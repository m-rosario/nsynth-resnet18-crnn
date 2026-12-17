"""Main entry point for training and evaluating the NSynth ResNet18CRNN classifier."""

import argparse
import json
import os
import platform
import sys
from pathlib import Path

# Configure deterministic cuBLAS workspace before importing torch / initializing CUDA
if "--no-deterministic" not in sys.argv:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

# Ensure repository root is importable whether invoked as `python src/main.py` or `python -m src.main`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from typing import Dict, Optional

import numpy as np
import torch

import config
from src.model import AcousticCoordinateTransform, ResNet18CRNNEnsemble
from src.utils import (
    FastSpectrogramBatchLoader,
    build_batch_loaders,
    cache_nsynth_split,
    compute_train_feature_stats,
    display_path,
    evaluate_ensemble_detailed,
    format_runtime_mode,
    get_runtime_device,
    load_nsynth_splits,
    load_pretrained_bundle,
    load_split_meta,
    plot_class_distribution,
    plot_feature_channels,
    plot_learning_curves,
    plot_sample_spectrograms,
    run_classical_baselines,
    save_evaluation_outputs,
    set_global_seed,
    train_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or evaluate the 5-Channel Coordinate-Aware SE-ResNet-18-CRNN on NSynth."
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate the saved checkpoint in checkpoints/nsynth_resnet18_crnn_best.pt.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=config.DEFAULT_CHECKPOINT_PATH,
        help="Path to save (training) or load (--eval-only) the model checkpoint.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=config.RESULTS_DIR,
        help="Directory to write generated figures, CSV training history, and JSON evaluation summary.",
    )
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS, help="Number of training epochs.")
    parser.add_argument("--warmup-epochs", type=int, default=config.WARMUP_EPOCHS, help="Linear warmup epochs.")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Training mini-batch size.")
    parser.add_argument(
        "--clips-per-family",
        type=int,
        default=config.CLIPS_PER_FAMILY,
        help="Balanced training clips per active instrument family.",
    )
    parser.add_argument(
        "--num-estimators",
        type=int,
        default=config.NUM_ESTIMATORS,
        help="Number of independent ResNet18CRNN estimators in the seed-diverse deep ensemble.",
    )
    parser.add_argument("--seed", type=int, default=config.SEED, help="Base deterministic random seed.")
    parser.add_argument(
        "--clean-bn-mode",
        choices=("off", "unconditional", "val_gated"),
        default=config.CLEAN_BN_MODE,
        help="Clean-BatchNorm population recalibration policy after Mixup training.",
    )
    parser.add_argument(
        "--run-baselines",
        action="store_true",
        help="Run classical pooled-Mel baselines (Uniform Random, Logistic Regression, MLP) and save results/baseline_comparison.json.",
    )
    parser.add_argument(
        "--deterministic",
        dest="deterministic",
        action="store_true",
        help="Enable deterministic PyTorch/cuDNN algorithms (enabled by default; disables cudnn.benchmark).",
    )
    parser.add_argument(
        "--no-deterministic",
        dest="deterministic",
        action="store_false",
        help="Disable deterministic algorithms and re-enable cudnn.benchmark for throughput.",
    )
    parser.set_defaults(deterministic=config.DETERMINISTIC)
    parser.add_argument("--eval-cache-dir", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error(f"--epochs must be >= 1, got {args.epochs}")
    if args.warmup_epochs < 0:
        parser.error(f"--warmup-epochs must be >= 0, got {args.warmup_epochs}")
    if args.batch_size < 1:
        parser.error(f"--batch-size must be >= 1, got {args.batch_size}")
    if args.clips_per_family < 1:
        parser.error(f"--clips-per-family must be >= 1, got {args.clips_per_family}")
    if args.num_estimators < 1:
        parser.error(f"--num-estimators must be >= 1, got {args.num_estimators}")
    return args


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device, use_amp, amp_device = get_runtime_device(deterministic=args.deterministic)

    print(f"Platform : {platform.system()} {platform.release()}")
    print(f"Python   : {platform.python_version()} | PyTorch : {torch.__version__}")
    print(
        f"Device   : {device}"
        + (f" ({torch.cuda.get_device_name(device.index or 0)}, AMP enabled)" if use_amp else "")
        + f" [{format_runtime_mode(device, args.deterministic)}]"
    )

    estimator_best_epochs = None
    train_clips_count = None
    valid_meta = None
    test_meta = None
    baseline_summary: Optional[Dict[str, object]] = None
    val_res: Optional[Dict[str, object]] = None
    test_res: Optional[Dict[str, object]] = None
    dsp_cfg = config.DEFAULT_DSP_CONFIG

    if args.eval_only:
        model, feature_transform, ckpt = load_pretrained_bundle(args.checkpoint, device=device)
        dsp_cfg = ckpt.get("resolved_dsp_config", config.DEFAULT_DSP_CONFIG)
        best_epoch = int(ckpt.get("epoch", 0))
        seed_used = int(ckpt.get("seed", args.seed))
        clips_per_family = int(ckpt.get("clips_per_family", args.clips_per_family))
        train_clips_count = int(ckpt.get("train_clips", clips_per_family * config.NUM_CLASSES))
        raw_est_epochs = ckpt.get("estimator_best_epochs")
        if raw_est_epochs is not None:
            estimator_best_epochs = [int(e) for e in raw_est_epochs]
        n_est = int(getattr(model, "num_estimators", 1))
        print(
            f"Loaded pre-trained checkpoint: {display_path(args.checkpoint)} "
            f"(estimators={n_est}, base_seed={seed_used}, epoch={best_epoch})"
        )

        args.results_dir.mkdir(parents=True, exist_ok=True)
        va_x_p, va_y_p, _ = cache_nsynth_split("valid", clips_per_family=None, dsp_config=dsp_cfg)
        te_x_p, te_y_p, _ = cache_nsynth_split("test", clips_per_family=None, dsp_config=dsp_cfg)
        valid_meta = load_split_meta("valid", clips_per_family=None, dsp_config=dsp_cfg)
        test_meta = load_split_meta("test", clips_per_family=None, dsp_config=dsp_cfg)

        valid_X = np.load(va_x_p).astype(np.float16, copy=False)
        valid_y = np.load(va_y_p).astype(np.int64)
        test_X = np.load(te_x_p).astype(np.float16, copy=False)
        test_y = np.load(te_y_p).astype(np.int64)

        stage_gpu = False
        if device.type == "cuda":
            try:
                free_bytes, _ = torch.cuda.mem_get_info()
                required_bytes = int((valid_X.nbytes + test_X.nbytes) * 2.2)
                stage_gpu = free_bytes >= max(required_bytes, int(1.5 * (1024 ** 3)))
            except Exception:
                stage_gpu = False

        eval_bs = args.batch_size * 2
        valid_loader = FastSpectrogramBatchLoader(
            valid_X, valid_y, batch_size=eval_bs, shuffle=False, device=device, stage_on_device=stage_gpu
        )
        test_loader = FastSpectrogramBatchLoader(
            test_X, test_y, batch_size=eval_bs, shuffle=False, device=device, stage_on_device=stage_gpu
        )
        print(
            f"Evaluation batches -> Valid: {len(valid_loader)} ({len(valid_y):,} clips) | "
            f"Test: {len(test_loader)} ({len(test_y):,} clips) (GPU-staged tensors: {stage_gpu})"
        )

        if args.run_baselines:
            val_cache = (args.eval_cache_dir / "valid_eval.npz") if args.eval_cache_dir is not None else None
            test_cache = (args.eval_cache_dir / "test_eval.npz") if args.eval_cache_dir is not None else None
            val_res = evaluate_ensemble_detailed(
                model, feature_transform, valid_loader, extract_attention=False, cache_path=val_cache
            )
            test_res = evaluate_ensemble_detailed(
                model, feature_transform, test_loader, extract_attention=True, cache_path=test_cache
            )
            tr_x_p, tr_y_p, _ = cache_nsynth_split(
                "train", clips_per_family=clips_per_family, dsp_config=dsp_cfg
            )
            train_X = np.load(tr_x_p).astype(np.float16, copy=False)
            train_y = np.load(tr_y_p).astype(np.int64)
            baseline_summary = run_classical_baselines(
                train_X=train_X,
                train_y=train_y,
                valid_X=valid_X,
                valid_y=valid_y,
                test_X=test_X,
                test_y=test_y,
                valid_meta=valid_meta,
                test_meta=test_meta,
                seed=seed_used,
                top_db=dsp_cfg.top_db,
                out_path=args.results_dir / "baseline_comparison.json",
                reference_valid_pred=val_res["y_pred"],
                reference_test_pred=test_res["y_pred"],
            )
            del train_X, train_y

        if baseline_summary is None:
            baseline_file = args.results_dir / "baseline_comparison.json"
            is_default_ckpt = args.checkpoint.resolve() == config.DEFAULT_CHECKPOINT_PATH.resolve()
            if baseline_file.exists() and is_default_ckpt:
                try:
                    cand = json.loads(baseline_file.read_text(encoding="utf-8"))
                    if (
                        int(cand.get("train_clips", -1)) == int(train_clips_count)
                        and int(cand.get("valid_clips", -1)) == int(len(valid_y))
                        and int(cand.get("test_clips", -1)) == int(len(test_y))
                        and int(cand.get("seed", -1)) == int(seed_used)
                    ):
                        baseline_summary = cand
                    else:
                        print(
                            f"Note: Skipping {display_path(baseline_file)} (split/seed mismatch with checkpoint); "
                            f"pass --run-baselines to regenerate."
                        )
                except Exception:
                    baseline_summary = None
            elif baseline_file.exists() and not is_default_ckpt:
                print(
                    f"Note: Not embedding pre-existing {display_path(baseline_file)} for custom checkpoint "
                    f"{args.checkpoint.name}; pass --run-baselines to compute matched baselines."
                )
    else:
        for folder in (config.CACHE_DIR, config.SAMPLE_WAV_DIR, args.checkpoint.parent, args.results_dir):
            folder.mkdir(parents=True, exist_ok=True)

        model_cfg = config.DEFAULT_MODEL_CONFIG
        splits = load_nsynth_splits(clips_per_family=args.clips_per_family, dsp_config=dsp_cfg)
        train_X, train_y, train_meta = splits["train"]
        valid_X, valid_y, valid_meta = splits["valid"]
        test_X, test_y, test_meta = splits["test"]
        train_clips_count = len(train_y)

        plot_class_distribution(
            train_y, valid_y, test_y, out_path=args.results_dir / "class_distribution.png", show=False
        )
        plot_sample_spectrograms(
            train_X, train_y, train_meta, out_path=args.results_dir / "sample_spectrograms.png", show=False
        )

        train_loader, valid_loader, test_loader, stage_gpu = build_batch_loaders(
            train_X, train_y, valid_X, valid_y, test_X, test_y,
            device=device, batch_size=args.batch_size, seed=args.seed,
        )
        print(
            f"Batches -> Train: {len(train_loader)} | Valid: {len(valid_loader)} | "
            f"Test: {len(test_loader)} (GPU-staged tensors: {stage_gpu})"
        )

        feature_stats = compute_train_feature_stats(train_X, device=device, dsp_config=dsp_cfg)
        feature_transform = AcousticCoordinateTransform(feature_stats, dsp_config=dsp_cfg).to(device)
        plot_feature_channels(
            train_X, train_y, feature_transform, device=device,
            out_path=args.results_dir / "acoustic_feature_channels.png", show=False,
            train_meta=train_meta,
        )

        probe_model = ResNet18CRNNEnsemble(
            num_estimators=args.num_estimators, model_config=model_cfg
        ).to(device)
        per_est_params = sum(p.numel() for p in probe_model.estimators[0].parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in probe_model.parameters() if p.requires_grad)

        with torch.no_grad():
            dummy_x = torch.zeros(2, config.IN_CHANNELS, dsp_cfg.n_mels, dsp_cfg.n_frames, device=device)
            dummy_out = probe_model(dummy_x)
            if dummy_out.shape != (2, config.NUM_CLASSES):
                raise RuntimeError(f"Unexpected output shape: {tuple(dummy_out.shape)}")
            dummy_probs = probe_model.predict_proba(dummy_x)
            ones = torch.ones(2, device=device)
            if not torch.allclose(dummy_probs.sum(dim=1), ones, atol=1e-5):
                raise RuntimeError("ResNet18CRNNEnsemble.predict_proba() outputs did not sum to 1.")
            if not torch.allclose(dummy_out.exp().sum(dim=1), ones, atol=1e-5):
                raise RuntimeError("ResNet18CRNNEnsemble log-probabilities did not normalize to 1.")
        print(
            f"ResNet18CRNN parameters per estimator: {per_est_params:,} "
            f"({args.num_estimators} estimators = {total_params:,} total)"
        )
        del probe_model

        model, history_df, best_info = train_model(
            feature_transform=feature_transform,
            feature_stats=feature_stats,
            train_loader=train_loader,
            valid_loader=valid_loader,
            device=device,
            use_amp=use_amp,
            amp_device=amp_device,
            num_epochs=args.epochs,
            warmup_epochs=args.warmup_epochs,
            seed=args.seed,
            num_estimators=args.num_estimators,
            checkpoint_path=args.checkpoint,
            results_dir=args.results_dir,
            clean_bn_mode=args.clean_bn_mode,
            dsp_config=dsp_cfg,
            model_config=model_cfg,
        )
        best_epoch = int(best_info["best_epoch"])
        seed_used = args.seed
        clips_per_family = args.clips_per_family
        raw_est_epochs = best_info.get("estimator_best_epochs")
        if raw_est_epochs is not None:
            estimator_best_epochs = [int(e) for e in raw_est_epochs]
        plot_learning_curves(
            history_df,
            best_epoch=best_epoch,
            out_path=args.results_dir / "learning_curves.png",
            show=False,
            best_info=best_info,
        )

        if args.run_baselines:
            val_cache = (args.eval_cache_dir / "valid_eval.npz") if args.eval_cache_dir is not None else None
            test_cache = (args.eval_cache_dir / "test_eval.npz") if args.eval_cache_dir is not None else None
            val_res = evaluate_ensemble_detailed(
                model, feature_transform, valid_loader, extract_attention=False, cache_path=val_cache
            )
            test_res = evaluate_ensemble_detailed(
                model, feature_transform, test_loader, extract_attention=True, cache_path=test_cache
            )
            baseline_summary = run_classical_baselines(
                train_X=train_X,
                train_y=train_y,
                valid_X=valid_X,
                valid_y=valid_y,
                test_X=test_X,
                test_y=test_y,
                valid_meta=valid_meta,
                test_meta=test_meta,
                seed=args.seed,
                top_db=dsp_cfg.top_db,
                out_path=args.results_dir / "baseline_comparison.json",
                reference_valid_pred=val_res["y_pred"],
                reference_test_pred=test_res["y_pred"],
            )
        elif (args.results_dir / "baseline_comparison.json").exists():
            baseline_file = args.results_dir / "baseline_comparison.json"
            is_default_ckpt = args.checkpoint.resolve() == config.DEFAULT_CHECKPOINT_PATH.resolve()
            is_default_results = args.results_dir.resolve() == config.RESULTS_DIR.resolve()
            if is_default_ckpt or not is_default_results:
                try:
                    stale_payload = json.loads(baseline_file.read_text(encoding="utf-8"))
                    stripped = False
                    for entry in stale_payload.get("baselines", {}).values():
                        if isinstance(entry, dict) and "paired_ensemble_minus_baseline" in entry:
                            del entry["paired_ensemble_minus_baseline"]
                            stripped = True
                    if stripped:
                        baseline_file.write_text(
                            json.dumps(stale_payload, indent=2), encoding="utf-8", newline="\n"
                        )
                except Exception:
                    pass
                print(
                    f"Note: Existing {display_path(baseline_file)} was not regenerated for this training run "
                    f"(stale paired ensemble CIs cleared); pass --run-baselines to refresh paired baseline CIs."
                )
            else:
                print(
                    f"Note: Preserving tracked {display_path(baseline_file)} during custom-checkpoint run "
                    f"({args.checkpoint.name}); pass --run-baselines (and optionally --results-dir) to compute matched baselines."
                )

    save_evaluation_outputs(
        model=model,
        feature_transform=feature_transform,
        valid_loader=valid_loader,
        test_loader=test_loader,
        use_amp=False,
        amp_device=amp_device,
        best_epoch=best_epoch,
        seed=seed_used,
        clips_per_family=clips_per_family,
        train_clips=train_clips_count,
        estimator_best_epochs=estimator_best_epochs,
        results_dir=args.results_dir,
        show_plots=False,
        valid_meta=valid_meta,
        test_meta=test_meta,
        baseline_summary=baseline_summary,
        dsp_config=dsp_cfg,
        eval_cache_dir=args.eval_cache_dir,
        val_res=val_res,
        test_res=test_res,
    )


if __name__ == "__main__":
    main()
