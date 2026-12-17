"""Out-of-the-box demo script for NSynth 10-Family Musical Instrument Classification.

Loads the pre-trained ResNet18CRNNEnsemble checkpoint, runs FP32 inference on the held-out
nsynth-test sample 16 kHz mono WAV recordings in `demo/sample_wavs/` (or custom `--input-dir`),
prints a summary table, and writes predictions + spectrogram visualizations to `results/`.

Usage (from repository root):
    python demo/demo.py
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config
from src.utils import (
    WAV_NAME_PATTERN,
    display_path,
    get_runtime_device,
    load_pretrained_bundle,
    load_wav_spectrogram,
    peak_normalize_mel_db,
)


def _load_benchmark_test_acc(
    results_dir: Path,
    checkpoint_path: Path = config.DEFAULT_CHECKPOINT_PATH,
    expected_model_name: Optional[str] = None,
    expected_num_estimators: Optional[int] = None,
) -> Optional[float]:
    """Reads held-out nsynth-test Top-1 accuracy from evaluation_summary.json when matched to this checkpoint."""
    is_default_ckpt = checkpoint_path.resolve() == config.DEFAULT_CHECKPOINT_PATH.resolve()
    if not is_default_ckpt and results_dir.resolve() == config.RESULTS_DIR.resolve():
        return None
    candidates = [results_dir / "evaluation_summary.json"]
    if is_default_ckpt and results_dir.resolve() != config.RESULTS_DIR.resolve():
        candidates.append(config.RESULTS_DIR / "evaluation_summary.json")
    for candidate in candidates:
        if candidate.exists():
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
                if "test_top1_acc" not in payload:
                    continue
                if expected_model_name is not None and str(payload.get("model_name", "")) != expected_model_name:
                    continue
                if expected_num_estimators is not None and int(payload.get("num_estimators", -1)) != int(expected_num_estimators):
                    continue
                return float(payload["test_top1_acc"])
            except Exception:
                continue
    return None


def infer_true_family(wav_path: Path, active_families: Optional[Sequence[str]] = None) -> str:
    """Extracts ground-truth NSynth family label from standard filename prefix when present."""
    valid_families = set(config.FAMILY_TO_IDX if active_families is None else active_families)
    match = WAV_NAME_PATTERN.match(wav_path.name.lower())
    if match is not None:
        fam = match.group(1)
        return fam if fam in valid_families else "unknown"
    prefix = wav_path.stem.split("_")[0].lower()
    return prefix if prefix in valid_families else "unknown"


@torch.no_grad()
def run_demo(
    checkpoint_path: Path = config.DEFAULT_CHECKPOINT_PATH,
    input_dir: Path = config.SAMPLE_WAV_DIR,
    results_dir: Path = config.RESULTS_DIR,
    show_plot: bool = False,
    normalize_peak_dbfs: Optional[float] = None,
    trim_leading_silence_db: Optional[float] = None,
) -> pd.DataFrame:
    """Runs pre-trained model FP32 inference across all WAV clips in input_dir and saves results."""
    device, _, _ = get_runtime_device()
    model, feature_transform, ckpt = load_pretrained_bundle(checkpoint_path, device=device)
    dsp_cfg = ckpt.get("resolved_dsp_config", config.DEFAULT_DSP_CONFIG)
    results_dir.mkdir(parents=True, exist_ok=True)

    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    wav_files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".wav"
    )
    if not wav_files:
        raise FileNotFoundError(f"No .wav files found in {input_dir}")

    n_est = int(getattr(model, "num_estimators", 1))
    model_display = str(getattr(model, "model_name", model.__class__.__name__))
    print(
        f"Loaded pre-trained {model_display} ({checkpoint_path.name}, "
        f"estimators={n_est}, device={device})"
    )
    if "val_acc" in ckpt:
        val_f1_str = f" | Macro F1: {float(ckpt['val_macro_f1']):.4f}" if "val_macro_f1" in ckpt else ""
        val_loss_str = f" | NLL Loss: {float(ckpt['val_loss']):.4f}" if "val_loss" in ckpt else ""
        print(
            f"Checkpoint validation metrics -> Valid Acc: {100*float(ckpt['val_acc']):.2f}%"
            f"{val_f1_str}{val_loss_str}"
        )

    if input_dir.resolve() == config.SAMPLE_WAV_DIR.resolve():
        is_default_ckpt = checkpoint_path.resolve() == config.DEFAULT_CHECKPOINT_PATH.resolve()
        bench_acc = _load_benchmark_test_acc(
            results_dir,
            checkpoint_path=checkpoint_path,
            expected_model_name=model_display,
            expected_num_estimators=n_est,
        )
        if bench_acc is not None:
            print(
                f"Note: demo/sample_wavs/ contains {len(wav_files)} unseen-instrument clips from held-out nsynth-test "
                f"(full 4,096-clip nsynth-test benchmark accuracy is {100.0 * bench_acc:.2f}%)."
            )
        elif is_default_ckpt:
            print(
                f"Note: demo/sample_wavs/ contains {len(wav_files)} unseen-instrument clips from held-out nsynth-test "
                f"(full 4,096-clip nsynth-test benchmark: see README.md)."
            )
        else:
            print(
                f"Note: demo/sample_wavs/ contains {len(wav_files)} unseen-instrument clips from held-out nsynth-test "
                f"(evaluated with custom checkpoint {checkpoint_path.name})."
            )

    specs_list: List[np.ndarray] = []
    rows: List[Dict[str, object]] = []
    raw_conf_pcts: List[float] = []

    is_custom_input = input_dir.resolve() != config.SAMPLE_WAV_DIR.resolve()
    truncated_clips: List[str] = []
    quiet_clips = 0

    for wav_path in wav_files:
        audio, mel_db = load_wav_spectrogram(
            wav_path,
            dsp_config=dsp_cfg,
            normalize_peak_dbfs=normalize_peak_dbfs,
            trim_leading_silence_db=trim_leading_silence_db,
        )
        if len(audio) > int(dsp_cfg.num_samples):
            truncated_clips.append(
                f"{wav_path.name} ({len(audio) / float(dsp_cfg.sample_rate):.2f} s)"
            )
        if is_custom_input and normalize_peak_dbfs is None and audio.size > 0:
            peak_amp = float(np.max(np.abs(audio)))
            if peak_amp > 1e-6 and (20.0 * float(np.log10(peak_amp))) < -18.0:
                quiet_clips += 1
        specs_list.append(mel_db)

    if truncated_clips:
        max_sec = float(dsp_cfg.num_samples) / float(dsp_cfg.sample_rate)
        preview = ", ".join(truncated_clips[:3])
        extra = f" (+{len(truncated_clips) - 3} more)" if len(truncated_clips) > 3 else ""
        print(
            f"Note: {len(truncated_clips)} WAV clip(s) exceed {max_sec:.1f} s ({preview}{extra}); "
            f"truncated to the leading {max_sec:.1f} s window."
        )
    if quiet_clips > 0:
        print(
            f"Note: {quiet_clips} custom WAV clip(s) peak below -18 dBFS; "
            f"pass --normalize-peak-dbfs -1.0 to align Channel 1 loudness with NSynth."
        )

    # Mini-batched FP32 inference avoids GPU OOM on large --input-dir folders and eliminates CPU/GPU AMP drift
    infer_batch_size = max(1, int(config.BATCH_SIZE))
    prob_batches: List[np.ndarray] = []
    for start in range(0, len(specs_list), infer_batch_size):
        batch_mel = torch.from_numpy(
            np.stack(specs_list[start : start + infer_batch_size], axis=0)
        ).to(device)
        feat_5ch = feature_transform(batch_mel, augment=False)
        if hasattr(model, "predict_proba"):
            batch_probs = model.predict_proba(feat_5ch).cpu().numpy()
        else:
            batch_probs = torch.softmax(model(feat_5ch).float(), dim=1).cpu().numpy()
        prob_batches.append(batch_probs)
    probs = np.concatenate(prob_batches, axis=0)

    active_families = ckpt.get("resolved_active_families", config.ACTIVE_FAMILIES)
    for idx, wav_path in enumerate(wav_files):
        p_vec = probs[idx]
        top3_idx = np.argsort(p_vec)[::-1][:3]
        pred_idx = int(top3_idx[0])
        pred_fam = active_families[pred_idx]
        true_fam = infer_true_family(wav_path, active_families=active_families)
        raw_conf = float(100.0 * p_vec[pred_idx])
        raw_conf_pcts.append(raw_conf)
        top3_str = ", ".join(
            f"{active_families[i]} ({100*p_vec[i]:.1f}%)" for i in top3_idx
        )
        rows.append(
            {
                "filename": wav_path.name,
                "true_family": true_fam,
                "predicted_family": pred_fam,
                "confidence_pct": round(raw_conf, 2),
                "correct": (pred_fam == true_fam) if true_fam != "unknown" else None,
                "top_3_predictions": top3_str,
            }
        )

    df = pd.DataFrame(rows)
    csv_path = results_dir / "demo_predictions.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8", lineterminator="\n")

    known = df[df["true_family"] != "unknown"]
    if len(known) > 0:
        demo_acc = 100.0 * float(known["correct"].mean())
        print(f"\nEvaluated {len(df)} sample WAV clips -> Demo Accuracy: {demo_acc:.1f}% ({int(known['correct'].sum())}/{len(known)})")
    else:
        print(f"\nEvaluated {len(df)} WAV clips (ground-truth family not encoded in filenames):")
    print(df[["filename", "true_family", "predicted_family", "confidence_pct", "top_3_predictions"]].to_string(index=False))

    # Render spectrogram + prediction confidence grid
    n_show = min(len(wav_files), 10)
    if len(wav_files) > 10:
        print(
            f"\nNote: Rendering the first {n_show} of {len(wav_files)} WAV clips in demo_predictions.png; "
            f"all {len(wav_files)} predictions are saved in {csv_path.name}."
        )
    n_cols = min(5, n_show)
    n_rows = (n_show + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.7 * n_cols, 3.1 * n_rows), squeeze=False)

    for idx in range(n_rows * n_cols):
        r, c = divmod(idx, n_cols)
        ax = axes[r][c]
        if idx >= n_show:
            ax.axis("off")
            continue
        raw_spec = specs_list[idx].astype(np.float32)
        rel_spec, _ = peak_normalize_mel_db(raw_spec, top_db=dsp_cfg.top_db)
        row = rows[idx]
        ax.imshow(rel_spec, origin="lower", aspect="auto", cmap="magma", vmin=-dsp_cfg.top_db, vmax=0.0)
        status_ok = row["correct"]
        if status_ok is True:
            title_color = "#047857"
        elif status_ok is False:
            title_color = "#DC2626"
        else:
            title_color = "#1F2937"
        ax.set_title(
            f"True: {row['true_family']} | Pred: {row['predicted_family']}\nConf: {raw_conf_pcts[idx]:.1f}%",
            fontsize=8.8,
            color=title_color,
            fontweight="bold",
        )
        ax.set_xlabel(f"Frame (0–{dsp_cfg.n_frames - 1})", fontsize=8)
        if c == 0:
            ax.set_ylabel(f"Mel Bin (0–{dsp_cfg.n_mels - 1})", fontsize=8)

    fig.suptitle(
        f"NSynth Pre-Trained {model_display} Demo — Sample WAV Spectrograms & Predictions",
        y=1.02,
        fontsize=12,
    )
    plt.tight_layout()
    fig_path = results_dir / "demo_predictions.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    print(f"\nSaved demo predictions CSV  -> {display_path(csv_path)}")
    print(f"Saved demo visualization PNG -> {display_path(fig_path)}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NSynth instrument classification demo on sample WAVs.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=config.DEFAULT_CHECKPOINT_PATH,
        help="Path to pre-trained ResNet18CRNNEnsemble .pt checkpoint.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=config.SAMPLE_WAV_DIR,
        help="Directory containing 8/16/24/32-bit PCM or IEEE-float .wav files (auto-downmixed to mono and resampled to 16 kHz).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=config.RESULTS_DIR,
        help="Output directory for predictions CSV and spectrogram figure.",
    )
    parser.add_argument(
        "--normalize-peak-dbfs",
        type=float,
        default=None,
        help="Optional waveform peak-normalization target in dBFS (e.g., -1.0) before log-Mel extraction.",
    )
    parser.add_argument(
        "--trim-leading-silence-db",
        type=float,
        default=None,
        help="Optional leading-silence trim threshold in dB below clip peak (e.g., -50.0, with 10 ms pre-roll) for unaligned external recordings.",
    )
    args = parser.parse_args()
    run_demo(
        checkpoint_path=args.checkpoint,
        input_dir=args.input_dir,
        results_dir=args.results_dir,
        normalize_peak_dbfs=args.normalize_peak_dbfs,
        trim_leading_silence_db=args.trim_leading_silence_db,
    )


if __name__ == "__main__":
    main()
