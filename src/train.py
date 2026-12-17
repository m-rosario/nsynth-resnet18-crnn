"""Deterministic runtime setup, Mixup, Clean-BN exact population stats, training, and checkpoint I/O."""

import hashlib
import os
from pathlib import Path
import random
import time
from typing import Dict, List, Optional, Tuple, Union
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from src.data import FastSpectrogramBatchLoader, _atomic_save_npz, _atomic_write_text
from src.dsp import display_path
from src.model import (
    AcousticCoordinateTransform,
    ResNet18CRNN,
    ResNet18CRNNEnsemble,
)


def set_global_seed(seed: int = config.SEED) -> None:
    """Seeds Python, NumPy, and PyTorch RNGs for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_runtime_device(
    deterministic: bool = config.DETERMINISTIC,
) -> Tuple[torch.device, bool, str]:
    """Detects CUDA / MPS / CPU accelerator and mixed-precision (AMP) availability."""
    if torch.cuda.is_available():
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        else:
            torch.use_deterministic_algorithms(False)
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.use_deterministic_algorithms(bool(deterministic), warn_only=True)
        device = torch.device("mps")
    else:
        # CPU oneDNN (mkldnn) AVX2 kernels are already bit-for-bit deterministic in FP32
        # and ~4x faster than reference loops disabled by use_deterministic_algorithms(True).
        torch.use_deterministic_algorithms(False)
        if hasattr(torch, "set_flush_denormal"):
            torch.set_flush_denormal(True)
        device = torch.device("cpu")
    use_amp = device.type == "cuda"
    amp_device = "cuda" if use_amp else "cpu"
    return device, use_amp, amp_device


def format_runtime_mode(
    device: torch.device,
    deterministic: bool = config.DETERMINISTIC,
) -> str:
    """Returns an accurate human-readable runtime execution-mode label for device."""
    if device.type == "cuda":
        return "deterministic, warn_only" if deterministic else "cudnn.benchmark"
    if device.type == "mps":
        return "deterministic, warn_only" if deterministic else "non-deterministic"
    return "oneDNN FP32, flush_denormal"


def compute_epoch_lr(
    epoch_1idx: int,
    total_epochs: int = config.NUM_EPOCHS,
    warmup_epochs: int = config.WARMUP_EPOCHS,
    peak_lr: float = config.LEARNING_RATE,
    min_lr: float = config.MIN_LR,
) -> float:
    """Linear warmup to peak_lr followed by smooth cosine annealing to min_lr."""
    if total_epochs <= 1:
        return peak_lr
    effective_warmup = min(warmup_epochs, total_epochs)
    if effective_warmup >= 1 and epoch_1idx <= effective_warmup:
        return peak_lr * (epoch_1idx / float(effective_warmup))
    decay_start = max(effective_warmup, 1)
    progress = (epoch_1idx - decay_start) / max(total_epochs - decay_start, 1)
    cosine = 0.5 * (1.0 + np.cos(np.pi * min(max(progress, 0.0), 1.0)))
    return float(min_lr + (peak_lr - min_lr) * cosine)


def mixup_batch(
    xb: torch.Tensor,
    yb: torch.Tensor,
    alpha: float = config.MIXUP_ALPHA,
    prob: float = config.MIXUP_PROB,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Applies convex feature-space Mixup over standardized log-Mel and derivative channels.

    Mixup runs after ``AcousticCoordinateTransform(..., augment=True)`` and interpolates
    channels ``0..3`` (standardized Peak-Norm Mel, Crest Mel, ``Delta_t``, ``Delta_f``)
    with dominant weight ``lam >= 0.5`` while partially filling SpecAugment ``0.0``-masked
    bands from the paired clip and leaving channel ``4`` (``FreqCoord``) invariant.
    """
    if xb.size(0) <= 1 or alpha <= 0.0 or prob <= 0.0:
        return xb, yb, yb, 1.0

    if generator is not None:
        p_val = float(torch.rand(1, generator=generator, device="cpu").item())
        if p_val >= prob:
            return xb, yb, yb, 1.0
        beta_seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator, device="cpu").item())
        raw_lam = float(np.random.default_rng(beta_seed).beta(alpha, alpha))
        perm = torch.randperm(xb.size(0), generator=generator, device="cpu").to(xb.device)
    else:
        if float(torch.rand(1, device="cpu").item()) >= prob:
            return xb, yb, yb, 1.0
        raw_lam = float(np.random.beta(alpha, alpha))
        perm = torch.randperm(xb.size(0), device="cpu").to(xb.device)

    lam = max(raw_lam, 1.0 - raw_lam)
    mixed_xb = lam * xb + (1.0 - lam) * xb[perm]
    return mixed_xb, yb, yb[perm], lam


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    feature_transform: AcousticCoordinateTransform,
    loader: FastSpectrogramBatchLoader,
    use_amp: bool = False,
    amp_device: str = "cpu",
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Evaluates unsmoothed NLL/cross-entropy loss, Top-1 accuracy, and Macro F1 on a split (FP32 by default)."""
    eval_criterion: nn.Module = (
        nn.NLLLoss() if isinstance(model, ResNet18CRNNEnsemble) else nn.CrossEntropyLoss()
    )
    model.eval()
    loss_sum = 0.0
    n_total = 0
    preds_all: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []

    for raw_xb, yb in loader:
        xb = feature_transform(raw_xb, augment=False)
        with torch.amp.autocast(device_type=amp_device, enabled=use_amp):
            logits = model(xb)
            loss = eval_criterion(logits.float(), yb)
        bs = yb.size(0)
        loss_sum += float(loss.item()) * bs
        n_total += bs
        preds_all.append(logits.argmax(dim=1).cpu().numpy())
        targets_all.append(yb.cpu().numpy())

    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(targets_all)
    avg_loss = loss_sum / max(n_total, 1)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1, y_true, y_pred


def _compute_model_state_fingerprint(model: nn.Module) -> str:
    """Computes a fast SHA-256 fingerprint over model architecture keys, shapes, and boundary tensor samples."""
    digest = hashlib.sha256()
    digest.update(model.__class__.__name__.encode("utf-8"))
    for key, val in model.state_dict().items():
        digest.update(f"|{key}:{tuple(val.shape)}:{val.dtype}".encode("ascii"))
        flat = val.detach().cpu().reshape(-1)
        n = int(flat.numel())
        if n > 0:
            head = flat[: min(16, n)].float().numpy().tobytes()
            digest.update(head)
            if n > 16:
                tail = flat[-min(16, n) :].float().numpy().tobytes()
                digest.update(tail)
    return digest.hexdigest()


@torch.no_grad()
def evaluate_ensemble_detailed(
    model: nn.Module,
    feature_transform: AcousticCoordinateTransform,
    loader: FastSpectrogramBatchLoader,
    extract_attention: bool = True,
    cache_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Single-pass FP32 evaluation extracting ensemble predictions, per-estimator predictions, and attention."""
    model.eval()
    has_ensemble = hasattr(model, "estimators") and len(model.estimators) > 0
    eval_criterion: nn.Module = nn.NLLLoss() if has_ensemble else nn.CrossEntropyLoss()
    num_est = len(model.estimators) if has_ensemble else 1
    model_fp = _compute_model_state_fingerprint(model) if cache_path is not None else ""

    if cache_path is not None and cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                n_cached = int(cached["n_samples"])
                est_cached = int(cached["num_estimators"])
                cached_fp = (
                    str(cached["model_fingerprint"].item())
                    if "model_fingerprint" in cached.files
                    else ""
                )
                has_attn_arr = "attn_all" in cached.files
                if (
                    n_cached == int(loader.n_samples)
                    and est_cached == num_est
                    and cached_fp == model_fp
                    and (not extract_attention or has_attn_arr)
                ):
                    return {
                        "loss": float(cached["loss"]),
                        "y_true": cached["y_true"],
                        "y_pred": cached["y_pred"],
                        "per_est_preds": [cached[f"est_pred_{i}"] for i in range(num_est)],
                        "attn_all": cached["attn_all"] if has_attn_arr else None,
                    }
        except Exception:
            pass

    loss_sum = 0.0
    n_total = 0
    y_true_chunks: List[np.ndarray] = []
    y_pred_chunks: List[np.ndarray] = []
    est_pred_chunks: List[List[np.ndarray]] = [[] for _ in range(num_est)]
    attn_chunks: List[np.ndarray] = []

    for raw_xb, yb in loader:
        xb = feature_transform(raw_xb, augment=False)
        bs = yb.size(0)

        if has_ensemble:
            log_probs_list: List[torch.Tensor] = []
            attn_sum: Optional[torch.Tensor] = None
            for est_idx, est in enumerate(model.estimators):
                if extract_attention and hasattr(est, "attn"):
                    logits_e, attn_e = est(xb, return_attention=True)
                    attn_f32 = attn_e.float()
                    attn_sum = attn_f32 if attn_sum is None else (attn_sum + attn_f32)
                else:
                    logits_e = est(xb)
                logits_f32 = logits_e.float()
                log_probs_list.append(F.log_softmax(logits_f32, dim=1))
                est_pred_chunks[est_idx].append(logits_f32.argmax(dim=1).cpu().numpy())

            if num_est == 1:
                ens_out = log_probs_list[0]
            else:
                ens_out = torch.logsumexp(torch.stack(log_probs_list, dim=0), dim=0) - np.log(
                    float(num_est)
                )
            loss = eval_criterion(ens_out, yb)
            y_pred_chunks.append(ens_out.argmax(dim=1).cpu().numpy())
            if extract_attention and attn_sum is not None:
                attn_chunks.append((attn_sum / float(num_est)).cpu().numpy())
        else:
            supports_attn = False
            if extract_attention and hasattr(model, "attn"):
                try:
                    out = model(xb, return_attention=True)
                    supports_attn = isinstance(out, tuple) and len(out) == 2
                except TypeError:
                    supports_attn = False
                if supports_attn:
                    logits, attn = out
                    attn_chunks.append(attn.float().cpu().numpy())
                else:
                    logits = model(xb)
            else:
                logits = model(xb)
            logits_f32 = logits.float()
            loss = eval_criterion(logits_f32, yb)
            preds = logits_f32.argmax(dim=1).cpu().numpy()
            y_pred_chunks.append(preds)
            est_pred_chunks[0].append(preds)

        loss_sum += float(loss.item()) * bs
        n_total += bs
        y_true_chunks.append(yb.cpu().numpy())

    y_true = np.concatenate(y_true_chunks)
    y_pred = np.concatenate(y_pred_chunks)
    per_est_preds = [np.concatenate(chunks) for chunks in est_pred_chunks]
    attn_all = np.concatenate(attn_chunks, axis=0) if attn_chunks else None
    res: Dict[str, object] = {
        "loss": loss_sum / max(n_total, 1),
        "y_true": y_true,
        "y_pred": y_pred,
        "per_est_preds": per_est_preds,
        "attn_all": attn_all,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        save_payload: Dict[str, object] = {
            "n_samples": np.asarray(n_total, dtype=np.int64),
            "num_estimators": np.asarray(num_est, dtype=np.int64),
            "model_fingerprint": np.asarray(model_fp),
            "loss": np.asarray(res["loss"], dtype=np.float64),
            "y_true": y_true,
            "y_pred": y_pred,
        }
        for est_idx, ep_arr in enumerate(per_est_preds):
            save_payload[f"est_pred_{est_idx}"] = ep_arr
        if attn_all is not None:
            save_payload["attn_all"] = attn_all
        _atomic_save_npz(cache_path, **save_payload)
    return res


@torch.no_grad()
def evaluate_subset_indices(
    model: nn.Module,
    feature_transform: AcousticCoordinateTransform,
    loader: FastSpectrogramBatchLoader,
    indices: torch.Tensor,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Evaluates clean unsmoothed cross-entropy, accuracy, and Macro F1 on fixed subset indices."""
    eval_criterion: nn.Module = (
        nn.NLLLoss() if isinstance(model, ResNet18CRNNEnsemble) else nn.CrossEntropyLoss()
    )
    was_training = model.training
    model.eval()

    loss_sum = 0.0
    n_total = 0
    preds_all: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []

    step = max(loader.batch_size * 2, 64)
    for start in range(0, int(indices.numel()), step):
        idx = indices[start : start + step]
        raw_xb = loader.specs.index_select(0, idx)
        yb = loader.labels.index_select(0, idx)
        if raw_xb.device != device:
            raw_xb = raw_xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
        xb = feature_transform(raw_xb, augment=False)
        logits = model(xb).float()
        loss = eval_criterion(logits, yb)
        bs = yb.size(0)
        loss_sum += float(loss.item()) * bs
        n_total += bs
        preds_all.append(logits.argmax(dim=1).cpu().numpy())
        targets_all.append(yb.cpu().numpy())

    if was_training:
        model.train()

    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(targets_all)
    return (
        loss_sum / max(n_total, 1),
        float(accuracy_score(y_true, y_pred)),
        float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    )


def build_adamw_optimizer(model: nn.Module) -> torch.optim.AdamW:
    """Applies decoupled weight decay strictly to weight matrices (ndim >= 2), excluding Norm scales and biases."""
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": config.WEIGHT_DECAY},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=config.LEARNING_RATE,
    )


@torch.no_grad()
def _build_clean_bn_calibration_indices(
    labels_tensor: torch.Tensor,
    max_clips: int = config.BN_CALIBRATION_CLIPS,
    seed: int = config.SEED,
) -> torch.Tensor:
    """Selects the first per_class clips per family in archive order and deterministically shuffles them."""
    labels_np = labels_tensor.detach().cpu().numpy()
    per_class = max(1, max_clips // config.NUM_CLASSES)
    chosen: List[np.ndarray] = []
    for cls_idx in range(config.NUM_CLASSES):
        cls_matches = np.where(labels_np == cls_idx)[0]
        if len(cls_matches) > 0:
            chosen.append(cls_matches[: min(per_class, len(cls_matches))])
    merged = np.concatenate(chosen) if chosen else np.arange(min(len(labels_np), max_clips))
    rng = np.random.default_rng(seed)
    rng.shuffle(merged)
    return torch.from_numpy(merged).to(labels_tensor.device)


@torch.no_grad()
def compute_exact_bn_population_stats(
    model: nn.Module,
    feature_transform: AcousticCoordinateTransform,
    train_loader: FastSpectrogramBatchLoader,
    cal_indices: torch.Tensor,
    device: torch.device,
) -> int:
    """Computes exact sample-weighted population mean and Bessel-corrected variance across cal_indices.

    Calibrates BatchNorm layers sequentially in topological execution order in ``eval()``
    mode (short-circuiting downstream layers once a target layer has been observed) using
    numerically stable Chan parallel mean/variance accumulation in ``float64`` so
    downstream layers always receive inputs normalized by exact upstream population stats
    without batch-size, accumulation-order, or catastrophic-cancellation bias.
    """
    bn_layers: List[nn.Module] = [
        mod for mod in model.modules() if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d))
    ]
    n_cal = int(cal_indices.numel())
    if not bn_layers or n_cal == 0:
        return 0

    model.eval()

    # 1. Discover exact topological execution order and per-forward call count via a 1-sample dry run.
    ordered_bn_layers: List[nn.Module] = []
    calls_per_forward: Dict[int, int] = {}
    probe_handles = []

    def _make_probe_hook(target_mod: nn.Module):
        def _probe_hook(_mod: nn.Module, _inputs: Tuple[torch.Tensor, ...]) -> None:
            mid = id(target_mod)
            if mid not in calls_per_forward:
                ordered_bn_layers.append(target_mod)
                calls_per_forward[mid] = 0
            calls_per_forward[mid] += 1

        return _probe_hook

    for mod in bn_layers:
        probe_handles.append(mod.register_forward_pre_hook(_make_probe_hook(mod)))
    try:
        idx0 = cal_indices[:1]
        raw0 = train_loader.specs.index_select(0, idx0)
        if raw0.device != device:
            raw0 = raw0.to(device, non_blocking=True)
        xb0 = feature_transform(raw0, augment=False)
        model(xb0)
    finally:
        for h in probe_handles:
            h.remove()

    if not ordered_bn_layers:
        return 0

    class _StopBNForward(Exception):
        """Internal control-flow signal to halt forward pass right after capturing a layer's inputs."""

    def _make_stats_hook(
        acc_mean: torch.Tensor,
        acc_m2: torch.Tensor,
        state: Dict[str, int],
        max_calls: int,
    ):
        def _stats_hook(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
            x = inputs[0].detach().double()
            if x.ndim == 2:
                reduce_dims: Tuple[int, ...] = (0,)
                n_b = int(x.shape[0])
                mean_shape: Tuple[int, ...] = (1, -1)
            elif x.ndim == 3:
                reduce_dims = (0, 2)
                n_b = int(x.shape[0]) * int(x.shape[2])
                mean_shape = (1, -1, 1)
            elif x.ndim == 4:
                reduce_dims = (0, 2, 3)
                n_b = int(x.shape[0]) * int(x.shape[2]) * int(x.shape[3])
                mean_shape = (1, -1, 1, 1)
            else:
                raise ValueError(
                    f"Unsupported BatchNorm input tensor rank {x.ndim} (expected 2, 3, or 4)."
                )
            if n_b > 0:
                b_mean = x.mean(dim=reduce_dims)
                b_centered = x - b_mean.view(mean_shape)
                b_m2 = (b_centered * b_centered).sum(dim=reduce_dims)
                n_a = state["total_n"]
                if n_a == 0:
                    acc_mean.copy_(b_mean)
                    acc_m2.copy_(b_m2)
                else:
                    n_new = float(n_a + n_b)
                    delta = b_mean - acc_mean
                    acc_mean.add_(delta * (float(n_b) / n_new))
                    acc_m2.add_(b_m2 + (delta * delta) * (float(n_a) * float(n_b) / n_new))
                state["total_n"] = n_a + n_b
            state["batch_calls"] += 1
            if state["batch_calls"] >= max_calls:
                raise _StopBNForward()

        return _stats_hook

    step = max(train_loader.batch_size * 2, 64)
    last_n_batches = 0

    # 2. Sequentially compute exact population mean/var per BN layer in topological order.
    for layer in ordered_bn_layers:
        target_calls = calls_per_forward.get(id(layer), 0)
        if target_calls <= 0:
            continue
        ch = int(layer.num_features)
        pop_mean = torch.zeros(ch, dtype=torch.float64, device=device)
        pop_m2 = torch.zeros(ch, dtype=torch.float64, device=device)
        hook_state = {"total_n": 0, "batch_calls": 0}

        handle = layer.register_forward_pre_hook(
            _make_stats_hook(pop_mean, pop_m2, hook_state, target_calls)
        )
        n_batches = 0
        try:
            for start in range(0, n_cal, step):
                idx = cal_indices[start : start + step]
                raw_xb = train_loader.specs.index_select(0, idx)
                if raw_xb.device != device:
                    raw_xb = raw_xb.to(device, non_blocking=True)
                xb = feature_transform(raw_xb, augment=False)
                hook_state["batch_calls"] = 0
                try:
                    model(xb)
                except _StopBNForward:
                    pass
                n_batches += 1
        finally:
            handle.remove()

        last_n_batches = n_batches
        total_n = hook_state["total_n"]
        if total_n <= 1:
            continue
        pop_var = pop_m2.clamp(min=0.0) / float(total_n - 1)
        if layer.running_mean is not None:
            layer.running_mean.copy_(pop_mean.to(layer.running_mean.dtype))
        if layer.running_var is not None:
            layer.running_var.copy_(pop_var.to(layer.running_var.dtype))
        if hasattr(layer, "num_batches_tracked") and layer.num_batches_tracked is not None:
            layer.num_batches_tracked.fill_(n_batches)

    return last_n_batches


@torch.no_grad()
def _maybe_recalibrate_clean_bn(
    model: nn.Module,
    best_state: Dict[str, torch.Tensor],
    raw_val_metrics: Tuple[float, float, float],
    feature_transform: AcousticCoordinateTransform,
    train_loader: FastSpectrogramBatchLoader,
    valid_loader: FastSpectrogramBatchLoader,
    cal_indices: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    amp_device: str,
    mode: str = config.CLEAN_BN_MODE,
) -> Tuple[Dict[str, torch.Tensor], float, float, float, bool]:
    """Computes exact unaugmented BatchNorm population stats under mode ('off'|'unconditional'|'val_gated').

    Empirical note: on the locked 3-estimator NSynth benchmark run, ``val_gated`` rejected
    clean-BN updates for Estimators 1 & 2 and accepted Estimator 3 (+0.0079 pp validation gain).
    Use ``--clean-bn-mode off`` when skipping the post-training topological calibration pass is
    preferred for faster turnaround.
    """
    _ = use_amp  # Run BN calibration and validation check in FP32 for CPU/GPU reproducibility
    raw_loss, raw_acc, raw_f1 = raw_val_metrics
    if mode == "off":
        return best_state, raw_loss, raw_acc, raw_f1, False
    if mode not in ("unconditional", "val_gated"):
        raise ValueError(f"Unsupported clean_bn_mode={mode!r}; expected 'off', 'unconditional', or 'val_gated'.")

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    compute_exact_bn_population_stats(
        model=model,
        feature_transform=feature_transform,
        train_loader=train_loader,
        cal_indices=cal_indices,
        device=device,
    )

    cal_loss, cal_acc, cal_f1, _, _ = evaluate_model(
        model, feature_transform, valid_loader, use_amp=False, amp_device=amp_device
    )
    if mode == "unconditional":
        cal_state = {k: tensor.detach().cpu().clone() for k, tensor in model.state_dict().items()}
        return cal_state, cal_loss, cal_acc, cal_f1, True

    raw_score = 0.5 * raw_acc + 0.5 * raw_f1
    cal_score = 0.5 * cal_acc + 0.5 * cal_f1
    if cal_score > raw_score + 1e-5:
        cal_state = {k: tensor.detach().cpu().clone() for k, tensor in model.state_dict().items()}
        return cal_state, cal_loss, cal_acc, cal_f1, True
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return best_state, raw_loss, raw_acc, raw_f1, False


def train_model(
    feature_transform: AcousticCoordinateTransform,
    feature_stats: Dict[str, np.ndarray],
    train_loader: FastSpectrogramBatchLoader,
    valid_loader: FastSpectrogramBatchLoader,
    device: torch.device,
    use_amp: bool,
    amp_device: str,
    num_epochs: Optional[int] = None,
    warmup_epochs: Optional[int] = None,
    seed: Optional[int] = None,
    num_estimators: Optional[int] = None,
    checkpoint_path: Path = config.DEFAULT_CHECKPOINT_PATH,
    results_dir: Path = config.RESULTS_DIR,
    clean_bn_mode: str = config.CLEAN_BN_MODE,
    dsp_config: Optional[config.DSPConfig] = None,
    model_config: Optional[config.ModelConfig] = None,
) -> Tuple[nn.Module, pd.DataFrame, Dict[str, object]]:
    """Trains a homogeneous ResNet18CRNNEnsemble and saves a self-describing checkpoint."""
    if num_epochs is None:
        num_epochs = config.NUM_EPOCHS
    if warmup_epochs is None:
        warmup_epochs = config.WARMUP_EPOCHS
    if seed is None:
        seed = config.SEED
    if num_estimators is None:
        num_estimators = config.NUM_ESTIMATORS

    dsp_cfg = config.DEFAULT_DSP_CONFIG if dsp_config is None else dsp_config
    model_cfg = config.DEFAULT_MODEL_CONFIG if model_config is None else model_config

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_criterion = nn.CrossEntropyLoss(label_smoothing=config.LABEL_SMOOTHING)
    cal_indices = _build_clean_bn_calibration_indices(train_loader.labels, seed=seed)

    estimator_states: List[Dict[str, torch.Tensor]] = []
    estimator_seeds: List[int] = []
    estimator_best_epochs: List[int] = []
    estimator_val_accs: List[float] = []
    estimator_val_f1s: List[float] = []
    estimator_clean_bn_accepted: List[bool] = []
    history: List[Dict[str, Union[int, float]]] = []
    train_start = time.perf_counter()

    for est_idx in range(num_estimators):
        est_num = est_idx + 1
        est_seed = int(seed + est_idx * config.SEED_STRIDE)
        estimator_seeds.append(est_seed)
        if num_estimators > 1:
            print(
                f"\n{'=' * 84}\n"
                f"Training ResNet18CRNN Estimator {est_num}/{num_estimators} "
                f"(seed={est_seed}, {num_epochs} epochs)\n"
                f"{'=' * 84}"
            )

        set_global_seed(est_seed)
        aug_gen = torch.Generator(device="cpu").manual_seed(est_seed + 17)
        if train_loader.shuffle:
            train_loader.reset_seed(est_seed)

        est_net = ResNet18CRNN.from_model_config(model_cfg).to(device)
        optimizer = build_adamw_optimizer(est_net)
        scaler = (
            torch.amp.GradScaler(amp_device, enabled=use_amp)
            if hasattr(torch.amp, "GradScaler")
            else torch.cuda.amp.GradScaler(enabled=use_amp)
        )

        best_score = -1.0
        best_acc = 0.0
        best_f1 = -1.0
        best_loss = float("inf")
        best_epoch = 0
        best_state: Optional[Dict[str, torch.Tensor]] = None

        for epoch in range(1, num_epochs + 1):
            ep_start = time.perf_counter()
            epoch_lr = compute_epoch_lr(epoch, total_epochs=num_epochs, warmup_epochs=warmup_epochs)
            for pg in optimizer.param_groups:
                pg["lr"] = epoch_lr

            est_net.train()
            running_loss = 0.0
            running_count = 0
            tr_preds: List[np.ndarray] = []
            tr_targets: List[np.ndarray] = []

            for raw_xb, yb in train_loader:
                # Apply acoustic-only SpecAugment (Ch 0..3) before standardized feature-space Mixup
                xb = feature_transform(raw_xb, augment=True, generator=aug_gen)
                mixed_xb, ya, yb_mix, lam = mixup_batch(xb, yb, generator=aug_gen)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=amp_device, enabled=use_amp):
                    logits = est_net(mixed_xb)
                    loss = (
                        train_criterion(logits, ya)
                        if lam == 1.0
                        else lam * train_criterion(logits, ya) + (1.0 - lam) * train_criterion(logits, yb_mix)
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(est_net.parameters(), max_norm=config.MAX_GRAD_NORM)
                scaler.step(optimizer)
                scaler.update()

                bs = yb.size(0)
                running_loss += float(loss.item()) * bs
                running_count += bs
                tr_preds.append(logits.detach().argmax(dim=1).cpu().numpy())
                tr_targets.append(ya.detach().cpu().numpy())

            y_tr_pred = np.concatenate(tr_preds)
            y_tr_true = np.concatenate(tr_targets)
            tr_loss = running_loss / max(running_count, 1)
            tr_acc = float(accuracy_score(y_tr_true, y_tr_pred))
            tr_f1 = float(f1_score(y_tr_true, y_tr_pred, average="macro", zero_division=0))

            clean_tr_loss, clean_tr_acc, clean_tr_f1 = evaluate_subset_indices(
                est_net, feature_transform, train_loader, cal_indices, device=device
            )
            val_loss, val_acc, val_f1, _, _ = evaluate_model(
                est_net, feature_transform, valid_loader, use_amp=False, amp_device=amp_device
            )
            val_score = 0.5 * val_acc + 0.5 * val_f1
            ep_sec = time.perf_counter() - ep_start

            marker = ""
            if val_score > best_score:
                best_score = val_score
                best_acc = val_acc
                best_f1 = val_f1
                best_loss = val_loss
                best_epoch = epoch
                best_state = {k: tensor.detach().cpu().clone() for k, tensor in est_net.state_dict().items()}
                marker = " *best*"

            history.append(
                {
                    "estimator": est_num,
                    "seed": est_seed,
                    "epoch": epoch,
                    "lr": epoch_lr,
                    "train_loss": tr_loss,
                    "train_acc": tr_acc,
                    "train_macro_f1": tr_f1,
                    "clean_train_loss": clean_tr_loss,
                    "clean_train_acc": clean_tr_acc,
                    "clean_train_macro_f1": clean_tr_f1,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "val_macro_f1": val_f1,
                    "epoch_sec": ep_sec,
                }
            )
            prefix = f"[E{est_num} Ep {epoch:02d}/{num_epochs:02d}]" if num_estimators > 1 else f"Epoch {epoch:02d}/{num_epochs:02d}"
            print(
                f"{prefix} ({ep_sec:4.1f}s, lr={epoch_lr:.2e}) | "
                f"Train(Aug): {tr_loss:.4f} / {100*tr_acc:5.2f}% | "
                f"CleanTr: {clean_tr_loss:.4f} / {100*clean_tr_acc:5.2f}% | "
                f"Valid: {val_loss:.4f} / {100*val_acc:5.2f}% (F1={val_f1:.4f}){marker}"
            )

        assert best_state is not None
        best_state, best_loss, best_acc, best_f1, bn_updated = _maybe_recalibrate_clean_bn(
            model=est_net,
            best_state=best_state,
            raw_val_metrics=(best_loss, best_acc, best_f1),
            feature_transform=feature_transform,
            train_loader=train_loader,
            valid_loader=valid_loader,
            cal_indices=cal_indices,
            device=device,
            use_amp=False,
            amp_device=amp_device,
            mode=clean_bn_mode,
        )
        bn_note = " (clean-BN calibrated)" if bn_updated else ""
        print(
            f"-> Estimator {est_num} (seed={est_seed}) Best Epoch {best_epoch:02d}{bn_note}: "
            f"Valid Acc = {100*best_acc:.2f}%, Macro F1 = {best_f1:.4f}, Loss = {best_loss:.4f}"
        )
        estimator_states.append(best_state)
        estimator_best_epochs.append(best_epoch)
        estimator_val_accs.append(best_acc)
        estimator_val_f1s.append(best_f1)
        estimator_clean_bn_accepted.append(bool(bn_updated))

        del est_net, optimizer, scaler
        if device.type == "cuda":
            torch.cuda.empty_cache()

    model: nn.Module = ResNet18CRNNEnsemble(num_estimators=num_estimators, model_config=model_cfg).to(device)
    for idx, sd in enumerate(estimator_states):
        model.estimators[idx].load_state_dict({k: v.to(device) for k, v in sd.items()})
    model_name = "ResNet18CRNNEnsemble"
    model.eval()

    ens_val_loss, ens_val_acc, ens_val_f1, _, _ = evaluate_model(
        model, feature_transform, valid_loader, use_amp=False, amp_device=amp_device
    )
    estimator_val_scores = [
        0.5 * acc + 0.5 * f1
        for acc, f1 in zip(estimator_val_accs, estimator_val_f1s, strict=True)
    ]
    primary_best_epoch = estimator_best_epochs[int(np.argmax(estimator_val_scores))]
    train_clips = int(train_loader.n_samples)
    clips_per_family = int(train_clips // config.NUM_CLASSES)

    ckpt_payload = {
        "model_name": model_name,
        "arch": model_cfg.arch,
        "num_estimators": int(num_estimators),
        "seed": int(seed),
        "clips_per_family": clips_per_family,
        "train_clips": train_clips,
        "estimator_seeds": estimator_seeds,
        "epoch": int(primary_best_epoch),
        "estimator_best_epochs": estimator_best_epochs,
        "estimator_val_accs": [round(float(a), 6) for a in estimator_val_accs],
        "estimator_val_macro_f1s": [round(float(f), 6) for f in estimator_val_f1s],
        "estimator_clean_bn_accepted": estimator_clean_bn_accepted,
        "clean_bn_mode": clean_bn_mode,
        "val_loss": float(ens_val_loss),
        "val_acc": float(ens_val_acc),
        "val_macro_f1": float(ens_val_f1),
        "dsp_config": dsp_cfg.to_dict(),
        "model_config": model_cfg.to_dict(),
        "active_families": list(config.ACTIVE_FAMILIES),
        "feature_stats": {
            k: torch.from_numpy(np.asarray(arr, dtype=np.float32))
            for k, arr in feature_stats.items()
        },
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    tmp_ckpt = checkpoint_path.with_name(f"{checkpoint_path.name}.pid{os.getpid()}.tmp")
    try:
        torch.save(ckpt_payload, tmp_ckpt)
        os.replace(tmp_ckpt, checkpoint_path)
    except BaseException:
        if tmp_ckpt.exists():
            try:
                tmp_ckpt.unlink()
            except OSError:
                pass
        raise

    total_sec = time.perf_counter() - train_start
    history_df = pd.DataFrame(history)
    _atomic_write_text(
        results_dir / "training_history.csv",
        history_df.to_csv(index=False, lineterminator="\n"),
    )

    restored = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict({k: v.to(device) for k, v in restored["model_state_dict"].items()})
    model.eval()
    print(
        f"\nFinished {num_estimators} estimator(s) ({len(history_df)} total epochs) in {total_sec:.1f}s | "
        f"Aggregated Ensemble Validation -> Acc = {100*ens_val_acc:.2f}%, "
        f"Macro F1 = {ens_val_f1:.4f}, NLL Loss = {ens_val_loss:.4f} -> {display_path(checkpoint_path)}"
    )
    best_info: Dict[str, object] = {
        "arch": model_cfg.arch,
        "model_name": model_name,
        "best_epoch": int(primary_best_epoch),
        "num_estimators": int(num_estimators),
        "clips_per_family": clips_per_family,
        "train_clips": train_clips,
        "estimator_seeds": estimator_seeds,
        "estimator_best_epochs": estimator_best_epochs,
        "estimator_val_accs": estimator_val_accs,
        "estimator_clean_bn_accepted": estimator_clean_bn_accepted,
        "val_acc": float(ens_val_acc),
        "val_macro_f1": float(ens_val_f1),
        "val_loss": float(ens_val_loss),
    }
    return model, history_df, best_info


def _check_dsp_compatibility(ckpt_dsp: config.DSPConfig, active_dsp: config.DSPConfig, strict: bool) -> None:
    drifts = []
    for field in ("sample_rate", "num_samples", "n_fft", "hop_length", "n_mels", "fmin", "fmax", "mel_norm", "top_db", "crest_floor_db"):
        cv = getattr(ckpt_dsp, field)
        av = getattr(active_dsp, field)
        if cv != av:
            drifts.append(f"{field}: checkpoint={cv!r} vs active_config={av!r}")
    if drifts:
        msg = (
            "Active config.py DSP settings differ from checkpoint dsp_config "
            f"({'; '.join(drifts)}). Using checkpoint dsp_config for inference consistency."
        )
        if strict:
            warnings.warn(msg, UserWarning, stacklevel=3)


def load_pretrained_bundle(
    checkpoint_path: Path = config.DEFAULT_CHECKPOINT_PATH,
    device: Optional[torch.device] = None,
    strict_dsp_check: bool = True,
) -> Tuple[nn.Module, AcousticCoordinateTransform, Dict[str, object]]:
    """Loads a saved ResNet18CRNNEnsemble (or single ResNet18CRNN) checkpoint."""
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint_path}.\n"
            f"Download the pre-trained model via gdown (included in requirements.txt):\n"
            f"  gdown {config.PRETRAINED_MODEL_ID} -O {checkpoint_path}\n"
            f"or in a web browser from:\n  {config.PRETRAINED_MODEL_URL}\n"
            f"and place it at {checkpoint_path}"
        )

    file_size = checkpoint_path.stat().st_size
    with checkpoint_path.open("rb") as fh:
        raw_header = fh.read(64)
    header = raw_header.lstrip().lower()
    if file_size < 1024 or header.startswith((b"<!doctype", b"<html")):
        raise ValueError(
            f"Checkpoint at {checkpoint_path} appears invalid or truncated ({file_size:,} bytes; "
            f"expected a PyTorch archive, ~158.8 MiB for the default 3-estimator checkpoint). "
            f"Direct curl/wget downloads of >100 MB Google Drive files often save an HTML "
            f"virus-scan warning page instead of the binary weights.\n"
            f"Download cleanly with:\n  gdown {config.PRETRAINED_MODEL_ID} -O {checkpoint_path}"
        )

    if device is None:
        device, _, _ = get_runtime_device()

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "dsp_config" in ckpt and isinstance(ckpt["dsp_config"], dict):
        dsp_cfg = config.DSPConfig.from_dict(ckpt["dsp_config"])
        _check_dsp_compatibility(dsp_cfg, config.DEFAULT_DSP_CONFIG, strict=strict_dsp_check)
    else:
        dsp_cfg = config.DEFAULT_DSP_CONFIG
    ckpt["resolved_dsp_config"] = dsp_cfg

    if "model_config" in ckpt and isinstance(ckpt["model_config"], dict):
        model_cfg = config.ModelConfig.from_dict(ckpt["model_config"])
    else:
        model_cfg = config.DEFAULT_MODEL_CONFIG
    ckpt["resolved_model_config"] = model_cfg

    ckpt_arch = str(ckpt.get("arch", model_cfg.arch))
    if model_cfg.arch != "resnet18_crnn" or ckpt_arch != "resnet18_crnn":
        raise ValueError(
            f"Unsupported checkpoint architecture: model_config.arch={model_cfg.arch!r}, "
            f"arch={ckpt_arch!r}; expected 'resnet18_crnn'."
        )

    if "active_families" in ckpt and isinstance(ckpt["active_families"], (list, tuple)):
        ckpt_families = [str(f) for f in ckpt["active_families"]]
        if ckpt_families != list(config.ACTIVE_FAMILIES) and strict_dsp_check:
            warnings.warn(
                f"Active config.ACTIVE_FAMILIES differs from checkpoint active_families "
                f"({list(config.ACTIVE_FAMILIES)!r} vs {ckpt_families!r}). "
                f"Using checkpoint active_families for prediction labels.",
                UserWarning,
                stacklevel=2,
            )
        ckpt["resolved_active_families"] = ckpt_families
    else:
        ckpt["resolved_active_families"] = list(config.ACTIVE_FAMILIES)

    feature_transform = AcousticCoordinateTransform(
        ckpt["feature_stats"], dsp_config=dsp_cfg
    ).to(device)
    feature_transform.eval()

    state_dict = ckpt["model_state_dict"]
    member_sds = ckpt.get("member_state_dicts")
    est_indices = [
        int(k.split(".")[1])
        for k in state_dict.keys()
        if k.startswith("estimators.") and len(k.split(".")) > 1 and k.split(".")[1].isdigit()
    ]
    if est_indices:
        inferred_est = max(est_indices) + 1
        num_est = int(ckpt.get("num_estimators", inferred_est))
        model: nn.Module = ResNet18CRNNEnsemble(
            num_estimators=num_est,
            model_config=model_cfg,
            model_name=str(ckpt.get("model_name", "ResNet18CRNNEnsemble")),
        ).to(device)
        model.load_state_dict({k: v.to(device) for k, v in state_dict.items()})
    elif isinstance(member_sds, (list, tuple)) and len(member_sds) > 0:
        model = ResNet18CRNNEnsemble(num_estimators=len(member_sds), model_config=model_cfg).to(device)
        for idx, member_sd in enumerate(member_sds):
            model.estimators[idx].load_state_dict({k: v.to(device) for k, v in member_sd.items()})
    else:
        model = ResNet18CRNN.from_model_config(model_cfg).to(device)
        model.load_state_dict({k: v.to(device) for k, v in state_dict.items()})
    model.eval()
    return model, feature_transform, ckpt
