"""Visualization, confusion matrices, temporal attention profiles, and evaluation reporting."""

import dataclasses
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import torch
import torch.nn as nn

import config
from src.baselines import compute_split_statistics
from src.data import FastSpectrogramBatchLoader, load_split_meta
from src.dsp import display_path, peak_normalize_mel_db
from src.model import AcousticCoordinateTransform
from src.train import evaluate_ensemble_detailed


def plot_class_distribution(
    train_y: np.ndarray,
    valid_y: np.ndarray,
    test_y: np.ndarray,
    out_path: Path,
    show: bool = False,
) -> pd.DataFrame:
    """Builds split distribution summary table and saves bar chart."""
    rows = []
    for idx, fam in enumerate(config.ACTIVE_FAMILIES):
        n_tr = int((train_y == idx).sum())
        n_va = int((valid_y == idx).sum())
        n_te = int((test_y == idx).sum())
        rows.append(
            {
                "Class": idx,
                "Family": fam,
                "Train Count": n_tr,
                "Train %": round(100.0 * n_tr / len(train_y), 2),
                "Valid Count": n_va,
                "Valid %": round(100.0 * n_va / len(valid_y), 2),
                "Test Count": n_te,
                "Test %": round(100.0 * n_te / len(test_y), 2),
            }
        )
    dist_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 4))
    x_pos = np.arange(config.NUM_CLASSES)
    bar_w = 0.27
    ax.bar(x_pos - bar_w, dist_df["Train %"], width=bar_w, label=f"Train (n={len(train_y):,})")
    ax.bar(x_pos, dist_df["Valid %"], width=bar_w, label=f"Valid (n={len(valid_y):,})")
    ax.bar(x_pos + bar_w, dist_df["Test %"], width=bar_w, label=f"Test (n={len(test_y):,})")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(config.ACTIVE_FAMILIES, rotation=25, ha="right")
    ax.set_ylabel("Percentage of Split (%)")
    ax.set_title("Instrument Family Distribution Across Splits (Balanced Train vs. Official Eval)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return dist_df


def plot_sample_spectrograms(
    train_X: np.ndarray,
    train_y: np.ndarray,
    train_meta: pd.DataFrame,
    out_path: Path,
    show: bool = False,
) -> None:
    """Renders up to four representative peak-referenced Log-Mel spectrograms."""
    if len(train_y) == 0 or len(train_X) == 0:
        return
    example_families = ["brass", "string", "mallet", "guitar"]
    selected = [
        int(np.where(train_y == config.FAMILY_TO_IDX[fam])[0][0])
        for fam in example_families
        if fam in config.FAMILY_TO_IDX and np.any(train_y == config.FAMILY_TO_IDX[fam])
    ]
    if not selected:
        for cls_idx in np.unique(train_y)[:4]:
            selected.append(int(np.where(train_y == cls_idx)[0][0]))
    if not selected:
        return

    fig, axes = plt.subplots(1, len(selected), figsize=(3.5 * len(selected), 3.3), sharey=True)
    if len(selected) == 1:
        axes = [axes]

    im = None
    for ax, idx in zip(axes, selected, strict=True):
        spec_db, peak_db = peak_normalize_mel_db(train_X[idx], top_db=config.TOP_DB)
        info = train_meta.iloc[idx]
        im = ax.imshow(spec_db, origin="lower", aspect="auto", cmap="magma", vmin=-config.TOP_DB, vmax=0.0)
        ax.set_title(
            f"{info['instrument_family_str']} ({info['instrument_source_str']}, p={info['pitch']}, pk={peak_db:.1f}dB)",
            fontsize=8.8,
        )
        ax.set_xlabel("Time Frame (0–125)")
        if ax is axes[0]:
            ax.set_ylabel("Mel Frequency Bin (0–127)")

    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.88, pad=0.02, label="Relative Power (dB re Peak)")
    fig.suptitle("Peak-Referenced 128 x 126 Log-Mel Spectrograms & Unnormalized STFT Peak Levels", y=1.03, fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_feature_channels(
    train_X: np.ndarray,
    train_y: np.ndarray,
    feature_transform: AcousticCoordinateTransform,
    device: torch.device,
    out_path: Path,
    show: bool = False,
    train_meta: Optional[pd.DataFrame] = None,
) -> None:
    """Renders all 5 coordinate-aware input channels plus an acoustic-only SpecAugment view in a 2x3 grid."""
    _ = device  # Illustrative transform runs on CPU so SpecAugment masks match identically across CPU/GPU hosts
    if len(train_X) == 0 or len(train_y) == 0:
        return
    target_cls = config.FAMILY_TO_IDX["reed"]
    matches = np.where(train_y == target_cls)[0]
    demo_idx = int(matches[0]) if len(matches) > 0 else 0
    fam_idx = int(train_y[demo_idx])
    fam_name = config.ACTIVE_FAMILIES[fam_idx] if 0 <= fam_idx < config.NUM_CLASSES else f"class_{fam_idx}"
    clip_label = fam_name
    if train_meta is not None and demo_idx < len(train_meta) and "note_str" in train_meta.columns:
        clip_label = f"{fam_name}: {train_meta.iloc[demo_idx]['note_str']}"

    cpu_stats = {
        k: getattr(feature_transform, k).detach().cpu() for k in AcousticCoordinateTransform.STAT_KEYS
    }
    xform_dsp = dataclasses.replace(
        config.DEFAULT_DSP_CONFIG,
        n_mels=int(getattr(feature_transform, "n_mels", config.N_MELS)),
        top_db=float(getattr(feature_transform, "top_db", config.TOP_DB)),
        crest_floor_db=float(getattr(feature_transform, "crest_floor_db", config.CREST_FLOOR_DB)),
    )
    cpu_transform = AcousticCoordinateTransform(
        cpu_stats,
        dsp_config=xform_dsp,
        specaug_prob=float(getattr(feature_transform, "specaug_prob", config.SPECAUG_PROB)),
        num_freq_masks=int(getattr(feature_transform, "num_freq_masks", config.NUM_FREQ_MASKS)),
        freq_mask_max_width=int(getattr(feature_transform, "freq_mask_max_width", config.FREQ_MASK_MAX_WIDTH)),
        num_time_masks=int(getattr(feature_transform, "num_time_masks", config.NUM_TIME_MASKS)),
        time_mask_max_width=int(getattr(feature_transform, "time_mask_max_width", config.TIME_MASK_MAX_WIDTH)),
        time_shift_max_frames=int(getattr(feature_transform, "time_shift_max_frames", config.TIME_SHIFT_MAX_FRAMES)),
    ).to(torch.device("cpu"))
    cpu_transform.eval()
    demo_raw = torch.from_numpy(np.array(train_X[demo_idx : demo_idx + 1], copy=True))
    clean_5ch = cpu_transform(demo_raw, augment=False)[0]
    aug_5ch = clean_5ch
    for seed_offset in range(16):
        local_gen = torch.Generator(device="cpu").manual_seed(config.SEED + seed_offset)
        candidate = cpu_transform(demo_raw, augment=True, generator=local_gen)[0]
        if int((candidate[0] == 0.0).sum().item()) > int((clean_5ch[0] == 0.0).sum().item()) + 400:
            aug_5ch = candidate
            break

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8), sharex=True, sharey=True)
    panels = [
        (clean_5ch[0].numpy(), "Ch 0: Peak-Norm Mel", "magma", -1.5, 2.8),
        (clean_5ch[1].numpy(), "Ch 1: Fixed-Floor Crest", "inferno", -1.2, 3.0),
        (clean_5ch[2].numpy(), "Ch 2: Temporal Δ_t", "coolwarm", -2.5, 2.5),
        (clean_5ch[3].numpy(), "Ch 3: Spectral Δ_f", "coolwarm", -2.5, 2.5),
        (clean_5ch[4].numpy(), "Ch 4: FreqCoord [-1, 1]", "viridis", -1.0, 1.0),
        (
            aug_5ch[0].numpy(),
            f"Ch 0 + SpecAug ({cpu_transform.num_freq_masks}F/{cpu_transform.num_time_masks}T, 0–{cpu_transform.freq_mask_max_width})",
            "magma",
            -1.5,
            2.8,
        ),
    ]
    for idx, (ax, (arr, title, cmap, vmin, vmax)) in enumerate(zip(axes.flat, panels, strict=True)):
        im = ax.imshow(arr, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=6)
        ax.tick_params(labelsize=9.0)
        r, c = divmod(idx, 3)
        if r == 1:
            ax.set_xlabel("Frame (0–125)", fontsize=10.0)
        if c == 0:
            ax.set_ylabel("Mel Frequency Bin (0–127)", fontsize=10.0)
        cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.03)
        cbar.ax.tick_params(labelsize=8.5)
    fig.suptitle(
        f"5-Channel Coordinate-Aware Harmonic–Temporal Input & SpecAugment ({clip_label})",
        y=0.99,
        fontsize=12.6,
        fontweight="bold",
    )
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_learning_curves(
    history_df: pd.DataFrame,
    best_epoch: int,
    out_path: Path,
    show: bool = False,
    best_info: Optional[Dict[str, object]] = None,
) -> None:
    """Renders 4-panel training and validation learning curves (including clean train diagnostics if logged)."""
    fig, axes = plt.subplots(1, 4, figsize=(17.8, 4.0))
    multi_est = "estimator" in history_df.columns and int(history_df["estimator"].nunique()) > 1
    has_clean_train = "clean_train_acc" in history_df.columns

    if multi_est:
        grouped = history_df.groupby("epoch", as_index=False)
        mean_df = grouped.mean(numeric_only=True)
        min_df = grouped.min(numeric_only=True)
        max_df = grouped.max(numeric_only=True)
        ep = mean_df["epoch"]
        n_est = int(history_df["estimator"].nunique())

        axes[0].plot(
            ep, mean_df["train_loss"], marker="o", markersize=2.8, color="#2563EB",
            label="Train Mean (Label-Smoothed CE, Aug.)",
        )
        if has_clean_train:
            axes[0].plot(
                ep, mean_df["clean_train_loss"], linestyle="--", linewidth=1.3, color="#0284C7",
                label="Clean Train Subset (Unsmoothed)",
            )
        axes[0].plot(
            ep, mean_df["val_loss"], marker="s", markersize=2.8, color="#D97706",
            label=f"Valid Mean (Unsmoothed, {n_est} Est.)",
        )
        axes[0].fill_between(
            ep, min_df["val_loss"], max_df["val_loss"], color="#D97706", alpha=0.16,
            label="Valid Min–Max Range",
        )

        axes[1].plot(
            ep, 100.0 * mean_df["train_acc"], marker="o", markersize=2.8, color="#2563EB",
            label="Train Mean (Aug. Batches)",
        )
        if has_clean_train:
            axes[1].plot(
                ep, 100.0 * mean_df["clean_train_acc"], linestyle="--", linewidth=1.3, color="#0284C7",
                label="Clean Train Subset",
            )
        axes[1].plot(ep, 100.0 * mean_df["val_acc"], marker="s", markersize=2.8, color="#D97706", label=f"Valid Mean ({n_est} Est.)")
        axes[1].fill_between(
            ep, 100.0 * min_df["val_acc"], 100.0 * max_df["val_acc"], color="#D97706", alpha=0.16,
            label="Valid Min–Max Range",
        )

        axes[2].plot(
            ep, mean_df["train_macro_f1"], marker="o", markersize=2.8, color="#2563EB",
            label="Train Mean (Aug. Batches)",
        )
        if has_clean_train:
            axes[2].plot(
                ep, mean_df["clean_train_macro_f1"], linestyle="--", linewidth=1.3, color="#0284C7",
                label="Clean Train Subset",
            )
        axes[2].plot(ep, mean_df["val_macro_f1"], marker="s", markersize=2.8, color="#D97706", label=f"Valid Mean ({n_est} Est.)")
        axes[2].fill_between(
            ep, min_df["val_macro_f1"], max_df["val_macro_f1"], color="#D97706", alpha=0.16,
            label="Valid Min–Max Range",
        )

        axes[3].plot(ep, mean_df["lr"], marker="d", markersize=3.0, color="#6D28D9", label="Warmup + Cosine LR")

        if best_info is not None and "val_acc" in best_info:
            ens_l = float(best_info["val_loss"])
            ens_a = 100.0 * float(best_info["val_acc"])
            ens_f = float(best_info["val_macro_f1"])
            axes[0].axhline(ens_l, color="#047857", linestyle="--", linewidth=1.7, label=f"Ensemble NLL ({ens_l:.4f})")
            axes[1].axhline(ens_a, color="#047857", linestyle="--", linewidth=1.7, label=f"Ensemble ({ens_a:.2f}%)")
            axes[2].axhline(ens_f, color="#047857", linestyle="--", linewidth=1.7, label=f"Ensemble ({ens_f:.4f})")

        est_best_epochs: List[int] = []
        if best_info is not None and best_info.get("estimator_best_epochs"):
            est_best_epochs = [int(e) for e in best_info["estimator_best_epochs"]]
        elif best_epoch > 0:
            est_best_epochs = [int(best_epoch)]
        if est_best_epochs:
            ep_str = ", ".join(str(e) for e in est_best_epochs)
            for idx_e, ep_val in enumerate(est_best_epochs):
                for ax in axes:
                    lbl = f"Est. Best Ep ({ep_str})" if idx_e == 0 else None
                    ax.axvline(ep_val, color="#047857", linestyle=":", linewidth=1.2, alpha=0.75, label=lbl)
    else:
        ep = history_df["epoch"]
        axes[0].plot(ep, history_df["train_loss"], marker="o", markersize=3.2, label="Train Loss (Label-Smoothed CE, Aug.)")
        if has_clean_train:
            axes[0].plot(ep, history_df["clean_train_loss"], linestyle="--", linewidth=1.3, label="Clean Train Subset")
        axes[0].plot(ep, history_df["val_loss"], marker="s", markersize=3.2, label="Valid Loss (Unsmoothed)")
        axes[1].plot(ep, 100.0 * history_df["train_acc"], marker="o", markersize=3.2, label="Train Acc (Aug. Batches)")
        if has_clean_train:
            axes[1].plot(ep, 100.0 * history_df["clean_train_acc"], linestyle="--", linewidth=1.3, label="Clean Train Subset")
        axes[1].plot(ep, 100.0 * history_df["val_acc"], marker="s", markersize=3.2, label="Valid Acc")
        axes[2].plot(ep, history_df["train_macro_f1"], marker="o", markersize=3.2, label="Train Macro F1 (Aug. Batches)")
        if has_clean_train:
            axes[2].plot(ep, history_df["clean_train_macro_f1"], linestyle="--", linewidth=1.3, label="Clean Train Subset")
        axes[2].plot(ep, history_df["val_macro_f1"], marker="s", markersize=3.2, label="Valid Macro F1")
        axes[3].plot(ep, history_df["lr"], marker="d", markersize=3.2, color="#6D28D9", label="Warmup + Cosine LR")
        for ax in axes:
            ax.axvline(best_epoch, color="#047857", linestyle="--", linewidth=1.5, label=f"Best Ep ({best_epoch})")

    min_ep = int(ep.min())
    max_ep = int(ep.max())
    titles = [
        ("Cross-Entropy / NLL Loss", "Loss"),
        ("Top-1 Accuracy (%)", "Accuracy (%)"),
        ("Macro-Averaged F1", "Macro F1"),
        ("Learning Rate Schedule", "Learning Rate"),
    ]
    for ax, (title_str, ylabel_str) in zip(axes, titles, strict=True):
        ax.set_title(title_str)
        ax.set_ylabel(ylabel_str)
        ax.set_xlabel("Epoch")
        if max_ep > min_ep:
            ax.set_xlim(min_ep - 0.5, max_ep + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=7.2)

    fig.suptitle(
        "5-Channel Coordinate-Aware SE-ResNet-18-CRNN Training & Ensemble Convergence",
        y=1.03,
        fontsize=12,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split_title: str,
    acc: float,
    macro_f1: float,
    out_path: Path,
    show: bool = False,
) -> None:
    """Renders row-normalized 10x10 instrument family confusion matrix with per-class sample counts."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(config.NUM_CLASSES)))
    row_totals = cm.sum(axis=1)
    cm_norm = cm.astype(np.float64) / np.maximum(row_totals[:, None], 1)

    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-Normalized Recall")
    ax.set_xticks(np.arange(config.NUM_CLASSES))
    ax.set_yticks(np.arange(config.NUM_CLASSES))
    ax.set_xticklabels(config.ACTIVE_FAMILIES, rotation=35, ha="right")
    ax.set_yticklabels(
        [f"{fam} (n={int(n)})" for fam, n in zip(config.ACTIVE_FAMILIES, row_totals, strict=True)]
    )
    ax.set_xlabel("Predicted Instrument Family")
    ax.set_ylabel("True Instrument Family (with Support)")
    ax.set_title(f"{split_title} (Acc = {100*acc:.2f}%, Macro F1 = {macro_f1:.4f})", fontsize=11.0)

    for i in range(config.NUM_CLASSES):
        for j in range(config.NUM_CLASSES):
            cell_val = cm_norm[i, j]
            ax.text(
                j, i, f"{cell_val:.2f}", ha="center", va="center",
                color=("white" if cell_val > 0.5 else "black"), fontsize=8.5,
            )

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


@torch.no_grad()
def extract_temporal_attention(
    model: nn.Module,
    feature_transform: AcousticCoordinateTransform,
    loader: FastSpectrogramBatchLoader,
    use_amp: bool = False,
    amp_device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts mean Softmax temporal attention weights across all clips in a split (FP32 by default)."""
    model.eval()
    attn_all: List[np.ndarray] = []
    targets_all: List[np.ndarray] = []
    for raw_xb, yb in loader:
        xb = feature_transform(raw_xb, augment=False)
        with torch.amp.autocast(device_type=amp_device, enabled=use_amp):
            _, attn = model(xb, return_attention=True)
        attn_all.append(attn.float().cpu().numpy())
        targets_all.append(yb.cpu().numpy())
    return np.concatenate(attn_all, axis=0), np.concatenate(targets_all, axis=0)


def compute_stage4_time_centers(
    n_steps: int = config.TIME_STEPS,
    dsp_config: Optional[config.DSPConfig] = None,
) -> np.ndarray:
    """Computes exact Stage-4 receptive-field center times in seconds.

    Tracing ``T = 126`` STFT frames (``center=True``, ``hop_length=512`` at ``16 kHz`` = ``32 ms``/frame)
    through ``stem.conv1(s=2) -> stem.maxpool(s=2) -> stage2(s=2)`` yields total stride ``8``
    STFT hops (``0.256 s``), so Stage-4 index ``s`` centers at STFT frame ``8 * s``
    (``[0.000, 0.256, ..., 3.840] s``).
    """
    dsp = config.DEFAULT_DSP_CONFIG if dsp_config is None else dsp_config
    step_sec = (config.STEP_HOP_FRAMES * int(dsp.hop_length)) / float(dsp.sample_rate)
    return np.arange(n_steps, dtype=np.float64) * step_sec


def _format_attention_footnote(
    mean_attn_matrix: np.ndarray, present_families: List[int]
) -> str:
    """Dynamically summarizes Steps 0–1 (and string release Steps 12–13) from observed attention weights."""
    n_steps = int(mean_attn_matrix.shape[1])
    if not present_families or n_steps < 2:
        return "Note: Bidirectional GRU Step 0 carries full backward-pass clip summary plus onset transient."

    str_idx = config.FAMILY_TO_IDX.get("string", -1)
    non_string = [i for i in present_families if i != str_idx]
    target_fams = non_string if non_string else present_families
    scope_label = "across non-string families" if non_string else "for string"
    s01_vals = [float(mean_attn_matrix[i, 0] + mean_attn_matrix[i, 1]) for i in target_fams]
    lo_pct = 100.0 * min(s01_vals)
    hi_pct = 100.0 * max(s01_vals)
    if abs(hi_pct - lo_pct) < 1e-9:
        range_str = f"{lo_pct:.1f}%"
    elif 99.9 <= hi_pct < 100.0:
        range_str = f"{lo_pct:.2f}%–{hi_pct:.2f}%"
    else:
        range_str = f"{lo_pct:.1f}%–{hi_pct:.1f}%"

    parts = [
        f"Note: Bidirectional GRU Step 0 carries full backward-pass clip summary + onset transient "
        f"({range_str} weight on Steps 0–1 {scope_label}"
    ]
    if str_idx in present_families and n_steps >= 14:
        str_rel_pct = 100.0 * float(mean_attn_matrix[str_idx, 12] + mean_attn_matrix[str_idx, 13])
        parts.append(f"; string adds {str_rel_pct:.1f}% at release Steps 12–13).")
    else:
        parts.append(").")
    return "".join(parts)


def plot_temporal_attention_profiles(
    attn_all: np.ndarray,
    y_true: np.ndarray,
    out_path: Path,
    show: bool = False,
    dsp_config: Optional[config.DSPConfig] = None,
) -> Tuple[List[float], Dict[str, List[float]]]:
    """Renders 3-panel mean temporal attention heatmap + linear & log curves across ALL active families."""
    dsp = config.DEFAULT_DSP_CONFIG if dsp_config is None else dsp_config
    n_steps = int(attn_all.shape[1]) if attn_all.ndim == 2 else config.TIME_STEPS
    note_sec = float(dsp.num_samples) / float(dsp.sample_rate)
    note_off_sec = 0.75 * note_sec
    step_sec = (config.STEP_HOP_FRAMES * int(dsp.hop_length)) / float(dsp.sample_rate)
    step_ms = int(round(step_sec * 1000.0))
    time_centers = compute_stage4_time_centers(n_steps=n_steps, dsp_config=dsp)
    note_off_step_pos = float(note_off_sec / max(step_sec, 1e-6))

    mean_attn_matrix = np.zeros((config.NUM_CLASSES, n_steps), dtype=np.float64)
    temporal_attention_by_family: Dict[str, List[float]] = {}
    present_families: List[int] = []
    for idx, fam in enumerate(config.ACTIVE_FAMILIES):
        mask = y_true == idx
        if np.any(mask):
            present_families.append(idx)
            mean_prof = attn_all[mask].mean(axis=0)
            mean_attn_matrix[idx] = mean_prof
            temporal_attention_by_family[fam] = [round(float(val), 5) for val in mean_prof]
        else:
            temporal_attention_by_family[fam] = [0.0] * n_steps

    fig, (ax_hm, ax_lin, ax_log) = plt.subplots(
        1, 3, figsize=(19.2, 6.0), gridspec_kw={"width_ratios": [1.15, 1.0, 1.0]}
    )
    im = ax_hm.imshow(mean_attn_matrix, aspect="auto", cmap="YlGnBu")
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04, label="Mean Softmax Weight")
    tick_stride = 2 if n_steps > 10 else 1
    tick_idx = np.arange(0, n_steps, tick_stride)
    ax_hm.set_xticks(tick_idx)
    ax_hm.set_xticklabels([f"{time_centers[i]:.3f}" for i in tick_idx], rotation=45, ha="right", fontsize=7.6)
    ax_hm.set_yticks(np.arange(config.NUM_CLASSES))
    ax_hm.set_yticklabels(config.ACTIVE_FAMILIES, fontsize=9.5)
    ax_hm.axvline(
        note_off_step_pos, color="crimson", linestyle="--", linewidth=1.6,
        label=f"MIDI Note-Off ({note_off_sec:.1f} s)",
    )
    ax_hm.set_xlabel(f"Stage-4 Frame Center (s, {step_ms} ms stride across {note_sec:.1f} s)")
    ax_hm.set_ylabel("True Instrument Family")
    ax_hm.set_title(f"A. Mean Temporal Attention Map (n={len(y_true):,})", fontweight="bold")
    ax_hm.legend(loc="upper right", fontsize=8.0)

    family_styles = [
        ("bass", "#0284C7", "-", "o", 3.0),
        ("brass", "#EA580C", "--", "^", 3.0),
        ("flute", "#16A34A", ":", "v", 3.0),
        ("guitar", "#DC2626", "-", "o", 3.0),
        ("keyboard", "#7C3AED", "--", "o", 3.0),
        ("mallet", "#D97706", "-", "o", 3.0),
        ("organ", "#0F766E", "-", "s", 2.9),
        ("reed", "#334155", ":", "s", 2.9),
        ("string", "#1D4ED8", "-", "s", 3.0),
        ("vocal", "#059669", "--", "s", 2.9),
    ]

    n_present = len(present_families)
    for ax_curve, use_log, panel_title in (
        (ax_lin, False, f"B. Linear Scale ({n_present}/{config.NUM_CLASSES} Families)"),
        (ax_log, True, f"C. Log Scale ({n_present}/{config.NUM_CLASSES} Families)"),
    ):
        for fam, col, ls, mk, ms in family_styles:
            if fam not in config.FAMILY_TO_IDX:
                continue
            prof = mean_attn_matrix[config.FAMILY_TO_IDX[fam]]
            prof_plot = np.where(prof > 0.0, prof, np.nan) if use_log else prof
            ax_curve.plot(
                time_centers, prof_plot, marker=mk, markersize=ms,
                color=col, linestyle=ls, linewidth=1.6, label=fam,
            )
        ax_curve.axhline(
            1.0 / n_steps, color="gray", linestyle=":", linewidth=1.1,
            label=f"Uniform (1/{n_steps})",
        )
        ax_curve.axvline(
            note_off_sec, color="crimson", linestyle="--", linewidth=1.4,
            label=f"Note-Off ({note_off_sec:.1f} s)",
        )
        ax_curve.set_xlabel("Stage-4 Frame Center (s)")
        ax_curve.set_title(panel_title, fontweight="bold")
        ax_curve.grid(True, which="both" if use_log else "major", linestyle="--", alpha=0.3)
        if use_log:
            ax_curve.set_yscale("log")
            ax_curve.set_ylim(5e-6, 2.2)
            ax_curve.set_ylabel("Mean Attention Weight (log)")
        else:
            ax_curve.set_ylim(-0.02, 1.02)
            ax_curve.set_ylabel("Mean Attention Weight (linear)")

    handles, labels = ax_lin.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.665, 0.995),
        ncol=6,
        fontsize=8.2,
        frameon=True,
        framealpha=0.95,
    )

    fig.text(
        0.5,
        0.01,
        _format_attention_footnote(mean_attn_matrix, present_families),
        ha="center",
        va="bottom",
        fontsize=8.8,
        style="italic",
        color="#475569",
    )
    plt.tight_layout(rect=(0.0, 0.055, 1.0, 0.88))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)

    centers_list = [round(float(t), 4) for t in time_centers]
    return centers_list, temporal_attention_by_family


def _infer_stage_channels(model: nn.Module) -> List[int]:
    """Resolves stage channel widths from the instantiated model rather than global config defaults."""
    ref = model.estimators[0] if (hasattr(model, "estimators") and len(model.estimators) > 0) else model
    if hasattr(ref, "stage_channels"):
        return [int(c) for c in ref.stage_channels]
    return list(config.STAGE_CHANNELS)


def _compute_per_source_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta_df: Optional[pd.DataFrame],
) -> Optional[Dict[str, Dict[str, object]]]:
    """Computes Top-1 accuracy stratified by instrument_source_str (acoustic/electronic/synthetic) and family."""
    if meta_df is None or len(meta_df) != len(y_true) or "instrument_source_str" not in meta_df.columns:
        return None
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    src_vals = meta_df["instrument_source_str"].astype(str).to_numpy()
    has_inst = "instrument_str" in meta_df.columns
    breakdown: Dict[str, Dict[str, object]] = {}
    for src_name in sorted(np.unique(src_vals).tolist()):
        mask = src_vals == src_name
        entry: Dict[str, object] = {
            "n_clips": int(mask.sum()),
            "top1_acc": round(float((y_t[mask] == y_p[mask]).mean()), 6),
        }
        if has_inst:
            entry["n_instruments"] = int(meta_df.loc[mask, "instrument_str"].nunique())
        by_family: Dict[str, Dict[str, object]] = {}
        for cls_idx, fam in enumerate(config.ACTIVE_FAMILIES):
            fmask = mask & (y_t == cls_idx)
            if np.any(fmask):
                by_family[fam] = {
                    "n_clips": int(fmask.sum()),
                    "top1_acc": round(float((y_t[fmask] == y_p[fmask]).mean()), 6),
                }
        entry["by_family"] = by_family
        breakdown[src_name] = entry
    return breakdown


def save_evaluation_outputs(
    model: nn.Module,
    feature_transform: AcousticCoordinateTransform,
    valid_loader: FastSpectrogramBatchLoader,
    test_loader: FastSpectrogramBatchLoader,
    use_amp: bool = False,
    amp_device: str = "cpu",
    best_epoch: int = 0,
    seed: Optional[int] = None,
    clips_per_family: Optional[int] = None,
    train_clips: Optional[int] = None,
    estimator_best_epochs: Optional[List[int]] = None,
    results_dir: Path = config.RESULTS_DIR,
    show_plots: bool = False,
    valid_meta: Optional[pd.DataFrame] = None,
    test_meta: Optional[pd.DataFrame] = None,
    baseline_summary: Optional[Dict[str, object]] = None,
    dsp_config: Optional[config.DSPConfig] = None,
    eval_cache_dir: Optional[Path] = None,
    val_res: Optional[Dict[str, object]] = None,
    test_res: Optional[Dict[str, object]] = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Evaluates locked model in FP32 on nsynth-valid and nsynth-test, saving figures and JSON summary."""
    _ = use_amp  # Locked-checkpoint evaluation runs in FP32 to guarantee CPU/GPU parity
    _ = amp_device
    if seed is None:
        seed = config.SEED
    if clips_per_family is None:
        clips_per_family = config.CLIPS_PER_FAMILY
    resolved_train_clips = (
        int(train_clips)
        if train_clips is not None
        else int(clips_per_family * config.NUM_CLASSES)
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    if valid_meta is None:
        valid_meta = load_split_meta("valid", clips_per_family=None, dsp_config=dsp_config)
    if test_meta is None:
        test_meta = load_split_meta("test", clips_per_family=None, dsp_config=dsp_config)

    num_est = int(getattr(model, "num_estimators", 1))
    model_name = str(getattr(model, "model_name", model.__class__.__name__))
    model_tag = f"{num_est}-Estimator {model_name}" if num_est > 1 else f"Best Epoch {best_epoch:02d}"

    val_cache = (eval_cache_dir / "valid_eval.npz") if eval_cache_dir is not None else None
    if val_res is None:
        val_res = evaluate_ensemble_detailed(
            model, feature_transform, valid_loader, extract_attention=False, cache_path=val_cache
        )
    val_loss = float(val_res["loss"])
    val_y_true = val_res["y_true"]
    val_y_pred = val_res["y_pred"]
    val_stats = compute_split_statistics(val_y_true, val_y_pred, meta_df=valid_meta, seed=seed)
    val_acc = float(val_stats["top1_acc"])
    val_bal_acc = float(val_stats["balanced_acc"])
    val_macro_f1 = float(val_stats["macro_f1"])
    val_weighted_f1 = float(val_stats["weighted_f1"])

    print(f"Validation Results (nsynth-valid, n={len(val_y_true):,}, {model_tag}):")
    print(f"  Unsmoothed Loss : {val_loss:.4f}")
    print(f"  Top-1 Acc       : {100.0 * val_acc:.2f}% | Balanced Acc (Macro Recall): {100.0 * val_bal_acc:.2f}%")
    print(f"  Macro F1        : {val_macro_f1:.4f} | Weighted F1: {val_weighted_f1:.4f}")
    if "macro_instrument_acc" in val_stats:
        ci_v = val_stats["cluster_bootstrap_95ci"]["top1_acc"]
        sci_v = val_stats["stratified_cluster_bootstrap_95ci"]["top1_acc"]
        print(
            f"  Macro-Inst Acc  : {100.0 * float(val_stats['macro_instrument_acc']):.2f}% "
            f"({val_stats['n_instruments']} inst | 95% cluster CI: [{100*ci_v[0]:.2f}%, {100*ci_v[1]:.2f}%], "
            f"stratified: [{100*sci_v[0]:.2f}%, {100*sci_v[1]:.2f}%])"
        )
    print()
    print(
        classification_report(
            val_y_true, val_y_pred, labels=list(range(config.NUM_CLASSES)),
            target_names=config.ACTIVE_FAMILIES, digits=4, zero_division=0,
        )
    )
    plot_confusion_matrix(
        val_y_true, val_y_pred,
        split_title="Validation Confusion Matrix — nsynth-valid",
        acc=val_acc, macro_f1=val_macro_f1,
        out_path=results_dir / "confusion_matrix_valid.png",
        show=show_plots,
    )

    if hasattr(model, "estimators") and len(model.estimators) > 0:
        has_attn = hasattr(model.estimators[0], "attn")
        resolved_in_ch = int(getattr(model.estimators[0], "in_channels", config.IN_CHANNELS))
    else:
        has_attn = hasattr(model, "attn")
        resolved_in_ch = int(getattr(model, "in_channels", config.IN_CHANNELS))
    test_cache = (eval_cache_dir / "test_eval.npz") if eval_cache_dir is not None else None
    if test_res is None:
        test_res = evaluate_ensemble_detailed(
            model, feature_transform, test_loader, extract_attention=has_attn, cache_path=test_cache
        )
    test_loss = float(test_res["loss"])
    test_y_true = test_res["y_true"]
    test_y_pred = test_res["y_pred"]
    test_stats = compute_split_statistics(test_y_true, test_y_pred, meta_df=test_meta, seed=seed)
    test_acc = float(test_stats["top1_acc"])
    test_bal_acc = float(test_stats["balanced_acc"])
    test_macro_f1 = float(test_stats["macro_f1"])
    test_weighted_f1 = float(test_stats["weighted_f1"])

    per_class_f1 = f1_score(
        test_y_true, test_y_pred, labels=list(range(config.NUM_CLASSES)), average=None, zero_division=0
    )
    per_family_test_f1 = {
        fam: round(float(score), 4)
        for fam, score in zip(config.ACTIVE_FAMILIES, per_class_f1, strict=True)
    }
    target_met = test_acc >= config.TARGET_TEST_ACCURACY
    practical_target_met = test_acc >= config.PRACTICAL_TARGET_ACCURACY
    target_pct = 100.0 * config.TARGET_TEST_ACCURACY
    margin_pct = 100.0 * (test_acc - config.TARGET_TEST_ACCURACY)
    target_col = f"Target (>= {target_pct:.1f}% Test Acc)"

    estimator_test_accs: Optional[List[float]] = None
    estimator_test_macro_f1s: Optional[List[float]] = None
    per_est_preds = test_res["per_est_preds"]
    if len(per_est_preds) > 1:
        estimator_test_accs = []
        estimator_test_macro_f1s = []
        for ep_arr in per_est_preds:
            est_acc = float((ep_arr == test_y_true).mean())
            est_f1 = float(f1_score(test_y_true, ep_arr, average="macro", zero_division=0))
            estimator_test_accs.append(round(est_acc, 6))
            estimator_test_macro_f1s.append(round(est_f1, 6))

    print(f"Held-Out Test Set Results (nsynth-test, n={len(test_y_true):,}, {model_tag}):")
    print(f"  Unsmoothed Loss : {test_loss:.4f}  (Valid: {val_loss:.4f})")
    print(f"  Top-1 Acc       : {100.0 * test_acc:.2f}% (Valid: {100.0 * val_acc:.2f}%)")
    print(f"  Balanced Acc    : {100.0 * test_bal_acc:.2f}% (Macro Recall across 10 uniform-trained families)")
    if "macro_instrument_acc" in test_stats:
        ci_t = test_stats["cluster_bootstrap_95ci"]["top1_acc"]
        ci_b = test_stats["cluster_bootstrap_95ci"]["balanced_acc"]
        ci_f = test_stats["cluster_bootstrap_95ci"]["macro_f1"]
        sci_f = test_stats["stratified_cluster_bootstrap_95ci"]["macro_f1"]
        print(
            f"  Macro-Inst Acc  : {100.0 * float(test_stats['macro_instrument_acc']):.2f}% "
            f"({test_stats['n_instruments']} unseen inst | 95% cluster CI Top-1: [{100*ci_t[0]:.2f}%, {100*ci_t[1]:.2f}%], "
            f"Bal: [{100*ci_b[0]:.2f}%, {100*ci_b[1]:.2f}%], "
            f"F1: [{100*ci_f[0]:.2f}%, {100*ci_f[1]:.2f}%] / strat: [{100*sci_f[0]:.2f}%, {100*sci_f[1]:.2f}%])"
        )
    if estimator_test_accs is not None:
        est_acc_str = ", ".join(f"{100.0 * a:.2f}%" for a in estimator_test_accs)
        print(f"  Per-Est Test Acc: [{est_acc_str}] (Ensemble: {100.0 * test_acc:.2f}%)")
    print(
        f"  Target (>={target_pct:.1f}%): {'MET' if target_met else 'BELOW TARGET'} "
        f"({margin_pct:+.2f} pp vs. {target_pct:.2f}% stretch; practical >=70%: {'PASS' if practical_target_met else 'FAIL'})"
    )
    per_source_valid = _compute_per_source_metrics(val_y_true, val_y_pred, valid_meta)
    per_source_test = _compute_per_source_metrics(test_y_true, test_y_pred, test_meta)
    if per_source_test is not None:
        src_str = ", ".join(
            f"{src}={100.0 * float(info['top1_acc']):.2f}% (n={info['n_clips']})"
            for src, info in per_source_test.items()
        )
        print(f"  Per-Source Acc  : {src_str}")
    print(f"  Macro F1        : {test_macro_f1:.4f}  (Valid: {val_macro_f1:.4f})")
    print(f"  Weighted F1     : {test_weighted_f1:.4f}  (Valid: {val_weighted_f1:.4f})\n")
    print(
        classification_report(
            test_y_true, test_y_pred, labels=list(range(config.NUM_CLASSES)),
            target_names=config.ACTIVE_FAMILIES, digits=4, zero_division=0,
        )
    )
    plot_confusion_matrix(
        test_y_true, test_y_pred,
        split_title="Held-Out Test Confusion Matrix — nsynth-test",
        acc=test_acc, macro_f1=test_macro_f1,
        out_path=results_dir / "confusion_matrix_test.png",
        show=show_plots,
    )

    test_attn_all = test_res["attn_all"]
    attn_centers: List[float] = []
    attn_by_family: Dict[str, List[float]] = {}
    if test_attn_all is not None:
        attn_centers, attn_by_family = plot_temporal_attention_profiles(
            test_attn_all,
            test_y_true,
            out_path=results_dir / "temporal_attention_profiles.png",
            show=show_plots,
            dsp_config=dsp_config,
        )

    eval_summary_df = pd.DataFrame(
        [
            {
                "Evaluation Split": "Validation (nsynth-valid)",
                "Clips": f"{len(val_y_true):,}",
                "Top-1 Accuracy (%)": round(100.0 * val_acc, 2),
                "Balanced Acc (%)": round(100.0 * val_bal_acc, 2),
                "Macro F1": round(val_macro_f1, 4),
                "Weighted F1": round(val_weighted_f1, 4),
                "Unsmoothed Loss": round(val_loss, 4),
                target_col: "Selection Split",
            },
            {
                "Evaluation Split": "Held-Out Test (nsynth-test)",
                "Clips": f"{len(test_y_true):,}",
                "Top-1 Accuracy (%)": round(100.0 * test_acc, 2),
                "Balanced Acc (%)": round(100.0 * test_bal_acc, 2),
                "Macro F1": round(test_macro_f1, 4),
                "Weighted F1": round(test_weighted_f1, 4),
                "Unsmoothed Loss": round(test_loss, 4),
                target_col: f"{'PASS' if target_met else 'BELOW'} ({margin_pct:+.2f} pp)",
            },
        ]
    )

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params_per_est = total_params // max(num_est, 1)
    summary_payload: Dict[str, object] = {
        "model_name": model_name,
        "num_estimators": num_est,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
    }
    if estimator_best_epochs is not None:
        summary_payload["estimator_best_epochs"] = [int(e) for e in estimator_best_epochs]
    all_channels = [
        "peak_norm_mel_db",
        "fixed_floor_crest_mel_db",
        "temporal_delta_t",
        "spectral_delta_f",
        "mel_freq_coord",
    ]
    summary_payload.update(
        {
            "clips_per_family": int(clips_per_family),
            "train_clips": resolved_train_clips,
            "valid_clips": int(len(val_y_true)),
            "test_clips": int(len(test_y_true)),
            "in_channels": resolved_in_ch,
            "channels": (
                all_channels[:resolved_in_ch]
                if resolved_in_ch <= len(all_channels)
                else all_channels
            ),
            "stage_channels": _infer_stage_channels(model),
            "trainable_params_per_estimator": int(params_per_est),
            "trainable_params": int(total_params),
            "practical_target_top1_acc": config.PRACTICAL_TARGET_ACCURACY,
            "practical_target_met": bool(practical_target_met),
            "target_test_top1_acc": config.TARGET_TEST_ACCURACY,
            "target_met": bool(target_met),
            "valid_loss": val_loss,
            "valid_top1_acc": val_acc,
            "valid_balanced_acc": val_bal_acc,
            "valid_macro_f1": val_macro_f1,
            "valid_weighted_f1": val_weighted_f1,
            "test_loss": test_loss,
            "test_top1_acc": test_acc,
            "test_balanced_acc": test_bal_acc,
            "test_macro_f1": test_macro_f1,
            "test_weighted_f1": test_weighted_f1,
            "test_iid_binomial_se": test_stats["iid_binomial_se"],
            "test_iid_binomial_95ci": test_stats["iid_binomial_95ci"],
        }
    )
    if "macro_instrument_acc" in val_stats:
        summary_payload["valid_macro_instrument_acc"] = val_stats["macro_instrument_acc"]
        summary_payload["valid_cluster_bootstrap_95ci"] = val_stats["cluster_bootstrap_95ci"]
        summary_payload["valid_stratified_cluster_bootstrap_95ci"] = val_stats[
            "stratified_cluster_bootstrap_95ci"
        ]
    if "macro_instrument_acc" in test_stats:
        summary_payload.update(
            {
                "n_eval_instruments": test_stats["n_instruments"],
                "test_macro_instrument_acc": test_stats["macro_instrument_acc"],
                "test_instrument_acc_std": test_stats["instrument_acc_std"],
                "test_cluster_bootstrap_resamples": test_stats["cluster_bootstrap_resamples"],
                "test_cluster_bootstrap_95ci": test_stats["cluster_bootstrap_95ci"],
                "test_stratified_cluster_bootstrap_95ci": test_stats[
                    "stratified_cluster_bootstrap_95ci"
                ],
            }
        )
    if estimator_test_accs is not None:
        summary_payload["estimator_test_accs"] = estimator_test_accs
    if estimator_test_macro_f1s is not None:
        summary_payload["estimator_test_macro_f1s"] = estimator_test_macro_f1s
    summary_payload["per_family_test_f1"] = per_family_test_f1
    if per_source_valid is not None:
        summary_payload["per_source_valid_metrics"] = per_source_valid
    if per_source_test is not None:
        summary_payload["per_source_test_metrics"] = per_source_test
    if attn_centers:
        summary_payload["temporal_attention_time_centers_sec"] = attn_centers
        summary_payload["temporal_attention_by_family"] = attn_by_family
    if baseline_summary is not None:
        summary_payload["baseline_comparison"] = baseline_summary

    summary_file = results_dir / "evaluation_summary.json"
    summary_file.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8", newline="\n")
    print(f"Saved evaluation summary -> {display_path(summary_file)}")
    return eval_summary_df, summary_payload
