"""In-repository classical baselines and 53-instrument cluster-bootstrap statistical evaluation."""

import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.dsp import display_path


def extract_pooled_mel_features(
    specs: np.ndarray,
    top_db: float = config.TOP_DB,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Extracts 256-D [temporal_mean(128), temporal_std(128)] peak-normalized Log-Mel vectors."""
    n_samples, n_mels, _ = specs.shape
    out = np.empty((n_samples, n_mels * 2), dtype=np.float32)
    top_db_f32 = np.float32(top_db)
    neg_top_db = np.float32(-float(top_db))
    zero_f32 = np.float32(0.0)
    for start in range(0, n_samples, chunk_size):
        end = min(start + chunk_size, n_samples)
        chunk = np.asarray(specs[start:end], dtype=np.float32)
        c_max = chunk.max(axis=(1, 2), keepdims=True)
        c_min = chunk.min(axis=(1, 2), keepdims=True)
        is_silent = (c_max <= np.float32(-99.0)) & ((c_max - c_min) < np.float32(1e-4))
        rel = np.clip(chunk - c_max, -top_db_f32, zero_f32)
        if np.any(is_silent):
            rel = np.where(is_silent, neg_top_db, rel)
        out[start:end, :n_mels] = rel.mean(axis=2)
        out[start:end, n_mels:] = rel.std(axis=2)
    return out


def _macro_f1_from_cm(cm: np.ndarray) -> float:
    """Computes macro-averaged F1 across classes with non-zero ground-truth support in cm.

    Filtering to ``row_sums > 0`` matches :func:`_balanced_acc_from_cm` and prevents
    unstratified cluster-bootstrap replicates that drop a rare-instrument family
    (e.g., ``flute`` or ``vocal``, with 2 eval instruments each) from injecting artificial
    ``0.0`` class F1 scores into the macro average.
    """
    row_sums = cm.sum(axis=1).astype(np.float64)
    present = row_sums > 0.0
    if not np.any(present):
        return 0.0
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = row_sums - tp
    denom = 2.0 * tp + fp + fn
    f1 = np.where(denom > 0.0, (2.0 * tp) / np.maximum(denom, 1.0), 0.0)
    return float(f1[present].mean())


def _balanced_acc_from_cm(cm: np.ndarray) -> float:
    """Computes macro-averaged recall (Balanced Accuracy) across classes present in cm."""
    row_sums = cm.sum(axis=1).astype(np.float64)
    present = row_sums > 0.0
    if not np.any(present):
        return 0.0
    recalls = np.diag(cm)[present].astype(np.float64) / row_sums[present]
    return float(recalls.mean())


def _bootstrap_metrics_from_weights(
    weights_iter,
    inst_counts: np.ndarray,
    inst_correct: np.ndarray,
    flat_cms: np.ndarray,
    n_resamples: int,
    n_cls: int,
) -> Dict[str, List[float]]:
    """Computes 95% percentile bootstrap CIs for Top-1, Balanced Acc, and Macro F1."""
    boot_top1 = np.empty(n_resamples, dtype=np.float64)
    boot_bal = np.empty(n_resamples, dtype=np.float64)
    boot_f1 = np.empty(n_resamples, dtype=np.float64)
    pos = 0
    for weights in weights_iter:
        k = int(weights.shape[0])
        boot_tot = weights @ inst_counts
        boot_cor = weights @ inst_correct
        boot_top1[pos : pos + k] = boot_cor / np.maximum(boot_tot, 1.0)
        res_cms = (weights @ flat_cms).reshape(k, n_cls, n_cls)
        for j in range(k):
            cm_j = res_cms[j]
            boot_bal[pos + j] = _balanced_acc_from_cm(cm_j)
            boot_f1[pos + j] = _macro_f1_from_cm(cm_j)
        pos += k
    return {
        "top1_acc": [float(np.percentile(boot_top1, 2.5)), float(np.percentile(boot_top1, 97.5))],
        "balanced_acc": [float(np.percentile(boot_bal, 2.5)), float(np.percentile(boot_bal, 97.5))],
        "macro_f1": [float(np.percentile(boot_f1, 2.5)), float(np.percentile(boot_f1, 97.5))],
    }


def compute_paired_cluster_bootstrap_diff(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    meta_df: pd.DataFrame,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.SEED,
) -> Dict[str, object]:
    """Computes unstratified and family-stratified paired instrument-cluster bootstrap 95% CIs for (Model A - Model B).

    Resampling identical instrument clusters for both models cancels shared instrument
    difficulty and provides tighter significance intervals than comparing unpaired CIs.
    Family-stratified paired CIs additionally keep every present instrument family
    represented in all bootstrap replicates (preventing rare-family omission).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred_a = np.asarray(y_pred_a, dtype=np.int64)
    y_pred_b = np.asarray(y_pred_b, dtype=np.int64)
    inst_series = meta_df["instrument_str"].astype(str).to_numpy()
    unique_insts, inv_idx = np.unique(inst_series, return_inverse=True)
    n_inst = int(len(unique_insts))
    n_cls = int(config.NUM_CLASSES)

    inst_counts = np.bincount(inv_idx, minlength=n_inst).astype(np.float64)
    cor_a = np.bincount(inv_idx, weights=(y_true == y_pred_a).astype(np.float64), minlength=n_inst)
    cor_b = np.bincount(inv_idx, weights=(y_true == y_pred_b).astype(np.float64), minlength=n_inst)

    cms_a = np.zeros((n_inst, n_cls, n_cls), dtype=np.int64)
    cms_b = np.zeros((n_inst, n_cls, n_cls), dtype=np.int64)
    np.add.at(cms_a, (inv_idx, y_true, y_pred_a), 1)
    np.add.at(cms_b, (inv_idx, y_true, y_pred_b), 1)
    flat_a = cms_a.reshape(n_inst, n_cls * n_cls)
    flat_b = cms_b.reshape(n_inst, n_cls * n_cls)

    rng = np.random.default_rng(int(seed))
    diff_top1 = np.empty(n_resamples, dtype=np.float64)
    diff_f1 = np.empty(n_resamples, dtype=np.float64)
    chunk = 500
    for b0 in range(0, n_resamples, chunk):
        b1 = min(b0 + chunk, n_resamples)
        k = b1 - b0
        draws = rng.integers(0, n_inst, size=(k, n_inst))
        weights = np.zeros((k, n_inst), dtype=np.int64)
        np.add.at(weights, (np.arange(k)[:, None], draws), 1)
        tot = np.maximum(weights @ inst_counts, 1.0)
        diff_top1[b0:b1] = ((weights @ cor_a) - (weights @ cor_b)) / tot
        res_a = (weights @ flat_a).reshape(k, n_cls, n_cls)
        res_b = (weights @ flat_b).reshape(k, n_cls, n_cls)
        for j in range(k):
            diff_f1[b0 + j] = _macro_f1_from_cm(res_a[j]) - _macro_f1_from_cm(res_b[j])

    inst_primary_cls = cms_a.sum(axis=2).argmax(axis=1)
    fam_inst_groups = [
        np.where(inst_primary_cls == c)[0]
        for c in range(n_cls)
        if np.any(inst_primary_cls == c)
    ]
    rng_strat = np.random.default_rng(int(seed) + 1)
    sdiff_top1 = np.empty(n_resamples, dtype=np.float64)
    sdiff_f1 = np.empty(n_resamples, dtype=np.float64)
    for b0 in range(0, n_resamples, chunk):
        b1 = min(b0 + chunk, n_resamples)
        k = b1 - b0
        weights = np.zeros((k, n_inst), dtype=np.int64)
        row_idx = np.arange(k)[:, None]
        for grp in fam_inst_groups:
            g_len = int(len(grp))
            local_draws = grp[rng_strat.integers(0, g_len, size=(k, g_len))]
            np.add.at(weights, (row_idx, local_draws), 1)
        tot = np.maximum(weights @ inst_counts, 1.0)
        sdiff_top1[b0:b1] = ((weights @ cor_a) - (weights @ cor_b)) / tot
        res_a = (weights @ flat_a).reshape(k, n_cls, n_cls)
        res_b = (weights @ flat_b).reshape(k, n_cls, n_cls)
        for j in range(k):
            sdiff_f1[b0 + j] = _macro_f1_from_cm(res_a[j]) - _macro_f1_from_cm(res_b[j])

    point_top1 = float(accuracy_score(y_true, y_pred_a) - accuracy_score(y_true, y_pred_b))
    point_f1 = float(
        f1_score(y_true, y_pred_a, average="macro", zero_division=0)
        - f1_score(y_true, y_pred_b, average="macro", zero_division=0)
    )
    return {
        "n_instruments": n_inst,
        "n_resamples": int(n_resamples),
        "top1_acc_diff": point_top1,
        "top1_acc_diff_95ci": [
            float(np.percentile(diff_top1, 2.5)),
            float(np.percentile(diff_top1, 97.5)),
        ],
        "prob_a_gt_b_top1": float((diff_top1 > 0.0).mean()),
        "macro_f1_diff": point_f1,
        "macro_f1_diff_95ci": [
            float(np.percentile(diff_f1, 2.5)),
            float(np.percentile(diff_f1, 97.5)),
        ],
        "prob_a_gt_b_macro_f1": float((diff_f1 > 0.0).mean()),
        "stratified_top1_acc_diff_95ci": [
            float(np.percentile(sdiff_top1, 2.5)),
            float(np.percentile(sdiff_top1, 97.5)),
        ],
        "stratified_prob_a_gt_b_top1": float((sdiff_top1 > 0.0).mean()),
        "stratified_macro_f1_diff_95ci": [
            float(np.percentile(sdiff_f1, 2.5)),
            float(np.percentile(sdiff_f1, 97.5)),
        ],
        "stratified_prob_a_gt_b_macro_f1": float((sdiff_f1 > 0.0).mean()),
    }


def compute_split_statistics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta_df: Optional[pd.DataFrame] = None,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.SEED,
) -> Dict[str, object]:
    """Computes Top-1, Balanced Acc (Macro Recall), Macro F1, i.i.d. binomial CI, and 53-instrument cluster-bootstrap 95% CIs.

    Reports both unstratified 53-instrument cluster-bootstrap CIs (filtering absent classes
    consistently in both Balanced Acc and Macro F1) and family-stratified cluster-bootstrap
    CIs (resampling instruments with replacement within each family so all 10 families remain
    represented in every replicate).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    n_clips = int(len(y_true))

    top1_acc = float(accuracy_score(y_true, y_pred))
    balanced_acc = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    se_iid = math.sqrt(max(top1_acc * (1.0 - top1_acc), 0.0) / max(n_clips, 1))
    z_95 = 1.959963984540054
    stats: Dict[str, object] = {
        "n_clips": n_clips,
        "top1_acc": top1_acc,
        "balanced_acc": balanced_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "iid_binomial_se": se_iid,
        "iid_binomial_95ci": [
            max(0.0, top1_acc - z_95 * se_iid),
            min(1.0, top1_acc + z_95 * se_iid),
        ],
    }

    if meta_df is not None and len(meta_df) == n_clips and "instrument_str" in meta_df.columns:
        inst_series = meta_df["instrument_str"].astype(str).to_numpy()
        unique_insts, inv_idx = np.unique(inst_series, return_inverse=True)
        n_inst = int(len(unique_insts))
        n_cls = int(config.NUM_CLASSES)

        inst_counts = np.bincount(inv_idx, minlength=n_inst).astype(np.float64)
        correct_flags = (y_true == y_pred).astype(np.float64)
        inst_correct = np.bincount(inv_idx, weights=correct_flags, minlength=n_inst)
        inst_accs = inst_correct / np.maximum(inst_counts, 1.0)

        # Precompute per-instrument confusion matrices for fast vectorized cluster bootstrapping
        inst_cms = np.zeros((n_inst, n_cls, n_cls), dtype=np.int64)
        np.add.at(inst_cms, (inv_idx, y_true, y_pred), 1)
        flat_cms = inst_cms.reshape(n_inst, n_cls * n_cls)

        chunk = 500
        rng = np.random.default_rng(int(seed))

        def _unstratified_weights():
            for b0 in range(0, n_resamples, chunk):
                k = min(b0 + chunk, n_resamples) - b0
                draws = rng.integers(0, n_inst, size=(k, n_inst))
                weights = np.zeros((k, n_inst), dtype=np.int64)
                np.add.at(weights, (np.arange(k)[:, None], draws), 1)
                yield weights

        unstrat_ci = _bootstrap_metrics_from_weights(
            _unstratified_weights(), inst_counts, inst_correct, flat_cms, n_resamples, n_cls
        )

        # Family-stratified cluster bootstrap: resample instruments within each family so all
        # present families remain represented in every replicate (eliminating rare-family drops).
        inst_primary_cls = inst_cms.sum(axis=2).argmax(axis=1)
        fam_inst_groups = [
            np.where(inst_primary_cls == c)[0]
            for c in range(n_cls)
            if np.any(inst_primary_cls == c)
        ]
        rng_strat = np.random.default_rng(int(seed) + 1)

        def _stratified_weights():
            for b0 in range(0, n_resamples, chunk):
                k = min(b0 + chunk, n_resamples) - b0
                weights = np.zeros((k, n_inst), dtype=np.int64)
                row_idx = np.arange(k)[:, None]
                for grp in fam_inst_groups:
                    g_len = int(len(grp))
                    local_draws = grp[rng_strat.integers(0, g_len, size=(k, g_len))]
                    np.add.at(weights, (row_idx, local_draws), 1)
                yield weights

        strat_ci = _bootstrap_metrics_from_weights(
            _stratified_weights(), inst_counts, inst_correct, flat_cms, n_resamples, n_cls
        )

        stats["n_instruments"] = n_inst
        stats["macro_instrument_acc"] = float(inst_accs.mean())
        stats["instrument_acc_std"] = float(inst_accs.std(ddof=1)) if n_inst > 1 else 0.0
        stats["instrument_acc_min"] = float(inst_accs.min())
        stats["instrument_acc_max"] = float(inst_accs.max())
        stats["cluster_bootstrap_resamples"] = int(n_resamples)
        stats["cluster_bootstrap_95ci"] = unstrat_ci
        stats["stratified_cluster_bootstrap_95ci"] = strat_ci
    return stats


def run_classical_baselines(
    train_X: np.ndarray,
    train_y: np.ndarray,
    valid_X: np.ndarray,
    valid_y: np.ndarray,
    test_X: np.ndarray,
    test_y: np.ndarray,
    valid_meta: Optional[pd.DataFrame] = None,
    test_meta: Optional[pd.DataFrame] = None,
    seed: int = config.SEED,
    top_db: float = config.TOP_DB,
    out_path: Optional[Path] = None,
    reference_valid_pred: Optional[np.ndarray] = None,
    reference_test_pred: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Trains and evaluates classical Lecture 2-3 baselines on 256-D pooled Log-Mel features.

    These models serve as static, single-channel spectral lower-bound baselines (temporal
    mean + std over peak-normalized Log-Mel frames, discarding attack/release dynamics and
    Channels 1-4). Note that ``MLPClassifier(early_stopping=True, validation_fraction=0.1)``
    performs internal early stopping on a random 10% clip-level split of ``train_X`` (which
    may share training instruments), while ``valid_X`` and ``test_X`` remain strictly
    instrument-disjoint from ``train_X``.
    """
    t0 = time.perf_counter()
    X_tr = extract_pooled_mel_features(train_X, top_db=top_db)
    X_va = extract_pooled_mel_features(valid_X, top_db=top_db)
    X_te = extract_pooled_mel_features(test_X, top_db=top_db)

    y_tr = np.asarray(train_y, dtype=np.int64)
    y_va = np.asarray(valid_y, dtype=np.int64)
    y_te = np.asarray(test_y, dtype=np.int64)

    models: Dict[str, Dict[str, object]] = {
        "uniform_random_guessing": {
            "family": "Analytical Reference",
            "input_features": "None (uniform 1/10 prior)",
            "valid": {
                "n_clips": int(len(y_va)),
                "top1_acc": 1.0 / float(config.NUM_CLASSES),
                "balanced_acc": 1.0 / float(config.NUM_CLASSES),
                "macro_f1": float(
                    np.mean(
                        [
                            2.0 * (p := float((y_va == c).mean())) * 0.1 / max(p + 0.1, 1e-12)
                            for c in range(config.NUM_CLASSES)
                        ]
                    )
                ),
            },
            "test": {
                "n_clips": int(len(y_te)),
                "top1_acc": 1.0 / float(config.NUM_CLASSES),
                "balanced_acc": 1.0 / float(config.NUM_CLASSES),
                "macro_f1": float(
                    np.mean(
                        [
                            2.0 * (p := float((y_te == c).mean())) * 0.1 / max(p + 0.1, 1e-12)
                            for c in range(config.NUM_CLASSES)
                        ]
                    )
                ),
            },
        }
    }

    specs: List[Tuple[str, str, Pipeline]] = [
        (
            "logreg_pooled_mel",
            "Classical Linear Model (StandardScaler + Multinomial LogisticRegression)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=2000,
                            random_state=int(seed),
                        ),
                    ),
                ]
            ),
        ),
        (
            "mlp_pooled_mel",
            "Shallow Neural Network (StandardScaler + 2-Layer MLP [256, 128])",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=(256, 128),
                            activation="relu",
                            alpha=1e-3,
                            batch_size=128,
                            learning_rate_init=1e-3,
                            max_iter=100,
                            early_stopping=True,
                            n_iter_no_change=8,
                            validation_fraction=0.1,
                            random_state=int(seed),
                        ),
                    ),
                ]
            ),
        ),
    ]

    try:
        from threadpoolctl import threadpool_limits as _threadpool_limits
    except ImportError:
        from contextlib import nullcontext

        def _threadpool_limits(limits: int = 1):  # type: ignore[misc]
            _ = limits
            return nullcontext()

    for key, desc, pipe in specs:
        fit_t0 = time.perf_counter()
        with _threadpool_limits(limits=1):
            pipe.fit(X_tr, y_tr)
        fit_sec = time.perf_counter() - fit_t0
        va_pred = pipe.predict(X_va)
        te_pred = pipe.predict(X_te)
        va_stats = compute_split_statistics(y_va, va_pred, meta_df=valid_meta, seed=seed)
        te_stats = compute_split_statistics(y_te, te_pred, meta_df=test_meta, seed=seed)

        clf = pipe.named_steps["clf"]
        raw_n_iter = getattr(clf, "n_iter_", None)
        if isinstance(raw_n_iter, np.ndarray):
            n_iter_val = int(np.max(raw_n_iter)) if raw_n_iter.size > 0 else 0
        elif raw_n_iter is not None:
            n_iter_val = int(raw_n_iter)
        else:
            n_iter_val = 0
        max_iter_val = int(getattr(clf, "max_iter", 0))
        converged = bool(n_iter_val < max_iter_val) if max_iter_val > 0 else True

        entry: Dict[str, object] = {
            "family": desc,
            "input_features": "256-D [temporal_mean(128), temporal_std(128)] peak-norm Log-Mel",
            "train_clips": int(len(y_tr)),
            "fit_sec": round(float(fit_sec), 2),
            "n_iter": n_iter_val,
            "max_iter": max_iter_val,
            "converged": converged,
            "valid": va_stats,
            "test": te_stats,
        }
        paired_diff: Dict[str, object] = {}
        if reference_valid_pred is not None and valid_meta is not None:
            paired_diff["valid"] = compute_paired_cluster_bootstrap_diff(
                y_va, reference_valid_pred, va_pred, meta_df=valid_meta, seed=seed
            )
        if reference_test_pred is not None and test_meta is not None:
            paired_diff["test"] = compute_paired_cluster_bootstrap_diff(
                y_te, reference_test_pred, te_pred, meta_df=test_meta, seed=seed
            )
        if paired_diff:
            entry["paired_ensemble_minus_baseline"] = paired_diff

        models[key] = entry
        print(
            f"[baseline:{key}] ({fit_sec:.1f}s, iter={n_iter_val}/{max_iter_val}, converged={converged}) | "
            f"Valid Acc: {100*va_stats['top1_acc']:.2f}% (F1={va_stats['macro_f1']:.4f}) | "
            f"Test Acc: {100*te_stats['top1_acc']:.2f}% "
            f"(Bal={100*te_stats['balanced_acc']:.2f}%, F1={te_stats['macro_f1']:.4f})"
        )

    payload: Dict[str, object] = {
        "seed": int(seed),
        "train_clips": int(len(y_tr)),
        "valid_clips": int(len(y_va)),
        "test_clips": int(len(y_te)),
        "elapsed_sec": round(float(time.perf_counter() - t0), 2),
        "baselines": models,
        "reference_comparators": {
            "literature_ramires_serra_2019": {
                "description": (
                    "Audio-Effects Augmented CNN (Ramires & Serra, 2019; trained/evaluated over 11 families "
                    "incl. synth_lead on 578k augmented clips — not strictly 10-way restricted)"
                ),
                "reported_test_top1_acc": 0.747,
            },
            "literature_grollmisch_cano_2021_sup_20pct": {
                "description": "Supervised CNN420 (20% class-balanced subset ≈ 17.6k clips; Grollmisch & Cano, 2021)",
                "reported_test_top1_acc": 0.752,
            },
            "literature_grollmisch_cano_2021_sup_full": {
                "description": "Supervised CNN420 (Full 284k active clips; Grollmisch & Cano, 2021)",
                "reported_test_top1_acc": 0.771,
            },
            "literature_grollmisch_cano_2021_fixmatch": {
                "description": "FixMatch SSL CNN420 (17.6k labeled + 284k unlabeled; Grollmisch & Cano, 2021)",
                "reported_test_top1_acc": 0.774,
            },
        },
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8", newline="\n")
        print(f"Saved baseline comparison -> {display_path(out_path)}")
    return payload
