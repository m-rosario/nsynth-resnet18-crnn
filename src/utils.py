"""Backwards-compatible facade re-exporting helpers across modular ``src`` packages.

New code should prefer importing directly from :mod:`src.dsp`, :mod:`src.data`,
:mod:`src.baselines`, :mod:`src.train`, :mod:`src.plotting`, and :mod:`src.model`.
"""

from __future__ import annotations

from src.baselines import (
    compute_paired_cluster_bootstrap_diff,
    compute_split_statistics,
    extract_pooled_mel_features,
    run_classical_baselines,
)
from src.data import (
    EXPECTED_OFFICIAL_SPLIT_COUNTS,
    NSYNTH_STREAM_URLS,
    WAV_NAME_PATTERN,
    FastSpectrogramBatchLoader,
    _build_cache_meta,
    _compute_4ch_chunk,
    _compute_specs_fingerprint,
    _find_local_tar_path,
    _iter_cache_candidates,
    _open_remote_tar,
    _split_cache_prefix,
    _validate_cache_meta,
    build_batch_loaders,
    cache_nsynth_split,
    compute_train_feature_stats,
    load_nsynth_splits,
    load_split_meta,
    resolve_cached_split,
    verify_file_sha256,
)
from src.dsp import (
    _decode_pcm24_bytes,
    _get_hann_window,
    _get_mel_filterbank,
    build_mel_filterbank,
    decode_wav_bytes,
    display_path,
    load_wav_spectrogram,
    peak_normalize_mel_db,
    peak_normalize_mel_db_torch,
    waveform_to_log_mel_db,
)
from src.model import (
    AcousticCoordinateTransform,
    ResNet18CRNN,
    ResNet18CRNNEnsemble,
)
from src.plotting import (
    compute_stage4_time_centers,
    extract_temporal_attention,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_channels,
    plot_learning_curves,
    plot_sample_spectrograms,
    plot_temporal_attention_profiles,
    save_evaluation_outputs,
)
from src.train import (
    _build_clean_bn_calibration_indices,
    _maybe_recalibrate_clean_bn,
    build_adamw_optimizer,
    compute_epoch_lr,
    compute_exact_bn_population_stats,
    evaluate_ensemble_detailed,
    evaluate_model,
    evaluate_subset_indices,
    format_runtime_mode,
    get_runtime_device,
    load_pretrained_bundle,
    mixup_batch,
    set_global_seed,
    train_model,
)

# Backwards-compatible private alias retained for legacy scripts.
_display_path = display_path

__all__ = [
    # Model architectures
    "AcousticCoordinateTransform",
    "ResNet18CRNN",
    "ResNet18CRNNEnsemble",
    # DSP & Audio
    "_decode_pcm24_bytes",
    "_display_path",
    "_get_hann_window",
    "_get_mel_filterbank",
    "build_mel_filterbank",
    "decode_wav_bytes",
    "display_path",
    "load_wav_spectrogram",
    "peak_normalize_mel_db",
    "peak_normalize_mel_db_torch",
    "waveform_to_log_mel_db",
    # Data & Caching
    "EXPECTED_OFFICIAL_SPLIT_COUNTS",
    "FastSpectrogramBatchLoader",
    "NSYNTH_STREAM_URLS",
    "WAV_NAME_PATTERN",
    "_build_cache_meta",
    "_compute_4ch_chunk",
    "_compute_specs_fingerprint",
    "_find_local_tar_path",
    "_iter_cache_candidates",
    "_open_remote_tar",
    "_split_cache_prefix",
    "_validate_cache_meta",
    "build_batch_loaders",
    "cache_nsynth_split",
    "compute_train_feature_stats",
    "load_nsynth_splits",
    "load_split_meta",
    "resolve_cached_split",
    "verify_file_sha256",
    # Baselines & Metrics
    "compute_paired_cluster_bootstrap_diff",
    "compute_split_statistics",
    "extract_pooled_mel_features",
    "run_classical_baselines",
    # Training & Evaluation
    "_build_clean_bn_calibration_indices",
    "_maybe_recalibrate_clean_bn",
    "build_adamw_optimizer",
    "compute_epoch_lr",
    "compute_exact_bn_population_stats",
    "evaluate_ensemble_detailed",
    "evaluate_model",
    "evaluate_subset_indices",
    "format_runtime_mode",
    "get_runtime_device",
    "load_pretrained_bundle",
    "mixup_batch",
    "set_global_seed",
    "train_model",
    # Plotting & Outputs
    "compute_stage4_time_centers",
    "extract_temporal_attention",
    "plot_class_distribution",
    "plot_confusion_matrix",
    "plot_feature_channels",
    "plot_learning_curves",
    "plot_sample_spectrograms",
    "plot_temporal_attention_profiles",
    "save_evaluation_outputs",
]
