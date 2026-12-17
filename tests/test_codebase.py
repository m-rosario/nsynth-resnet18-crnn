"""Comprehensive unit and integration tests for DSP, data, model, training, metrics, and demo."""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import sys
import warnings
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

import config
from demo.demo import run_demo
from src.baselines import (
    _balanced_acc_from_cm,
    _macro_f1_from_cm,
    compute_paired_cluster_bootstrap_diff,
    compute_split_statistics,
    extract_pooled_mel_features,
    run_classical_baselines,
)
from src.data import (
    FastSpectrogramBatchLoader,
    _build_cache_meta,
    _split_cache_prefix,
    _validate_cache_meta,
    build_batch_loaders,
    compute_train_feature_stats,
    load_nsynth_splits,
    resolve_cached_split,
    verify_file_sha256,
)
from src.dsp import (
    build_mel_filterbank,
    decode_wav_bytes,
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
from src.plotting import _compute_per_source_metrics, _format_attention_footnote
from src.train import (
    _maybe_recalibrate_clean_bn,
    build_adamw_optimizer,
    compute_epoch_lr,
    compute_exact_bn_population_stats,
    format_runtime_mode,
    load_pretrained_bundle,
    mixup_batch,
)


def _dummy_stats(n_mels: int = config.N_MELS) -> dict:
    return {
        "mel_mean": np.zeros(n_mels, dtype=np.float32),
        "mel_std": np.ones(n_mels, dtype=np.float32),
        "crest_mean": np.zeros(n_mels, dtype=np.float32),
        "crest_std": np.ones(n_mels, dtype=np.float32),
        "dt_mean": np.zeros(n_mels, dtype=np.float32),
        "dt_std": np.ones(n_mels, dtype=np.float32),
        "df_mean": np.zeros(n_mels, dtype=np.float32),
        "df_std": np.ones(n_mels, dtype=np.float32),
    }


def _save_tiny_crnn_checkpoint(
    path: Path,
    dsp_config: config.DSPConfig | None = None,
    model_config: config.ModelConfig | None = None,
    active_families: list[str] | None = None,
    num_estimators: int = 1,
    arch: str | None = None,
) -> Path:
    """Saves a compact synthetic ResNet18CRNNEnsemble checkpoint for offline unit tests."""
    dsp = config.DEFAULT_DSP_CONFIG if dsp_config is None else dsp_config
    cfg = (
        config.ModelConfig(stage_channels=(8, 16, 32, 64), rnn_hidden=32, attn_dim=16)
        if model_config is None
        else model_config
    )
    model = ResNet18CRNNEnsemble(num_estimators=num_estimators, model_config=cfg)
    stats = _dummy_stats(n_mels=dsp.n_mels)
    torch.save(
        {
            "model_name": "ResNet18CRNNEnsemble",
            "arch": cfg.arch if arch is None else arch,
            "num_estimators": int(num_estimators),
            "seed": 42,
            "clips_per_family": 3,
            "train_clips": 30,
            "epoch": 1,
            "val_acc": 0.5,
            "val_macro_f1": 0.5,
            "val_loss": 1.0,
            "dsp_config": dsp.to_dict(),
            "model_config": cfg.to_dict(),
            "active_families": list(config.ACTIVE_FAMILIES if active_families is None else active_families),
            "feature_stats": {k: torch.from_numpy(v) for k, v in stats.items()},
            "model_state_dict": model.state_dict(),
        },
        path,
    )
    return path


def _make_pcm_wav_bytes(samples_f32: np.ndarray, sr: int, sampwidth: int, n_channels: int = 1) -> bytes:
    """Encodes mono or multi-channel float32 samples into 8/16/24/32-bit PCM WAV bytes."""
    mono = np.clip(samples_f32, -0.999, 0.999)
    if n_channels > 1:
        interleaved = np.repeat(mono[:, None], n_channels, axis=1).reshape(-1)
    else:
        interleaved = mono

    if sampwidth == 1:
        payload = np.round(interleaved * 127.0 + 128.0).astype(np.uint8).tobytes()
    elif sampwidth == 2:
        payload = np.round(interleaved * 32767.0).astype("<i2").tobytes()
    elif sampwidth == 3:
        ints = np.round(interleaved * 8388607.0).astype(np.int32)
        b0 = (ints & 0xFF).astype(np.uint8)
        b1 = ((ints >> 8) & 0xFF).astype(np.uint8)
        b2 = ((ints >> 16) & 0xFF).astype(np.uint8)
        payload = np.stack([b0, b1, b2], axis=1).tobytes()
    elif sampwidth == 4:
        payload = np.round(interleaved * 2147483647.0).astype("<i4").tobytes()
    else:
        raise ValueError(f"Unsupported sampwidth: {sampwidth}")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sr)
        wf.writeframes(payload)
    return buf.getvalue()


def _make_ieee_float32_wav_bytes(samples_f32: np.ndarray, sr: int, n_channels: int = 1) -> bytes:
    """Encodes IEEE float32 (format tag 3) WAV bytes."""
    from scipy.io import wavfile

    arr = samples_f32.astype(np.float32)
    if n_channels > 1:
        arr = np.repeat(arr[:, None], n_channels, axis=1)
    buf = io.BytesIO()
    wavfile.write(buf, sr, arr)
    return buf.getvalue()


def test_decode_wav_all_formats_resampling_and_peak_norm() -> None:
    t_16k = np.arange(16000, dtype=np.float32) / 16000.0
    sine_16k = 0.25 * np.sin(2.0 * np.pi * 440.0 * t_16k).astype(np.float32)

    for width, tol in [(1, 0.02), (2, 1e-3), (3, 1e-4), (4, 1e-5)]:
        wav_bytes = _make_pcm_wav_bytes(sine_16k, sr=16000, sampwidth=width, n_channels=1)
        decoded = decode_wav_bytes(wav_bytes, target_sr=16000)
        assert decoded.dtype == np.float32
        assert decoded.shape == (16000,)
        assert np.max(np.abs(decoded - sine_16k)) < tol

    # IEEE float32 + stereo downmix + 44.1 kHz resampling -> 16 kHz
    t_44k = np.arange(44100, dtype=np.float32) / 44100.0
    sine_44k = 0.30 * np.sin(2.0 * np.pi * 440.0 * t_44k).astype(np.float32)
    float_wav = _make_ieee_float32_wav_bytes(sine_44k, sr=44100, n_channels=2)
    decoded_44k = decode_wav_bytes(float_wav, target_sr=16000)
    assert decoded_44k.dtype == np.float32
    assert abs(len(decoded_44k) - 16000) <= 16
    assert abs(float(np.max(np.abs(decoded_44k))) - 0.30) < 0.02

    # Optional peak normalization in dBFS
    norm_audio = decode_wav_bytes(
        _make_pcm_wav_bytes(sine_16k, sr=16000, sampwidth=2),
        target_sr=16000,
        normalize_peak_dbfs=-1.0,
    )
    expected_peak = 10.0 ** (-1.0 / 20.0)
    assert abs(float(np.max(np.abs(norm_audio))) - expected_peak) < 1e-3


def test_mel_filterbank_none_vs_slaney() -> None:
    fb_htk = build_mel_filterbank(mel_norm=None)
    fb_slaney = build_mel_filterbank(mel_norm="slaney")
    assert fb_htk.shape == (config.N_MELS, config.N_FFT // 2 + 1)
    assert fb_slaney.shape == fb_htk.shape

    # HTK filters have height <= 1.0 and strongly growing row sums with Mel bandwidth
    assert float(fb_htk.max()) <= 1.0 + 1e-6
    row_sums_htk = fb_htk.sum(dim=1)
    assert float(row_sums_htk[-1] / row_sums_htk[0]) > 5.0

    # Slaney area-normalized filters have roughly uniform bin-energy weighting
    row_sums_slaney = fb_slaney.sum(dim=1)
    ratio_slaney = float(row_sums_slaney.max() / row_sums_slaney.min())
    assert ratio_slaney < 1.25

    with pytest.raises(ValueError, match="Unsupported mel_norm"):
        build_mel_filterbank(mel_norm="invalid_mode")


def test_peak_normalize_mel_db_numpy_and_torch() -> None:
    raw = np.linspace(-70.0, -5.0, config.N_MELS * config.N_FRAMES, dtype=np.float32).reshape(
        config.N_MELS, config.N_FRAMES
    )
    rel_np, peak_db = peak_normalize_mel_db(raw, top_db=80.0)
    rel_th = peak_normalize_mel_db_torch(torch.from_numpy(raw).unsqueeze(0), top_db=80.0).squeeze(0).numpy()
    assert abs(peak_db - (-5.0)) < 1e-5
    assert abs(float(rel_np.max()) - 0.0) < 1e-6
    assert np.allclose(rel_np, rel_th, atol=1e-5)

    # Silent clip maps to uniform -top_db rather than 0 dB
    silent = np.full((config.N_MELS, config.N_FRAMES), -100.0, dtype=np.float32)
    silent_np, _ = peak_normalize_mel_db(silent, top_db=80.0)
    silent_th = peak_normalize_mel_db_torch(torch.from_numpy(silent).unsqueeze(0), top_db=80.0).squeeze(0).numpy()
    assert np.allclose(silent_np, -80.0)
    assert np.allclose(silent_th, -80.0)


def test_acoustic_coordinate_transform_shapes_invariance_generator_and_shift() -> None:
    torch.manual_seed(0)
    raw_batch = torch.randn(4, config.N_MELS, config.N_FRAMES) * 10.0 - 30.0
    stats = _dummy_stats()

    xform = AcousticCoordinateTransform(stats, specaug_prob=1.0)
    out_clean = xform(raw_batch, augment=False)
    assert out_clean.shape == (4, 5, config.N_MELS, config.N_FRAMES)

    # Channel 4 FreqCoord must span [-1, +1] linearly and stay unmasked under SpecAugment
    expected_coord = torch.linspace(-1.0, 1.0, config.N_MELS).view(1, config.N_MELS, 1).expand(4, -1, config.N_FRAMES)
    assert torch.allclose(out_clean[:, 4], expected_coord, atol=1e-6)

    g1 = torch.Generator(device="cpu").manual_seed(1234)
    g2 = torch.Generator(device="cpu").manual_seed(1234)
    out_aug1 = xform(raw_batch, augment=True, generator=g1)
    out_aug2 = xform(raw_batch, augment=True, generator=g2)
    assert torch.equal(out_aug1, out_aug2)
    assert torch.allclose(out_aug1[:, 4], expected_coord, atol=1e-6)
    assert not torch.equal(out_aug1[:, :4], out_clean[:, :4])

    # Optional time-shift jitter runs safely and keeps FreqCoord invariant
    xform_shift = AcousticCoordinateTransform(stats, specaug_prob=0.0, time_shift_max_frames=4)
    g_shift = torch.Generator(device="cpu").manual_seed(99)
    out_shift = xform_shift(raw_batch, augment=True, generator=g_shift)
    assert out_shift.shape == (4, 5, config.N_MELS, config.N_FRAMES)
    assert torch.isfinite(out_shift).all()
    assert torch.allclose(out_shift[:, 4], expected_coord, atol=1e-6)


def test_resnet18_crnn_params_and_gru_orthogonality() -> None:
    net = ResNet18CRNN()
    n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert n_params == 13_852_619

    # Verify per-gate orthogonal initialization on bidirectional GRU hidden-to-hidden matrices
    checked_hh_gates = 0
    for name, param in net.gru.named_parameters():
        if "weight_hh" in name:
            for gate_idx, gate in enumerate(param.data.chunk(3, dim=0)):
                rows, cols = gate.shape
                assert rows == cols
                gram = gate @ gate.T
                eye = torch.eye(rows, dtype=gram.dtype)
                assert torch.allclose(gram, eye, atol=1e-5), f"{name} gate {gate_idx} not orthogonal"
                checked_hh_gates += 1
    assert checked_hh_gates == 6  # 1 layer x 2 directions x 3 GRU gates

    net.eval()
    x = torch.zeros(2, config.IN_CHANNELS, config.N_MELS, config.N_FRAMES)
    with torch.no_grad():
        logits, attn = net(x, return_attention=True)
    assert logits.shape == (2, config.NUM_CLASSES)
    assert attn.shape == (2, config.TIME_STEPS)
    assert torch.allclose(attn.sum(dim=1), torch.ones(2), atol=1e-5)


def test_ensemble_logsumexp_normalization_and_extreme_logit_grads() -> None:
    ens = ResNet18CRNNEnsemble(num_estimators=3)
    ens.eval()
    x = torch.randn(2, config.IN_CHANNELS, config.N_MELS, config.N_FRAMES)
    with torch.no_grad():
        log_probs, attn = ens(x, return_attention=True)
        probs = ens.predict_proba(x)
    assert log_probs.shape == (2, config.NUM_CLASSES)
    assert attn.shape == (2, config.TIME_STEPS)
    assert torch.allclose(log_probs.exp().sum(dim=1), torch.ones(2), atol=1e-5)
    assert torch.allclose(log_probs.exp(), probs, atol=1e-5)

    # Replace estimators with minimal differentiable stub yielding -100.0 logits
    class _ExtremeLogitEstimator(nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.tensor(scale, dtype=torch.float32))

        def forward(self, _x: torch.Tensor) -> torch.Tensor:
            row = torch.stack(
                [self.w * 100.0] + [torch.zeros_like(self.w) for _ in range(config.NUM_CLASSES - 1)]
            )
            return row.unsqueeze(0)

    stub_ens = ResNet18CRNNEnsemble(num_estimators=2)
    stub_ens.estimators = nn.ModuleList([_ExtremeLogitEstimator(-1.0), _ExtremeLogitEstimator(-1.0)])
    out = stub_ens(torch.zeros(1, 5, 8, 8))
    loss = -out[0, 0]
    loss.backward()
    for est in stub_ens.estimators:
        assert est.w.grad is not None
        assert torch.isfinite(est.w.grad)
        assert float(est.w.grad.abs()) > 0.0


def test_compute_exact_bn_population_stats_uneven_batches() -> None:
    torch.manual_seed(7)
    n_samples = 75  # With batch_size=32, internal calibration step uses minibatches (64, 11)
    raw_specs = (torch.randn(n_samples, 3, 4, 4) * 3.5 + 1.25).numpy().astype(np.float32)
    labels = np.arange(n_samples, dtype=np.int64) % config.NUM_CLASSES

    class _Identity3ChTransform(nn.Module):
        def forward(self, xb: torch.Tensor, augment: bool = False) -> torch.Tensor:
            _ = augment
            return xb.float()

    class _TriBNToy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn2d = nn.BatchNorm2d(3)
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.bn1d_3d = nn.BatchNorm1d(3)
            self.bn1d_2d = nn.BatchNorm1d(3)

        def forward(self, xb: torch.Tensor) -> torch.Tensor:
            h = self.bn2d(xb)
            z3 = self.pool(h).flatten(1).unsqueeze(-1)
            z2 = self.bn1d_3d(z3).squeeze(-1)
            return self.bn1d_2d(z2)

    loader = FastSpectrogramBatchLoader(
        raw_specs, labels, batch_size=32, shuffle=False, device=torch.device("cpu"), stage_on_device=False
    )
    toy = _TriBNToy()
    with torch.no_grad():
        toy.bn1d_3d.weight.copy_(torch.tensor([2.5, 0.5, 4.0]))
        toy.bn1d_3d.bias.copy_(torch.tensor([-3.0, 7.5, 1.25]))
    cal_indices = torch.arange(n_samples, dtype=torch.long)
    n_batches = compute_exact_bn_population_stats(
        model=toy,
        feature_transform=_Identity3ChTransform(),  # type: ignore[arg-type]
        train_loader=loader,
        cal_indices=cal_indices,
        device=torch.device("cpu"),
    )
    assert n_batches == 2  # 64 + 11 uneven batches

    raw_t = torch.from_numpy(raw_specs).double()
    exp_mean_2d = raw_t.mean(dim=(0, 2, 3)).float()
    exp_var_2d = raw_t.var(dim=(0, 2, 3), unbiased=True).float()
    assert torch.allclose(toy.bn2d.running_mean, exp_mean_2d, atol=1e-5)
    assert torch.allclose(toy.bn2d.running_var, exp_var_2d, atol=1e-4)

    # Verify downstream 3D BN1d population mean/var match exact post-bn2d pooled tensors
    h_2d = torch.nn.functional.batch_norm(
        torch.from_numpy(raw_specs), toy.bn2d.running_mean, toy.bn2d.running_var,
        toy.bn2d.weight, toy.bn2d.bias, training=False, eps=toy.bn2d.eps
    ).mean(dim=(-2, -1))
    assert torch.allclose(toy.bn1d_3d.running_mean, h_2d.double().mean(dim=0).float(), atol=1e-5)
    assert torch.allclose(toy.bn1d_3d.running_var, h_2d.double().var(dim=0, unbiased=True).float(), atol=1e-4)

    # Verify downstream 2D (N, C) BN1d population mean/var also match exact post-bn1d_3d tensors (P0-04)
    h_1d = torch.nn.functional.batch_norm(
        h_2d.unsqueeze(-1), toy.bn1d_3d.running_mean, toy.bn1d_3d.running_var,
        toy.bn1d_3d.weight, toy.bn1d_3d.bias, training=False, eps=toy.bn1d_3d.eps
    ).squeeze(-1).double()
    assert torch.allclose(toy.bn1d_2d.running_mean, h_1d.mean(dim=0).float(), atol=1e-5)
    assert torch.allclose(toy.bn1d_2d.running_var, h_1d.var(dim=0, unbiased=True).float(), atol=1e-4)


def test_mixup_batch_deterministic_generator() -> None:
    xb = torch.randn(8, 5, 16, 16)
    coord = torch.linspace(-1.0, 1.0, 16).view(1, 16, 1).expand(8, 16, 16)
    xb[:, 4] = coord
    yb = torch.arange(8, dtype=torch.long)

    g1 = torch.Generator(device="cpu").manual_seed(2026)
    g2 = torch.Generator(device="cpu").manual_seed(2026)
    m1, ya1, yb1, lam1 = mixup_batch(xb, yb, alpha=0.3, prob=1.0, generator=g1)
    m2, ya2, yb2, lam2 = mixup_batch(xb, yb, alpha=0.3, prob=1.0, generator=g2)

    assert lam1 == pytest.approx(lam2)
    assert lam1 >= 0.5
    assert torch.equal(m1, m2)
    assert torch.equal(ya1, ya2)
    assert torch.equal(yb1, yb2)
    assert torch.allclose(m1[:, 4], coord, atol=1e-6)


def test_cache_sidecar_validation_rejects_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    expected = _build_cache_meta("valid", n_clips=20, clips_per_family=None, dsp_config=config.DEFAULT_DSP_CONFIG)
    good_json = tmp_path / "valid_cache_meta.json"
    good_json.write_text(json.dumps(expected), encoding="utf-8")
    assert _validate_cache_meta(good_json, expected) is None

    # Mismatched mel_norm or sample rate must be flagged
    slaney_dsp = dataclasses.replace(config.DEFAULT_DSP_CONFIG, mel_norm="slaney")
    assert _validate_cache_meta(
        good_json, _build_cache_meta("valid", n_clips=20, clips_per_family=None, dsp_config=slaney_dsp)
    ) is not None

    bad_sr = dict(expected, sample_rate=44100)
    (tmp_path / "bad_sr_meta.json").write_text(json.dumps(bad_sr), encoding="utf-8")
    assert "sample_rate" in (_validate_cache_meta(tmp_path / "bad_sr_meta.json", expected) or "")

    # resolve_cached_split rejects mismatched sidecar alongside valid npy files
    np.save(tmp_path / "valid_X.npy", np.zeros((20, config.N_MELS, config.N_FRAMES), dtype=np.float16))
    np.save(tmp_path / "valid_y.npy", np.repeat(np.arange(10, dtype=np.int64), 2))
    pd.DataFrame({"family_str": np.repeat(list(config.ACTIVE_FAMILIES), 2)}).to_csv(
        tmp_path / "valid_meta.csv", index=False
    )
    # Missing instrument_str column must be rejected even with matching sidecar
    assert resolve_cached_split("valid", clips_per_family=None, search_roots=(tmp_path,), dsp_config=config.DEFAULT_DSP_CONFIG) is None

    pd.DataFrame(
        {
            "family_str": np.repeat(list(config.ACTIVE_FAMILIES), 2),
            "instrument_str": [f"inst_{i:02d}" for i in range(20)],
        }
    ).to_csv(tmp_path / "valid_meta.csv", index=False)
    assert resolve_cached_split("valid", clips_per_family=None, search_roots=(tmp_path,), dsp_config=slaney_dsp) is None
    assert resolve_cached_split("valid", clips_per_family=None, search_roots=(tmp_path,), dsp_config=config.DEFAULT_DSP_CONFIG) is not None

    # Legacy cache without sidecar is only accepted in config.CACHE_DIR and only for config.DEFAULT_DSP_CONFIG
    good_json.unlink()
    assert resolve_cached_split("valid", clips_per_family=None, search_roots=(tmp_path,), dsp_config=config.DEFAULT_DSP_CONFIG) is None
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    assert resolve_cached_split("valid", clips_per_family=None, search_roots=(tmp_path,), dsp_config=slaney_dsp) is None
    assert resolve_cached_split("valid", clips_per_family=None, search_roots=(tmp_path,), dsp_config=config.DEFAULT_DSP_CONFIG) is not None


def test_load_pretrained_bundle_dsp_drift_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ckpt_path = _save_tiny_crnn_checkpoint(tmp_path / "tiny_dsp.pt")
    with warnings.catch_warnings(record=True) as clean_warn:
        warnings.simplefilter("always")
        _, _, ckpt = load_pretrained_bundle(ckpt_path, device=torch.device("cpu"))
    assert len(clean_warn) == 0
    assert ckpt["resolved_dsp_config"] == config.DEFAULT_DSP_CONFIG

    bad_arch_path = _save_tiny_crnn_checkpoint(tmp_path / "bad_arch.pt", arch="unsupported_cnn")
    with pytest.raises(ValueError, match="Unsupported checkpoint architecture"):
        load_pretrained_bundle(bad_arch_path, device=torch.device("cpu"))

    drifted_dsp = dataclasses.replace(config.DEFAULT_DSP_CONFIG, mel_norm="slaney")
    monkeypatch.setattr(config, "DEFAULT_DSP_CONFIG", drifted_dsp)
    with pytest.warns(UserWarning, match="dsp_config"):
        _, _, drifted_ckpt = load_pretrained_bundle(ckpt_path, device=torch.device("cpu"))
    assert drifted_ckpt["resolved_dsp_config"].mel_norm is None


def test_compute_split_statistics_cluster_bootstrap() -> None:
    rng = np.random.default_rng(11)
    instruments = [f"inst_{i:02d}" for i in range(20) for _ in range(10)]
    y_true = np.repeat(np.arange(config.NUM_CLASSES, dtype=np.int64), 20)
    y_pred = y_true.copy()
    flip_idx = rng.choice(len(y_true), size=40, replace=False)
    y_pred[flip_idx] = (y_pred[flip_idx] + 1) % config.NUM_CLASSES

    meta_df = pd.DataFrame({"instrument_str": instruments})
    stats = compute_split_statistics(y_true, y_pred, meta_df=meta_df, n_resamples=300, seed=42)
    assert stats["n_clips"] == 200
    assert stats["n_instruments"] == 20
    assert 0.0 < float(stats["balanced_acc"]) <= 1.0
    assert "macro_instrument_acc" in stats
    top1_ci = stats["cluster_bootstrap_95ci"]["top1_acc"]
    assert 0.0 <= top1_ci[0] <= float(stats["top1_acc"]) <= top1_ci[1] <= 1.0


def test_waveform_to_log_mel_db_contract() -> None:
    audio = np.zeros(config.NUM_SAMPLES, dtype=np.float32)
    mel_db = waveform_to_log_mel_db(audio, dsp_config=config.DEFAULT_DSP_CONFIG)
    assert mel_db.shape == (config.N_MELS, config.N_FRAMES)
    assert mel_db.dtype == np.float16
    assert np.allclose(mel_db.astype(np.float32), -100.0)


def test_run_demo_end_to_end_synthetic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ckpt_path = _save_tiny_crnn_checkpoint(tmp_path / "tiny_demo.pt")
    df = run_demo(
        checkpoint_path=ckpt_path,
        input_dir=config.SAMPLE_WAV_DIR,
        results_dir=tmp_path,
        show_plot=False,
    )
    out = capsys.readouterr().out
    assert len(df) == 10
    assert (tmp_path / "demo_predictions.csv").exists()
    assert (tmp_path / "demo_predictions.png").exists()
    # Custom checkpoint must not print the locked default ensemble's 78.59% benchmark (P1-08)
    assert "evaluated with custom checkpoint tiny_demo.pt" in out
    assert "78.59%" not in out


@pytest.mark.skipif(
    not config.DEFAULT_CHECKPOINT_PATH.exists(),
    reason="Pre-trained 158.8 MiB checkpoint not downloaded; run gdown first.",
)
def test_run_demo_pretrained_regression(tmp_path: Path) -> None:
    df = run_demo(
        checkpoint_path=config.DEFAULT_CHECKPOINT_PATH,
        input_dir=config.SAMPLE_WAV_DIR,
        results_dir=tmp_path,
        show_plot=False,
    )
    assert len(df) == 10
    assert int(df["correct"].sum()) == 7
    assert (tmp_path / "demo_predictions.csv").exists()
    assert (tmp_path / "demo_predictions.png").exists()

    expected_preds = {
        "bass": "keyboard",
        "brass": "brass",
        "flute": "flute",
        "guitar": "guitar",
        "keyboard": "keyboard",
        "mallet": "mallet",
        "organ": "vocal",
        "reed": "brass",
        "string": "string",
        "vocal": "vocal",
    }
    pred_map = dict(zip(df["true_family"], df["predicted_family"], strict=True))
    assert pred_map == expected_preds


def test_resnet18_crnn_multi_estimator_train_and_eval(tmp_path: Path) -> None:
    from src.plotting import save_evaluation_outputs
    from src.train import train_model

    rng = np.random.default_rng(123)
    specs = (rng.standard_normal((30, config.N_MELS, config.N_FRAMES)) * 6.0 - 25.0).astype(np.float16)
    labels = np.repeat(np.arange(config.NUM_CLASSES, dtype=np.int64), 3)
    stats = _dummy_stats()
    ft = AcousticCoordinateTransform(stats)
    tr_loader = FastSpectrogramBatchLoader(
        specs, labels, batch_size=10, shuffle=True, device=torch.device("cpu"), stage_on_device=False, seed=42
    )
    va_loader = FastSpectrogramBatchLoader(
        specs[:20], labels[:20], batch_size=10, shuffle=False, device=torch.device("cpu"), stage_on_device=False
    )

    tiny_cfg = config.ModelConfig(stage_channels=(8, 16, 32, 64), rnn_hidden=32, attn_dim=16)
    ckpt_path = tmp_path / "crnn_ens.pt"
    out_dir = tmp_path / "results"
    _, _, best_info = train_model(
        feature_transform=ft,
        feature_stats=stats,
        train_loader=tr_loader,
        valid_loader=va_loader,
        device=torch.device("cpu"),
        use_amp=False,
        amp_device="cpu",
        num_epochs=1,
        warmup_epochs=1,
        seed=42,
        num_estimators=2,
        checkpoint_path=ckpt_path,
        results_dir=out_dir,
        clean_bn_mode="val_gated",
        model_config=tiny_cfg,
    )
    loaded_model, loaded_ft, _ = load_pretrained_bundle(ckpt_path, device=torch.device("cpu"))
    assert loaded_model.model_name == "ResNet18CRNNEnsemble"
    _, payload = save_evaluation_outputs(
        model=loaded_model,
        feature_transform=loaded_ft,
        valid_loader=va_loader,
        test_loader=va_loader,
        best_epoch=int(best_info["best_epoch"]),
        seed=42,
        clips_per_family=3,
        train_clips=30,
        results_dir=out_dir,
        show_plots=False,
    )
    assert payload["model_name"] == "ResNet18CRNNEnsemble"
    assert payload["in_channels"] == config.IN_CHANNELS
    assert payload["channels"] == [
        "peak_norm_mel_db",
        "fixed_floor_crest_mel_db",
        "temporal_delta_t",
        "spectral_delta_f",
        "mel_freq_coord",
    ]
    assert payload["stage_channels"] == [8, 16, 32, 64]
    assert payload["num_estimators"] == 2
    assert "temporal_attention_by_family" in payload
    assert len(payload["temporal_attention_time_centers_sec"]) == config.TIME_STEPS
    with torch.no_grad():
        log_probs, attn = loaded_model(
            torch.zeros(1, config.IN_CHANNELS, config.N_MELS, config.N_FRAMES), return_attention=True
        )
    assert log_probs.shape == (1, config.NUM_CLASSES)
    assert attn.shape == (1, config.TIME_STEPS)


def test_active_families_warning_and_eval_cache_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.train import evaluate_ensemble_detailed

    ckpt_path = _save_tiny_crnn_checkpoint(tmp_path / "tiny_fam.pt")
    monkeypatch.setattr(config, "ACTIVE_FAMILIES", list(reversed(config.ACTIVE_FAMILIES)))
    with pytest.warns(UserWarning, match="active_families"):
        _, _, ckpt = load_pretrained_bundle(ckpt_path, device=torch.device("cpu"))
    assert ckpt["resolved_active_families"] != list(config.ACTIVE_FAMILIES)
    assert ckpt["resolved_active_families"][0] == "bass"

    # Verify evaluate_ensemble_detailed invalidates cached .npz when model weights change
    rng = np.random.default_rng(7)
    specs = (rng.standard_normal((8, config.N_MELS, config.N_FRAMES)) * 5.0 - 20.0).astype(np.float16)
    labels = np.arange(8, dtype=np.int64) % config.NUM_CLASSES
    loader = FastSpectrogramBatchLoader(
        specs, labels, batch_size=4, shuffle=False, device=torch.device("cpu"), stage_on_device=False
    )
    ft = AcousticCoordinateTransform(_dummy_stats())
    cache_p = tmp_path / "eval_cache.npz"

    m1 = ResNet18CRNN(stage_channels=(8, 16, 32, 64), rnn_hidden=32, attn_dim=16)
    m2 = ResNet18CRNN(stage_channels=(8, 16, 32, 64), rnn_hidden=32, attn_dim=16)
    with torch.no_grad():
        m1.fc.bias.zero_()
        m1.fc.bias[0] = 10.0
        m2.fc.bias.zero_()
        m2.fc.bias[1] = 10.0

    res1 = evaluate_ensemble_detailed(m1, ft, loader, extract_attention=False, cache_path=cache_p)
    res2 = evaluate_ensemble_detailed(m2, ft, loader, extract_attention=False, cache_path=cache_p)
    assert not np.array_equal(res1["y_pred"], res2["y_pred"]) or res1["loss"] != pytest.approx(res2["loss"])


def test_mel_norm_none_not_overridden_by_global_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test for F-01: explicit mel_norm=None must bypass global config.MEL_NORM."""
    fb_htk_ref = build_mel_filterbank(mel_norm=None)
    t = np.arange(config.NUM_SAMPLES, dtype=np.float32) / float(config.SAMPLE_RATE)
    tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    spec_htk_ref = waveform_to_log_mel_db(tone, dsp_config=config.DSPConfig(mel_norm=None))

    monkeypatch.setattr(config, "MEL_NORM", "slaney")
    fb_htk_after = build_mel_filterbank(mel_norm=None)
    fb_default_after = build_mel_filterbank()
    assert torch.equal(fb_htk_after, fb_htk_ref)
    assert not torch.allclose(fb_default_after, fb_htk_ref)

    spec_htk_after = waveform_to_log_mel_db(tone, dsp_config=config.DSPConfig(mel_norm=None))
    assert np.array_equal(spec_htk_after, spec_htk_ref)


def test_macro_f1_excludes_absent_classes_and_paired_cluster_bootstrap() -> None:
    """Regression test for F-03 and F-06: absent-class Macro F1 consistency and paired cluster CIs."""
    cm = np.eye(config.NUM_CLASSES, dtype=np.int64) * 10
    cm[2, 2] = 0  # Class 2 absent in a bootstrap draw
    assert _balanced_acc_from_cm(cm) == pytest.approx(1.0)
    assert _macro_f1_from_cm(cm) == pytest.approx(1.0)

    instruments = [f"inst_{i:02d}" for i in range(20) for _ in range(10)]
    y_true = np.repeat(np.arange(config.NUM_CLASSES, dtype=np.int64), 20)
    y_pred_a = y_true.copy()
    y_pred_b = (y_true + 1) % config.NUM_CLASSES
    meta_df = pd.DataFrame({"instrument_str": instruments})

    stats = compute_split_statistics(y_true, y_pred_a, meta_df=meta_df, n_resamples=200, seed=42)
    assert "stratified_cluster_bootstrap_95ci" in stats
    assert stats["stratified_cluster_bootstrap_95ci"]["macro_f1"] == [1.0, 1.0]

    paired = compute_paired_cluster_bootstrap_diff(
        y_true, y_pred_a, y_pred_b, meta_df=meta_df, n_resamples=200, seed=42
    )
    assert paired["top1_acc_diff"] == pytest.approx(1.0)
    assert paired["top1_acc_diff_95ci"][0] > 0.99
    assert paired["macro_f1_diff_95ci"][0] > 0.99
    assert paired["prob_a_gt_b_top1"] == pytest.approx(1.0)


def test_attention_footnote_is_dynamic() -> None:
    """Regression test for F-05: temporal attention caption reflects observed weights, not static text."""
    attn = np.zeros((config.NUM_CLASSES, config.TIME_STEPS), dtype=np.float64)
    attn[:, 5] = 0.80
    attn[:, 0] = 0.15
    attn[:, 1] = 0.05
    str_idx = config.FAMILY_TO_IDX["string"]
    attn[str_idx, :] = 0.0
    attn[str_idx, 12] = 0.20
    attn[str_idx, 13] = 0.25
    attn[str_idx, 0] = 0.55

    note = _format_attention_footnote(attn, list(range(config.NUM_CLASSES)))
    assert "20.0%" in note
    assert "45.0%" in note
    assert "96.1%" not in note
    assert "28.0%" not in note

    # String-only subset must not claim 'across non-string families' (P3-17)
    str_only = _format_attention_footnote(attn, [str_idx])
    assert "non-string" not in str_only
    assert "for string" in str_only
    assert "55.0%" in str_only
    assert "45.0%" in str_only

    # Near-100% range uses consistent 2-decimal precision on both bounds
    attn_hi = np.zeros((config.NUM_CLASSES, config.TIME_STEPS), dtype=np.float64)
    attn_hi[:, 0] = 0.9610
    attn_hi[0, 0] = 0.9995
    hi_note = _format_attention_footnote(attn_hi, list(range(config.NUM_CLASSES)))
    assert "96.10%–99.95%" in hi_note


def test_ensemble_model_config_merging_and_custom_estimators() -> None:
    """Regression test for F-08 and F-09: kwargs merge with model_config and custom estimators wrap cleanly."""
    custom_cfg = config.ModelConfig(stage_channels=(16, 32, 64, 128), rnn_hidden=64, dropout_prob=0.25)
    ens = ResNet18CRNNEnsemble(num_estimators=1, model_config=custom_cfg, dropout_prob=0.10)
    assert ens.estimators[0].stage_channels == (16, 32, 64, 128)
    assert ens.estimators[0].dropout.p == pytest.approx(0.10)

    with pytest.raises(TypeError, match="Unknown ModelConfig override"):
        ResNet18CRNNEnsemble(num_estimators=1, model_config=custom_cfg, bogus_flag=True)

    custom_est = ResNet18CRNN(stage_channels=(16, 32, 64, 128), rnn_hidden=64)
    custom_ens = ResNet18CRNNEnsemble(
        estimators=[custom_est],
        model_name="CustomCRNNEnsemble",
    )
    assert custom_ens.num_estimators == 1
    assert custom_ens.model_name == "CustomCRNNEnsemble"
    assert custom_ens.estimators[0] is custom_est


def test_batch_loader_singleton_guard_reset_seed_and_feature_stats_mel_norm(tmp_path: Path) -> None:
    """Regression test for F-11, F-12, and F-15: BatchNorm size-1 guard, reset_seed, and mel_norm cache check."""
    specs = np.zeros((70, 8, 8), dtype=np.float16)
    labels = np.arange(70, dtype=np.int64) % config.NUM_CLASSES
    tr_loader, _, _, _ = build_batch_loaders(
        specs, labels, specs[:10], labels[:10], specs[:10], labels[:10],
        device=torch.device("cpu"), batch_size=69, seed=42,
    )
    assert tr_loader.drop_last is True
    assert len(tr_loader) == 1
    assert [int(xb.shape[0]) for xb, _ in tr_loader] == [69]

    # reset_seed reproduces exact batch order deterministically
    tr_loader.reset_seed(77)
    first_pass = [yb.clone() for _, yb in tr_loader]
    tr_loader.reset_seed(77)
    second_pass = [yb.clone() for _, yb in tr_loader]
    assert all(torch.equal(a, b) for a, b in zip(first_pass, second_pass, strict=True))

    # compute_train_feature_stats invalidates cache when dsp_config.mel_norm changes
    stats_path = tmp_path / "stats.npz"
    small_specs = np.linspace(-60.0, -5.0, 4 * config.N_MELS * config.N_FRAMES, dtype=np.float32).reshape(
        4, config.N_MELS, config.N_FRAMES
    ).astype(np.float16)
    htk_dsp = config.DSPConfig(mel_norm=None)
    slaney_dsp = config.DSPConfig(mel_norm="slaney")
    compute_train_feature_stats(small_specs, stats_cache_path=stats_path, dsp_config=htk_dsp)
    with np.load(stats_path, allow_pickle=False) as d:
        assert str(d["mel_norm"].item()) == "none"
    compute_train_feature_stats(small_specs, stats_cache_path=stats_path, dsp_config=slaney_dsp)
    with np.load(stats_path, allow_pickle=False) as d:
        assert str(d["mel_norm"].item()) == "slaney"


def test_decode_wav_coprime_sample_rate_bounded_polyphase() -> None:
    """Regression test for F-16: coprime sample rates use bounded rational polyphase resampling."""
    sr = 44101  # Coprime with 16000
    t = np.arange(sr // 4, dtype=np.float32) / float(sr)
    tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    wav_bytes = _make_pcm_wav_bytes(tone, sr=sr, sampwidth=2, n_channels=1)
    decoded = decode_wav_bytes(wav_bytes, target_sr=16000)
    assert decoded.dtype == np.float32
    assert np.isfinite(decoded).all()
    assert abs(len(decoded) - 4000) <= 32


def test_build_adamw_optimizer_and_lr_schedule() -> None:
    """Verifies decoupled AdamW param-group weight decay split and warmup-cosine LR schedule (P2-16)."""
    net = ResNet18CRNN(stage_channels=(8, 16, 32, 64), rnn_hidden=16, attn_dim=8)
    opt = build_adamw_optimizer(net)
    assert len(opt.param_groups) == 2
    decay_group, nodecay_group = opt.param_groups
    assert decay_group["weight_decay"] == pytest.approx(config.WEIGHT_DECAY)
    assert nodecay_group["weight_decay"] == pytest.approx(0.0)
    assert len(decay_group["params"]) > 0
    assert len(nodecay_group["params"]) > 0
    assert all(p.ndim >= 2 for p in decay_group["params"])
    assert all(p.ndim < 2 for p in nodecay_group["params"])
    total_grouped = len(decay_group["params"]) + len(nodecay_group["params"])
    assert total_grouped == sum(1 for p in net.parameters() if p.requires_grad)

    assert compute_epoch_lr(1, total_epochs=1, warmup_epochs=2, peak_lr=1e-3, min_lr=1e-5) == pytest.approx(1e-3)
    assert compute_epoch_lr(1, total_epochs=10, warmup_epochs=2, peak_lr=1e-3, min_lr=1e-5) == pytest.approx(5e-4)
    assert compute_epoch_lr(2, total_epochs=10, warmup_epochs=2, peak_lr=1e-3, min_lr=1e-5) == pytest.approx(1e-3)
    assert compute_epoch_lr(10, total_epochs=10, warmup_epochs=2, peak_lr=1e-3, min_lr=1e-5) == pytest.approx(1e-5)
    decay_lrs = [
        compute_epoch_lr(ep, total_epochs=10, warmup_epochs=2, peak_lr=1e-3, min_lr=1e-5)
        for ep in range(2, 11)
    ]
    assert all(a >= b for a, b in zip(decay_lrs, decay_lrs[1:]))


def test_load_pretrained_bundle_missing_and_html_guard(tmp_path: Path) -> None:
    """Verifies actionable FileNotFoundError and HTML virus-scan stub ValueError guards (P2-16)."""
    missing_path = tmp_path / "missing_checkpoint.pt"
    with pytest.raises(FileNotFoundError, match=config.PRETRAINED_MODEL_ID):
        load_pretrained_bundle(missing_path, device=torch.device("cpu"))

    html_stub = tmp_path / "drive_virus_warning.pt"
    html_stub.write_bytes(
        b"<!DOCTYPE html><html><body>Google Drive virus scan warning</body></html>" + b" " * 2048
    )
    with pytest.raises(ValueError, match=config.PRETRAINED_MODEL_ID):
        load_pretrained_bundle(html_stub, device=torch.device("cpu"))


def test_verify_file_sha256_and_leakage_guard(tmp_path: Path) -> None:
    """Verifies SHA-256 integrity checks and train-vs-eval instrument leakage rejection (P2-16)."""
    blob = b"nsynth-sha256-verification-payload"
    blob_path = tmp_path / "archive.bin"
    blob_path.write_bytes(blob)
    expected_sha = hashlib.sha256(blob).hexdigest()
    assert verify_file_sha256(blob_path, expected_sha.upper()) == expected_sha
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_file_sha256(blob_path, "0" * 64)

    x_arr = np.full((20, config.N_MELS, config.N_FRAMES), -40.0, dtype=np.float16)
    y_arr = np.repeat(np.arange(config.NUM_CLASSES, dtype=np.int64), 2)
    fams = np.repeat(list(config.ACTIVE_FAMILIES), 2)

    def _write_split(prefix: str, split: str, cpf: int | None, instruments: list[str]) -> None:
        np.save(tmp_path / f"{prefix}_X.npy", x_arr)
        np.save(tmp_path / f"{prefix}_y.npy", y_arr)
        pd.DataFrame({"instrument_family_str": fams, "instrument_str": instruments}).to_csv(
            tmp_path / f"{prefix}_meta.csv", index=False
        )
        (tmp_path / f"{prefix}_cache_meta.json").write_text(
            json.dumps(_build_cache_meta(split, len(y_arr), cpf, dsp_config=config.DEFAULT_DSP_CONFIG)),
            encoding="utf-8",
        )

    _write_split("train_2cpf", "train", 2, ["shared_inst_00"] + [f"tr_inst_{i:02d}" for i in range(1, 20)])
    _write_split("valid", "valid", None, ["shared_inst_00"] + [f"va_inst_{i:02d}" for i in range(1, 20)])
    _write_split("test", "test", None, [f"te_inst_{i:02d}" for i in range(20)])

    with pytest.raises(RuntimeError, match="Instrument leakage detected"):
        load_nsynth_splits(
            clips_per_family=2,
            cache_dir=tmp_path,
            search_roots=(tmp_path,),
            dsp_config=config.DEFAULT_DSP_CONFIG,
        )

    # Disjoint instruments succeed cleanly
    _write_split("valid", "valid", None, [f"va_inst_{i:02d}" for i in range(20)])
    splits = load_nsynth_splits(
        clips_per_family=2,
        cache_dir=tmp_path,
        search_roots=(tmp_path,),
        dsp_config=config.DEFAULT_DSP_CONFIG,
    )
    assert splits["train"][0].shape == (20, config.N_MELS, config.N_FRAMES)
    assert splits["valid"][0].shape == (20, config.N_MELS, config.N_FRAMES)
    assert splits["test"][0].shape == (20, config.N_MELS, config.N_FRAMES)


def test_cli_parse_args_and_classical_baselines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies CLI flag parsing, truthful runtime mode labels, and classical baselines pipeline (P2-15, P2-16)."""
    from src.main import parse_args

    monkeypatch.setattr(
        sys,
        "argv",
        ["main.py", "--eval-only", "--run-baselines", "--no-deterministic", "--epochs", "5"],
    )
    args = parse_args()
    assert args.eval_only is True
    assert args.run_baselines is True
    assert args.deterministic is False
    assert args.epochs == 5

    monkeypatch.setattr(sys, "argv", ["main.py", "--epochs", "0"])
    with pytest.raises(SystemExit):
        parse_args()

    assert format_runtime_mode(torch.device("cpu"), deterministic=True) == "oneDNN FP32, flush_denormal"
    assert format_runtime_mode(torch.device("cuda"), deterministic=True) == "deterministic, warn_only"
    assert format_runtime_mode(torch.device("cuda"), deterministic=False) == "cudnn.benchmark"
    assert format_runtime_mode(torch.device("mps"), deterministic=True) == "deterministic, warn_only"

    rng = np.random.default_rng(77)

    def _make_separable_specs(per_class: int) -> tuple[np.ndarray, np.ndarray]:
        n = per_class * config.NUM_CLASSES
        y = np.repeat(np.arange(config.NUM_CLASSES, dtype=np.int64), per_class)
        x = (rng.standard_normal((n, config.N_MELS, 16)) * 1.0 - 60.0).astype(np.float32)
        for i, cls_idx in enumerate(y):
            b0 = int(cls_idx) * 12
            x[i, b0 : b0 + 12, :] += 45.0
        return x.astype(np.float16), y

    train_X, train_y = _make_separable_specs(per_class=16)  # 160 clips -> 144 inner train >= batch_size 128
    valid_X, valid_y = _make_separable_specs(per_class=3)
    test_X, test_y = _make_separable_specs(per_class=3)

    pooled = extract_pooled_mel_features(test_X, top_db=config.TOP_DB)
    assert pooled.shape == (len(test_y), config.N_MELS * 2)
    assert np.isfinite(pooled).all()

    out_json = tmp_path / "baseline_comparison.json"
    payload = run_classical_baselines(
        train_X=train_X,
        train_y=train_y,
        valid_X=valid_X,
        valid_y=valid_y,
        test_X=test_X,
        test_y=test_y,
        valid_meta=None,
        test_meta=None,
        seed=42,
        out_path=out_json,
    )
    assert out_json.exists()
    assert payload["baselines"]["logreg_pooled_mel"]["test"]["top1_acc"] > 0.90
    assert payload["baselines"]["mlp_pooled_mel"]["test"]["top1_acc"] > 0.90


def test_decode_wav_rejects_nonfinite_and_config_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies NaN/Inf WAV rejection, DSPConfig/ModelConfig validation, and DSP-keyed stats caching (P2-14)."""
    for bad_val in (np.nan, np.inf):
        bad_arr = np.array([0.0, bad_val, 0.1, -0.1], dtype=np.float32)
        wav_bytes = _make_ieee_float32_wav_bytes(bad_arr, sr=16000)
        with pytest.raises(ValueError, match="non-finite"):
            decode_wav_bytes(wav_bytes, target_sr=16000)

    with pytest.raises(ValueError, match="n_frames"):
        config.DSPConfig(n_frames=99)
    with pytest.raises(ValueError, match="mel_norm"):
        config.DSPConfig(mel_norm="bogus")
    with pytest.raises(ValueError, match="fmin"):
        config.DSPConfig(fmin=9000.0, fmax=8000.0)
    with pytest.raises(ValueError, match="top_db"):
        config.DSPConfig(top_db=0.0)

    with pytest.raises(ValueError, match="dropout_prob"):
        config.ModelConfig(dropout_prob=1.0)
    with pytest.raises(ValueError, match="stage_channels"):
        config.ModelConfig(stage_channels=(8, 16, 32))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rnn_hidden"):
        config.ModelConfig(rnn_hidden=0)

    # Distinct DSPConfigs on identical specs must produce distinct fingerprinted stats caches without clobbering
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "CACHE_SEARCH_ROOTS", (tmp_path,))
    monkeypatch.setattr(config, "TRAIN_SUBSET_SIZE", 4)
    small_specs = np.linspace(-60.0, -5.0, 4 * config.N_MELS * config.N_FRAMES, dtype=np.float32).reshape(
        4, config.N_MELS, config.N_FRAMES
    ).astype(np.float16)
    compute_train_feature_stats(small_specs, dsp_config=config.DSPConfig(mel_norm=None))
    compute_train_feature_stats(small_specs, dsp_config=config.DSPConfig(mel_norm="slaney"))
    compute_train_feature_stats(small_specs, dsp_config=config.DSPConfig(crest_floor_db=-40.0))
    assert (tmp_path / "acoustic_feature_stats.npz").exists()
    assert len(list(tmp_path.glob("acoustic_feature_stats_*.npz"))) == 2


def test_maybe_recalibrate_clean_bn_modes() -> None:
    """Verifies clean-BN calibration 'off', 'unconditional', 'val_gated', and invalid-mode paths (P2-16)."""
    torch.manual_seed(13)
    rng = np.random.default_rng(13)
    specs = (rng.standard_normal((16, config.N_MELS, config.N_FRAMES)) * 6.0 - 20.0).astype(np.float16)
    labels = np.zeros(16, dtype=np.int64)
    ft = AcousticCoordinateTransform(_dummy_stats())
    loader = FastSpectrogramBatchLoader(
        specs, labels, batch_size=8, shuffle=False, device=torch.device("cpu"), stage_on_device=False
    )
    cal_indices = torch.arange(16, dtype=torch.long)

    net = ResNet18CRNN(stage_channels=(8, 16, 32, 64), rnn_hidden=16, attn_dim=8)
    with torch.no_grad():
        net.fc.weight.zero_()
        net.fc.bias.zero_()
        net.fc.bias[0] = 5.0
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    # 1. 'off' returns raw metrics untouched
    st_off, l_off, a_off, f_off, upd_off = _maybe_recalibrate_clean_bn(
        net, best_state, (1.23, 0.5, 0.5), ft, loader, loader, cal_indices,
        device=torch.device("cpu"), use_amp=False, amp_device="cpu", mode="off",
    )
    assert upd_off is False
    assert (l_off, a_off, f_off) == (1.23, 0.5, 0.5)
    assert st_off is best_state

    # 2. 'unconditional' always accepts updated population stats
    st_unc, _, a_unc, _, upd_unc = _maybe_recalibrate_clean_bn(
        net, best_state, (0.01, 1.0, 1.0), ft, loader, loader, cal_indices,
        device=torch.device("cpu"), use_amp=False, amp_device="cpu", mode="unconditional",
    )
    assert upd_unc is True
    assert a_unc == pytest.approx(1.0)
    assert not torch.equal(st_unc["stem.1.running_mean"], best_state["stem.1.running_mean"])

    # 3. 'val_gated' rejects when calibrated score does not beat raw score + 1e-5
    _, l_rej, a_rej, f_rej, upd_rej = _maybe_recalibrate_clean_bn(
        net, best_state, (0.01, 1.0, 1.0), ft, loader, loader, cal_indices,
        device=torch.device("cpu"), use_amp=False, amp_device="cpu", mode="val_gated",
    )
    assert upd_rej is False
    assert (l_rej, a_rej, f_rej) == (0.01, 1.0, 1.0)

    # 4. 'val_gated' accepts when calibrated score strictly beats raw score + 1e-5
    _, _, a_acc, _, upd_acc = _maybe_recalibrate_clean_bn(
        net, best_state, (9.9, 0.0, 0.0), ft, loader, loader, cal_indices,
        device=torch.device("cpu"), use_amp=False, amp_device="cpu", mode="val_gated",
    )
    assert upd_acc is True
    assert a_acc == pytest.approx(1.0)

    # 5. Unsupported mode raises ValueError
    with pytest.raises(ValueError, match="Unsupported clean_bn_mode"):
        _maybe_recalibrate_clean_bn(
            net, best_state, (1.0, 0.5, 0.5), ft, loader, loader, cal_indices,
            device=torch.device("cpu"), use_amp=False, amp_device="cpu", mode="invalid_mode",
        )


def test_decode_wav_trim_leading_silence_opt_in(tmp_path: Path) -> None:
    """Verifies opt-in leading-silence trimming preserves default NSynth alignment and 10 ms pre-roll."""
    sr = 16000
    t_tone = np.arange(8000, dtype=np.float32) / float(sr)
    tone = 0.3 * np.sin(2.0 * np.pi * 440.0 * t_tone).astype(np.float32)
    sig = np.concatenate([np.zeros(16000, dtype=np.float32), tone])
    wav_bytes = _make_pcm_wav_bytes(sig, sr=sr, sampwidth=2, n_channels=1)

    # Default trim_leading_silence_db=None preserves full length and leading silence
    decoded = decode_wav_bytes(wav_bytes, target_sr=sr)
    assert decoded.shape == (24000,)
    assert float(np.max(np.abs(decoded[:15000]))) < 1e-4

    # Opt-in trim removes leading silence while retaining ~10 ms (160 samples) pre-roll
    trimmed = decode_wav_bytes(wav_bytes, target_sr=sr, trim_leading_silence_db=-50.0)
    assert abs(len(trimmed) - (8000 + 160)) <= 32
    assert float(np.max(np.abs(trimmed[:320]))) > 0.05

    # Disk helper forwards trim_leading_silence_db and produces valid float16 Log-Mel
    wav_path = tmp_path / "delayed_tone.wav"
    wav_path.write_bytes(wav_bytes)
    audio_disk, mel_disk = load_wav_spectrogram(wav_path, trim_leading_silence_db=-50.0)
    assert np.array_equal(audio_disk, trimmed)
    assert mel_disk.shape == (config.N_MELS, config.N_FRAMES)
    assert mel_disk.dtype == np.float16
    assert np.isfinite(mel_disk).all()

    # All-silent WAV does not crash and preserves unchanged length
    silent_bytes = _make_pcm_wav_bytes(np.zeros(sr, dtype=np.float32), sr=sr, sampwidth=2)
    silent_trimmed = decode_wav_bytes(silent_bytes, target_sr=sr, trim_leading_silence_db=-50.0)
    assert silent_trimmed.shape == (sr,)


def test_split_cache_prefix_prevents_dsp_and_full_train_collisions(tmp_path: Path) -> None:
    """Verifies non-colliding cache prefixes for train_full and non-default DSPConfig."""
    assert _split_cache_prefix("train", config.CLIPS_PER_FAMILY) == "train"
    assert _split_cache_prefix("valid", None) == "valid"
    assert _split_cache_prefix("test", None) == "test"
    assert _split_cache_prefix("train", 500) == "train_500cpf"
    assert _split_cache_prefix("train", None) == "train_full"

    slaney_dsp = dataclasses.replace(config.DEFAULT_DSP_CONFIG, mel_norm="slaney")
    p_tr = _split_cache_prefix("train", config.CLIPS_PER_FAMILY, dsp_config=slaney_dsp)
    p_va = _split_cache_prefix("valid", None, dsp_config=slaney_dsp)
    p_full = _split_cache_prefix("train", None, dsp_config=slaney_dsp)
    assert p_tr.startswith("train_") and p_tr not in {"train", "train_full"}
    assert p_va.startswith("valid_") and p_va != "valid"
    assert p_full.startswith("train_full_")
    assert p_tr.split("_")[-1] == p_va.split("_")[-1] == p_full.split("_")[-1]

    # Write default valid_* and train_full_* caches and verify non-colliding resolution
    n_clips = config.NUM_CLASSES
    y_arr = np.arange(n_clips, dtype=np.int64)
    x_arr = np.zeros((n_clips, config.N_MELS, config.N_FRAMES), dtype=np.float16)
    meta_df = pd.DataFrame(
        {
            "family_str": list(config.ACTIVE_FAMILIES),
            "instrument_str": [f"{fam}_acoustic_000" for fam in config.ACTIVE_FAMILIES],
        }
    )

    for split_name, prefix in (("valid", "valid"), ("train", "train_full")):
        np.save(tmp_path / f"{prefix}_X.npy", x_arr)
        np.save(tmp_path / f"{prefix}_y.npy", y_arr)
        meta_df.to_csv(tmp_path / f"{prefix}_meta.csv", index=False)
        sidecar = _build_cache_meta(
            split_name, n_clips=n_clips, clips_per_family=None, dsp_config=config.DEFAULT_DSP_CONFIG
        )
        (tmp_path / f"{prefix}_cache_meta.json").write_text(json.dumps(sidecar), encoding="utf-8")

    res_valid_default = resolve_cached_split(
        "valid", clips_per_family=None, search_roots=(tmp_path,), dsp_config=config.DEFAULT_DSP_CONFIG
    )
    assert res_valid_default is not None and res_valid_default[0] == tmp_path / "valid_X.npy"
    assert (
        resolve_cached_split(
            "valid", clips_per_family=None, search_roots=(tmp_path,), dsp_config=slaney_dsp
        )
        is None
    )

    res_train_full = resolve_cached_split(
        "train", clips_per_family=None, search_roots=(tmp_path,), dsp_config=config.DEFAULT_DSP_CONFIG
    )
    assert res_train_full is not None and res_train_full[0] == tmp_path / "train_full_X.npy"
    assert (
        resolve_cached_split(
            "train", clips_per_family=1, search_roots=(tmp_path,), dsp_config=config.DEFAULT_DSP_CONFIG
        )
        is None
    )


def test_vectorized_pooled_mel_stratified_paired_ci_and_per_source_metrics() -> None:
    """Verifies vectorized pooled-Mel parity, family-stratified paired CIs, and per-source breakdown."""
    rng = np.random.default_rng(123)
    specs = rng.uniform(-80.0, 20.0, size=(4, config.N_MELS, 16)).astype(np.float16)
    specs[0] = np.float16(-100.0)  # all-silent clip edge case

    vec = extract_pooled_mel_features(specs, top_db=config.TOP_DB, chunk_size=2)
    ref = np.empty((4, config.N_MELS * 2), dtype=np.float32)
    for i in range(4):
        rel_i, _ = peak_normalize_mel_db(specs[i], top_db=config.TOP_DB)
        ref[i, : config.N_MELS] = rel_i.mean(axis=1)
        ref[i, config.N_MELS :] = rel_i.std(axis=1)

    assert vec.shape == (4, config.N_MELS * 2)
    assert vec.dtype == np.float32
    assert np.allclose(vec, ref, atol=1e-5)
    assert np.allclose(vec[0, : config.N_MELS], -float(config.TOP_DB), atol=1e-5)
    assert np.allclose(vec[0, config.N_MELS :], 0.0, atol=1e-5)

    # 20 instruments across 10 classes (1 acoustic + 1 synthetic per class, 4 clips/instrument)
    rows = []
    y_true_list = []
    y_pred_b_list = []
    for cls_idx, fam in enumerate(config.ACTIVE_FAMILIES):
        for src_idx, src in enumerate(("acoustic", "synthetic")):
            inst_id = f"{fam}_{src}_{src_idx:03d}"
            for clip_idx in range(4):
                rows.append({"instrument_str": inst_id, "instrument_source_str": src})
                y_true_list.append(cls_idx)
                if src == "synthetic" and clip_idx >= 2:
                    y_pred_b_list.append((cls_idx + 1) % config.NUM_CLASSES)
                else:
                    y_pred_b_list.append(cls_idx)

    y_true = np.array(y_true_list, dtype=np.int64)
    y_pred_a = y_true.copy()
    y_pred_b = np.array(y_pred_b_list, dtype=np.int64)
    meta_df = pd.DataFrame(rows)

    paired = compute_paired_cluster_bootstrap_diff(
        y_true, y_pred_a, y_pred_b, meta_df, n_resamples=200, seed=42
    )
    strat_top1_ci = paired["stratified_top1_acc_diff_95ci"]
    strat_f1_ci = paired["stratified_macro_f1_diff_95ci"]
    assert isinstance(strat_top1_ci, list) and len(strat_top1_ci) == 2
    assert isinstance(strat_f1_ci, list) and len(strat_f1_ci) == 2
    assert 0.05 < strat_top1_ci[0] < strat_top1_ci[1] < 0.50
    assert 0.05 < strat_f1_ci[0] < strat_f1_ci[1] < 0.50
    assert float(paired["stratified_prob_a_gt_b_top1"]) > 0.99
    assert float(paired["stratified_prob_a_gt_b_macro_f1"]) > 0.99

    per_src = _compute_per_source_metrics(y_true, y_pred_b, meta_df)
    assert per_src is not None
    assert set(per_src.keys()) == {"acoustic", "synthetic"}
    assert per_src["acoustic"]["n_clips"] == 40
    assert per_src["acoustic"]["n_instruments"] == 10
    assert per_src["acoustic"]["top1_acc"] == pytest.approx(1.0)
    assert len(per_src["acoustic"]["by_family"]) == config.NUM_CLASSES  # type: ignore[arg-type]
    assert per_src["synthetic"]["n_clips"] == 40
    assert per_src["synthetic"]["n_instruments"] == 10
    assert per_src["synthetic"]["top1_acc"] == pytest.approx(0.5)
    assert _compute_per_source_metrics(y_true, y_pred_b, meta_df.drop(columns=["instrument_source_str"])) is None
    assert _compute_per_source_metrics(y_true, y_pred_b, None) is None
