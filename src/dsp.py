"""Audio decoding, Mel filterbank construction, STFT extraction, and shared DSP helpers."""

from fractions import Fraction
import functools
import io
import math
from pathlib import Path
from typing import Any, Optional, Tuple
import wave

import numpy as np
import torch

import config

_UNSET: Any = object()


def display_path(path: Path, root: Optional[Path] = None) -> str:
    """Formats paths relative to config.PROJECT_ROOT (or root) when inside the workspace."""
    base = config.PROJECT_ROOT if root is None else root
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return str(path)


def peak_normalize_mel_db_torch(
    raw_mel: torch.Tensor, top_db: float = config.TOP_DB
) -> torch.Tensor:
    """Normalizes (..., F, T) Log-Mel tensors relative to per-clip peak within [-top_db, 0]."""
    x = raw_mel.float()
    x_max = x.amax(dim=(-2, -1), keepdim=True)
    x_min = x.amin(dim=(-2, -1), keepdim=True)
    is_silent = (x_max <= -99.0) & ((x_max - x_min) < 1e-4)
    rel_mel = (x - x_max).clamp(min=-float(top_db), max=0.0)
    return torch.where(is_silent, torch.full_like(rel_mel, -float(top_db)), rel_mel)


def peak_normalize_mel_db(
    raw_mel: np.ndarray, top_db: float = config.TOP_DB
) -> Tuple[np.ndarray, float]:
    """NumPy peak-referenced Log-Mel normalization returning (rel_spec_f32, peak_db)."""
    arr = np.asarray(raw_mel, dtype=np.float32)
    peak_db = float(arr.max())
    min_db = float(arr.min())
    if peak_db <= -99.0 and (peak_db - min_db) < 1e-4:
        rel = np.full_like(arr, -float(top_db))
    else:
        rel = np.clip(arr - peak_db, -float(top_db), 0.0)
    return rel, peak_db


def build_mel_filterbank(
    sr: Optional[int] = None,
    n_fft: Optional[int] = None,
    n_mels: Optional[int] = None,
    fmin: Optional[float] = None,
    fmax: Optional[float] = None,
    mel_norm: Any = _UNSET,
) -> torch.Tensor:
    """Constructs a (n_mels, n_fft // 2 + 1) triangular Mel filterbank matrix.

    Args:
        mel_norm: Optional filterbank normalization mode. When omitted, defaults to
            ``config.MEL_NORM``. Passing ``None`` explicitly always preserves unit-peak
            HTK triangular filters (matching ``v1`` cached spectrograms and pre-trained
            checkpoints) regardless of ``config.MEL_NORM``; ``"slaney"`` scales each
            triangle by ``2 / (f_right - f_left)`` for equal-energy area normalization.
    """
    sr = int(config.SAMPLE_RATE if sr is None else sr)
    n_fft = int(config.N_FFT if n_fft is None else n_fft)
    n_mels = int(config.N_MELS if n_mels is None else n_mels)
    fmin = float(config.MEL_FMIN if fmin is None else fmin)
    fmax = float(config.MEL_FMAX if fmax is None else fmax)
    norm_mode = config.MEL_NORM if mel_norm is _UNSET else mel_norm
    if norm_mode is not None and norm_mode != "slaney":
        raise ValueError(f"Unsupported mel_norm={norm_mode!r}; expected None or 'slaney'.")

    def hz_to_mel(f: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mel_pts = np.linspace(hz_to_mel(np.array(fmin)), hz_to_mel(np.array(fmax)), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (fft_freqs - f_left) / (f_center - f_left)
        down = (f_right - fft_freqs) / (f_right - f_center)
        tri = np.maximum(0.0, np.minimum(up, down))
        if norm_mode == "slaney":
            enorm = 2.0 / max(float(f_right - f_left), 1e-12)
            tri = tri * enorm
        fb[m] = tri
    return torch.from_numpy(fb)


@functools.lru_cache(maxsize=8)
def _get_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    fmin: float,
    fmax: float,
    mel_norm: Optional[str] = None,
) -> torch.Tensor:
    """Lazily caches triangular Mel filterbanks keyed purely on explicit DSP arguments."""
    return build_mel_filterbank(
        sr=sr, n_fft=n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax, mel_norm=mel_norm
    )


@functools.lru_cache(maxsize=8)
def _get_hann_window(n_fft: int) -> torch.Tensor:
    """Lazily caches periodic float32 Hann windows keyed on FFT size."""
    return torch.hann_window(n_fft, periodic=True, dtype=torch.float32)


def _decode_pcm24_bytes(pcm: bytes) -> np.ndarray:
    """Decodes little-endian signed 24-bit PCM bytes into float32 in [-1.0, 1.0)."""
    if len(pcm) % 3 != 0:
        raise ValueError(f"24-bit PCM payload byte length ({len(pcm)}) is not a multiple of 3.")
    if not pcm:
        return np.empty(0, dtype=np.float32)
    raw = np.frombuffer(pcm, dtype=np.uint8).reshape(-1, 3)
    samples = (
        raw[:, 0].astype(np.int32)
        | (raw[:, 1].astype(np.int32) << 8)
        | (raw[:, 2].astype(np.int32) << 16)
    )
    samples = np.where(samples & 0x800000, samples - 0x1000000, samples)
    return samples.astype(np.float32) / 8388608.0


def decode_wav_bytes(
    raw_bytes: bytes,
    target_sr: int = config.SAMPLE_RATE,
    normalize_peak_dbfs: Optional[float] = None,
    trim_leading_silence_db: Optional[float] = None,
) -> np.ndarray:
    """Decodes 8/16/24/32-bit PCM or 32/64-bit IEEE-float WAV bytes into mono float32 audio.

    Args:
        raw_bytes: Raw WAV file bytes.
        target_sr: Output sample rate (resamples via ``scipy.signal.resample_poly`` when different).
        normalize_peak_dbfs: Optional target peak level in dBFS (e.g. ``-1.0``) for external
            recordings whose studio gain differs from NSynth. ``None`` preserves native PCM gain.
        trim_leading_silence_db: Optional leading-silence trim threshold in dB relative to clip
            peak (e.g. ``-50.0``; retains a 10 ms pre-roll guard) for unaligned external
            recordings. ``None`` preserves native NSynth onset alignment.
    """
    audio: Optional[np.ndarray] = None
    sr: int = 0
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            pcm = wf.readframes(wf.getnframes())
        if sampwidth == 1:
            audio = (np.frombuffer(pcm, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sampwidth == 2:
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        elif sampwidth == 3:
            audio = _decode_pcm24_bytes(pcm)
        elif sampwidth == 4:
            audio = np.frombuffer(pcm, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported PCM sample width: sampwidth={sampwidth}")
        if n_channels > 1 and audio.size > 0:
            audio = audio.reshape(-1, n_channels).mean(axis=1)
    except wave.Error as exc:
        from scipy.io import wavfile

        sr, data = wavfile.read(io.BytesIO(raw_bytes))
        if data.dtype == np.uint8:
            audio = (data.astype(np.float32) - 128.0) / 128.0
        elif data.dtype == np.int16:
            audio = data.astype(np.float32) / 32768.0
        elif data.dtype == np.int32:
            audio = data.astype(np.float32) / 2147483648.0
        elif np.issubdtype(data.dtype, np.floating):
            audio = data.astype(np.float32, copy=False)
        else:
            raise ValueError(f"Unsupported WAV sample dtype: {data.dtype}") from exc
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

    if sr <= 0:
        raise ValueError(f"Invalid WAV sample rate: {sr} Hz")
    assert audio is not None
    if audio.size > 0 and not np.all(np.isfinite(audio)):
        raise ValueError("Decoded WAV contains non-finite (NaN or Inf) samples.")

    if sr != int(target_sr) and audio.size > 0:
        from scipy.signal import resample_poly

        g = math.gcd(int(sr), int(target_sr))
        up = int(target_sr) // g
        down = int(sr) // g
        # Bound rational factors for unusual coprime sample rates (e.g. 44,101 Hz) so
        # resample_poly's FIR filter cannot blow up memory/latency while keeping standard rates exact.
        if max(up, down) > 1000:
            approx = Fraction(int(target_sr), int(sr)).limit_denominator(512)
            up, down = approx.numerator, approx.denominator
        audio = resample_poly(audio, up, down).astype(np.float32, copy=False)

    if trim_leading_silence_db is not None and audio.size > 0:
        peak_for_trim = float(np.max(np.abs(audio)))
        if peak_for_trim > 1e-6:
            thresh = peak_for_trim * (10.0 ** (float(trim_leading_silence_db) / 20.0))
            above = np.flatnonzero(np.abs(audio) >= thresh)
            if above.size > 0:
                pre_roll = int(round(0.01 * int(target_sr)))
                start_idx = max(0, int(above[0]) - pre_roll)
                audio = audio[start_idx:]

    if normalize_peak_dbfs is not None and audio.size > 0:
        peak = float(np.max(np.abs(audio)))
        if peak > 1e-6:
            target_amp = 10.0 ** (float(normalize_peak_dbfs) / 20.0)
            audio = (audio * (target_amp / peak)).astype(np.float32, copy=False)

    return np.ascontiguousarray(audio, dtype=np.float32)


def waveform_to_log_mel_db(
    audio: np.ndarray, dsp_config: Optional[config.DSPConfig] = None
) -> np.ndarray:
    """Converts a mono waveform into an 80 dB window (n_mels, n_frames) float16 Log-Mel spectrogram."""
    dsp = config.DEFAULT_DSP_CONFIG if dsp_config is None else dsp_config
    if audio.shape[0] < dsp.num_samples:
        audio = np.pad(audio, (0, dsp.num_samples - audio.shape[0]))
    elif audio.shape[0] > dsp.num_samples:
        audio = audio[: dsp.num_samples]

    hann_window = _get_hann_window(int(dsp.n_fft))
    mel_filterbank = _get_mel_filterbank(
        int(dsp.sample_rate),
        int(dsp.n_fft),
        int(dsp.n_mels),
        float(dsp.fmin),
        float(dsp.fmax),
        dsp.mel_norm,
    )

    wav_tensor = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))
    stft_complex = torch.stft(
        wav_tensor,
        n_fft=int(dsp.n_fft),
        hop_length=int(dsp.hop_length),
        win_length=int(dsp.n_fft),
        window=hann_window,
        center=True,
        return_complex=True,
    )
    power_spec = stft_complex.abs().pow(2.0)
    mel_power = mel_filterbank @ power_spec
    mel_db = 10.0 * torch.log10(mel_power.clamp(min=1e-10))
    mel_db = torch.maximum(mel_db, mel_db.max() - float(dsp.top_db))
    return mel_db.numpy().astype(np.float16)


def load_wav_spectrogram(
    wav_path: Path,
    dsp_config: Optional[config.DSPConfig] = None,
    normalize_peak_dbfs: Optional[float] = None,
    trim_leading_silence_db: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reads a WAV file from disk and returns (waveform_f32, log_mel_f16)."""
    dsp = config.DEFAULT_DSP_CONFIG if dsp_config is None else dsp_config
    audio = decode_wav_bytes(
        wav_path.read_bytes(),
        target_sr=int(dsp.sample_rate),
        normalize_peak_dbfs=normalize_peak_dbfs,
        trim_leading_silence_db=trim_leading_silence_db,
    )
    mel_db = waveform_to_log_mel_db(audio, dsp_config=dsp)
    return audio, mel_db
