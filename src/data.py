"""Dataset streaming, spectrogram caching, provenance validation, and batch loading."""

import gc
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile
import time
from typing import Dict, Iterator, List, Optional, Tuple
import urllib.request

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import config
from src.dsp import decode_wav_bytes, display_path, peak_normalize_mel_db_torch, waveform_to_log_mel_db
from src.model import (
    AcousticCoordinateTransform,
    compute_fixed_floor_crest,
    compute_spectral_delta,
    compute_temporal_delta,
)

WAV_NAME_PATTERN = re.compile(
    r"^(?:.*/)?([a-z_]+)_(acoustic|electronic|synthetic)_(\d+)-(\d+)-(\d+)\.wav$"
)

EXPECTED_OFFICIAL_SPLIT_COUNTS: Dict[str, int] = {
    "valid": 12678,
    "test": 4096,
}

# HTTPS-only archive endpoints (unencrypted HTTP fallback removed)
NSYNTH_STREAM_URLS: Dict[str, List[str]] = {
    split: [
        f"https://storage.googleapis.com/download.magenta.tensorflow.org/datasets/nsynth/nsynth-{split}.jsonwav.tar.gz",
    ]
    for split in ("train", "valid", "test")
}


def verify_file_sha256(path: Path, expected_sha256: str, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Verifies a local file's SHA-256 digest against expected_sha256."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            digest.update(buf)
    actual = digest.hexdigest().lower()
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}"
        )
    return actual


def _split_cache_prefix(
    split: str,
    clips_per_family: Optional[int],
    dsp_config: Optional[config.DSPConfig] = None,
) -> str:
    """Returns a non-colliding cache filename stem for split, sample budget, and DSPConfig."""
    if split == "train" and clips_per_family is None:
        stem = "train_full"
    elif clips_per_family is not None and clips_per_family != config.CLIPS_PER_FAMILY:
        stem = f"{split}_{int(clips_per_family)}cpf"
    else:
        stem = split

    dsp = config.DEFAULT_DSP_CONFIG if dsp_config is None else dsp_config
    if dsp != config.DEFAULT_DSP_CONFIG:
        dsp_hash = hashlib.sha256(
            json.dumps(dsp.to_dict(), sort_keys=True).encode("utf-8")
        ).hexdigest()[:8]
        return f"{stem}_{dsp_hash}"
    return stem


def _build_cache_meta(
    split: str,
    n_clips: int,
    clips_per_family: Optional[int],
    dsp_config: Optional[config.DSPConfig] = None,
) -> Dict[str, object]:
    """Constructs DSP/schema provenance metadata saved alongside cached spectrogram arrays."""
    dsp = config.DEFAULT_DSP_CONFIG if dsp_config is None else dsp_config
    meta: Dict[str, object] = {
        "pipeline_version": f"nsynth-mel-v{int(dsp.cache_format_version)}",
        "sample_rate": int(dsp.sample_rate),
        "num_samples": int(dsp.num_samples),
        "n_fft": int(dsp.n_fft),
        "hop_length": int(dsp.hop_length),
        "n_mels": int(dsp.n_mels),
        "fmin": float(dsp.fmin),
        "fmax": float(dsp.fmax),
        "top_db": float(dsp.top_db),
        "dtype": "float16",
        "split": str(split),
        "n_clips": int(n_clips),
        "clips_per_family": None if clips_per_family is None else int(clips_per_family),
    }
    if dsp.mel_norm is not None:
        meta["mel_norm"] = str(dsp.mel_norm)
    return meta


def _validate_cache_meta(
    meta_json_path: Path, expected: Dict[str, object]
) -> Optional[str]:
    """Validates a *_cache_meta.json sidecar against active config; returns None if valid else reason."""
    try:
        payload = json.loads(meta_json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return f"unreadable {meta_json_path.name} ({exc})"
    if not isinstance(payload, dict):
        return f"invalid JSON object in {meta_json_path.name}"

    float_keys = {"fmin", "fmax", "top_db"}
    int_keys = {"sample_rate", "num_samples", "n_fft", "hop_length", "n_mels", "n_clips"}
    str_keys = {"pipeline_version", "dtype", "split"}

    for key, exp_val in expected.items():
        if key not in payload:
            return f"missing '{key}' in {meta_json_path.name}"
        val = payload[key]
        if key in float_keys:
            if isinstance(val, bool):
                return f"{key}={val!r} != {exp_val}"
            try:
                if abs(float(val) - float(exp_val)) > 1e-3:
                    return f"{key}={val} != {exp_val}"
            except (TypeError, ValueError):
                return f"invalid {key}={val!r}"
        elif key in int_keys:
            if isinstance(val, bool):
                return f"{key}={val!r} != {exp_val}"
            try:
                if int(val) != int(exp_val):
                    return f"{key}={val} != {exp_val}"
            except (TypeError, ValueError):
                return f"invalid {key}={val!r}"
        elif key in str_keys:
            if str(val) != str(exp_val):
                return f"{key}={val!r} != {exp_val!r}"
        elif key == "mel_norm":
            if str(val) != str(exp_val):
                return f"mel_norm={val!r} != {exp_val!r}"
        elif key == "clips_per_family":
            if exp_val is None:
                if val is not None:
                    return f"clips_per_family={val!r} != None"
            else:
                if val is None or isinstance(val, bool):
                    return f"clips_per_family={val!r} != {exp_val}"
                try:
                    if int(val) != int(exp_val):
                        return f"clips_per_family={val} != {exp_val}"
                except (TypeError, ValueError):
                    return f"invalid clips_per_family={val!r}"
    if "mel_norm" not in expected and payload.get("mel_norm") not in (None, "", "none"):
        return f"mel_norm={payload.get('mel_norm')!r} != None"
    return None


def _iter_cache_candidates(roots: Tuple[Path, ...], filename: str) -> List[Path]:
    """Lists candidate files directly in each search root and one subdirectory level deep."""
    candidates: List[Path] = []
    seen_files = set()
    for root in roots:
        if not root.exists() or not root.is_dir():
            continue
        direct = root / filename
        if direct.is_file():
            resolved = direct.resolve()
            if resolved not in seen_files:
                seen_files.add(resolved)
                candidates.append(direct)
        try:
            subdirs = sorted(p for p in root.iterdir() if p.is_dir())
        except OSError:
            continue
        for sub in subdirs:
            nested = sub / filename
            if nested.is_file():
                resolved = nested.resolve()
                if resolved not in seen_files:
                    seen_files.add(resolved)
                    candidates.append(nested)
    return candidates


def resolve_cached_split(
    split: str,
    clips_per_family: Optional[int] = None,
    search_roots: Optional[Tuple[Path, ...]] = None,
    dsp_config: Optional[config.DSPConfig] = None,
) -> Optional[Tuple[Path, Path, Path]]:
    """Locates and validates an existing local spectrogram cache (checking DSP sidecar and class balance)."""
    dsp = config.DEFAULT_DSP_CONFIG if dsp_config is None else dsp_config
    roots = config.CACHE_SEARCH_ROOTS if search_roots is None else search_roots
    prefix = _split_cache_prefix(split, clips_per_family, dsp_config=dsp)
    seen_dirs = set()
    candidates = _iter_cache_candidates(roots, f"{prefix}_X.npy")

    fallback_match: Optional[Tuple[Path, Path, Path, int, bool]] = None
    expected_official = (
        EXPECTED_OFFICIAL_SPLIT_COUNTS.get(split) if clips_per_family is None else None
    )
    default_cache_dir = config.CACHE_DIR.resolve()

    for cx in candidates:
        parent_resolved = cx.parent.resolve()
        if parent_resolved in seen_dirs:
            continue
        seen_dirs.add(parent_resolved)
        cy = cx.with_name(f"{prefix}_y.npy")
        cm = cx.with_name(f"{prefix}_meta.csv")
        cmeta_json = cx.with_name(f"{prefix}_cache_meta.json")
        if not (cx.exists() and cy.exists() and cm.exists()):
            continue
        try:
            y_arr = np.load(cy)
            x_mmap = np.load(cx, mmap_mode="r")
            try:
                x_ndim = x_mmap.ndim
                x_dtype = x_mmap.dtype
                x_shape = x_mmap.shape
            finally:
                mm = getattr(x_mmap, "_mmap", None)
                if mm is not None:
                    mm.close()
                del x_mmap
        except Exception:
            continue

        if (
            y_arr.ndim != 1
            or len(y_arr) == 0
            or not np.issubdtype(y_arr.dtype, np.integer)
            or int(y_arr.min()) < 0
            or int(y_arr.max()) >= config.NUM_CLASSES
        ):
            continue
        if (
            x_ndim != 3
            or x_dtype != np.float16
            or x_shape != (len(y_arr), int(dsp.n_mels), int(dsp.n_frames))
        ):
            print(
                f"[{split}] Skipping cache {display_path(cx.parent)}: "
                f"unexpected array shape/dtype {x_shape} ({x_dtype})."
            )
            continue
        try:
            meta_df = pd.read_csv(cm)
        except Exception:
            continue
        if len(meta_df) != len(y_arr) or "instrument_str" not in meta_df.columns:
            continue
        if clips_per_family is not None:
            if len(y_arr) != clips_per_family * config.NUM_CLASSES:
                continue
            counts = np.bincount(y_arr, minlength=config.NUM_CLASSES)
            if len(counts) != config.NUM_CLASSES or not np.all(counts == clips_per_family):
                continue

        legacy_unverified = False
        if cmeta_json.exists():
            mismatch = _validate_cache_meta(
                cmeta_json,
                _build_cache_meta(split, len(y_arr), clips_per_family, dsp_config=dsp),
            )
            if mismatch is not None:
                print(f"[{split}] Skipping cache {display_path(cx.parent)}: {mismatch}.")
                continue
        elif parent_resolved == default_cache_dir and dsp == config.DEFAULT_DSP_CONFIG:
            legacy_unverified = True
        else:
            print(
                f"[{split}] Skipping cache {display_path(cx.parent)}: "
                f"missing {cmeta_json.name} preprocessing sidecar."
            )
            continue

        if expected_official is not None and len(y_arr) != expected_official:
            if fallback_match is None:
                fallback_match = (cx, cy, cm, len(y_arr), legacy_unverified)
            continue

        if legacy_unverified:
            print(
                f"[{split}] WARNING: Reusing legacy cache in {display_path(cx.parent)} without "
                f"{cmeta_json.name}; preprocessing parameters could not be verified. "
                f"Delete the cache files to rebuild with verified metadata."
            )
        print(f"[{split}] Verified local spectrogram cache ({len(y_arr):,} clips).")
        return cx, cy, cm

    if fallback_match is not None:
        cx, cy, cm, n_found, legacy_unverified = fallback_match
        if legacy_unverified:
            print(
                f"[{split}] WARNING: Reusing legacy cache in {display_path(cx.parent)} without "
                f"{prefix}_cache_meta.json; preprocessing parameters could not be verified."
            )
        print(
            f"[{split}] Warning: verified local spectrogram cache has {n_found:,} clips "
            f"(official NSynth {split} has {expected_official:,})."
        )
        return cx, cy, cm
    return None


def _atomic_save_npy(target_path: Path, arr: np.ndarray) -> None:
    """Atomically writes a NumPy .npy array via a PID-unique temporary sibling file and rename."""
    tmp_path = target_path.with_name(f"{target_path.name}.pid{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as fh:
            np.save(fh, arr)
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_save_npz(target_path: Path, **arrays: object) -> None:
    """Atomically writes a NumPy .npz archive via a PID-unique temporary sibling file and rename."""
    tmp_path = target_path.with_name(f"{target_path.name}.pid{os.getpid()}.tmp")
    try:
        with tmp_path.open("wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_write_text(target_path: Path, content: str) -> None:
    """Atomically writes UTF-8 text via a PID-unique temporary sibling file and rename."""
    tmp_path = target_path.with_name(f"{target_path.name}.pid{os.getpid()}.tmp")
    try:
        tmp_path.write_text(content, encoding="utf-8", newline="\n")
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _find_local_tar_path(split: str) -> Optional[Path]:
    """Locates a pre-downloaded local NSynth .jsonwav.tar.gz archive if present."""
    filename = f"nsynth-{split}.jsonwav.tar.gz"
    env_tar_dir = os.environ.get("NSYNTH_TAR_DIR", "").strip()
    search_dirs = [Path(env_tar_dir).expanduser()] if env_tar_dir else []
    search_dirs.extend([config.DATA_DIR, config.CACHE_DIR])
    for folder in search_dirs:
        candidate = folder / filename
        if candidate.is_file():
            return candidate
    return None


def _open_remote_tar(split: str, max_retries: int = 3):
    """Opens a local NSynth archive if staged, or an HTTPS stream with retry backoff."""
    local_tar = _find_local_tar_path(split)
    if local_tar is not None:
        env_sha = os.environ.get(f"NSYNTH_{split.upper()}_SHA256", "").strip()
        if env_sha:
            verify_file_sha256(local_tar, env_sha)
        print(f"[{split}] Reading local archive {display_path(local_tar)}...")
        return None, tarfile.open(local_tar, mode="r|gz")

    last_err: Optional[Exception] = None
    for url in NSYNTH_STREAM_URLS[split]:
        if not url.startswith("https://"):
            raise ValueError(f"Refusing insecure non-HTTPS NSynth stream URL: {url}")
        for attempt in range(1, max_retries + 1):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "NSynth-Audio-Pipeline"})
                resp = urllib.request.urlopen(req, timeout=60)
                return resp, tarfile.open(fileobj=resp, mode="r|gz")
            except Exception as exc:
                last_err = exc
                if attempt < max_retries:
                    time.sleep(min(2.0 * attempt, 6.0))
    raise RuntimeError(f"Failed to connect to NSynth '{split}' archive: {last_err}")


def cache_nsynth_split(
    split: str,
    clips_per_family: Optional[int] = None,
    cache_dir: Path = config.CACHE_DIR,
    search_roots: Optional[Tuple[Path, ...]] = None,
    dsp_config: Optional[config.DSPConfig] = None,
) -> Tuple[Path, Path, Path]:
    """Loads a verified local NSynth cache or streams and caches float16 Log-Mel arrays from Magenta."""
    dsp = config.DEFAULT_DSP_CONFIG if dsp_config is None else dsp_config
    found = resolve_cached_split(
        split, clips_per_family=clips_per_family, search_roots=search_roots, dsp_config=dsp
    )
    if found is not None:
        return found

    prefix = _split_cache_prefix(split, clips_per_family, dsp_config=dsp)
    cache_dir.mkdir(parents=True, exist_ok=True)
    x_path = cache_dir / f"{prefix}_X.npy"
    y_path = cache_dir / f"{prefix}_y.npy"
    meta_path = cache_dir / f"{prefix}_meta.csv"
    cache_meta_path = cache_dir / f"{prefix}_cache_meta.json"

    # Non-destructive fast path: slice smaller custom training budgets from an existing full default cache
    if clips_per_family is not None and clips_per_family < config.CLIPS_PER_FAMILY:
        base_found = resolve_cached_split(
            split,
            clips_per_family=config.CLIPS_PER_FAMILY,
            search_roots=search_roots,
            dsp_config=dsp,
        )
        if base_found is not None:
            bx_p, by_p, bm_p = base_found
            base_y = np.load(by_p).astype(np.int64)
            chosen_idx: List[int] = []
            for cls_idx in range(config.NUM_CLASSES):
                cls_matches = np.where(base_y == cls_idx)[0]
                chosen_idx.extend(int(i) for i in cls_matches[:clips_per_family])
            chosen_idx.sort()
            base_x = np.load(bx_p, mmap_mode="r")
            try:
                sub_x = np.array(base_x[chosen_idx], dtype=np.float16, copy=True)
            finally:
                mm = getattr(base_x, "_mmap", None)
                if mm is not None:
                    mm.close()
                del base_x
            sub_y = base_y[chosen_idx]
            sub_meta = pd.read_csv(bm_p).iloc[chosen_idx].reset_index(drop=True)
            _atomic_save_npy(x_path, sub_x)
            _atomic_save_npy(y_path, sub_y)
            _atomic_write_text(meta_path, sub_meta.to_csv(index=False, lineterminator="\n"))
            _atomic_write_text(
                cache_meta_path,
                json.dumps(
                    _build_cache_meta(split, len(sub_y), clips_per_family, dsp_config=dsp),
                    indent=2,
                ),
            )
            print(
                f"[{split}] Derived balanced {len(sub_y):,}-clip subset cache ({x_path.name}) "
                f"from existing default cache without overwriting {bx_p.name}."
            )
            return x_path, y_path, meta_path

    specs: List[np.ndarray] = []
    labels: List[int] = []
    rows: List[Dict[str, object]] = []
    family_counts = [0] * config.NUM_CLASSES
    target_total = clips_per_family * config.NUM_CLASSES if clips_per_family is not None else None
    scanned_active = 0

    resp, tf = _open_remote_tar(split)
    pbar = tqdm(total=target_total, desc=f"Streaming nsynth-{split}", unit="clip")

    try:
        for member in tf:
            if not member.isfile() or not member.name.lower().endswith(".wav"):
                continue
            match = WAV_NAME_PATTERN.match(member.name)
            if match is None:
                continue

            fam_str, src_str, inst_num, pitch_str, vel_str = match.groups()
            if fam_str not in config.FAMILY_TO_IDX:
                continue

            scanned_active += 1
            fam_idx = config.FAMILY_TO_IDX[fam_str]
            if clips_per_family is not None and family_counts[fam_idx] >= clips_per_family:
                if scanned_active % 1000 == 0:
                    filled = sum(c >= clips_per_family for c in family_counts)
                    pbar.set_postfix_str(
                        f"filled={filled}/{config.NUM_CLASSES}, scanned={scanned_active:,}"
                    )
                continue

            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            raw_bytes = extracted.read()

            audio = decode_wav_bytes(raw_bytes, target_sr=int(dsp.sample_rate))
            mel_db = waveform_to_log_mel_db(audio, dsp_config=dsp)

            instrument_str = f"{fam_str}_{src_str}_{inst_num}"
            specs.append(mel_db)
            labels.append(fam_idx)
            family_counts[fam_idx] += 1
            rows.append(
                {
                    "note_str": f"{instrument_str}-{pitch_str}-{vel_str}",
                    "instrument_str": instrument_str,
                    "instrument_family_str": fam_str,
                    "family_idx": fam_idx,
                    "instrument_source_str": src_str,
                    "pitch": int(pitch_str),
                    "velocity": int(vel_str),
                }
            )
            pbar.update(1)
            if target_total is not None and len(specs) >= target_total:
                break
    finally:
        pbar.close()
        for handle in (tf, resp):
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass

    if clips_per_family is not None and not all(c == clips_per_family for c in family_counts):
        counts_map = dict(zip(config.ACTIVE_FAMILIES, family_counts, strict=True))
        raise RuntimeError(f"Incomplete balanced stream for '{split}': {counts_map}")

    _atomic_save_npy(x_path, np.stack(specs, axis=0))
    _atomic_save_npy(y_path, np.array(labels, dtype=np.int64))
    _atomic_write_text(meta_path, pd.DataFrame(rows).to_csv(index=False, lineterminator="\n"))
    _atomic_write_text(
        cache_meta_path,
        json.dumps(
            _build_cache_meta(split, len(labels), clips_per_family, dsp_config=dsp), indent=2
        ),
    )
    del specs
    gc.collect()
    print(f"[{split}] Cached {len(labels):,} unnormalized STFT Log-Mel spectrograms.")
    return x_path, y_path, meta_path


def load_split_meta(
    split: str,
    clips_per_family: Optional[int] = None,
    search_roots: Optional[Tuple[Path, ...]] = None,
    dsp_config: Optional[config.DSPConfig] = None,
) -> Optional[pd.DataFrame]:
    """Loads `{prefix}_meta.csv` if a verified cached split exists on disk."""
    found = resolve_cached_split(
        split, clips_per_family=clips_per_family, search_roots=search_roots, dsp_config=dsp_config
    )
    if found is None:
        return None
    _, _, meta_p = found
    return pd.read_csv(meta_p)


def load_nsynth_splits(
    clips_per_family: int = config.CLIPS_PER_FAMILY,
    cache_dir: Path = config.CACHE_DIR,
    search_roots: Optional[Tuple[Path, ...]] = None,
    dsp_config: Optional[config.DSPConfig] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, pd.DataFrame]]:
    """Loads train, valid, and test spectrogram arrays, integer labels, and metadata tables."""
    t0 = time.perf_counter()
    tr_x_p, tr_y_p, tr_m_p = cache_nsynth_split(
        "train",
        clips_per_family=clips_per_family,
        cache_dir=cache_dir,
        search_roots=search_roots,
        dsp_config=dsp_config,
    )
    va_x_p, va_y_p, va_m_p = cache_nsynth_split(
        "valid",
        clips_per_family=None,
        cache_dir=cache_dir,
        search_roots=search_roots,
        dsp_config=dsp_config,
    )
    te_x_p, te_y_p, te_m_p = cache_nsynth_split(
        "test",
        clips_per_family=None,
        cache_dir=cache_dir,
        search_roots=search_roots,
        dsp_config=dsp_config,
    )

    train_X = np.load(tr_x_p).astype(np.float16, copy=False)
    train_y = np.load(tr_y_p).astype(np.int64)
    train_meta = pd.read_csv(tr_m_p)

    valid_X = np.load(va_x_p).astype(np.float16, copy=False)
    valid_y = np.load(va_y_p).astype(np.int64)
    valid_meta = pd.read_csv(va_m_p)

    test_X = np.load(te_x_p).astype(np.float16, copy=False)
    test_y = np.load(te_y_p).astype(np.int64)
    test_meta = pd.read_csv(te_m_p)

    train_inst = set(train_meta["instrument_str"])
    eval_inst = set(valid_meta["instrument_str"]) | set(test_meta["instrument_str"])
    overlap = train_inst & eval_inst
    if overlap:
        raise RuntimeError(
            f"Instrument leakage detected between train and eval splits ({len(overlap)} shared instruments)!"
        )

    print(f"Dataset ready in {time.perf_counter() - t0:.1f}s")
    print(f"Train : {train_X.shape} | Valid : {valid_X.shape} | Test (held out) : {test_X.shape}")
    print(
        f"Verified zero instrument overlap: {len(train_inst)} unique train instruments vs. "
        f"{len(eval_inst)} held-out evaluation instruments."
    )
    return {
        "train": (train_X, train_y, train_meta),
        "valid": (valid_X, valid_y, valid_meta),
        "test": (test_X, test_y, test_meta),
    }


def _compute_specs_fingerprint(specs: np.ndarray) -> str:
    """Computes a fast SHA-256 content fingerprint over array shape, dtype, and evenly sampled rows."""
    digest = hashlib.sha256()
    digest.update(f"{specs.shape}:{specs.dtype}".encode("ascii"))
    n_samples = len(specs)
    if n_samples > 0:
        sample_idx = np.linspace(0, n_samples - 1, num=min(n_samples, 64), dtype=np.int64)
        sample_rows = np.ascontiguousarray(specs[sample_idx], dtype=np.float32)
        digest.update(sample_rows.tobytes())
    return digest.hexdigest()


@torch.no_grad()
def _compute_4ch_chunk(
    train_specs: np.ndarray,
    start: int,
    chunk_size: int,
    stat_device: torch.device,
    dsp_cfg: config.DSPConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extracts the 4 acoustic channels (rel_mel, crest_mel, dt, df) for one chunk."""
    raw = torch.from_numpy(
        np.asarray(train_specs[start : start + chunk_size], dtype=np.float32)
    ).to(stat_device)
    rel = peak_normalize_mel_db_torch(raw, top_db=dsp_cfg.top_db)
    crest = compute_fixed_floor_crest(
        raw, floor_db=dsp_cfg.crest_floor_db, top_db=dsp_cfg.top_db
    )
    dt = compute_temporal_delta(rel)
    df = compute_spectral_delta(rel)
    return rel, crest, dt, df


@torch.no_grad()
def compute_train_feature_stats(
    train_specs: np.ndarray,
    stats_cache_path: Optional[Path] = None,
    device: Optional[torch.device] = None,
    chunk_size: int = 2500,
    dsp_config: Optional[config.DSPConfig] = None,
) -> Dict[str, np.ndarray]:
    """Computes split-safe (128, 1) mean and std for all 4 acoustic channels strictly over train."""
    dsp_cfg = config.DEFAULT_DSP_CONFIG if dsp_config is None else dsp_config
    expected_mel_norm = "none" if dsp_cfg.mel_norm is None else str(dsp_cfg.mel_norm)
    stat_keys = AcousticCoordinateTransform.STAT_KEYS
    meta_keys = (
        "n_train",
        "crest_floor_db",
        "sample_rate",
        "n_fft",
        "hop_length",
        "n_mels",
        "fmin",
        "fmax",
        "top_db",
        "data_fingerprint",
    )

    default_stats_path = config.CACHE_DIR / "acoustic_feature_stats.npz"
    use_default_search = (
        stats_cache_path is None
        or stats_cache_path.resolve() == default_stats_path.resolve()
    )
    resolved_cache_path = default_stats_path if stats_cache_path is None else stats_cache_path
    if len(train_specs) != config.TRAIN_SUBSET_SIZE and use_default_search:
        resolved_cache_path = config.CACHE_DIR / f"acoustic_feature_stats_{len(train_specs)}.npz"

    data_fingerprint = _compute_specs_fingerprint(train_specs)
    dsp_cache_key = hashlib.sha256(
        f"{data_fingerprint}:{json.dumps(dsp_cfg.to_dict(), sort_keys=True)}".encode("utf-8")
    ).hexdigest()
    fingerprinted_stats_path = (
        config.CACHE_DIR / f"acoustic_feature_stats_{dsp_cache_key[:8]}.npz"
    )

    candidate_stats: List[Path] = [resolved_cache_path]
    if use_default_search:
        if fingerprinted_stats_path.resolve() != resolved_cache_path.resolve():
            candidate_stats.append(fingerprinted_stats_path)
        for cand in _iter_cache_candidates(config.CACHE_SEARCH_ROOTS, resolved_cache_path.name):
            if cand.resolve() not in {p.resolve() for p in candidate_stats}:
                candidate_stats.append(cand)

    for cand in candidate_stats:
        if not cand.exists():
            continue
        try:
            with np.load(cand) as cached:
                cached_mel_norm = (
                    str(cached["mel_norm"].item()) if "mel_norm" in cached else "none"
                )
                if (
                    all(k in cached for k in (*stat_keys, *meta_keys))
                    and int(cached["n_train"]) == len(train_specs)
                    and abs(float(cached["crest_floor_db"]) - dsp_cfg.crest_floor_db) < 1e-3
                    and int(cached["sample_rate"]) == dsp_cfg.sample_rate
                    and int(cached["n_fft"]) == dsp_cfg.n_fft
                    and int(cached["hop_length"]) == dsp_cfg.hop_length
                    and int(cached["n_mels"]) == dsp_cfg.n_mels
                    and abs(float(cached["fmin"]) - dsp_cfg.fmin) < 1e-3
                    and abs(float(cached["fmax"]) - dsp_cfg.fmax) < 1e-3
                    and abs(float(cached["top_db"]) - dsp_cfg.top_db) < 1e-3
                    and cached_mel_norm == expected_mel_norm
                    and str(cached["data_fingerprint"].item()) == data_fingerprint
                ):
                    stats_dict = {k: cached[k].astype(np.float32) for k in stat_keys}
                    if not resolved_cache_path.exists():
                        resolved_cache_path.parent.mkdir(parents=True, exist_ok=True)
                        _atomic_save_npz(
                            resolved_cache_path,
                            **stats_dict,
                            n_train=len(train_specs),
                            crest_floor_db=dsp_cfg.crest_floor_db,
                            sample_rate=dsp_cfg.sample_rate,
                            n_fft=dsp_cfg.n_fft,
                            hop_length=dsp_cfg.hop_length,
                            n_mels=dsp_cfg.n_mels,
                            fmin=dsp_cfg.fmin,
                            fmax=dsp_cfg.fmax,
                            top_db=dsp_cfg.top_db,
                            mel_norm=expected_mel_norm,
                            data_fingerprint=data_fingerprint,
                        )
                    return stats_dict
        except Exception:
            continue

    n_samples, n_mels, n_frames = train_specs.shape
    total_frames = float(n_samples * n_frames)
    stat_device = (
        device if (device is not None and device.type == "cuda") else torch.device("cpu")
    )

    sum_mel = torch.zeros(n_mels, dtype=torch.float64, device=stat_device)
    sum_crest = torch.zeros(n_mels, dtype=torch.float64, device=stat_device)
    sum_dt = torch.zeros(n_mels, dtype=torch.float64, device=stat_device)
    sum_df = torch.zeros(n_mels, dtype=torch.float64, device=stat_device)

    for start in range(0, n_samples, chunk_size):
        rel, crest, dt, df = _compute_4ch_chunk(
            train_specs, start, chunk_size, stat_device, dsp_cfg
        )
        sum_mel += rel.double().sum(dim=(0, 2))
        sum_crest += crest.double().sum(dim=(0, 2))
        sum_dt += dt.double().sum(dim=(0, 2))
        sum_df += df.double().sum(dim=(0, 2))

    mean_mel = sum_mel / total_frames
    mean_crest = sum_crest / total_frames
    mean_dt = sum_dt / total_frames
    mean_df = sum_df / total_frames

    sq_mel = torch.zeros(n_mels, dtype=torch.float64, device=stat_device)
    sq_crest = torch.zeros(n_mels, dtype=torch.float64, device=stat_device)
    sq_dt = torch.zeros(n_mels, dtype=torch.float64, device=stat_device)
    sq_df = torch.zeros(n_mels, dtype=torch.float64, device=stat_device)

    for start in range(0, n_samples, chunk_size):
        rel, crest, dt, df = _compute_4ch_chunk(
            train_specs, start, chunk_size, stat_device, dsp_cfg
        )
        sq_mel += (rel.double() - mean_mel[None, :, None]).pow(2).sum(dim=(0, 2))
        sq_crest += (crest.double() - mean_crest[None, :, None]).pow(2).sum(dim=(0, 2))
        sq_dt += (dt.double() - mean_dt[None, :, None]).pow(2).sum(dim=(0, 2))
        sq_df += (df.double() - mean_df[None, :, None]).pow(2).sum(dim=(0, 2))

    def finalize(m_t: torch.Tensor, sq_t: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        m_np = m_t.cpu().numpy().reshape(n_mels, 1).astype(np.float32)
        s_np = (
            np.maximum(np.sqrt(np.maximum(sq_t.cpu().numpy() / total_frames, 0.0)), 1e-5)
            .reshape(n_mels, 1)
            .astype(np.float32)
        )
        return m_np, s_np

    mel_mean, mel_std = finalize(mean_mel, sq_mel)
    crest_mean, crest_std = finalize(mean_crest, sq_crest)
    dt_mean, dt_std = finalize(mean_dt, sq_dt)
    df_mean, df_std = finalize(mean_df, sq_df)

    stats_dict = {
        "mel_mean": mel_mean,
        "mel_std": mel_std,
        "crest_mean": crest_mean,
        "crest_std": crest_std,
        "dt_mean": dt_mean,
        "dt_std": dt_std,
        "df_mean": df_mean,
        "df_std": df_std,
    }
    save_path = resolved_cache_path
    if (
        use_default_search
        and resolved_cache_path.resolve() == default_stats_path.resolve()
        and default_stats_path.exists()
    ):
        save_path = fingerprinted_stats_path
        print(
            f"[stats] Existing {display_path(default_stats_path)} did not match current training "
            f"cache/config; preserving it and caching recomputed stats to {display_path(save_path)}."
        )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_save_npz(
        save_path,
        **stats_dict,
        n_train=n_samples,
        crest_floor_db=dsp_cfg.crest_floor_db,
        sample_rate=dsp_cfg.sample_rate,
        n_fft=dsp_cfg.n_fft,
        hop_length=dsp_cfg.hop_length,
        n_mels=dsp_cfg.n_mels,
        fmin=dsp_cfg.fmin,
        fmax=dsp_cfg.fmax,
        top_db=dsp_cfg.top_db,
        mel_norm=expected_mel_norm,
        data_fingerprint=data_fingerprint,
    )
    return stats_dict


class FastSpectrogramBatchLoader:
    """Contiguous tensor batch slicer (stages float16 arrays directly on GPU when VRAM permits)."""

    def __init__(
        self,
        specs: np.ndarray,
        labels: np.ndarray,
        batch_size: int,
        shuffle: bool,
        device: torch.device,
        stage_on_device: bool,
        drop_last: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        self.runtime_device = device
        storage_device = device if stage_on_device else torch.device("cpu")
        self.specs = torch.from_numpy(np.ascontiguousarray(specs)).to(storage_device)
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64)).to(storage_device)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n_samples = int(self.labels.size(0))
        self.drop_last = bool(drop_last and self.n_samples >= self.batch_size)
        self._generator: Optional[torch.Generator] = None
        if seed is not None:
            self._generator = torch.Generator(device="cpu").manual_seed(int(seed))

    def reset_seed(self, seed: int) -> None:
        """Resets the internal CPU shuffle generator for deterministic epoch ordering."""
        self._generator = torch.Generator(device="cpu").manual_seed(int(seed))

    def __len__(self) -> int:
        if self.drop_last:
            return self.n_samples // self.batch_size
        return (self.n_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        limit = (
            (self.n_samples // self.batch_size) * self.batch_size
            if self.drop_last
            else self.n_samples
        )
        if self.shuffle:
            # Always sample permutations on CPU RNG so epoch shuffle order is invariant to GPU VRAM staging
            if self._generator is not None:
                order = torch.randperm(
                    self.n_samples, generator=self._generator, device="cpu"
                ).to(self.specs.device)
            else:
                order = torch.randperm(self.n_samples, device="cpu").to(self.specs.device)
            for start in range(0, limit, self.batch_size):
                idx = order[start : start + self.batch_size]
                xb = self.specs.index_select(0, idx)
                yb = self.labels.index_select(0, idx)
                if xb.device != self.runtime_device:
                    xb = xb.to(self.runtime_device, non_blocking=True)
                    yb = yb.to(self.runtime_device, non_blocking=True)
                yield xb, yb
        else:
            for start in range(0, limit, self.batch_size):
                xb = self.specs[start : start + self.batch_size]
                yb = self.labels[start : start + self.batch_size]
                if xb.device != self.runtime_device:
                    xb = xb.to(self.runtime_device, non_blocking=True)
                    yb = yb.to(self.runtime_device, non_blocking=True)
                yield xb, yb


def build_batch_loaders(
    train_X: np.ndarray,
    train_y: np.ndarray,
    valid_X: np.ndarray,
    valid_y: np.ndarray,
    test_X: np.ndarray,
    test_y: np.ndarray,
    device: torch.device,
    batch_size: int = config.BATCH_SIZE,
    seed: Optional[int] = None,
) -> Tuple[FastSpectrogramBatchLoader, FastSpectrogramBatchLoader, FastSpectrogramBatchLoader, bool]:
    """Constructs train, valid, and test batch loaders, staging float16 spectrograms on GPU if VRAM allows."""
    stage_gpu = False
    if device.type == "cuda":
        try:
            free_bytes, _ = torch.cuda.mem_get_info()
            required_bytes = int((train_X.nbytes + valid_X.nbytes + test_X.nbytes) * 2.2)
            stage_gpu = free_bytes >= max(required_bytes, int(2.8 * (1024 ** 3)))
        except Exception:
            stage_gpu = False

    n_train = len(train_X)
    # Enforce uniform mini-batches whenever >= 2 full batches exist, and guard BatchNorm
    # in train() mode against trailing size-1 mini-batches on smaller subsets.
    drop_last_train = n_train > batch_size and (
        n_train >= batch_size * 2 or (n_train % batch_size) == 1
    )

    train_loader = FastSpectrogramBatchLoader(
        train_X,
        train_y,
        batch_size=batch_size,
        shuffle=True,
        device=device,
        stage_on_device=stage_gpu,
        drop_last=drop_last_train,
        seed=seed,
    )
    valid_loader = FastSpectrogramBatchLoader(
        valid_X, valid_y, batch_size=batch_size * 2, shuffle=False, device=device, stage_on_device=stage_gpu
    )
    test_loader = FastSpectrogramBatchLoader(
        test_X, test_y, batch_size=batch_size * 2, shuffle=False, device=device, stage_on_device=stage_gpu
    )
    return train_loader, valid_loader, test_loader, stage_gpu
