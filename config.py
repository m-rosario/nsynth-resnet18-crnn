"""Centralized configuration, immutable DSP/Model dataclasses, and hyperparameters for NSynth 10-Family Classification."""

from dataclasses import asdict, dataclass
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

# Project directory layout (anchored to repository root so scripts run from any CWD)
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "nsynth_mel"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
DEFAULT_CHECKPOINT_PATH = CHECKPOINT_DIR / "nsynth_resnet18_crnn_best.pt"
DEMO_DIR = PROJECT_ROOT / "demo"
SAMPLE_WAV_DIR = DEMO_DIR / "sample_wavs"
RESULTS_DIR = PROJECT_ROOT / "results"

# Candidate local cache roots inside the repository (plus optional opt-in NSYNTH_CACHE_DIR env var)
_ENV_CACHE_DIR = os.environ.get("NSYNTH_CACHE_DIR", "").strip()
CACHE_SEARCH_ROOTS: Tuple[Path, ...] = tuple(
    p
    for p in (
        Path(_ENV_CACHE_DIR).expanduser() if _ENV_CACHE_DIR else None,
        CACHE_DIR,
        DATA_DIR,
        PROJECT_ROOT / "data_cache",
    )
    if p is not None
)

# Direct download link to the pre-trained ResNet18CRNNEnsemble checkpoint on Google Drive
PRETRAINED_MODEL_ID = "1HydQG7xuQG_vikqXVqua_fj5ATQUjfus"
PRETRAINED_MODEL_URL = (
    f"https://drive.google.com/uc?export=download&id={PRETRAINED_MODEL_ID}"
)

# Active NSynth instrument families (synth_lead is absent from official valid and test splits)
ACTIVE_FAMILIES: List[str] = [
    "bass",      # 0
    "brass",     # 1
    "flute",     # 2
    "guitar",    # 3
    "keyboard",  # 4
    "mallet",    # 5
    "organ",     # 6
    "reed",      # 7
    "string",    # 8
    "vocal",     # 9
]
NUM_CLASSES = len(ACTIVE_FAMILIES)
FAMILY_TO_IDX: Dict[str, int] = {fam: idx for idx, fam in enumerate(ACTIVE_FAMILIES)}
PRACTICAL_TARGET_ACCURACY = 0.70   # 70.0% practical unseen-instrument bar
PRACTICAL_TARGET_MACRO_F1 = 0.68   # 0.68 Macro F1 practical target
TARGET_TEST_ACCURACY = 0.78        # 78.0% Top-1 Held-Out Test Accuracy stretch target (literature parity)

# Audio & Log-Mel spectrogram parameters (4.0 s @ 16 kHz -> 64,000 samples -> 128 x 126)
SAMPLE_RATE = 16000
NUM_SAMPLES = 64000
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
MEL_FMIN = 20.0
MEL_FMAX = 8000.0
MEL_NORM: Optional[str] = None     # None preserves HTK unit-peak triangles (v1 parity); "slaney" enables area norm
N_FRAMES = 126
TOP_DB = 80.0
CREST_FLOOR_DB = -45.0             # Uniform silence floor for fixed-floor (-45 dB) unnormalized STFT Log-Mel crest channel
CACHE_FORMAT_VERSION = 1           # Schema/DSP version stamped into *_cache_meta.json sidecars

# Class-balanced training subset quota (2,000 clips per family = 20,000 total)
CLIPS_PER_FAMILY = 2000
TRAIN_SUBSET_SIZE = CLIPS_PER_FAMILY * NUM_CLASSES

# 5-Channel Coordinate-Aware SE-ResNet-18-CRNN hyperparameters
IN_CHANNELS = 5                    # [Peak-Norm Mel, Fixed-Floor Crest Mel, Temporal dt, Spectral df, FreqCoord]
STAGE_CHANNELS: Tuple[int, int, int, int] = (64, 128, 256, 512)
SE_REDUCTION = 16
NUM_FREQ_ZONES = 4                 # Stage-4 frequency rows (128 -> 64 -> 32 -> 16 -> 8 -> 4; nominally 32 Mel bins each, wider receptive field)
TIME_STEPS = 16                    # Asymmetric (2, 1) strides in Stages 3 & 4 preserve 16 steps (8 STFT hops = 256 ms stride across 126 frames)
STEP_HOP_FRAMES = 8
STEP_STRIDE_SEC = (STEP_HOP_FRAMES * HOP_LENGTH) / float(SAMPLE_RATE)
RNN_HIDDEN = 256
RNN_LAYERS = 1
ATTN_DIM = 128
DROPOUT_PROB = 0.40

# Acoustic-only SpecAugment hyperparameters (applied to channels 0..3 during training)
SPECAUG_PROB = 0.80
NUM_FREQ_MASKS = 2
FREQ_MASK_MAX_WIDTH = 16
NUM_TIME_MASKS = 2
TIME_MASK_MAX_WIDTH = 16
TIME_SHIFT_MAX_FRAMES = 0          # Optional onset-jitter shift frames during training (0 preserves default studio alignment)

# Deterministic seeding & 3-estimator seed-diverse deep ensemble optimization schedule
SEED = 42
SEED_STRIDE = 100
NUM_ESTIMATORS = 3                 # Homogeneous 3-estimator Softmax deep ensemble for unseen-instrument stability
DETERMINISTIC = True               # Default to deterministic PyTorch/cuDNN execution for reproducible grading runs
CLEAN_BN_MODE = "val_gated"        # "off", "unconditional", or "val_gated" clean-BN population recalibration mode
BN_CALIBRATION_CLIPS = 2560        # 256 unaugmented train clips per family for clean-BN calibration & clean train tracking
BOOTSTRAP_RESAMPLES = 10000        # Cluster-bootstrap resamples across the 53 evaluation instruments
MIXUP_PROB = 0.50
MIXUP_ALPHA = 0.30
LABEL_SMOOTHING = 0.10
MAX_GRAD_NORM = 2.0
BATCH_SIZE = 64
LEARNING_RATE = 5.5e-4
MIN_LR = 1.0e-5
WEIGHT_DECAY = 1.2e-2
NUM_EPOCHS = 28
WARMUP_EPOCHS = 2


@dataclass(frozen=True)
class DSPConfig:
    """Immutable audio front-end and 5-channel feature extraction specification."""

    sample_rate: int = SAMPLE_RATE
    num_samples: int = NUM_SAMPLES
    n_fft: int = N_FFT
    hop_length: int = HOP_LENGTH
    n_mels: int = N_MELS
    fmin: float = MEL_FMIN
    fmax: float = MEL_FMAX
    mel_norm: Optional[str] = MEL_NORM
    n_frames: int = N_FRAMES
    top_db: float = TOP_DB
    crest_floor_db: float = CREST_FLOOR_DB
    cache_format_version: int = CACHE_FORMAT_VERSION

    def __post_init__(self) -> None:
        for name in ("sample_rate", "num_samples", "n_fft", "hop_length", "n_mels", "n_frames"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"DSPConfig.{name} must be > 0, got {getattr(self, name)!r}")
        if int(self.cache_format_version) < 1:
            raise ValueError(
                f"DSPConfig.cache_format_version must be >= 1, got {self.cache_format_version!r}"
            )
        if float(self.top_db) <= 0.0:
            raise ValueError(f"DSPConfig.top_db must be > 0, got {self.top_db!r}")
        nyquist = float(self.sample_rate) / 2.0
        if not (0.0 <= float(self.fmin) < float(self.fmax) <= nyquist):
            raise ValueError(
                f"DSPConfig requires 0 <= fmin < fmax <= sample_rate/2 ({nyquist:g} Hz); "
                f"got fmin={self.fmin}, fmax={self.fmax}"
            )
        if self.mel_norm not in (None, "slaney"):
            raise ValueError(
                f"DSPConfig.mel_norm must be None or 'slaney', got {self.mel_norm!r}"
            )
        expected_frames = 1 + (int(self.num_samples) // int(self.hop_length))
        if int(self.n_frames) != expected_frames:
            raise ValueError(
                f"DSPConfig.n_frames ({self.n_frames}) must equal 1 + num_samples // hop_length "
                f"({expected_frames}) for centered STFT"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DSPConfig":
        raw_norm = data.get("mel_norm", MEL_NORM)
        return cls(
            sample_rate=int(data.get("sample_rate", SAMPLE_RATE)),
            num_samples=int(data.get("num_samples", NUM_SAMPLES)),
            n_fft=int(data.get("n_fft", N_FFT)),
            hop_length=int(data.get("hop_length", HOP_LENGTH)),
            n_mels=int(data.get("n_mels", N_MELS)),
            fmin=float(data.get("fmin", MEL_FMIN)),
            fmax=float(data.get("fmax", MEL_FMAX)),
            mel_norm=None if raw_norm in (None, "", "none", "None") else str(raw_norm),
            n_frames=int(data.get("n_frames", N_FRAMES)),
            top_db=float(data.get("top_db", TOP_DB)),
            crest_floor_db=float(data.get("crest_floor_db", CREST_FLOOR_DB)),
            cache_format_version=int(data.get("cache_format_version", CACHE_FORMAT_VERSION)),
        )


@dataclass(frozen=True)
class ModelConfig:
    """Immutable neural architecture specification stored inside checkpoints.

    Note: ``time_steps`` records the expected Stage-4 temporal step count for the default
    ``126``-frame input and is preserved for checkpoint schema parity; ``ResNet18CRNN`` adapts
    dynamically to arbitrary Stage-4 temporal lengths at forward time.
    """

    arch: str = "resnet18_crnn"
    in_channels: int = IN_CHANNELS
    num_classes: int = NUM_CLASSES
    stage_channels: Tuple[int, int, int, int] = STAGE_CHANNELS
    se_reduction: int = SE_REDUCTION
    num_zones: int = NUM_FREQ_ZONES
    time_steps: int = TIME_STEPS
    rnn_hidden: int = RNN_HIDDEN
    rnn_layers: int = RNN_LAYERS
    attn_dim: int = ATTN_DIM
    dropout_prob: float = DROPOUT_PROB

    def __post_init__(self) -> None:
        if len(self.stage_channels) != 4 or any(int(c) < 1 for c in self.stage_channels):
            raise ValueError(
                f"ModelConfig.stage_channels must contain 4 positive ints, got {self.stage_channels!r}"
            )
        for name in (
            "in_channels",
            "num_classes",
            "se_reduction",
            "num_zones",
            "time_steps",
            "rnn_hidden",
            "rnn_layers",
            "attn_dim",
        ):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"ModelConfig.{name} must be >= 1, got {getattr(self, name)!r}")
        if not (0.0 <= float(self.dropout_prob) < 1.0):
            raise ValueError(
                f"ModelConfig.dropout_prob must be in [0.0, 1.0), got {self.dropout_prob!r}"
            )

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["stage_channels"] = list(self.stage_channels)
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelConfig":
        raw_sc = data.get("stage_channels", STAGE_CHANNELS)
        sc = tuple(int(v) for v in raw_sc)
        if len(sc) != 4:
            raise ValueError(f"Expected 4 stage_channels entries, got {raw_sc}")
        return cls(
            arch=str(data.get("arch", "resnet18_crnn")),
            in_channels=int(data.get("in_channels", IN_CHANNELS)),
            num_classes=int(data.get("num_classes", NUM_CLASSES)),
            stage_channels=(sc[0], sc[1], sc[2], sc[3]),
            se_reduction=int(data.get("se_reduction", SE_REDUCTION)),
            num_zones=int(data.get("num_zones", NUM_FREQ_ZONES)),
            time_steps=int(data.get("time_steps", TIME_STEPS)),
            rnn_hidden=int(data.get("rnn_hidden", RNN_HIDDEN)),
            rnn_layers=int(data.get("rnn_layers", RNN_LAYERS)),
            attn_dim=int(data.get("attn_dim", ATTN_DIM)),
            dropout_prob=float(data.get("dropout_prob", DROPOUT_PROB)),
        )


DEFAULT_DSP_CONFIG = DSPConfig()
DEFAULT_MODEL_CONFIG = ModelConfig()
