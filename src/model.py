"""Model definitions and 5-channel coordinate-aware feature transform for NSynth classification."""

import dataclasses
import math
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
from src.dsp import peak_normalize_mel_db_torch


def compute_temporal_delta(x: torch.Tensor) -> torch.Tensor:
    """Computes central finite difference along the time axis (-1) for (..., F, T) tensors."""
    dt = torch.empty_like(x)
    dt[..., 1:-1] = 0.5 * (x[..., 2:] - x[..., :-2])
    dt[..., 0] = x[..., 1] - x[..., 0]
    dt[..., -1] = x[..., -1] - x[..., -2]
    return dt


def compute_spectral_delta(x: torch.Tensor) -> torch.Tensor:
    """Computes central finite difference along the Mel-frequency axis (-2) for (..., F, T) tensors."""
    df = torch.empty_like(x)
    df[..., 1:-1, :] = 0.5 * (x[..., 2:, :] - x[..., :-2, :])
    df[..., 0, :] = x[..., 1, :] - x[..., 0, :]
    df[..., -1, :] = x[..., -1, :] - x[..., -2, :]
    return df


def compute_fixed_floor_crest(
    x: torch.Tensor,
    floor_db: float = config.CREST_FLOOR_DB,
    top_db: float = config.TOP_DB,
) -> torch.Tensor:
    """Pins floating per-clip silence floors uniformly to floor_db while preserving active STFT dB levels.

    Note: Because ``v1`` cached spectrograms store ``[peak - top_db, peak]`` dB values from an
    unnormalized STFT, clips whose peak exceeds ``+35 dB`` (``96.7%`` / ``3,959`` of ``4,096``
    clips in ``nsynth-test``) have a floating floor above ``-45 dB``; snapping floor-clamped
    pixels to ``floor_db`` via ``is_floor`` introduces a gain-dependent step transition
    (p10–p90: ``5.3–16.2 dB``, up to ``19.9 dB``) at silence boundaries. This behavior is
    preserved intentionally for locked ``v1`` cache and checkpoint parity.
    """
    clip_min = x.amin(dim=(-2, -1), keepdim=True)
    expected_floor = (x.amax(dim=(-2, -1), keepdim=True) - float(top_db)).clamp(min=-100.0)
    has_floor = clip_min <= (expected_floor + 0.08)
    is_floor = has_floor & (x <= (clip_min + 0.08))
    floor_fill = torch.full_like(x, float(floor_db))
    return torch.where(is_floor, floor_fill, x).clamp(min=float(floor_db))


def _apply_random_time_shift(
    x: torch.Tensor,
    max_shift_frames: int,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Applies per-sample random temporal shift along axis -1, padding vacated frames with clip floor."""
    if max_shift_frames <= 0 or x.size(-1) <= 1:
        return x
    bsz, _, n_frames = x.shape
    if generator is not None:
        shifts = torch.randint(
            -max_shift_frames,
            max_shift_frames + 1,
            (bsz,),
            generator=generator,
            device=generator.device,
        ).to(x.device)
    else:
        shifts = torch.randint(
            -max_shift_frames,
            max_shift_frames + 1,
            (bsz,),
            device=x.device,
        )
    if torch.all(shifts == 0):
        return x

    out = x.amin(dim=(-2, -1), keepdim=True).expand_as(x).clone()
    for i in range(bsz):
        s = int(shifts[i].item())
        if s == 0:
            out[i] = x[i]
        elif s > 0 and s < n_frames:
            out[i, :, s:] = x[i, :, : n_frames - s]
        elif s < 0 and (-s) < n_frames:
            k = -s
            out[i, :, : n_frames - k] = x[i, :, k:]
    return out


class AcousticCoordinateTransform(nn.Module):
    """On-device 5-channel harmonic-temporal + CoordConv builder with acoustic-only SpecAugment.

    Channels produced from an unnormalized STFT (B, 128, 126) Log-Mel spectrogram:
      - Ch 0: Peak-referenced Log-Mel energy in [-80, 0] dB (Z-scored)
      - Ch 1: Fixed-floor (-45 dB) unnormalized STFT Log-Mel energy (Z-scored)
      - Ch 2: Temporal derivative Delta_t (Z-scored)
      - Ch 3: Spectral derivative Delta_f (Z-scored)
      - Ch 4: Linear Mel-frequency coordinate map in [-1, +1] (unmasked by SpecAugment)
    """

    STAT_KEYS = (
        "mel_mean", "mel_std",
        "crest_mean", "crest_std",
        "dt_mean", "dt_std",
        "df_mean", "df_std",
    )

    def __init__(
        self,
        stats: Dict[str, Union[np.ndarray, torch.Tensor]],
        dsp_config: Optional[config.DSPConfig] = None,
        specaug_prob: float = config.SPECAUG_PROB,
        num_freq_masks: int = config.NUM_FREQ_MASKS,
        freq_mask_max_width: int = config.FREQ_MASK_MAX_WIDTH,
        num_time_masks: int = config.NUM_TIME_MASKS,
        time_mask_max_width: int = config.TIME_MASK_MAX_WIDTH,
        time_shift_max_frames: int = config.TIME_SHIFT_MAX_FRAMES,
    ) -> None:
        super().__init__()
        dsp = config.DEFAULT_DSP_CONFIG if dsp_config is None else dsp_config
        self.n_mels = int(dsp.n_mels)
        self.top_db = float(dsp.top_db)
        self.crest_floor_db = float(dsp.crest_floor_db)
        self.specaug_prob = float(specaug_prob)
        self.num_freq_masks = int(num_freq_masks)
        self.freq_mask_max_width = int(freq_mask_max_width)
        self.num_time_masks = int(num_time_masks)
        self.time_mask_max_width = int(time_mask_max_width)
        self.time_shift_max_frames = int(time_shift_max_frames)

        for key in self.STAT_KEYS:
            val = stats[key]
            tensor = (
                val.detach().clone().float()
                if isinstance(val, torch.Tensor)
                else torch.from_numpy(np.asarray(val, dtype=np.float32))
            )
            self.register_buffer(key, tensor.view(1, self.n_mels, 1))

        freq_line = torch.linspace(-1.0, 1.0, steps=self.n_mels, dtype=torch.float32).view(
            1, self.n_mels, 1
        )
        self.register_buffer("freq_coord_line", freq_line)

    @torch.no_grad()
    def forward(
        self,
        raw_mel: torch.Tensor,
        augment: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        x = raw_mel.float()
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if augment and self.time_shift_max_frames > 0:
            x = _apply_random_time_shift(x, self.time_shift_max_frames, generator=generator)

        bsz, n_mels, n_frames = x.shape

        rel_mel = peak_normalize_mel_db_torch(x, top_db=self.top_db)
        crest_mel = compute_fixed_floor_crest(
            x, floor_db=self.crest_floor_db, top_db=self.top_db
        )
        dt = compute_temporal_delta(rel_mel)
        df = compute_spectral_delta(rel_mel)

        ch0 = (rel_mel - self.mel_mean) / self.mel_std
        ch1 = (crest_mel - self.crest_mean) / self.crest_std
        ch2 = (dt - self.dt_mean) / self.dt_std
        ch3 = (df - self.df_mean) / self.df_std
        acoustic_4ch = torch.stack((ch0, ch1, ch2, ch3), dim=1)  # (B, 4, 128, 126)

        if augment and self.specaug_prob > 0.0:
            rng_dev = generator.device if generator is not None else acoustic_4ch.device
            rand_kw = {"generator": generator} if generator is not None else {}

            active_aug = (torch.rand(bsz, device=rng_dev, **rand_kw) < self.specaug_prob).to(
                acoustic_4ch.device
            )
            f_bins = torch.arange(n_mels, device=acoustic_4ch.device).view(1, n_mels)
            t_bins = torch.arange(n_frames, device=acoustic_4ch.device).view(1, n_frames)

            for _ in range(self.num_freq_masks):
                fw = torch.randint(
                    0, self.freq_mask_max_width + 1, (bsz, 1), device=rng_dev, **rand_kw
                )
                max_f0 = (n_mels - fw + 1).clamp(min=1)
                f0 = (torch.rand(bsz, 1, device=rng_dev, **rand_kw) * max_f0.float()).long()
                fw_dev = fw.to(acoustic_4ch.device)
                f0_dev = f0.to(acoustic_4ch.device)
                f_mask = (f_bins >= f0_dev) & (f_bins < (f0_dev + fw_dev)) & active_aug.unsqueeze(1)
                acoustic_4ch = acoustic_4ch.masked_fill(f_mask[:, None, :, None], 0.0)

            for _ in range(self.num_time_masks):
                tw = torch.randint(
                    0, self.time_mask_max_width + 1, (bsz, 1), device=rng_dev, **rand_kw
                )
                max_t0 = (n_frames - tw + 1).clamp(min=1)
                t0 = (torch.rand(bsz, 1, device=rng_dev, **rand_kw) * max_t0.float()).long()
                tw_dev = tw.to(acoustic_4ch.device)
                t0_dev = t0.to(acoustic_4ch.device)
                t_mask = (t_bins >= t0_dev) & (t_bins < (t0_dev + tw_dev)) & active_aug.unsqueeze(1)
                acoustic_4ch = acoustic_4ch.masked_fill(t_mask[:, None, None, :], 0.0)

        fcoord = self.freq_coord_line.expand(bsz, n_mels, n_frames).unsqueeze(1)
        return torch.cat((acoustic_4ch, fcoord), dim=1)  # (B, 5, 128, 126)


class SqueezeExcitation2d(nn.Module):
    """Channel-wise Squeeze-and-Excitation recalibration gate."""

    def __init__(self, channels: int, reduction: int = config.SE_REDUCTION) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, ch, _, _ = x.shape
        scale = self.fc(x.mean(dim=(-2, -1))).view(bsz, ch, 1, 1)
        return x * scale


class SEResNetBasicBlock(nn.Module):
    """Two-layer 3x3 ResNet-18 residual block augmented with Squeeze-and-Excitation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: Union[int, Tuple[int, int]] = (1, 1),
        se_reduction: int = config.SE_REDUCTION,
    ) -> None:
        super().__init__()
        stride_tuple = (stride, stride) if isinstance(stride, int) else tuple(stride)
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride_tuple, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=(1, 1), padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SqueezeExcitation2d(out_channels, reduction=se_reduction)

        if stride_tuple != (1, 1) or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride_tuple, bias=False
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.relu(out + self.shortcut(x))


class ResNet18CRNN(nn.Module):
    """5-Channel Coordinate-Aware SE-ResNet-18-CRNN with Attentive + Mid-Sequence Bi-GRU Readout."""

    def __init__(
        self,
        in_channels: int = config.IN_CHANNELS,
        num_classes: int = config.NUM_CLASSES,
        stage_channels: Tuple[int, int, int, int] = config.STAGE_CHANNELS,
        se_reduction: int = config.SE_REDUCTION,
        num_zones: int = config.NUM_FREQ_ZONES,
        rnn_hidden: int = config.RNN_HIDDEN,
        rnn_layers: int = config.RNN_LAYERS,
        attn_dim: int = config.ATTN_DIM,
        dropout_prob: float = config.DROPOUT_PROB,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = stage_channels
        self.in_channels = int(in_channels)
        self.stage_channels: Tuple[int, int, int, int] = (int(c1), int(c2), int(c3), int(c4))
        self.num_zones = num_zones
        self.se_reduction = int(se_reduction)

        # ResNet-18 stem: (B, 5, 128, 126) -> (B, 64, 32, 32)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # 4 SE-ResNet-18 stages with time-preserving (2, 1) strides in Stages 3 & 4 -> (B, 512, 4, 16)
        self.stage1 = self._make_stage(c1, c1, stride=(1, 1), se_reduction=self.se_reduction)
        self.stage2 = self._make_stage(c1, c2, stride=(2, 2), se_reduction=self.se_reduction)
        self.stage3 = self._make_stage(c2, c3, stride=(2, 1), se_reduction=self.se_reduction)
        self.stage4 = self._make_stage(c3, c4, stride=(2, 1), se_reduction=self.se_reduction)

        # [4 Stage-4 Frequency Rows (2048; nominally 32 Mel bins each, wider RF) + Peak Max (512)] -> 512-D 1x1 Proj
        feat_dim = rnn_hidden * 2
        self.subband_proj = nn.Sequential(
            nn.Conv1d(c4 * (num_zones + 1), feat_dim, kernel_size=1, bias=False),
            nn.BatchNorm1d(feat_dim),
            nn.GELU(),
        )

        self.gru = nn.GRU(
            input_size=feat_dim,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.20 if rnn_layers > 1 else 0.0,
        )
        self.temporal_norm = nn.LayerNorm(feat_dim)

        # Attentive + Mid-Sequence Bi-GRU Linear Classifier ([mu_attn, mu_mid, sigma_mid])
        self.attn = nn.Sequential(
            nn.Linear(feat_dim, attn_dim),
            nn.Tanh(),
            nn.Linear(attn_dim, 1),
        )
        self.head_norm = nn.LayerNorm(feat_dim * 3)
        self.dropout = nn.Dropout(p=dropout_prob)
        self.fc = nn.Linear(feat_dim * 3, num_classes)

        self._init_weights()

    @classmethod
    def from_model_config(cls, model_config: config.ModelConfig) -> "ResNet18CRNN":
        """Instantiates a ResNet18CRNN directly from an immutable ModelConfig."""
        return cls(
            in_channels=model_config.in_channels,
            num_classes=model_config.num_classes,
            stage_channels=model_config.stage_channels,
            se_reduction=model_config.se_reduction,
            num_zones=model_config.num_zones,
            rnn_hidden=model_config.rnn_hidden,
            rnn_layers=model_config.rnn_layers,
            attn_dim=model_config.attn_dim,
            dropout_prob=model_config.dropout_prob,
        )

    def _init_weights(self) -> None:
        for mod_name, m in self.named_modules():
            if isinstance(m, (nn.Conv2d, nn.Conv1d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                if mod_name.endswith(".se.fc.0"):
                    nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                elif mod_name == "attn.0":
                    nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("tanh"))
                else:
                    nn.init.xavier_uniform_(m.weight, gain=1.0)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GRU):
                for name, param in m.named_parameters():
                    if "weight_ih" in name:
                        for gate_w in param.chunk(3, dim=0):
                            nn.init.xavier_uniform_(gate_w)
                    elif "weight_hh" in name:
                        # PyTorch stacks [W_hr; W_hz; W_hn] along dim 0; orthogonalize each square gate separately.
                        for gate_w in param.chunk(3, dim=0):
                            nn.init.orthogonal_(gate_w)
                    elif "bias" in name:
                        nn.init.zeros_(param)

    @staticmethod
    def _make_stage(
        in_channels: int,
        out_channels: int,
        stride: Tuple[int, int],
        se_reduction: int = config.SE_REDUCTION,
    ) -> nn.Sequential:
        return nn.Sequential(
            SEResNetBasicBlock(
                in_channels, out_channels, stride=stride, se_reduction=se_reduction
            ),
            SEResNetBasicBlock(
                out_channels, out_channels, stride=(1, 1), se_reduction=se_reduction
            ),
        )

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x = self.stem(x)                                         # (B, 64, 32, 32)
        x = self.stage1(x)                                       # (B, 64, 32, 32)
        x = self.stage2(x)                                       # (B, 128, 16, 16)
        x = self.stage3(x)                                       # (B, 256, 8, 16)
        x = self.stage4(x)                                       # (B, 512, 4, 16)

        if x.size(2) == self.num_zones:
            zones = x.flatten(1, 2)                              # (B, 2048, 16)
        elif x.size(2) > self.num_zones and x.size(2) % self.num_zones == 0:
            stride_f = x.size(2) // self.num_zones
            zones = F.avg_pool2d(x, kernel_size=(stride_f, 1), stride=(stride_f, 1)).flatten(1, 2)
        else:
            zones = F.adaptive_avg_pool2d(x, (self.num_zones, x.size(-1))).flatten(1, 2)
        subband_cat = torch.cat([zones, x.amax(dim=2)], dim=1)                        # (B, 2560, 16)

        seq = self.subband_proj(subband_cat).transpose(1, 2)     # (B, 16, 512)
        rnn_out, _ = self.gru(seq)                               # (B, 16, 512)
        states = self.temporal_norm(seq + rnn_out)

        # Compute Softmax attention & steps 4..11 Bi-GRU state statistics in float32
        # (each Bi-GRU state carries bidirectional whole-clip context)
        states_f32 = states.float()
        scores = self.attn(states).float().squeeze(-1)           # (B, 16)
        attn_weights = torch.softmax(scores, dim=1)
        mu_attn = torch.bmm(attn_weights.unsqueeze(1), states_f32).squeeze(1)

        n_steps = states_f32.size(1)
        t_start = n_steps // 4
        t_end = max(t_start + 1, (3 * n_steps) // 4)
        sustain_slice = states_f32[:, t_start:t_end, :]          # Steps 4..11 (nominally 1.024-2.816 s at 256 ms stride)
        mu_sustain = sustain_slice.mean(dim=1)
        std_sustain = torch.sqrt(sustain_slice.var(dim=1, unbiased=False).clamp(min=1e-5))
        pooled = self.head_norm(
            torch.cat([mu_attn, mu_sustain, std_sustain], dim=1).to(states.dtype)
        )
        logits = self.fc(self.dropout(pooled))
        if return_attention:
            return logits, attn_weights
        return logits


class ResNet18CRNNEnsemble(nn.Module):
    """Homogeneous Softmax-aggregated ensemble of ResNet18CRNN estimators.

    Averages per-estimator Softmax probabilities across independent random seeds/initializations
    (a seed-diverse deep ensemble) to suppress unseen-instrument variance across NSynth's
    instrument-disjoint splits, returning log-probabilities via exact ``logsumexp`` aggregation
    so ``nn.NLLLoss()``, ``nn.CrossEntropyLoss()``, ``.argmax(dim=1)``, and
    ``torch.softmax(..., dim=1)`` work seamlessly with valid gradients everywhere.
    """

    def __init__(
        self,
        num_estimators: int = config.NUM_ESTIMATORS,
        model_config: Optional[config.ModelConfig] = None,
        estimators: Optional[Sequence[nn.Module]] = None,
        model_name: Optional[str] = None,
        **estimator_kwargs,
    ) -> None:
        super().__init__()
        if estimators is not None:
            est_list = list(estimators)
            if not est_list:
                raise ValueError("estimators sequence must be non-empty.")
            self.estimators = nn.ModuleList(est_list)
            self.num_estimators = len(est_list)
            inferred_name = (
                f"{est_list[0].__class__.__name__}Ensemble"
                if est_list[0].__class__.__name__ != "ResNet18CRNN"
                else "ResNet18CRNNEnsemble"
            )
            self.model_name = model_name or inferred_name
            return

        if num_estimators < 1:
            raise ValueError(f"num_estimators must be >= 1, got {num_estimators}")
        self.num_estimators = int(num_estimators)
        if model_config is not None:
            if estimator_kwargs:
                valid_fields = {f.name for f in dataclasses.fields(config.ModelConfig)}
                unknown = set(estimator_kwargs) - valid_fields
                if unknown:
                    raise TypeError(
                        f"Unknown ModelConfig override(s) passed alongside model_config: {sorted(unknown)}"
                    )
                resolved_cfg = dataclasses.replace(model_config, **estimator_kwargs)
            else:
                resolved_cfg = model_config
            self.estimators = nn.ModuleList(
                [ResNet18CRNN.from_model_config(resolved_cfg) for _ in range(self.num_estimators)]
            )
        else:
            self.estimators = nn.ModuleList(
                [ResNet18CRNN(**estimator_kwargs) for _ in range(self.num_estimators)]
            )
        self.model_name = model_name or "ResNet18CRNNEnsemble"

    def predict_proba(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Computes mean float32 Softmax class probabilities across all estimators."""
        prob_sum = None
        attn_sum = None
        for estimator in self.estimators:
            if return_attention:
                if not hasattr(estimator, "attn"):
                    raise ValueError(
                        "return_attention=True is not supported by estimators without temporal attention."
                    )
                logits, attn = estimator(x, return_attention=True)
                probs = torch.softmax(logits.float(), dim=1)
                attn_f32 = attn.float()
                attn_sum = attn_f32 if attn_sum is None else (attn_sum + attn_f32)
            else:
                probs = torch.softmax(estimator(x).float(), dim=1)
            prob_sum = probs if prob_sum is None else (prob_sum + probs)
        assert prob_sum is not None
        mean_probs = prob_sum / float(self.num_estimators)
        if return_attention:
            assert attn_sum is not None
            return mean_probs, attn_sum / float(self.num_estimators)
        return mean_probs

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if self.num_estimators == 1:
            if return_attention:
                if not hasattr(self.estimators[0], "attn"):
                    raise ValueError(
                        "return_attention=True is not supported by estimators without temporal attention."
                    )
                logits, attn = self.estimators[0](x, return_attention=True)
                return F.log_softmax(logits.float(), dim=1), attn.float()
            return F.log_softmax(self.estimators[0](x).float(), dim=1)

        log_probs_list = []
        attn_sum = None
        for estimator in self.estimators:
            if return_attention:
                if not hasattr(estimator, "attn"):
                    raise ValueError(
                        "return_attention=True is not supported by estimators without temporal attention."
                    )
                logits, attn = estimator(x, return_attention=True)
                attn_f32 = attn.float()
                attn_sum = attn_f32 if attn_sum is None else (attn_sum + attn_f32)
            else:
                logits = estimator(x)
            log_probs_list.append(F.log_softmax(logits.float(), dim=1))

        ens_log_probs = torch.logsumexp(torch.stack(log_probs_list, dim=0), dim=0) - math.log(
            float(self.num_estimators)
        )
        if return_attention:
            assert attn_sum is not None
            return ens_log_probs, attn_sum / float(self.num_estimators)
        return ens_log_probs
