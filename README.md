# Musical Instrument Family Classification on NSynth — 5-Channel Coordinate-Aware `SE-ResNet-18-CRNN` Ensemble

**Author:** Miguel Rosario  
**Course:** EEP 596 — Practical Introduction to Deep Learning Applications and Theory  

---

## 1. Project Overview

This repository implements an end-to-end deep learning system for classifying 4.0-second (`16 kHz` mono PCM/IEEE-float WAV) monophonic musical note recordings from the [Google Magenta NSynth Dataset](https://magenta.withgoogle.com/datasets/nsynth) across **10 active musical instrument families**:

`bass`, `brass`, `flute`, `guitar`, `keyboard`, `mallet`, `organ`, `reed`, `string`, `vocal`

*(Note: `synth_lead` is excluded because the official NSynth validation and test splits contain zero recordings from that class.)*

### Problem Statement & Architectural Summary
NSynth enforces **strict train-vs-evaluation unseen-instrument generalization**: training uses a class-balanced `20,000`-clip subset of the official `nsynth-train` split (`289,205` notes across `953` instruments and `11` families) formed by taking the first `2,000` clips of each of the `10` active families in tar-archive order (spanning `937` instruments; deterministic, not randomly sampled). This training split shares **zero overlapping instruments** with `nsynth-valid` (`12,678` clips) or held-out `nsynth-test` (`4,096` clips), while the official Magenta `nsynth-valid` and `nsynth-test` splits evaluate disjoint notes across the **same `53` unseen evaluation instruments** (sharing `99.3%` of `(instrument, pitch)` pairs). To clear both the practical course objective (**`≥ 70.0%` Top-1 Accuracy, `≥ 0.68` Macro F1**) and the external CNN benchmark target (**`≥ 78.0%` Top-1 Test Accuracy**), **`ResNet18CRNNEnsemble`** combines:

1. **5-Channel Coordinate-Aware Harmonic–Temporal Input `(5, 128, 126)`:**
   * **Ch 0 (`Peak-Norm Log-Mel`):** Clip-gain-invariant relative dB energy (`[-80.0, 0.0] dB`, Z-scored).
   * **Ch 1 (`Fixed-Floor Crest Log-Mel`):** Fixed-floor (`-45.0 dB`) unnormalized STFT Log-Mel energy preserving spectral concentration above the uniform `-45.0 dB` silence floor (Z-scored).
   * **Ch 2 (`Temporal Δ_t`) & Ch 3 (`Spectral Δ_f`):** Central finite differences (2nd-order interior, 1st-order boundary) capturing onset attack velocity and harmonic overtone sharpness (Z-scored).
   * **Ch 4 (`FreqCoord ∈ [-1, +1]`):** Explicit Mel-frequency coordinate map (*CoordConv*) giving every 2D convolutional filter pitch-register awareness (`keyboard` vs. `bass` vs. `guitar`).
2. **Time-Preserving `SE-ResNet-18` + Sub-Band `Bi-GRU` + Attentive & Mid-Sequence Pooling:**
   * A 4-stage `[64, 128, 256, 512]` `ResNet-18` backbone with Squeeze-and-Excitation (`SE`) gates and `(2, 1)` strides in Stages 3 & 4 produces `(B, 512, 4, 16)` (`4` Stage-4 frequency rows spaced at a `32`-Mel-bin stride across **`16` temporal steps spaced at a `256 ms` hop stride** = `8` STFT frames × `32 ms`, centers spanning `0.000–3.840 s`). Because stacked `7×7` + `3×3` convolutions yield a Stage-4 theoretical receptive field of **`227` STFT frames (`7.264 s`) × `435` Mel bins** — wider than the full `4.0 s × 128`-bin spectrogram — each Stage-4 cell integrates broad global context centered (via an effective Gaussian receptive field) around its nominal time-frequency grid coordinate.
   * Concatenated `[4-Row Frequency Map, Sub-Band Peak Max]` features feed a 1-layer residual Bidirectional `GRU` (initialized with per-gate orthogonal matrices across all 3 GRU gates), followed by attentive + mid-sequence pooling (`[μ_attn, μ_mid(steps 4–11), σ_mid(steps 4–11)]`, where steps `4–11` center at `1.024–2.816 s` over bidirectional whole-clip `Bi-GRU` states `→ head_norm (LayerNorm(1536)) → Dropout(0.40) → Linear(1536, 10)`).
3. **Seed-Diverse Deep Ensembling & Variance-Stabilized Regularization:**
   * Averages Softmax probabilities (via numerically stable `logsumexp` over per-estimator `log_softmax` logits) across `3` independently initialized `ResNet18CRNN` estimators in a seed-diverse deep ensemble (Lakshminarayanan et al.) encapsulated in a single `nn.Module` (`ResNet18CRNNEnsemble`), suppressing single-trajectory variance across NSynth's `53` evaluation instruments.
   * Trains each estimator with acoustic-only `SpecAugment` (`2` frequency + `2` time masks, widths `~ U{0,...,16}`, `p = 0.80`, leaving `FreqCoord` unmasked), post-SpecAugment convex **standardized feature-space `Mixup`** (`p = 0.50`, `Beta(0.30, 0.30)`, dominant weight `λ ≥ 0.5`, partially filling `0.0`-masked bands from the paired clip while leaving `FreqCoord` invariant), label smoothing (`0.10`), decoupled `AdamW` weight decay (excluding normalization scales and biases), mini-batch (`64`) training with `drop_last=True` (and trailing size-1 BatchNorm guard), and optional validation-gated exact sequential Chan-parallel `float64` unaugmented `BatchNorm` population calibration (`config.CLEAN_BN_MODE = "val_gated"`, evaluated on `2,560` unaugmented training clips; empirically retained raw Mixup BN stats for Estimators 1–2 and accepted Estimator 3 for `+0.0079 pp` validation gain — pass `--clean-bn-mode off` to skip calibration for faster turnaround).

---

## 2. Repository Structure

Committed artifacts vs. runtime-generated / ignored files (`.gitignore` unignores `data/nsynth_mel/acoustic_feature_stats.npz` and the **`10` pre-computed benchmark artifacts** in `results/`, while ignoring `results/demo_predictions.*`, `checkpoints/*.pt`, `.pytest_cache/`, and large `.npy` caches):

```text
├── .gitattributes                         # Cross-platform LF line-ending normalization for text/code/CSV/notebook files
├── .gitignore                             # Ignore caches, checkpoints, and runtime demo outputs while tracking 10 benchmark files
├── README.md                              # Setup, usage, expected output, baselines & error analysis
├── requirements.txt                       # Bounded Python dependencies (torch, scipy, scikit-learn, pytest, gdown, etc.)
├── config.py                              # Centralized config constants + validated frozen DSPConfig / ModelConfig dataclasses
├── nsynth_resnet18_crnn.ipynb             # End-to-end training/eval & baseline notebook (14 cells, TRAIN_FROM_SCRATCH & RUN_BASELINES toggles)
├── src/
│   ├── __init__.py                        # Package exports (AcousticCoordinateTransform, ResNet18CRNN, ResNet18CRNNEnsemble)
│   ├── main.py                            # CLI entry point (--eval-only, --run-baselines, --clean-bn-mode)
│   ├── dsp.py                             # Audio decoding (8/16/24/32-bit PCM & IEEE-float, NaN/Inf guard), bounded resampling, STFT & Mel
│   ├── data.py                            # HTTPS-only streaming, PID-unique atomic caching, SHA-256 checks & cache sidecar validation
│   ├── model.py                           # AcousticCoordinateTransform, ResNet18CRNN & ResNet18CRNNEnsemble
│   ├── baselines.py                       # Classical pooled-Mel baselines, unstratified/stratified & paired 53-inst cluster CIs
│   ├── train.py                           # Deterministic runtime setup, Mixup, sequential exact clean-BN calibration & atomic checkpoints
│   ├── plotting.py                        # Confusion matrices (with support), dynamic 3-panel attention plots & eval artifact writer
│   └── utils.py                           # Backwards-compatible re-export facade across modular src submodules
├── tests/
│   ├── __init__.py
│   └── test_codebase.py                   # 31 offline unit & integration tests covering DSP, data, model, training, CLI, baselines & demo
├── data/
│   ├── README.md                          # Public NSynth archive links & local spectrogram cache layout
│   └── nsynth_mel/
│       └── acoustic_feature_stats.npz     # Committed train-only 4-channel mean/std, DSP config (fmin/fmax) & fingerprint
├── checkpoints/
│   ├── README.md                          # Checkpoint schema & pre-trained download instructions
│   └── nsynth_resnet18_crnn_best.pt       # Self-describing pre-trained 3-estimator weights (158.8 MiB; downloaded separately)
├── demo/
│   ├── __init__.py
│   ├── demo.py                            # Out-of-the-box CLI demo script (--normalize-peak-dbfs & --trim-leading-silence-db)
│   ├── demo.ipynb                         # Interactive demo notebook (inline players for first 3 sample WAVs)
│   └── sample_wavs/                       # 10 held-out 4.0 s 16 kHz mono WAVs from nsynth-test (unseen instruments)
└── results/
    ├── README.md                          # Committed benchmark files vs. runtime demo outputs
    ├── acoustic_feature_channels.png      # Committed: 2x3 grid of 5 input channels + SpecAugment
    ├── baseline_comparison.json           # Committed: Uniform Random, LogReg & MLP [256,128] baselines + paired CIs & literature comparators
    ├── class_distribution.png             # Committed: train / valid / test family distribution chart
    ├── confusion_matrix_test.png          # Committed: Held-out nsynth-test confusion matrix (with n support)
    ├── confusion_matrix_valid.png         # Committed: nsynth-valid confusion matrix (with n support)
    ├── evaluation_summary.json            # Committed: aggregate, Balanced Acc, unstratified/stratified cluster CIs & baselines
    ├── learning_curves.png                # Committed: 3-estimator loss, accuracy, F1 & LR curves
    ├── sample_spectrograms.png            # Committed: representative 128x126 Log-Mel spectrograms
    ├── temporal_attention_profiles.png    # Committed: 3-panel mean attention heatmap, linear (10/10) & log (10/10) curves
    ├── training_history.csv               # Committed: 84-epoch training/validation metrics log
    ├── demo_predictions.csv               # Runtime (ignored): generated by demo/demo.py or demo/demo.ipynb
    └── demo_predictions.png               # Runtime (ignored): generated by demo/demo.py or demo/demo.ipynb
```

---

## 3. Setup Instructions

Requires **Python 3.10 – 3.12** (tested on Python `3.12` with `torch>=2.3.0,<3.0.0` across NVIDIA CUDA, macOS Apple Silicon MPS, and Linux CPU).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 2. Upgrade pip
pip install --upgrade pip

# 3. Install PyTorch FIRST (choose GPU, CPU-only, or Apple Silicon):
# Option A — NVIDIA GPU (Windows / Linux, CUDA 12.6):
pip install "torch>=2.3.0,<3.0.0" --index-url https://download.pytorch.org/whl/cu126
# Option B — CPU-only (Windows / Linux; recommended for quick demo/evaluation/tests without multi-GB CUDA wheels):
pip install "torch>=2.3.0,<3.0.0" --index-url https://download.pytorch.org/whl/cpu
# Option C — macOS Apple Silicon (Metal / MPS):
pip install "torch>=2.3.0,<3.0.0"

# 4. Install all remaining project dependencies
pip install -r requirements.txt
```

---

## 4. Pre-Trained Model Link

* **Direct Download (Google Drive, web browser):** [`nsynth_resnet18_crnn_best.pt` (`158.8 MiB`)](https://drive.google.com/uc?export=download&id=1HydQG7xuQG_vikqXVqua_fj5ATQUjfus)
* **CLI Download via `gdown` (installed via `requirements.txt`):**
  ```bash
  gdown 1HydQG7xuQG_vikqXVqua_fj5ATQUjfus -O checkpoints/nsynth_resnet18_crnn_best.pt
  ```
  *(Note: Avoid direct `curl`/`wget` on >100 MB Google Drive links because Drive returns an HTML virus-scan confirmation page instead of the binary weights; `gdown` handles confirmation automatically and `load_pretrained_bundle()` validates file size/HTML headers plus checkpoint `dsp_config` & `model_config` compatibility before loading.)*

After downloading, ensure the file is placed at:

```text
checkpoints/nsynth_resnet18_crnn_best.pt
```

*(Note: Training normalization statistics and full DSP/model schemas are embedded directly inside the `.pt` checkpoint, so the demo works out of the box with zero extra files.)*

---

## 5. How to Run

### A. Quick Out-of-the-Box Demo (`~8–20 seconds` on CPU, MPS, or CUDA)
Runs the pre-trained `ResNet18CRNNEnsemble` model in FP32 on the 10 held-out `nsynth-test` unseen-instrument WAV recordings in `demo/sample_wavs/` (or custom `--input-dir` with 8/16/24/32-bit PCM or 32/64-bit IEEE-float WAV files) and writes predictions and spectrogram visualizations to `results/`:

```bash
python demo/demo.py
```

For real-world / non-NSynth external recordings recorded at arbitrary gain levels or with leading silence before note onset, optionally peak-normalize waveforms in dBFS and trim leading silence (both default to `None` to preserve exact NSynth alignment/gain):

```bash
python demo/demo.py --input-dir path/to/wavs --normalize-peak-dbfs -1.0 --trim-leading-silence-db -50.0
```

Or launch the interactive demo notebook (renders inline HTML5 audio players for the first 3 sample clips and runs `run_demo()` across all 10):

```bash
jupyter lab demo/demo.ipynb
```

### B. Full Training, Baselines & Evaluation Reproduction (`~29 min` training on RTX 3060 once cached)
* **First-run data streaming & resources:** On a fresh environment with no local caches, `load_nsynth_splits()` checks local search roots (`config.CACHE_SEARCH_ROOTS`) for verified caches or pre-downloaded `.tar.gz` archives before streaming over **HTTPS** (~65,000 clips scanned in `nsynth-train` until the scarcest active family `flute` reaches `2,000` clips, plus `nsynth-valid` `1.07 GB` and `nsynth-test` `0.35 GB`). Verified `float16` caches take `~1.2 GB` on disk under `data/nsynth_mel/` (written atomically and guarded by `*_cache_meta.json` DSP sidecars) and are reused automatically on subsequent runs. Training holds `~1.2 GB` of `float16` spectrograms in RAM (`4 GB+` RAM recommended) and stages them on GPU when `≥ 2.8 GB` VRAM is free; wall-clock training time once cached is `29.3 min` (`1,755.5 s`) for `3 × 28 = 84` epochs on an NVIDIA RTX 3060.
* **Determinism default & checkpoint provenance:** Deterministic mode (`config.DETERMINISTIC = True`) is **enabled by default** (enforces `cudnn.deterministic=True` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` on CUDA; keeps PyTorch's bit-exact `oneDNN` AVX2 FP32 kernels enabled on CPU). Pass `--no-deterministic` to opt into `cudnn.benchmark=True` throughput mode on CUDA. The shipped `checkpoints/nsynth_resnet18_crnn_best.pt` weights preserve the locked Dec 11 benchmark run (matching the Dec 14 project presentation `78.6%` / `0.78` Macro F1); running full training under the refactored deterministic pipeline logs per-epoch `clean_train_*` diagnostics and may vary by ~`±0.5–1.0 pp` due to the isolated deterministic RNG stream.

Run full training or evaluation via the CLI entry point:

```bash
# Default: train 3-estimator SE-ResNet-18-CRNN ensemble cleanly with deterministic defaults
python src/main.py

# Train and also compute classical pooled-Mel baselines + paired cluster CIs (results/baseline_comparison.json)
python src/main.py --run-baselines

# Toggle clean-BatchNorm calibration policy ('val_gated' default, 'unconditional', or 'off')
python src/main.py --clean-bn-mode val_gated
```

Or open and run all cells in [`nsynth_resnet18_crnn.ipynb`](nsynth_resnet18_crnn.ipynb) (defaults to `TRAIN_FROM_SCRATCH = False`, with `RUN_BASELINES` automatically enabled when a local `train_X.npy` cache is present and automatically `False` on a fresh clone so graders do not trigger a `23.8 GB` `nsynth-train` stream unless they explicitly set `RUN_BASELINES = True` or `TRAIN_FROM_SCRATCH = True`):

```bash
jupyter lab nsynth_resnet18_crnn.ipynb
```

To evaluate the pre-trained checkpoint directly on the full `nsynth-valid` (`12,678` clips) and `nsynth-test` (`4,096` clips) splits without retraining (`~35–60 s` on an RTX 3060 GPU once cached, or `~30–40 min` on a 4-vCPU CPU machine; add `--run-baselines` to also compute classical baselines and paired cluster-bootstrap CIs):

```bash
python src/main.py --eval-only --run-baselines
```

### C. Automated Unit & Integration Test Suite (`31` tests, `~9–30 seconds`)

```bash
pytest -v

# Optional zero-cache invocation (avoids generating __pycache__/ or .pytest_cache/):
python -B -m pytest -p no:cacheprovider -v
```

---

## 6. Expected Output & Benchmarks

### Demo Output (`python demo/demo.py`)
*(Note: The 10 clips in `demo/sample_wavs/` are deterministically selected — first clip per active family in `nsynth-test` archive order, not cherry-picked — unseen-instrument samples with zero overlap against `nsynth-train` instruments; see the full 4,096-clip `nsynth-test` benchmark table below for `78.59%` CPU / `78.56%` CUDA Top-1 Accuracy. On CUDA/MPS hosts the first line reports `device=cuda` or `device=mps`.)*

```text
Loaded pre-trained ResNet18CRNNEnsemble (nsynth_resnet18_crnn_best.pt, estimators=3, device=cpu)
Checkpoint validation metrics -> Valid Acc: 77.40% | Macro F1: 0.7720 | NLL Loss: 0.7814
Note: demo/sample_wavs/ contains 10 unseen-instrument clips from held-out nsynth-test (full 4,096-clip nsynth-test benchmark accuracy is 78.59%).

Evaluated 10 sample WAV clips -> Demo Accuracy: 70.0% (7/10)
                           filename true_family predicted_family  confidence_pct                              top_3_predictions
     bass_synthetic_034-039-050.wav        bass         keyboard           55.75  keyboard (55.7%), bass (25.7%), guitar (5.0%)
     brass_acoustic_015-052-075.wav       brass            brass           91.93     brass (91.9%), flute (1.1%), mallet (1.0%)
    flute_synthetic_000-022-050.wav       flute            flute           44.42     flute (44.4%), vocal (17.7%), bass (16.6%)
    guitar_acoustic_010-097-025.wav      guitar           guitar           67.87  guitar (67.9%), keyboard (10.2%), bass (7.1%)
keyboard_electronic_003-065-127.wav    keyboard         keyboard           86.70   keyboard (86.7%), guitar (3.0%), bass (1.7%)
    mallet_acoustic_056-101-050.wav      mallet           mallet           96.28 mallet (96.3%), keyboard (0.8%), guitar (0.7%)
   organ_electronic_007-020-100.wav       organ            vocal           77.32   vocal (77.3%), organ (5.1%), keyboard (4.2%)
      reed_acoustic_023-050-025.wav        reed            brass           86.93  brass (86.9%), keyboard (2.7%), string (2.2%)
    string_acoustic_014-064-075.wav      string           string           91.97       string (92.0%), reed (1.0%), bass (1.0%)
    vocal_synthetic_003-097-075.wav       vocal            vocal           66.62       vocal (66.6%), bass (10.5%), reed (7.2%)
```
Generates `results/demo_predictions.csv` and `results/demo_predictions.png` (and `results/demo_predictions.csv` / `.png` remain ignored in `.gitignore`).

### Full Split Evaluation Benchmark (`nsynth-valid` & `nsynth-test`)

| Evaluation Split | Clips | Top-1 Accuracy | Balanced Acc (Macro Recall) | Macro F1 | Weighted F1 | Unsmoothed NLL Loss | Target (`≥ 70%` Practical / `≥ 78%` Stretch) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean Train Subset (Unaugmented)** | `2,560` | `99.96%` | — | `0.9996` | — | `0.0964` | Generalization-Gap Diagnostic |
| **Validation (`nsynth-valid`)** | `12,678` | **`77.40%`** | `80.81%` | `0.7720` | `0.7744` | `0.7814` | Selection Split |
| **Held-Out Test (`nsynth-test`, CPU FP32)** | `4,096` | **`78.59%`** | **`81.81%`** | **`0.7839`** | **`0.7859`** | **`0.7565`** | **PASS (`+0.59 pp` stretch / `+8.59 pp` practical)** |

* **CPU vs. GPU FP32 hardware-parity note:** Evaluating the identical locked checkpoint in FP32 on CPU oneDNN (`3,219 / 4,096 = 78.59%`, Macro F1 `0.7839`, NLL `0.756543`) vs. CUDA RTX 3060 cuDNN (`3,218 / 4,096 = 78.56%`, Macro F1 `0.7834`, NLL `0.756539`, `Δ = 4.1e-6`) differs by a single borderline `flute`/`reed` IEEE-754 FMA tie-break clip (`±0.02 pp`); both round identically to **`78.6%` Top-1 Accuracy** and **`0.78` Macro F1**.
* **Selection-bias & valid/test split disclosure:** While `nsynth-train` (`937` instruments) has **zero instrument overlap** with `nsynth-valid`/`nsynth-test`, the official Magenta `nsynth-valid` (`12,678` clips) and `nsynth-test` (`4,096` clips) splits draw disjoint notes from the **same `53` unseen evaluation instruments** (`99.3%` `(instrument, pitch)` overlap). Because `nsynth-valid` selects per-estimator best epochs (`[17, 21, 22]`) and gates clean-BN acceptance (`[False, False, True]`, where Estimator 3 gained `+0.0079 pp`), `nsynth-valid` scores are selection-biased and `nsynth-test` measures disjoint-note generalization on the official `53` unseen instruments rather than a second independent instrument cohort.
* **Clean-train generalization gap & capacity-to-diversity trade-off:** Evaluating the locked ensemble (`41.6M` total / `13.9M` per-estimator params trained on `20,000` clips = `6.9%` of official `nsynth-train` across `937` instruments, including only `43` `flute` and `48` `vocal` training instruments) on `2,560` clean unaugmented training clips yields **`99.96%`** Top-1 Accuracy (`0.0964` NLL) versus **`77.40%`** (`0.7814` NLL) on unseen-instrument `nsynth-valid` — a **`+22.56 pp`** generalization gap across unseen timbres (masked if comparing label-smoothed augmented training loss `~0.70` directly against clean validation NLL). Key structural mitigations for future iterations include carving an internal instrument-disjoint validation fold from `nsynth-train` for hyperparameter/checkpoint selection, scaling training beyond `2,000` clips/family, and evaluating narrower backbone widths (e.g., `stage_channels=(32, 64, 128, 256)`).
* **Per-estimator ensemble spread on `nsynth-test`:** Individual estimators achieve `[76.81%, 78.05%, 77.56%]` Top-1 Accuracy (mean `77.47%`, Macro F1 `[0.7699, 0.7778, 0.7710]`), whereas Softmax probability averaging reaches `78.59%` CPU / `78.56%` CUDA (`+0.54 pp` / `+0.51 pp` over the best single estimator and `+1.12 pp` / `+1.09 pp` over the individual mean; recorded in [`results/evaluation_summary.json`](results/evaluation_summary.json)).
* **Statistical Uncertainty (`53`-Instrument Unstratified & Family-Stratified Cluster Bootstrap vs. i.i.d. Binomial `95%` CIs):** Because `nsynth-test` evaluates `4,096` clips drawn from only **`53` unseen instruments** (with only `2` evaluation instruments each in `flute` and `vocal`), clips from the same instrument are correlated and naive clip-level binomial bounds (`[77.33%, 79.85%]`, `SE = 0.64%`) understate true generalization variance. Resampling the `53` instruments with replacement (`10,000` replicates in [`src/baselines.py`](src/baselines.py), filtering absent classes consistently in both Balanced Acc and Macro F1) yields:
  * **Held-Out Test (`nsynth-test`) — Unstratified Cluster `95%` CIs:** Top-1 **`[68.81%, 87.57%]`** | Balanced Acc **`[73.11%, 90.23%]`** | Macro F1 **`[65.32%, 87.64%]`** | Macro-Instrument Acc **`81.37%`** (std across instruments `30.88%`).
  * **Held-Out Test (`nsynth-test`) — Family-Stratified Cluster `95%` CIs** *(preserves all `10` families in every draw)*: Top-1 **`[69.01%, 87.20%]`** | Balanced Acc **`[74.79%, 89.76%]`** | Macro F1 **`[67.65%, 87.67%]`**.
  * **Validation (`nsynth-valid`):** Unstratified Top-1 `95%` CI **`[67.48%, 86.56%]`** (Stratified **`[67.63%, 86.14%]`**) | Macro-Instrument Acc **`81.12%`**.
  * **Paired `53`-Instrument Cluster-Bootstrap Significance (`nsynth-test`, `Ensemble - Baseline`):**
    * **vs. `Logistic Regression`:** `ΔTop-1 = +36.50 pp` (`95% CI [+27.49, +45.59] pp`, strat. `[+28.10, +44.65] pp`, `P(Δ > 0) = 1.0000`) | `ΔMacro F1 = +0.3784` (`95% CI [+0.2796, +0.4601]`, strat. `[+0.2987, +0.4549]`, `P(Δ > 0) = 1.0000`).
    * **vs. `2-Layer MLP [256, 128]`:** `ΔTop-1 = +18.70 pp` (`95% CI [+11.50, +26.02] pp`, strat. `[+11.57, +25.66] pp`, `P(Δ > 0) = 1.0000`) | `ΔMacro F1 = +0.1834` (`95% CI [+0.1153, +0.2469]`, strat. `[+0.1236, +0.2394]`, `P(Δ > 0) = 1.0000`).

### Baseline & Literature Comparison (`nsynth-test`, `4,096` Unseen-Instrument Clips)

Empirical classical baselines serve as **static, single-channel spectral lower-bound baselines** trained on the identical `20,000`-clip `nsynth-train` pool (`256`-D `[temporal_mean(128), temporal_std(128)]` pooled peak-normalized Log-Mel features, discarding temporal envelope evolution and Channels 1–4; recorded in [`results/baseline_comparison.json`](results/baseline_comparison.json); note `MLPClassifier(early_stopping=True)` uses scikit-learn's internal random 10% clip-level holdout inside `nsynth-train`, while `nsynth-valid` and `nsynth-test` remain strictly instrument-disjoint) and are compared alongside published NSynth benchmarks:

| Model / Method | Features & Training Budget | Valid Acc / Macro F1 | Test Top-1 Acc | Test Bal Acc / Macro F1 | Test `53`-Inst Cluster CI |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Uniform Random Guessing** | `1/10` analytical prior (`0` params) | `10.00%` / `0.0906` | `10.00%` | `10.00%` / `0.0914` | — |
| **Logistic Regression (Pooled Mel)** | `256`-D Mean+Std Mel (`20k` clips, `iter=610/2000`, converged) | `41.37%` / `0.4020` | `42.09%` | `44.18%` / `0.4055` | `[33.92%, 50.68%]` |
| **2-Layer MLP `[256, 128]` (Pooled Mel)** | `256`-D Mean+Std Mel (`20k` clips, `iter=37/100`, converged) | `59.47%` / `0.5911` | `59.89%` | `62.16%` / `0.6005` | `[50.88%, 68.89%]` |
| **Audio-Effects Augmented CNN** *(Ramires & Serra, 2019)* | `11` families incl. `synth_lead`, `578k` clips *(not 10-way restricted)* | — | `74.7%` | — | — |
| **Supervised CNN420 (`20%` Labels)** *(Grollmisch & Cano, 2021)* | `~17.6k` class-balanced clips | — | `75.2%` | — | — |
| **Supervised CNN420 (Full)** *(Grollmisch & Cano, 2021)* | Full `284k` active training clips | — | `77.1%` | — | — |
| **FixMatch SSL CNN420** *(Grollmisch & Cano, 2021)* | `17.6k` labeled + `284k` unlabeled clips | — | `77.4%` | — | — |
| **5-Ch SE-ResNet-18-CRNN (Single-Model Mean)** | `5`-Ch + CoordConv (`20k` clips, `13.9M` params) | `76.30%` / `0.7623` | `77.47%` | — | — |
| **5-Ch SE-ResNet-18-CRNN (3-Model Ensemble)** | `3 × ResNet18CRNN` Softmax Average (`20k` clips) | **`77.40%`** / `0.7720` | **`78.59%`** *(CPU)* / **`78.56%`** *(GPU)* | **`81.81%`** / **`0.7839`** | **`[68.81%, 87.57%]`** *(strat. `[69.01%, 87.20%]`)* |

### Error Analysis, Class-Prior Shift & Dataset Limitations
* **Per-family strengths & systematic acoustic confusions (`nsynth-test`):**
  * **Highest recalls:** `string` (`99.7%`, F1 `0.9807`), `mallet` (`96.0%`, F1 `0.7776`), `vocal` (`94.3%`, F1 `0.7131`), `flute` (`87.8%`, F1 `0.7980`), `keyboard` (`82.0%`, F1 `0.8198`).
  * **Lowest recalls & primary failure modes:** `reed → brass` (`31%` of `reed` clips, driving `reed` recall to `68.5%`), `guitar → keyboard` (`17%`, plucked string vs. hammered acoustic piano harmonics; `guitar` recall `71.3%`), `brass → guitar` (`17%`), `organ → vocal` (`15%`, formant-like additive drawbar spectra; `organ` recall `62.2%`), `bass → guitar` (`12%`), and `organ → flute` (`11%`).
  * **Class-prior shift (`Train` Uniform `10%` vs. `Eval` Imbalanced `3.4%–20.6%`):** Uniform `2,000`-clip/family training maximizes macro recall (`Balanced Acc = 81.81% > Top-1 Acc = 78.59%`), explaining why rare evaluation families (`vocal` `3.4%`, `mallet` `4.9%`) combine very high recall (`94.3%`, `96.0%`) with lower precision (`57.3%`, `65.3%`).
  * **Stage-4 receptive field & Bi-GRU temporal attention behavior:** Because the stacked `SE-ResNet-18` backbone reaches a theoretical Stage-4 receptive field of `227` STFT frames (`7.264 s`) × `435` Mel bins (wider than the full `4.0 s × 128`-bin input, with effective Gaussian-centered focus) and the `Bi-GRU` backward pass additionally summarizes whole-clip context at every step, Bi-GRU attention is whole-clip contextual readout rather than strictly causal local attribution. Across non-string families, **`96.11%–99.95%`** of Softmax attention lands on **Steps `0–1`** (`0.000–0.256 s`; Step 0 alone holds `51.6%–95.5%`, while Step 1 adds `1.8%–33.3%`), whereas `string` allocates **`28.0%`** to release Steps `12–13` (`3.072–3.328 s`, aligned with NSynth's synthetic `3.0 s` MIDI note-off) and partially exploits studio `3.0 s` release timing.
* **Data quality & front-end assumptions:**
  1. **Isolated 4-second studio notes & MIDI extremes:** NSynth clips are monophonic clean studio notes trimmed/padded to `4.0 s` with note-off at `3.0 s`, and span extreme MIDI pitches `9–120` (`90` valid / `30` test clips below A0 MIDI `21`; `22` valid / `6` test above C8 MIDI `108`). Real-world polyphonic recordings, reverberant rooms, or unaligned onsets fall outside training conditions (external clips with leading silence can opt into `--trim-leading-silence-db -50.0` in `demo/demo.py`).
  2. **Gain sensitivity & floor-cliff discontinuity of Channel 1 (`Fixed-Floor Crest Log-Mel`):** Because cached `v1` unnormalized STFT spectrograms span `[peak - 80 dB, peak]`, **loud clips** (`peak > +35 dB`, **`96.7%` / `3,959` of `4,096`** clips in `nsynth-test`) have a floating silence floor above `-45.0 dB` that snaps down to `-45.0 dB` via `is_floor`, introducing a gain-dependent step cliff at silence boundaries (**p10–p90: `5.3–16.2 dB`**, up to **`19.9 dB`**; `v1` parity trade-off documented in [`src/model.py`](src/model.py)); conversely, very quiet clips (`peak < +35 dB`) clamp continuously at `-45.0 dB` without a cliff, compressing dynamic range. External WAVs recorded at arbitrary gain levels should use `--normalize-peak-dbfs -1.0` to align loudness with NSynth's studio distribution.
  3. **HTK Unit-Peak Mel Filterbank (`mel_norm=None`), `instrument_source` shift & unused `qualities`:** `mel_norm=None` is preserved as default for locked-checkpoint parity while `src/dsp.py` also supports `"slaney"` equal-area normalization with non-colliding DSP-hashed caches and sidecar validation. `instrument_source_str` (`acoustic`/`electronic`/`synthetic`) is extracted from WAV filenames into `*_meta.csv` and logged in stratified `per_source_*` evaluation metrics (`nsynth-test`: **`acoustic` `85.97%`** [`n=1,689`], **`electronic` `77.33%`** [`n=1,372`], **`synthetic` `68.21%`** [`n=1,035`]; exposing minority-source failure modes on **`keyboard × synthetic` (`1.85%`** across `108` test clips / `1` unseen instrument, `1.81%` valid, vs. `6.25%` of train `keyboard` clips) and **`guitar × electronic` (`45.61%`** across `171` test clips / `2` instruments, `45.74%` valid, vs. `80.46%` on `acoustic` guitar), alongside source confounding such as `organ` `99.5%` electronic / `bass` `87.7%` synthetic and train→test shift such as `guitar` `32.9% → 73.8%` acoustic and `vocal` `59.2% → 84.4%` synthetic), while `examples.json` `qualities` attributes remain unextracted in v1.
  4. **Future extensions:** Multi-label polyphonic instrument tagging, higher-resolution pitch/onset transforms (e.g., CQT / PCEN), conditioning/multi-task heads on `instrument_source` & `qualities`, onset-jitter training (`TIME_SHIFT_MAX_FRAMES > 0`), and distilling the 3-model ensemble into a single lightweight student model.

---

## 7. Reproducibility & Hyperparameters (`config.py`)

All hyperparameters are centralized in [`config.py`](config.py) with immutable `DSPConfig` and `ModelConfig` dataclasses:

| Parameter Group | Setting |
| :--- | :--- |
| **Audio & Log-Mel STFT** | `16 kHz` mono (`8/16/24/32-bit PCM & IEEE-float` decoded, bounded rational polyphase resampling), `4.0 s` (`64,000` samples), `n_fft=2048`, `hop_length=512`, `n_mels=128`, `20–8,000 Hz`, `mel_norm=None` (`"slaney"` optional), `80 dB` window (`128 × 126`) |
| **5-Channel Input** | `[Peak-Norm Mel, Fixed-Floor (-45 dB) Crest Mel, Temporal Δ_t, Spectral Δ_f, FreqCoord ∈ [-1, 1]]` |
| **Balanced Train Split** | `20,000`-clip subset of official `nsynth-train` (`289,205` notes, `953` instruments): first `2,000` clips per active family in archive order across `937` instruments (deterministic, not randomly sampled); `0` overlap with `valid`/`test`; clean-BN calibration uses first `256` clips/family (`config.BN_CALIBRATION_CLIPS = 2560`) |
| **Estimator (`ResNet18CRNN`)** | `SE-ResNet-18` `[64, 128, 256, 512]` (`SE` reduction `16`, `(2,1)` strides in Stages 3–4 → `4` stage-4 frequency rows × `16` steps at `256 ms` stride) + sub-band & peak `1×1` proj + 1-layer orthogonal-gate `Bi-GRU(256)` + `[μ_attn, μ_mid(4–11), σ_mid(4–11)]` linear head (`13,852,619` params/estimator) |
| **Seed-Diverse Deep Ensemble** | `NUM_ESTIMATORS=3` (`ResNet18CRNNEnsemble`, `SEED=42`, `SEED_STRIDE=100` → seeds `42, 142, 242`; best epochs `[17, 21, 22]`; exact `logsumexp` Softmax averaging) |
| **Regularization** | Acoustic-only `SpecAugment` (`p=0.80`, `2` freq. + `2` time masks, widths `~ U{0,...,16}`), post-SpecAugment standardized feature-space `Mixup` (`p=0.50`, `α=0.30`), `Dropout(0.40)`, `Label Smoothing (0.10)` |
| **Optimization & Reproducibility** | Decoupled `AdamW` (`lr=5.5e-4 → 1.0e-5`, `weight_decay=1.2e-2` on `ndim≥2` weights, `0.0` on Norm/bias), `2`-epoch warmup + `26`-epoch cosine decay (`28` epochs total per estimator), `batch_size=64` (`drop_last=True` + size-1 BN guard), grad clip `2.0`, `DETERMINISTIC=True` default, validation-gated exact sequential Chan-parallel `float64` `BatchNorm` calibration (`CLEAN_BN_MODE="val_gated"`), CUDA `AMP` training (`FP32` evaluation) |

---

## 8. Acknowledgments

* **Dataset:** Jesse Engel, Cinjon Resnick, Adam Roberts, Sander Dieleman, Mohammad Norouzi, Douglas Eck, and Karen Simonyan, *"Neural Audio Synthesis of Musical Notes with WaveNet Autoencoders (NSynth),"* ICML 2017 ([Google Magenta NSynth](https://magenta.withgoogle.com/datasets/nsynth)).
* **External Benchmark References:** Sascha Grollmisch and Estefanía Cano, *"Improving Semi-Supervised Learning for Audio Classification with FixMatch,"* MDPI *Electronics* 10(15):1807, 2021 ([DOI: 10.3390/electronics10151807](https://doi.org/10.3390/electronics10151807)); Antonio Ramires and Xavier Serra, *"Data Augmentation for Instrument Classification Robust to Audio Effects,"* DAFx 2019.
* **Architectural Foundations:** He et al. (*ResNet*, CVPR 2016), Hu et al. (*Squeeze-and-Excitation Networks*, CVPR 2018), Liu et al. (*CoordConv*, NeurIPS 2018), Park et al. (*SpecAugment*, Interspeech 2019), Zhang et al. (*Mixup*, ICLR 2018), and Lakshminarayanan et al. (*Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*, NeurIPS 2017).
* **Software Stack:** Built with [PyTorch](https://pytorch.org/), [NumPy](https://numpy.org/), [SciPy](https://scipy.org/) (`scipy.signal.resample_poly`), [pandas](https://pandas.pydata.org/), [scikit-learn](https://scikit-learn.org/), [Matplotlib](https://matplotlib.org/), [tqdm](https://tqdm.github.io/), [pytest](https://pytest.org/), [JupyterLab](https://jupyter.org/), and [gdown](https://github.com/wkentaro/gdown).
