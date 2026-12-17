# Saved Model Checkpoints (`checkpoints/`)

Place the pre-trained **`ResNet18CRNNEnsemble`** model weights in this directory as:

```text
checkpoints/nsynth_resnet18_crnn_best.pt
```

## Direct Pre-Trained Model Download Link

* **Direct Download (Google Drive, web browser):** [Download `nsynth_resnet18_crnn_best.pt` (`158.8 MiB`)](https://drive.google.com/uc?export=download&id=14oHs_jf9YwRnmCIrF-z3lL3XrmXxMiWG)
* **CLI Download via `gdown` (installed via `requirements.txt`):**
  ```bash
  gdown 14oHs_jf9YwRnmCIrF-z3lL3XrmXxMiWG -O checkpoints/nsynth_resnet18_crnn_best.pt
  ```
  *(Note: Avoid direct `curl`/`wget` on >100 MB Google Drive links, as Drive serves an HTML virus-scan warning page instead of the binary checkpoint; `gdown` handles confirmation automatically.)*

## Checkpoint Contents

`nsynth_resnet18_crnn_best.pt` (`166,541,509` bytes, `158.8 MiB`) is serialized with `torch.save(...)` and loads safely via `torch.load(..., weights_only=True)` without altering any learned tensor weights (`0.0` `max_abs_diff` across all `528` state tensors and `8` feature statistic tensors). It bundles:
* `model_state_dict`: Weights only for the unified `ResNet18CRNNEnsemble` module (`3` independent `ResNet18CRNN` estimators × `13,852,619` parameters = `41,557,857` total weights).
* `feature_stats`: Training-split `(128, 1)` mean and standard deviation tensors for all four acoustic input channels (`mel_mean`, `mel_std`, `crest_mean`, `crest_std`, `dt_mean`, `dt_std`, `df_mean`, `df_std`), enabling standalone WAV inference without external cache files.
* **Self-describing DSP & architecture schema keys:**
  * `dsp_config`: Immutable STFT/Mel front-end dictionary (`sample_rate=16000`, `num_samples=64000`, `n_fft=2048`, `hop_length=512`, `n_mels=128`, `fmin=20.0`, `fmax=8000.0`, `mel_norm=None`, `n_frames=126`, `top_db=80.0`, `crest_floor_db=-45.0`, `cache_format_version=1`), checked by [`load_pretrained_bundle()`](../src/train.py) against active [`config.py`](../config.py) settings.
  * `model_config`: Architecture configuration (`arch="resnet18_crnn"`, `in_channels=5`, `num_classes=10`, `stage_channels=(64, 128, 256, 512)`, `se_reduction=16`, `num_zones=4`, `time_steps=16`, `rnn_hidden=256`, `rnn_layers=1`, `attn_dim=128`, `dropout_prob=0.4`).
  * `active_families`: Ordered tuple/list of all 10 class names (`["bass", "brass", "flute", "guitar", "keyboard", "mallet", "organ", "reed", "string", "vocal"]`).
  * `arch` (`"resnet18_crnn"`) & `clean_bn_mode` (`"val_gated"`).
* **Training & validation metadata keys:** `model_name` (`"ResNet18CRNNEnsemble"`), `num_estimators` (`3`), `seed` (`42`), `clips_per_family` (`2000`), `train_clips` (`20000`), `estimator_seeds` (`[42, 142, 242]`), `epoch` (`21`, best epoch of the highest-scoring estimator on `nsynth-valid`), `estimator_best_epochs` (`[17, 21, 22]`), `estimator_val_accs` (`[0.756271, 0.770074, 0.762660]`), `estimator_val_macro_f1s` (`[0.760959, 0.767067, 0.758725]`), `estimator_clean_bn_accepted` (`[False, False, True]`), and aggregated `nsynth-valid` (`12,678` clips) ensemble metrics `val_acc = 77.40%` (`0.774018`), `val_macro_f1 = 0.7720`, `val_loss = 0.7814`.
* **Held-out evaluation cross-reference:** Verified metrics on `nsynth-test` (`4,096` clips) are persisted in [`results/evaluation_summary.json`](../results/evaluation_summary.json): **`78.59%`** Top-1 Accuracy (`81.81%` Balanced Acc, `0.7839` Macro F1, `0.7859` Weighted F1, `0.7565` NLL Loss on CPU oneDNN FP32; CUDA RTX 3060 FP32 evaluates at `78.56%` / `0.7834`, differing by a single borderline `flute`/`reed` tie-break clip; both round to **`78.6%` / `0.78`**; individual estimator test accuracies `[76.81%, 78.05%, 77.56%]`). On the `2,560`-clip clean unaugmented training subset, the locked checkpoint achieves `99.96%` Top-1 Accuracy (`0.0964` NLL).
* **Provenance note:** `nsynth_resnet18_crnn_best.pt` preserves the locked Dec 11 training run matching the Dec 14 project presentation; retraining from scratch under the refactored deterministic pipeline (`python src/main.py`) logs per-epoch `clean_train_*` diagnostics and uses isolated per-estimator CPU shuffle generators, which may shift test accuracy by ~`±0.5–1.0 pp`.
