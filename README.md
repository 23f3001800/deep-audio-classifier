# 🎵 Deep Audio Classifier

Fine-tuned [Audio Spectrogram Transformer (AST)](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) for 10-class music genre classification on noisy stem mashups — trained as part of the **Messy Mashup** project, where test audio consists of stems mixed from different songs with added environmental noise (ESC-50).

**Author:** Vikas · Roll No. 23f3001800
**Live Demo:** [audioclassificationproj.streamlit.app](https://audioclassificationproj.streamlit.app/)

[![Model](https://img.shields.io/badge/model-AST--v2-blue)](https://huggingface.co/Vikas25S/messy-mashup-ast-v2)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/)

---

## Overview

| Property | Value |
|---|---|
| Base model | `MIT/ast-finetuned-audioset-10-10-0.4593` |
| Task | 10-class music genre classification |
| Input | FBANK features — 10s audio at 16kHz |
| Output | Probabilities over 10 genres |
| Parameters | 86.2M total, 10-class head replaced |
| Val Macro F1 | **0.9116** (optimistic, see [Results & leakage](#results--leakage)) |

**Genres:** `blues` · `classical` · `country` · `disco` · `hiphop` · `jazz` · `metal` · `pop` · `reggae` · `rock`

---

## Repository Structure

```
deep-audio-classifier/
├── app.py              # Streamlit app — the live demo entry point
├── notebooks/          # Exploratory analysis & training notebooks
├── reports/            # Evaluation reports, plots, write-ups
├── scripts/            # Standalone scripts (training, preprocessing, etc.)
├── src/                # Core library code (model, data, inference utils)
└── requirements.txt    # Python dependencies
```

---

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/23f3001800/deep-audio-classifier.git
cd deep-audio-classifier
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app locally

```bash
streamlit run app.py
```

This launches the same interface as the [live demo](https://audioclassificationproj.streamlit.app/) — upload an audio clip and get genre predictions with per-class confidence scores.

---

## Using the Model Directly

The fine-tuned model is hosted on Hugging Face at [`Vikas25S/messy-mashup-ast-v2`](https://huggingface.co/Vikas25S/messy-mashup-ast-v2) and can be used independently of this app:

```python
from transformers import ASTFeatureExtractor, ASTForAudioClassification
import torch
import librosa
import numpy as np

# Load model and feature extractor
model_id = "Vikas25S/messy-mashup-ast-v2"
fe    = ASTFeatureExtractor.from_pretrained(model_id)
model = ASTForAudioClassification.from_pretrained(model_id)
model.eval()

# Load and preprocess audio
y, _ = librosa.load("your_audio.wav", sr=16000, mono=True)

# Crop or pad to 10 seconds
CLIP_SAMPLES = 160000
if len(y) >= CLIP_SAMPLES:
    y = y[:CLIP_SAMPLES]
else:
    y = np.pad(y, (0, CLIP_SAMPLES - len(y)))

# Extract features
inputs = fe(y, sampling_rate=16000, return_tensors="pt", padding="max_length")

# Predict
with torch.no_grad():
    logits = model(input_values=inputs["input_values"]).logits

probs  = torch.softmax(logits, dim=-1)[0]
genres = ["blues", "classical", "country", "disco", "hiphop",
          "jazz", "metal", "pop", "reggae", "rock"]

top_idx   = probs.argmax().item()
top_genre = genres[top_idx]
top_conf  = probs[top_idx].item()

print(f"Predicted genre : {top_genre}")
print(f"Confidence      : {top_conf:.2%}")

for genre, prob in zip(genres, probs.tolist()):
    bar = "█" * int(prob * 30)
    print(f"  {genre:12s} {bar:<30s} {prob:.3f}")
```

---

## Training Details

### Dataset

- **Training data:** 1,000 songs total across 10 genres × 4 stems (drums, vocals, bass, other)
- **Test data:** 3,020 noisy mashups — stems from different songs + ESC-50 environmental noise
- **Validation split:** Last 10 songs per genre held out (100 songs total, deterministic)

These settings describe the AST-v2 run that produced the published weights, read from its
[notebook log](https://github.com/23f3001800/deep-audio-classifier/blob/410e640/notebooks/dl-23f3001800-notebook-t12026.ipynb).

### Key Design Decisions

**Stem mixing from different songs**
Each training sample mixes drums, vocals, bass, and other stems from 4 different songs of the same genre. This forces the model to learn genre-level features rather than song-specific patterns — exactly how the test mashups were constructed.

**ESC-50 noise curriculum**
Environmental noise (ESC-50) was scheduled over 30 planned epochs. Early stopping ended
the run at epoch 15, and the best checkpoint came from epoch 8:

| Epochs | Pool | Scheduled noise probability | Reached? |
|---|---|---|---|
| 1–5 (phase 1) | None | 0% | Yes |
| 6–9 | ESC-10 (easy) | 50% | Yes, includes the published checkpoint |
| 10–15 | ESC-50 non-musical | 75% | Yes, but no improvement |
| 16+ | Full ESC-50 | 90% | No |

A separate 80% gate applies on top, so about 40% of samples were noisy at the 50% stage.
The published weights therefore only saw ESC-10 noise.

**2-phase fine-tuning**
- Phase 1 (5 epochs): backbone frozen, only the 10-class head trains at `lr=3e-4`
- Phase 2 (up to 25 epochs, stopped at 10, best at 3): full model fine-tuned with Layer-wise LR Decay (LLRD, decay=0.80)

**Class-weighted loss**
AST-v2 was trained with class weights in both phases, from 0.50 (classical, jazz) to
1.40 (rock). The extracted `src/train.py` later replaced the weighted criterion with an
unweighted one; that is now fixed. The notebook run did not have this bug.

**Augmentations applied during training**
- Time stretch ±15% (P=0.50)
- Pitch shift ±2 semitones (P=0.40)
- Random gain per stem 0.6–1.4× (P=0.50)
- SpecAugment: frequency masking ±24 bins, time masking ±96 frames (P=0.70)

### Training Config

```python
SAMPLE_RATE     = 16000
CLIP_DURATION   = 10          # seconds
BATCH_SIZE      = 32          # × accum_steps=8 in phase 2 → effective=256
PHASE1_LR       = 3e-4
PHASE2_LR       = 1e-4
LLRD_DECAY      = 0.80        # layer-wise learning-rate decay, phase 2
WEIGHT_DECAY    = 0.01        # AdamW
LABEL_SMOOTHING = 0.1
GRAD_CLIP       = 1.0
EARLY_STOPPING  = 7           # patience, phase 2 only
```

---

## Evaluations

### Fresh checks — 2 October 2026

| Check | Result | What it establishes |
|---|---|---|
| Training regression tests | 2 passed | Weighted loss, best-checkpoint retention and partial gradient accumulation |
| Published AST-v2 loading | Passed on CPU | Actual weights and saved feature extractor load in a clean runtime |
| Inference on silence, 440 Hz tone and seeded noise | 3 inputs passed; 6 forward passes | Finite `(1, 10)` logits and repeatable outputs |
| Genre labels and input rate | Verified | Ten named classes; 16 kHz feature extractor |
| Independent labelled genre test | Not run | No fresh test accuracy or F1 is claimed |

[Real checkpoint run](https://github.com/23f3001800/deep-audio-classifier/actions/runs/37021499380)
· [Training tests](https://github.com/23f3001800/deep-audio-classifier/actions/runs/37016798917)
· [Machine-readable receipt](model-cards/audio-smoke.json).

The evaluated Hub revision is `eeef47a362c32313b6c4df23e126675e16c0eb9c`, with
86,196,490 parameters. The receipt records the weights hash, input hashes,
runtime and timings. Synthetic inputs test the inference path, not music-genre
accuracy. The reported **0.9116 validation macro F1** is historical: it was logged
by the AST-v2 training run and has not been independently reproduced for this
checkpoint. The trainer fixes have not retrained the published weights.

### Published model cards

Cards for [AST-v2](https://huggingface.co/Vikas25S/messy-mashup-ast-v2),
[AST](https://huggingface.co/Vikas25S/messy-mashup-ast),
[legacy AST](https://huggingface.co/Vikas25S/ast-messy-mashup-classifier),
[ensemble artifacts](https://huggingface.co/Vikas25S/messy-mashup-ensemble) and
[the email adapter](https://huggingface.co/Vikas25S/llama-3.2-email-formatter)
were published and their contents verified. See the
[publication receipt](model-cards/publish-receipt.json) and
[recommended next models](model-cards/RECOMMENDATIONS.md).

### Historical per-class validation results

Best epoch of the AST-v2 run that produced the published weights
([log](https://github.com/23f3001800/deep-audio-classifier/blob/410e640/notebooks/dl-23f3001800-notebook-t12026.ipynb)):

| Genre | Validation F1 | Notes |
|---|---|---|
| classical | 1.000 | Acoustically unique — orchestral, no drums |
| hiphop | 1.000 | 808 bass, rap vocals, clear signature |
| jazz | 0.990 | Piano + brass + distinct harmony |
| pop | 0.980 | Polished production, distinct |
| disco | 0.971 | Strong 4-on-floor kick |
| metal | 0.947 | Distorted guitar, some overlap with rock |
| reggae | 0.851 | Offbeat skank, some overlap with hiphop |
| country | 0.842 | Acoustic guitar, some overlap with blues |
| rock | 0.833 | Guitar + drums + vocals |
| blues | 0.702 | 12-bar structure, confused with rock, hardest genre |

---

## Results & leakage

### How was the split made? Is it by source song?

**Yes, by source song.** Within each genre, song folders are sorted by name and the
last 10 are held out: 90 train / 10 validation songs per genre, 900 / 100 overall.
The split happens *before* any mixing, and all four stems of a song stay on the same
side, so no validation mashup contains a stem from a training song.

| Leakage route | Status |
|---|---|
| Same song in train and validation | Blocked: song-level split, made before mixing |
| Stems of one song split across sides | Blocked: the whole song folder is held out |
| Same noise clip in train and validation | Blocked: training uses ESC-50 folds 1–4 only; validation uses fold 5 (CNN runs) or no noise (AST runs) |
| Model selection on the validation set | **Present:** early stopping and best-checkpoint choice use the same 100 songs, so the scores below are optimistic |
| Validation feedback in training | **Present for AST-v2:** its class weights were set from the first AST run's per-genre validation F1 on these same songs |
| Same artist, or duplicate recordings under different names | **Not checked:** the split does not group by artist. File names such as `classical.00000` match the GTZAN naming scheme, and GTZAN is known to contain repeats and same-artist clips |

Validation is 500 mixes (50 per genre) built from those 100 songs. Mixes and crops are
redrawn every epoch, so scores move between epochs even for similar weights.
This is one fixed holdout, not cross-validation, and there is no labelled test set.

### How does it compare with a baseline CNN?

All runs use the same song split, but **not the same validation audio**: the CNN runs
were scored on mixes with ESC-50 noise, the AST runs on clean mixes. Scores are the best
validation macro F1 logged in the notebook at the linked commit.

| Model | Parameters | Validation audio | Best val macro F1 | Log |
|---|---:|---|---:|---|
| CRNN (3-block CNN + BiGRU, from scratch) | 4.9M | Noisy | 0.7233 | [`c9ecd95`](https://github.com/23f3001800/deep-audio-classifier/blob/c9ecd95/notebooks/dl-23f3001800-notebook-t12026.ipynb) |
| ResNet34 CNN (ImageNet-pretrained, 1-channel mel) | 21.3M | Noisy | 0.7610 | [`862300d`](https://github.com/23f3001800/deep-audio-classifier/blob/862300d/notebooks/dl-23f3001800-notebook-t12026.ipynb) |
| AST, first run | 86.2M | Clean | 0.8871 | [`c9ecd95`](https://github.com/23f3001800/deep-audio-classifier/blob/c9ecd95/notebooks/dl-23f3001800-notebook-t12026.ipynb) |
| **AST-v2 (published weights)** | 86.2M | Clean | **0.9116** | [`410e640`](https://github.com/23f3001800/deep-audio-classifier/blob/410e640/notebooks/dl-23f3001800-notebook-t12026.ipynb) |

The 15-point gap between AST-v2 and the best CNN is therefore not like-for-like: part of
it may come from the easier, noise-free validation. Scoring all models on the same noisy
mixes is still to be done. AST-v2's lead over the first AST run is also uncertain,
because validation results informed its class weights.
These are single logged runs, so there are no error bars.

The published weights were uploaded from the AST-v2 run, and their
[Hub commit](https://huggingface.co/Vikas25S/messy-mashup-ast-v2/commit/a169471363)
records 0.9116. Earlier versions of this README quoted 0.8871 macro F1 and 0.8905
accuracy; that F1 belongs to the first AST run. No accuracy was logged for AST-v2's
best epoch. Neither F1 score has been independently reproduced.

### How fast is inference?

| Setting | Time per 10 s clip | Includes |
|---|---:|---|
| CPU, 2 threads, batch 1 | **≈1.8 s** | AST-v2 forward pass only |
| Kaggle GPU, batch 32 | ≈28 ms (amortised) | Audio loading, features and forward pass |

The CPU figure averages six forward passes on a GitHub Actions runner
([receipt](model-cards/audio-smoke.json)) with no warm-up; audio decoding and feature
extraction add to it. The GPU figure is throughput, not single-request latency: 3,020
test mashups in 84 s, using AST-v3 weights (same architecture).

---

## Limitations

- The reported 0.9116 macro F1 is a historical validation result, not an independent test score. It was measured on mixes without added noise, so it does not show performance on noisy mashups.
- Trained on 30-second stems at 16kHz. Very short clips (< 5s) may produce unreliable results.
- Performance degrades on genres with high acoustic overlap (rock/blues/reggae trio).
- Optimised for noisy mashup conditions — clean single-instrument audio may behave differently from the training distribution.
- Training data is limited to 100 songs per genre — uncommon subgenres within each category may not be well represented.

## Intended Use

- Music genre classification research
- Audio tagging pipelines
- Educational demonstrations of audio transformer fine-tuning

**Not intended for:** commercial music rights identification, artist attribution, or any application requiring high precision on ambiguous borderline genres.

---

## Citation

```bibtex
@misc{messy-mashup-ast-v2,
  author    = {Vikas25S},
  title     = {Messy Mashup AST V2 — Music Genre Classifier},
  year      = {2026},
  publisher = {HuggingFace},
  url       = {https://huggingface.co/Vikas25S/messy-mashup-ast-v2}
}
```

Base model citation:

```bibtex
@article{gong2021ast,
  title   = {AST: Audio Spectrogram Transformer},
  author  = {Gong, Yuan and Chung, Yu-An and Glass, James},
  journal = {Interspeech 2021},
  year    = {2021}
}
```

---

## License

Released under the [MIT License](LICENSE).

## Author

**Vikas** — Roll No. 23f3001800 — Jan 2026 Deep Learning Project


## Reproducing training

The full data preparation and model construction live in
`notebooks/dl-23f3001800-notebook-t12026.ipynb`. The extracted `src/train.py`
contains the shared training loop, not a complete command-line training pipeline.
Install `requirements-training.txt` for notebook training; `requirements.txt`
continues to describe the inference app.

When importing `run_two_phase_training`, pass the notebook configuration explicitly
with `config=CFG`. It must provide `DEVICE`, `SAMPLE_RATE`, and `CLIP_DURATION`.
Pass `kaggle_handle=None` to keep checkpoints local. The trainer saves the best
first-phase checkpoint before continuing, so a second phase without improvement
can still reload the best model.

```bash
python -m unittest discover -s tests -v
```

These CPU tests check loss weighting, checkpoint retention and a final partial
gradient-accumulation window. They do not retrain the published model. Before a
new benchmark, record the dataset version, song-level split, seed, dependency
versions and checkpoint hash, then report validation and test results separately.
