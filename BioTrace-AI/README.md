# BioTrace AI

Multimodal open-set biodiversity intelligence for **Ooty Hacks 2026, Mission 02 – Beyond the Canopy**.

BioTrace AI analyses wildlife recordings, camera-trap images and ecological context. Each animal or sound gets one of four decisions:

| Decision | Meaning |
|---|---|
| `KNOWN_SPECIES` | Usable biological evidence, an accepted species match and low novelty |
| `POTENTIALLY_UNKNOWN` | Usable biological evidence, strong novelty and no accepted match: **a candidate for expert investigation** |
| `ENVIRONMENTAL_NOISE` | Supported non-biological evidence and weak biological presence |
| `AMBIGUOUS` | Poor quality, weak evidence or contradictory evidence |

The system never claims that a new species was discovered, and low confidence alone never produces `POTENTIALLY_UNKNOWN`.

## Ghost Population mission (bonus)

`population/` separates genuine species loss from changes in effort, firmware and conditions, quantifies uncertainty and plans
field verification. It runs offline in about 30 seconds: `python -m population.analysis`. Details: [docs/GHOST_POPULATION.md](docs/GHOST_POPULATION.md).

## Start here (Windows PowerShell)

Needs Python 3.10–3.13. Run everything from the repository folder.

```powershell
cd D:\Ooty_hacks\BioTrace-AI
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# GPU machines: install PyTorch first, with the command that https://pytorch.org/get-started/locally/ shows for your CUDA version.
# CPU machines: skip that step.
pip install -r requirements-dev.txt -r requirements-vision.txt

python -m scripts.smoke_test        # about a minute, no downloads: synthetic data through training, export and the API
python -m pytest                    # full test suite
```

Try the API with the synthetic model (its outputs have no biological meaning):

```powershell
python -m scripts.make_synthetic_fixture
python -m training.pipeline --config configs/fixture.yaml
$env:BIOTRACE_BUNDLE = "outputs/fixture/biotrace_bundle.zip"
uvicorn backend.main:app --port 8000
```

Open http://127.0.0.1:8000/docs for Swagger.

## From real data to a running backend

```powershell
# 1. Pretrained weights: downloads DINOv2 and MegaDetector, and explains the manual BEATs download
python -m scripts.download_weights
python -m scripts.download_weights --import-file beats_iter3_plus_as2m="$HOME\Downloads\BEATs_iter3_plus_AS2M.pt"
python -m scripts.verify_weights --load

# 2. Data. The organisers' dataset comes first when it is available
python -m scripts.prepare_data --organiser D:\path\to\organiser_data --metadata metadata.csv
#    otherwise the public sources (xeno-canto needs a free personal key)
$env:XENO_CANTO_API_KEY = "<your key>"
python -m scripts.download_datasets --profile lightweight --estimate
python -m scripts.download_datasets --profile lightweight --max-gb 8 --max-minutes 120

# 3. Train, evaluate, export -> outputs\biotrace_bundle.zip, metrics.json, model_card.md
python -m training.pipeline --config configs/local.yaml

# 4. Serve
python -m scripts.verify_bundle outputs\biotrace_bundle.zip --load
Copy-Item .env.example .env
uvicorn backend.main:app --port 8000
```

Training on Kaggle: [docs/KAGGLE.md](docs/KAGGLE.md). Copy the resulting `biotrace_bundle.zip` to `outputs\` and continue at step 4.

**No weights yet?** `configs/lightweight.yaml` uses handcrafted features and whole-frame images. It is a separate, clearly reported configuration, and is
clearly weaker. Nothing switches to it silently.

| Setting | How |
|---|---|
| GPU or CPU | `--set runtime.device=cuda` (or `cpu`); `auto` by default |
| RTX 4090 | `--set runtime.initial_batch_size=128`; the batch halves automatically if memory runs out |
| Two GPUs | Automatic: audio and images are embedded in parallel, one GPU each. VRAM is not pooled |
| Partial fine-tuning | `--set training.finetune_encoder=true`; kept only if validation improves |
| Biology-specific encoders | `--config configs/kaggle_bio.yaml` (BEATs + Perch v2 ONNX joined, BioCLIP 2 with zero-shot) |
| Repeat over several held-out species sets | `python -m scripts.multi_seed --config configs/kaggle.yaml --seeds 42 1 2` |
| PostgreSQL | `pip install -r requirements-postgres.txt`, then set `BIOTRACE_DATABASE_URL` |
| Docker | `docker compose up --build` with `POSTGRES_PASSWORD` set |

## How it works

```
media + context -> validation (license, integrity, labels, duplicates) -> leakage-free splits
audio  -> 5 s windows -> BEATs          -> species (multilabel) | biological presence | noise classes
images -> MegaDetector -> animal crops  -> DINOv2 -> species
both   -> calibrated confidence + prototype distance + KNN distance -> novelty -> four-way decision per subject
       -> quality-aware fusion (only for linked events and shared labels; conflicts are kept)
       -> ecological plausibility (supporting evidence, never a veto)
       -> HDBSCAN clusters of unfamiliar patterns -> Discovery Priority Score -> evidence-based explanation -> REST API
```

| Problem statement | Where |
|---|---|
| A. Preprocessing and integration | `data_collection/`, `data_validation/`, `preprocessing/` |
| B. Acoustic and visual recognition, overlaps, several animals, noise, poor quality | `intelligence/audio_*`, `visual_*`, `biological_detector.py`, `noise_detector.py` |
| C. Multimodal intelligence, conflicts, missing modalities, plausibility | `intelligence/fusion.py`, `ecological_engine.py` |
| D. Self-supervised representations and pattern discovery | pretrained encoders, `intelligence/clustering.py` (including an artefact-risk flag) |
| E. Open-set recognition | `intelligence/open_set.py`, `training/calibrate.py` |
| F. Ecology, explanations, priorities | `ecological_engine.py`, `explainability.py`, `priority.py` |
| 5. Dashboard | Backend contract ready: [docs/API.md](docs/API.md). The frontend is not part of this repository |

Notebooks, command line and API all call the same `InferenceEngine`. Model settings travel inside the bundle, and a bundle refuses to run with a different
encoder than it was trained with.

**Discovery Priority Score** = 100 × (0.35 novelty + 0.25 recurrence + 0.20 signal quality + 0.10 multimodal corroboration + 0.10 ecological unusualness).
Weights are renormalised when evidence is missing. Recurrence counts independent events, so re-uploading a file does not raise it. The score ranks follow-up
work; it is not a probability of a new species.

## What has and has not been verified

Read [docs/VERIFICATION.md](docs/VERIFICATION.md) before quoting any number. In short: the software is tested end to end, and the acoustic pipeline has a
benchmark on real ESC-50 sounds. **No model has been trained on real species data yet, and the real BEATs and DINOv2 weights have not been run.**

## Layout

`configs/` settings · `population/` Ghost Population mission · `common/` shared utilities · `data_collection/` · `data_validation/` · `preprocessing/` · `intelligence/` models and inference ·
`training/` · `backend/` API · `notebooks/` Kaggle · `scripts/` command line · `tests/` · `docs/`

`common/`, `scripts/prepare_data.py`, `scripts/predict.py` and `training/pipeline.py` were added to the requested structure, so that configuration, hashing and
orchestration exist only once.

Differences from the original brief: SHAP values come from CatBoost's built-in exact TreeSHAP; visual attribution uses model-agnostic occlusion rather than
Captum; nearest-neighbour search is exact NumPy, because the reference bank is too small to benefit from FAISS.

## Licenses

BEATs model code is vendored under Microsoft's MIT license (`intelligence/third_party/beats`). ESC-50 is CC BY-NC and many recordings and photos are
non-commercial too, so check `dataset_provenance.json` before any commercial use.
