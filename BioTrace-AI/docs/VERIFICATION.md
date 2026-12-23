# Verification report (updated 21 December 2026)

Environment: Linux, 2 CPU cores, no GPU, restricted internet access.

## Passed

| Check | Result |
|---|---|
| Automated tests | 144 of 144 passed (21 December), earlier 121 of 121 passed with current library versions (Python 3.12) and again with the oldest supported versions (Python 3.10) |
| PostgreSQL 16 | 6 API tests (lifecycle, reviews, discovery, clustering, analytics, failures) passed on a real server |
| Notebooks 00, 01, 02 | Executed from top to bottom on the synthetic fixture, outside Kaggle |
| Live server | `uvicorn` with the ESC-50 bundle analysed a real recording over HTTP |
| MegaDetector v5a | **Real weights**, MD5 equal to the published value. Found animals in 5 of 5 sample camera-trap images (a spot check, not an accuracy measurement) |
| DINOv2 loader | Same output as Meta's official code at 518 px and cosine similarity above 0.9999 at 224 px, using random weights |
| BEATs loader | Vendored official code, masking and pooling tested with a small random checkpoint |
| Fine-tuning path | Runs and reloads with random checkpoints; whether it helps is unknown |

## Not verified

- **Real BEATs, DINOv2 and Perch weights.** The download hosts were blocked here. The Perch adapter has not been run at all.
- **Live collection** from xeno-canto, iNaturalist, GBIF and LILA. Adapters were tested with responses shaped like the documented ones. Run `--estimate` first.
  The xeno-canto field names could not be checked against its own v3 documentation.
- **Any species-level accuracy.** No real species data set was available.
- **GPU behaviour**, including mixed precision, out-of-memory recovery and the two-GPU workers.
- **Kaggle, Windows and the Docker image.** The code avoids platform-specific paths, but has not been run there.
- **Fusion on real paired events.** Its weights are a heuristic until you have paired validation data.

## Benchmark on real sounds: ESC-50

This is real audio, but the classes are sound categories such as "dog" or "insects", **not species**. It uses **handcrafted features, not BEATs**, so it is a
baseline to beat. Twelve animal classes, 18 noise classes, official folds (1–3 train, 4 development, 5 test). Each row withholds other classes as unknown.

| Seed | Withheld test classes | Macro-F1 | mAP | Unknown AUROC, confidence only | Unknown AUROC, hybrid | Unknowns accepted as known, confidence only | Same, full policy | Unknowns flagged | Known flagged as unknown | Noise taken for animal |
|---|---|---|---|---|---|---|---|---|---|---|
| 42 | frog, pig | 0.82 | 0.81 | 0.90 | 0.85 | 21% | 11% | 29% | 8% | 14% |
| 1 | crow, hen | 0.68 | 0.68 | 0.76 | 0.80 | 62% | 32% | 21% | 3% | 6% |
| 2 | pig, rooster | 0.75 | 0.73 | 0.83 | 0.78 | 21% | 13% | 13% | 5% | 6% |
| 3 | cow, rooster | 0.74 | 0.67 | 0.70 | 0.70 | 41% | 29% | 11% | 5% | 12% |
| 4 | cow, insects | 0.70 | 0.66 | 0.93 | 0.67 | 6% | 3% | 3% | 11% | 11% |
| **Mean** | | **0.74** | **0.71** | **0.82** | **0.76** | **30%** | **18%** | **15%** | **6%** | **10%** |

What this shows:

- **With handcrafted features, the hybrid novelty score ranks unknowns worse than confidence alone** (mean AUROC 0.76 against 0.82). Distances in this
  feature space say little about classes. Do not claim that the hybrid method is better until the BEATs run shows it.
- The full decision policy still accepts fewer unknowns as known (18% against 30%), mainly by answering `AMBIGUOUS`. Only 15% of unknowns are actively flagged.
- Results depend heavily on which classes are withheld, so report several seeds.
- Seed 42 stress test, share of files whose top class is correct: clean 82%, noise at 10 dB 80%, noise at 0 dB 65%. In mixtures of two calls,
  47% of the classes were found, and both classes in 17% of mixtures.
- Clustering of withheld classes was weak (adjusted Rand index 0.08). Discovery needs a pretrained encoder.

Test results were seen once during development, before the model-selection rule, presence threshold, overlap augmentation and clustering were revised on
development data. Treat the numbers as a development benchmark, not as an untouched final test.

Reproduce (seed 42 is the default; change `project.seed` in `configs/base.yaml` for the others):

```powershell
python -m scripts.prepare_data --config configs/esc50_benchmark.yaml --esc50-benchmark path\to\ESC-50-master
python -m training.pipeline --config configs/esc50_benchmark.yaml
# with BEATs: add  --set audio.encoder=beats
```

## Accuracy upgrades added on 21 December

New in the code (all tested with randomly initialised weights in the official formats; real weights not yet run):
BioCLIP / BioCLIP 2 image encoders with a zero-shot species head, Perch v2 via ONNX (no TensorFlow), joined BEATs + Perch
embeddings, Mahalanobis and energy unknown scores with selection on development unknowns, class-balanced training with
label smoothing, mirror-image test-time averaging, camera-trap-style image augmentation, automatic exclusion of species with
fewer than 8 independent groups, per-species results and multi-seed evaluation (`scripts.multi_seed`).

ESC-50 rerun with the same five seeds (handcrafted features, so this tests the logic, not the encoders):

| Measure | Before | After |
|---|---|---|
| Known-class macro-F1 | 0.74 | 0.74 |
| Unknown AUROC, chosen method | 0.76 | 0.73 |
| Unknown AUROC, confidence only | 0.82 | 0.82 |
| Unknowns accepted as known | 18% | 16% |
| Known classes flagged as unknown | 6% | 4% |

The method chosen on two development species does not transfer reliably to two other test species, so do not claim a gain
in unknown detection until the pretrained-encoder run shows one. These test numbers were not used to change any setting.

## Synthetic fixture

The generated tones and shapes only prove that the software works. Every bundle, model card and API response built from them says so.
