# BioTrace AI model card

Model version `4703a5783842`, created 2026-12-23T07:18:30+00:00.

## Intended use

Decision support that helps experts triage wildlife recordings and camera-trap images. `POTENTIALLY_UNKNOWN` marks a candidate for investigation. It never establishes a new species.

## Data

- esc-50 (audio): 1192 files
- inaturalist (image): 2985 files
- xeno-canto (audio): 547 files

Splits (files): train 2421, test 650, excluded 641, validation 559, calibration 386, unknown_dev 380, unknown_test 328

## Results on held-out data

### Audio

Encoder `beats-iter3plus+perch-v2-onnx`, head `mlp_balanced`.

| Measure | Value |
|---|---|
| Known-species macro-F1 (n=67) | 0.946 [0.884, 0.991] |
| Known-species accuracy | 0.940 |
| Unknown AUROC, hybrid | 0.917 |
| Unknown AUROC, confidence only | 0.857 |
| Unknown false acceptance rate | 0.241 |
| Known-species rejection rate | 0.075 |
| False biological detection rate | 0.014 |
| Expected calibration error | 0.026 |

### Image

Encoder `bioclip2`, head `logistic_regression`.

| Measure | Value |
|---|---|
| Known-species macro-F1 (n=344) | 0.977 [0.957, 0.99] |
| Known-species accuracy | 0.977 |
| Unknown AUROC, hybrid | 0.968 |
| Unknown AUROC, confidence only | 0.944 |
| Unknown false acceptance rate | 0.244 |
| Known-species rejection rate | 0.029 |
| False biological detection rate | n/a |
| Expected calibration error | 0.009 |

## Fusion

Evaluated on paired events: False. only 0 verified audio-image events in the evaluation data; none were constructed artificially Fusion weights are a heuristic (quality x development reliability) and are not validated on paired data.

## Ecology

CatBoost model used: True. 

## Limitations

- Withheld species were excluded from project training, but pretrained encoders may have seen them.
- Wildlife and noise recordings come from different collections, so presence detection can partly learn recording style.
- Xeno-canto lists only some background species. Unlisted species are weak negatives.
- Few withheld species means unknown-detection estimates vary strongly with the species chosen.
- Occurrence records reflect observer effort. A missing record is not evidence of absence.
- Scores are calibrated for data resembling the calibration split, and will drift at new sites.
