# Data sources and validation

| Source | Access used | Needs | Notes |
|---|---|---|---|
| Organisers | local folder + CSV | – | Map column names in `configs/dataset_sources.yaml → organiser.columns` |
| Xeno-canto | API v3 `/api/3/recordings` | Free personal key in `XENO_CANTO_API_KEY` | Quality A/B only |
| iNaturalist | API v1 `/v1/observations` | – | Research Grade, wild, licensed photos. Provider guidance: about 1 request/s; media limits of 5 GB/h and 24 GB/day. We stay at 4 GB/h |
| GBIF | `/v1/species/match`, `/v1/occurrence/search` | – | Names and occurrences. Heavy use may be throttled |
| LILA BC | published label CSV + image URLs | `lila.enabled: true` | Downloads only datasets whose license you have listed. The label file is large |
| ESC-50 | GitHub archive (about 600 MB) | – | Noise classes, and animal sounds for presence training |

Profiles: `lightweight`, `standard`, `extended`. Their sizes are **limits, not promises**; real counts are in `collection_report.json`.
The Western Ghats species list is a starting point. Xeno-canto is dominated by birds and iNaturalist photos are not camera-trap frames, so expect little audio
for mammals and a domain gap for images. LILA has little Indian coverage.

## Rules worth knowing

- **Unknown is not bad.** A record is never rejected because it looks or sounds unusual. Unidentified recordings go to the `discovery` split.
- **Background species** named on a recording are masked, not treated as absent. Species that are *not* listed are weak negatives (weight 0.5).
- **No-derivatives licenses** (common on xeno-canto) are quarantined by default. Change `validation.no_derivatives_policy` only if your team accepts the terms.
- **Disputed xeno-canto identifications** are not marked in the fields this adapter reads. Add their numbers to `xeno_canto.exclude_ids` and use
  `manual_review_samples.csv`.
- **Sequence-level camera-trap labels** are quarantined from supervised training, because the animal may be missing from a given frame.
- **Audio and images are paired only by event.** They are never paired because they show the same species.
- GBIF republishes iNaturalist and xeno-canto records. Occurrences that match our own evaluation observations are removed from the ecological reference.

## Files written to `datasets/manifests/`

`validated_manifest.parquet`, `split_manifest.parquet`, `dataset_audit.json`, `dataset_quality_report.csv`, `rejected_samples.csv`,
`manual_review_samples.csv`, `dataset_provenance.json`, `taxonomy.json`, `gbif_occurrences.parquet`, `collection_report.json`.

## Splits

Files are grouped by event, parent recording, camera burst (30 minutes), exact and near duplicates, then split as groups. Ten percent of species become
development unknowns (used to set thresholds) and another ten percent final unknowns (used once, for the report). Automated assertions stop the run on leakage.
For a stricter camera-trap test set `splits.group_by_site: true`.

Sources: [iNaturalist API practices](https://www.inaturalist.org/pages/api+recommended+practices) · [GBIF API](https://techdocs.gbif.org/en/openapi/) ·
[LILA constants in the MegaDetector repository](https://github.com/agentmorris/MegaDetector) · [ESC-50](https://github.com/karolpiczak/ESC-50)
