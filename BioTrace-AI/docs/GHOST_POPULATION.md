# Ghost Population mission: sampling-bias correction

> Discover what is truly disappearing, not merely what is no longer being detected.

## Run it

```powershell
# copy the six mission CSV files to datasets\ghost_population\ (already there in this repository), then
python -m population.analysis                     # about 30 s on a laptop CPU, fully offline
python -m population.analysis --budget 30 --bootstrap 100
```

Results go to `outputs\population\`; `population_report.md` is the human summary. On Kaggle use `notebooks/03_ghost_population.ipynb`.
Through the API: `POST /v1/population/run`, then the `/v1/population/*` endpoints (no model bundle needed).

## Method

1. **Cleaning** (`population/cleaning.py`): 34 kinds of defects are repaired and logged (IDs with spaces or lower case, waves as `w1`,
   scores as percentages, `true`/`false` flags, sentinels −0.25 and 1.27, event count −1, negative or impossible active minutes,
   duplicate and conflicting rows). Nothing is invented: unusable values become missing and are handled by the model.
2. **Detection model**: for every survey, P(detector output | species present) and P(detector output | absent) are learned on CAL
   sites. Covariates: effort (active/scheduled minutes), noise, rain, obstruction, modality, firmware, time of day by guild and species
   suitability. False positives are modelled explicitly, so a firmware that raises false alarms cannot create species.
   A survey with low effort contributes little evidence either way, so missing detections are not mistaken for absence.
3. **Occupancy dynamics**: a hidden Markov model over waves. Initial occupancy, persistence and colonisation depend on habitat
   (canopy, fragmentation, disturbance, water, elevation, isolation) and its change. Forward-backward gives P(present) for every site,
   species and wave; P(loss) (present early, absent at the end) is computed exactly.
4. **Uncertainty**: bootstrap refits over CAL sites (parameter uncertainty) × posterior path draws (state uncertainty) give 90% intervals
   for every regional and species trend.
5. **Verdicts**: genuine decline / increase, misleading increase / decline, declines hidden or understated by raw detections.
   Thresholds are in `configs/population.yaml`.
6. **Field verification**: exact integer optimisation over BLIND sites. Value = conservation-weighted uncertainty about losses
   + 0.5 × conservation-weighted expected losses; constraints: budget 30, at least 2 sites per region.

## Validation (out-of-fold on CAL sites, grouped by site)

See `/v1/population/validation` or the report. Each correction is removed in turn to show what it contributes; the raw "any detection"
rule is the baseline. BLIND truth is never available to the code.

## Robustness

`population_report.md` recomputes every verdict under nine alternative settings: two other bootstrap seeds, regularisation
C = 0.1 and 2, a flag-only observation model, and smaller or larger verdict thresholds. All four regional verdicts hold in
89-100% of settings; species with lower agreement are listed with the settings that disagree.

Checks that did not change the model: regularisation strength barely matters (CAL Brier 0.056-0.057 for C from 0.05 to 2),
and event counts carry almost no information (mean 3.6 events per detection when the species is absent, 3.9 when present),
so they are not used.

## Limitations

- CAL sites train everything, so conclusions for BLIND sites assume they behave like CAL sites.
- The verdict thresholds and the verification value formula are choices; both are configurable and reported.
- Habitat change is treated as known; its measurement error is not modelled.
