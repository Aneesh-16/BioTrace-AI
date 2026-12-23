# Ghost Population: corrected biodiversity trends

Generated 2026-12-23T05:02:22+00:00 from `/home/claude/BioTrace-AI/datasets/ghost_population`.

## Validation on CAL sites (out-of-fold)

| Method | Mean AUC | Mean Brier | Loss precision | Loss recall | Regional change error | Species-region change error |
|---|---|---|---|---|---|---|
| full model | 0.976 | 0.056 | 0.807 | 0.721 | 0.009 | 0.044 |
| raw detections | n/a | 0.257 | 0.359 | 0.459 | 0.065 | 0.145 |
| flag only (no scores) | 0.975 | 0.059 | 0.822 | 0.721 | 0.007 | 0.045 |
| no firmware correction | 0.973 | 0.062 | 0.819 | 0.631 | 0.047 | 0.071 |
| no effort correction | 0.974 | 0.059 | 0.777 | 0.770 | 0.039 | 0.062 |
| static (no wave-to-wave model) | 0.953 | 0.081 | 0.632 | 0.844 | 0.020 | 0.065 |

## BLIND regions

| Region | Raw change | Corrected change (90% interval) | P(decline) | Verdict |
|---|---|---|---|---|
| CENTRAL | -0.060 | -0.142 (-0.180 to -0.100) | 1.00 | genuine decline, understated by raw detections |
| NORTH | -0.165 | -0.106 (-0.150 to -0.060) | 1.00 | genuine decline |
| SOUTH | +0.115 | -0.045 (-0.080 to -0.010) | 0.97 | misleading increase |
| ALL | -0.037 | -0.098 (-0.123 to -0.073) | 1.00 | genuine decline |

## Species and regions needing attention

- CENTRAL SP01 (canopy_bird, weight 3): raw -0.30, corrected -0.49 [-0.65, -0.35] -> **genuine decline, understated by raw detections**
- SOUTH SP03 (amphibian, weight 2): raw -0.20, corrected -0.38 [-0.50, -0.25] -> **genuine decline, understated by raw detections**
- CENTRAL SP03 (amphibian, weight 2): raw -0.40, corrected -0.37 [-0.50, -0.20] -> **genuine decline**
- NORTH SP03 (amphibian, weight 2): raw -0.30, corrected -0.36 [-0.50, -0.20] -> **genuine decline**
- NORTH SP01 (canopy_bird, weight 3): raw -0.35, corrected -0.35 [-0.50, -0.20] -> **genuine decline**
- CENTRAL SP07 (ground_mammal, weight 4): raw -0.10, corrected -0.32 [-0.45, -0.15] -> **genuine decline, understated by raw detections**
- SOUTH SP01 (canopy_bird, weight 3): raw +0.05, corrected -0.23 [-0.35, -0.10] -> **genuine decline hidden in raw detections**
- NORTH SP05 (understory_bird, weight 2): raw -0.30, corrected -0.22 [-0.30, -0.10] -> **genuine decline**
- CENTRAL SP05 (understory_bird, weight 2): raw +0.05, corrected -0.13 [-0.20, -0.05] -> **genuine decline hidden in raw detections**
- NORTH SP09 (nocturnal_mammal, weight 3): raw -0.25, corrected -0.12 [-0.25, +0.00] -> **misleading decline**
- SOUTH SP08 (amphibian, weight 2): raw +0.05, corrected -0.12 [-0.20, +0.00] -> **genuine decline hidden in raw detections**
- NORTH SP07 (ground_mammal, weight 4): raw -0.25, corrected -0.11 [-0.25, +0.05] -> **misleading decline**
- CENTRAL SP06 (canopy_bird, weight 1): raw +0.05, corrected -0.09 [-0.15, +0.00] -> **genuine decline hidden in raw detections**
- SOUTH SP05 (understory_bird, weight 2): raw +0.20, corrected -0.07 [-0.15, +0.00] -> **misleading increase**
- SOUTH SP07 (ground_mammal, weight 4): raw +0.25, corrected -0.05 [-0.15, +0.05] -> **misleading increase**
- NORTH SP02 (ground_mammal, weight 1): raw -0.20, corrected -0.03 [-0.20, +0.10] -> **misleading decline**
- NORTH SP06 (canopy_bird, weight 1): raw +0.10, corrected -0.01 [-0.15, +0.15] -> **misleading increase**
- NORTH SP08 (amphibian, weight 2): raw -0.15, corrected -0.00 [-0.15, +0.10] -> **misleading decline**
- SOUTH SP09 (nocturnal_mammal, weight 3): raw +0.35, corrected +0.07 [-0.05, +0.20] -> **misleading increase**
- SOUTH SP10 (understory_bird, weight 1): raw +0.05, corrected +0.09 [+0.05, +0.10] -> **genuine increase**
- SOUTH SP04 (nocturnal_mammal, weight 4): raw +0.35, corrected +0.18 [+0.05, +0.35] -> **genuine increase, exaggerated by raw detections**

## Field verification plan

Budget 30 units, 30.0 used, 18 sites (CENTRAL 7, NORTH 6, SOUTH 5). Captures 38% of total verification value (greedy best-ratio choice: 38%).

| Site | Region | Cost | Value | Likely losses | Main species at risk |
|---|---|---|---|---|---|
| SITE-100 | CENTRAL | 4.0 | 9.10 | 5 | SP07, SP09, SP01 |
| SITE-015 | NORTH | 2.0 | 7.53 | 4 | SP04, SP05, SP03 |
| SITE-113 | CENTRAL | 3.0 | 7.19 | 3 | SP07, SP01, SP05 |
| SITE-073 | CENTRAL | 3.0 | 6.83 | 4 | SP04, SP09, SP01 |
| SITE-031 | SOUTH | 2.0 | 6.56 | 5 | SP07, SP05, SP08 |
| SITE-062 | NORTH | 1.0 | 6.53 | 3 | SP07, SP05, SP03 |
| SITE-047 | NORTH | 2.0 | 6.04 | 3 | SP07, SP01, SP03 |
| SITE-114 | NORTH | 1.0 | 5.85 | 3 | SP01, SP05, SP03 |
| SITE-039 | NORTH | 2.0 | 5.85 | 2 | SP01, SP03, SP08 |
| SITE-041 | CENTRAL | 1.0 | 5.65 | 4 | SP07, SP09, SP03 |
| SITE-040 | CENTRAL | 1.0 | 5.63 | 5 | SP09, SP05, SP08 |
| SITE-001 | CENTRAL | 2.0 | 5.16 | 3 | SP07, SP01, SP03 |
| SITE-088 | SOUTH | 1.0 | 5.12 | 3 | SP01, SP03, SP08 |
| SITE-009 | SOUTH | 1.0 | 4.90 | 3 | SP09, SP07, SP03 |
| SITE-099 | SOUTH | 1.0 | 4.45 | 2 | SP07, SP04, SP06 |
| SITE-074 | CENTRAL | 1.0 | 4.33 | 3 | SP01, SP05, SP06 |
| SITE-096 | SOUTH | 1.0 | 3.59 | 2 | SP07, SP03 |
| SITE-004 | NORTH | 1.0 | 3.47 | 1 | SP01, SP10 |

## Robustness

Verdicts were recomputed under 9 alternative settings (bootstrap seed 7; bootstrap seed 99; regularisation C=0.1; regularisation C=2; flag only (no scores); smaller decline size (0.030); larger decline size (0.080); smaller misleading bias (0.048); larger misleading bias (0.120)).
Share of flagged species whose verdict holds in at least 80% of settings: 90%.

| Region | Verdict | Agreement | Corrected change range |
|---|---|---|---|
| CENTRAL | genuine decline, understated by raw detections | 100% | -0.146 to -0.124 |
| NORTH | genuine decline | 100% | -0.107 to -0.102 |
| SOUTH | misleading increase | 78% | -0.047 to -0.041 |
| ALL | genuine decline | 100% | -0.099 to -0.090 |

## Notes

- Probabilities on BLIND sites come from a model fitted only on CAL sites; BLIND truth is never used.
- Intervals combine state uncertainty and parameter uncertainty (bootstrap over CAL sites).
- A missing detection is not treated as absence: every survey contributes a likelihood ratio given its conditions.
