# API guide for the frontend

Run the server and open `/docs`. The contract is in [openapi.json](openapi.json). In [examples/](examples), the `population_*` files are real
responses on the Ghost Population mission data; the other files show the response shapes from the **synthetic test model**, so their species
and numbers have no biological meaning. `python -m scripts.check_backend_live ... --save-examples <folder>` saves the same responses from the real model.

## Flow

```
POST /v1/observations            -> 202 {observation_id, job_id}
GET  /v1/jobs/{job_id}           -> poll until status is completed or failed
GET  /v1/observations/{id}       -> full result
```

```powershell
curl.exe -F "audio=@call.wav" -F "images=@frame1.jpg" -F "association=verified_event" `
  -F "metadata={\`"latitude\`":11.41,\`"longitude\`":76.70,\`"timestamp\`":\`"2026-12-19T06:10:00+05:30\`"}" http://127.0.0.1:8000/v1/observations
```

| Form field | Notes |
|---|---|
| `audio` | One WAV, FLAC, MP3 or OGG |
| `images` | Repeat the field for several JPG or PNG files |
| `metadata` | JSON: `timestamp`, `latitude`, `longitude`, `elevation`, `temperature`, `humidity`, `habitat`, `season`, `site_id`, `sensor_id`. All optional |
| `association` | `verified_event` (same event), `spatiotemporal` (same place and time) or `unverified` (default). Fusion needs one of the first two |
| `event_id` | Shared by recordings of one event, so that they count once |

## Endpoints

| Endpoint | Use in the dashboard |
|---|---|
| `GET /health`, `GET /ready` | Status. `/ready` returns 503 with a reason when no model is loaded |
| `GET /v1/media/{id}`, `/v1/media/{id}/spectrogram` | Player, image viewer, spectrogram PNG |
| `GET /v1/species` | Species the model knows |
| `GET /v1/clusters`, `GET /v1/clusters/{id}`, `POST /v1/clusters/rebuild` | Unfamiliar patterns with 2-D coordinates and linked clusters |
| `GET /v1/investigations` | Ranked queue; filters `band`, `decision`, `reviewed` |
| `GET /v1/analytics/summary`, `/species-distribution`, `/geographic` | Tiles, charts, map |
| `POST /v1/observations/{id}/reviews` | Expert verdict; never alters model output |
| `GET /v1/models/current` | Version, encoders, thresholds, limitations |
| `GET /v1/observations/{id}/units/{unit_id}/attribution` (`.png`) | Image explanation: which parts of the animal crop drove the decision (JSON grid or PNG overlay). Audio units return 422 `NOT_IMAGE` |

## Ghost Population endpoints (no model bundle needed)

```
POST /v1/population/run   {"bootstrap": 40}   -> 202 {job_id}; poll GET /v1/jobs/{job_id}, about a minute
```

| Endpoint | Use in the dashboard |
|---|---|
| `GET /v1/population/status` | Data files present, whether results exist |
| `GET /v1/population/summary` | Everything in one call: data, regions, plan, validation |
| `GET /v1/population/regions` | Raw vs corrected occupancy per wave with 90% intervals and the verdict per region |
| `GET /v1/population/species-trends?region=&verdict=` | Species × region trends, P(decline), verdict |
| `GET /v1/population/presence?split=BLIND&site_id=&species_id=&limit=&offset=` | Probability of presence per site, species and wave (paged) |
| `GET /v1/population/sites/{site_id}` | One site: presence, losses, cost |
| `GET /v1/population/verification-plan?budget=&min_per_region=` | Field plan; with parameters it re-optimises live (422 if impossible) |
| `GET /v1/population/region-priorities`, `/validation`, `/diagnostics`, `/data-quality` | Priorities, held-out CAL checks, detection diagnostics by wave, data-cleaning log |
| `GET /v1/population/report`, `/chart` | Markdown report, PNG chart |

## Display rules

- Show every entry of `decisions`; one file can hold several animals. `decision` at the top level is only the most actionable one.
- `bounding_box` is `[x, y, width, height]` from 0 to 1. `intervals` are seconds.
- `species_id` is set only for `KNOWN_SPECIES`. For other decisions, label `closest_species_name` as "closest known species", never as an identification.
- Show `explanation.caution` with every `POTENTIALLY_UNKNOWN`, and `priority.note` next to priority scores.
- `null` means "not assessed", not zero.
- Show `warnings` and the model's `limitations`.
- Species charts reflect recording effort, not abundance.

Errors always look like `{"error": {"code", "message", "details"}}`.

## Security

Set `BIOTRACE_API_KEY` before exposing the server: write endpoints then need `X-API-Key`. Read endpoints stay open, so put the server behind your own
authentication if recordings are private. Map coordinates are rounded to two decimals (about 1 km) to protect sensitive species; the observation endpoint returns
exact coordinates.
