# BioTrace AI: frontend handover

BioTrace AI analyses wildlife **recordings** (bird and mammal calls) and **photos** from the Western Ghats. For every animal
it finds, it returns one of four decisions, with the evidence and the reasons:

| Decision | Meaning | Suggested colour |
|---|---|---|
| `KNOWN_SPECIES` | One of the trained species (12 by call, 24 by photo) | green |
| `POTENTIALLY_UNKNOWN` | An animal that matches none of them: a **candidate for expert review, never a "new species"** | orange |
| `AMBIGUOUS` | The system declined to decide; send to review | grey |
| `ENVIRONMENTAL_NOISE` | Rain, wind, engines, chainsaws… no animal | blue |

A second part, **Ghost Population**, separates real species loss from survey artefacts at 60 survey sites and plans a 30-unit field
verification. It needs no model and runs from the mission CSVs.

The backend is finished and tested (151 automated tests; live check with the real model and real files: all passed). **Build the
frontend against the API only. Do not change backend code, model files or thresholds**: every number the UI shows must come from the API.

## What is in this pack

| Folder | Contents |
|---|---|
| `BioTrace-AI/` | Backend source (FastAPI), configs, tests, `docs/API.md`, `docs/openapi.json` (the full contract), `docs/examples/` |
| `model/biotrace_bundle.zip` | The trained model (run `4703a5783842`): BEATs + Perch v2 for calls, BioCLIP 2 for photos, MegaDetector v5a for animal boxes |
| `results/` | Held-out test results for a "Model performance" page: `model_performance.json` (everything in one file), CSVs, figures, Ghost Population outputs |
| `demo_media/` | 24 real held-out test files (calls, photos, noise) with credits and the decision this model gave each one in testing (`EXPECTED_RESULTS.csv`): upload them to check that the UI shows exactly the same result |

## 1 · Run the backend

Python 3.12. A GPU is optional (CPU works; uploads just take longer).

```powershell
cd BioTrace-AI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-vision.txt
```

**Model weights** go in `BioTrace-AI\pretrained_weights\`. Three download automatically (internet needed once):

```powershell
python -m scripts.download_weights --config configs/local.yaml --only perch_v2_onnx bioclip2 megadetector_v5a
```

The fourth, `BEATs_iter3_plus_AS2M.pt`, is not downloadable by script (Microsoft OneDrive). Ask the project owner for the file and import it:

```powershell
python -m scripts.download_weights --import-file beats_iter3_plus_as2m=C:\path\to\BEATs_iter3_plus_AS2M.pt
```

Check that the model and weights match (the backend refuses weights whose checksums differ from the ones the model was trained with):

```powershell
python -m scripts.verify_bundle ..\model\biotrace_bundle.zip --load
```

Start the server, allowing your dev server's origin:

```powershell
$env:BIOTRACE_BUNDLE = "..\model\biotrace_bundle.zip"
$env:BIOTRACE_CORS_ORIGINS = "http://localhost:5173,http://localhost:3000"
uvicorn backend.main:app --port 8000
```

Open http://127.0.0.1:8000/docs to try every endpoint. `GET /ready` says whether the model is loaded and, if not, why.
**Without the weights** the server still starts: `/ready` returns 503 with the reason, and all Ghost Population endpoints work.

Docker alternative: set `POSTGRES_PASSWORD`, put the bundle at `outputs/biotrace_bundle.zip` and the weights in `pretrained_weights/`, then `docker compose up`.

## 2 · Screens and the endpoints behind them

Full details: `BioTrace-AI/docs/API.md` and `openapi.json` (generate a typed client from it if you like).

**Upload and analyse** (the live demo)
1. `POST /v1/observations` (multipart): `audio` (one WAV/FLAC/MP3/OGG) and/or `images` (repeat for several JPG/PNG), optional
   `metadata` (JSON string: latitude, longitude, timestamp, habitat, season…), `association` (`unverified` by default).
   Returns `202 {observation_id, job_id}`.
2. Poll `GET /v1/jobs/{job_id}` every 0.5–1 s until `status` is `completed` or `failed`. Show progress; on GPU a call takes about
   2 s and a photo about 0.4 s, on CPU several times longer.
3. `GET /v1/observations/{observation_id}` gives the full result.

**Result view**, per entry of `decisions` (one file can contain several animals):
- decision badge; `species_name` (only for `KNOWN_SPECIES`); otherwise `closest_species_name` labelled **"closest known species"**,
  never as an identification
- `confidence`, `novelty`, `biological_presence`, `noise_score` as bars (0–1); `null` means "not assessed", not zero
- `explanation.headline`, `explanation.decision_reasons` (list), `supporting_evidence`, `contrary_evidence`, `missing_evidence`,
  and `explanation.caution` with every `POTENTIALLY_UNKNOWN`
- `top_species` (ranked alternatives), `nearest_references` (most similar training examples)
- photos: draw `bounding_box` `[x, y, width, height]` (0–1) on the image; heatmap from
  `GET /v1/observations/{id}/units/{unit_id}/attribution.png`
- calls: spectrogram from `media[].spectrogram_url`; `intervals` (seconds) mark where the animal was heard; audio player from `media[].url`
- `ecology` (habitat context, shown as supporting evidence only), `warnings`, and the model's `limitations`
- experts can add a verdict with `POST /v1/observations/{id}/reviews`; it never changes the model output

The result for a whole file, as used in testing and in `demo_media/EXPECTED_RESULTS.csv`: the `KNOWN_SPECIES` entry with the highest
`confidence` if there is one, otherwise the entry with the highest `novelty`. (The top-level `decision` of an observation is the most
actionable one, which can differ when a file holds several animals.)

**Discovery**: `GET /v1/clusters`, `/v1/clusters/{id}` (unfamiliar patterns with 2-D coordinates for a scatter plot),
`GET /v1/investigations` (ranked review queue; filters `band`, `decision` (default `POTENTIALLY_UNKNOWN`), `reviewed`). Call them "candidate groups for review".

**Overview / analytics**: `GET /v1/analytics/summary`, `/species-distribution`, `/geographic` (map; coordinates rounded to about 1 km),
`GET /v1/species` (what the model knows), `GET /v1/models/current` (version, encoders, thresholds, limitations).

**Ghost Population**: run once with `POST /v1/population/run` (about a minute), then:
- regional chart from `/v1/population/regions`: raw vs corrected occupancy over 4 waves with the 90% band and the verdict
- species table from `/v1/population/species-trends` (filters `region`, `verdict`)
- presence heat map from `/v1/population/presence` (site × species × wave probabilities, paged)
- field plan from `/v1/population/verification-plan`; let the user change `budget` and `min_per_region` and re-query (live re-optimisation;
  422 means the request is impossible: show the message)
- site detail page from `/v1/population/sites/{site_id}`; validation and diagnostics pages from `/validation`, `/diagnostics`, `/data-quality`

**Model performance**: read `results/model_performance.json` (held-out test results; every number there comes from the run's own
`metrics.json`). Key figures: calls 94% accuracy (12 species), photos 98% (24 species), withheld species flagged as potentially unknown
62% (calls) and 60% (photos).

## 3 · Rules the UI must keep

- Never call `POTENTIALLY_UNKNOWN` a "new species" or "discovery"; it is a candidate for expert investigation.
- Never invent, round up or smooth numbers; show what the API returns.
- Errors are always `{"error": {"code", "message", "details"}}`; show `message`.
- Credit media: recordings from xeno-canto and photos from iNaturalist carry their creator and licence (see `demo_media/EXPECTED_RESULTS.csv`).
- The model was trained on iNaturalist photos and xeno-canto recordings, not on camera-trap frames; say so on the about page.
- Set `BIOTRACE_API_KEY` before putting the server online; write endpoints then need the `X-API-Key` header.

## 4 · Handing the frontend back

Keep it as a separate folder (for example `frontend/`) that talks to the API at a configurable base URL (`VITE_API_URL` or similar).
Send back the folder with its build command. Hosting the backend and frontend together comes next.
