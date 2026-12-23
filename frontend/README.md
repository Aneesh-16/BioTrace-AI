# BioTrace AI Field Studio

A light-themed, responsive biodiversity research dashboard for QuadraCode and Ooty Hacks Mission 02. Designed for the exact API contracts in the supplied BioTrace frontend handoff. It uses semantic HTML, CSS, JavaScript ES modules, locally bundled open-source fonts and the supplied real field media. No external frontend packages, CDNs, build downloads or model inference libraries are needed.

## Run the frontend

Install Node.js 20+ (Node 24 was used for checks). Extract this ZIP so there is a separate `frontend` folder alongside the existing backend project.

Windows PowerShell:

```powershell
cd frontend
npm run dev
```

Open http://localhost:5173. There is no npm install step because the frontend has no external dependencies.

To build and serve the production static directory:

```powershell
npm run build
npm run preview
```

The static output is `dist/`. Serve the folder through HTTP rather than opening index.html directly. Hash routing needs no server-side rewrites. The bundled Node server supports byte-range requests for audio. To use another port: `npm run dev -- --port 3000`.

## Connect the backend

No backend source, model file or threshold has been modified. Use the original BioTrace_frontend_handoff.zip and its FRONTEND_HANDOFF.md to install Python 3.12, dependencies and compatible pretrained weights.

In a separate PowerShell window, from the original handoff's BioTrace-AI folder, with its Python environment activated:

```powershell
$env:BIOTRACE_BUNDLE = "..\model\biotrace_bundle.zip"
$env:BIOTRACE_CORS_ORIGINS = "http://localhost:5173,http://localhost:3000"
uvicorn backend.main:app --port 8000
```

Open http://localhost:8000/docs and http://localhost:8000/ready. The actual trained run requires the BEATs, Perch, BioCLIP 2 and MegaDetector checkpoints matching its bundle. The handoff specifically notes that the BEATs checkpoint must be manually imported from the project owner's copy. If the model is not ready, the population endpoints may still operate.

In Field Studio select **Connection & settings**. Enter the API base URL (default `http://localhost:8000`) and optional API key, then choose **Connect to API**. Use the exact frontend origin in the backend CORS settings. Keys are tab-session scoped; do not enter a production key into an untrusted frontend. If hosting remotely, configure HTTPS and restricted CORS and set an API key as directed by the original handoff.

The frontend uses only documented routes and attaches X-API-Key when configured.

## Modes and screens

| Screen | Saved results mode | Connected API mode |
| --- | --- | --- |
| Overview | Actual held-out metrics, sample library and population chart | Live summary, geographic coordinate plot and species counts; supplied field examples remain identified |
| Observation lab | 24 real held-out examples with supplied CSV outcomes and credits | Multipart media upload, metadata, job polling, per-unit decisions, boxes, spectrograms, attribution, ecological evidence, review submission |
| Discovery & review | Actual withheld-species clustering evaluation and recorded unfamiliar samples | Candidate groups, member scatterplot, review filters, ranked investigations, rebuild job |
| Ghost Population | Regional occupancy curves and 90% intervals, species-level trends, presence matrix, validation, diagnostics, cleaning audit | Run analysis, query live results, inspect sites |
| Field verification | Supplied 30-unit plan, site details, CSV export | Live budget/minimum-site re-optimization and error handling |
| Species atlas | Reference taxa and reported per-species F1 from supplied evaluation | Search/filter currently available reference species |
| Model performance | Actual supplied run 4703a5783842 evaluation, model limitations and classifier comparisons | Same historical held-out report (not falsely labeled as a new/live evaluation) |
| Connection & settings | Base URL and mode controls | Health, readiness, selected model info and thresholds |

Saved results mode does not simulate new classifications. Its 24 media files and outcomes are supplied in demo_media/EXPECTED_RESULTS.csv. The recorded outcome may differ from the ground truth, and both are accessible. The image and audio credits and media licenses are visible in the individual evidence dialogs; noncommercial media licenses must be respected. The chart data and field plan come from the supplied results/model_performance.json and ghost_population CSVs. Coordinates exposed by the live backend are privacy-rounded. The geographic plot is a coordinate scatter rather than a map with invented boundaries.

Source and license information for the dashboard hero is displayed beneath the image. The fonts are bundled with their OFL license copies. The backend's example response files under tests/fixtures are used only for contract tests and are never loaded by the production app.

## Demo sequence

1. Open **Overview** to show measured held-out accuracy and the South region's apparent increase versus declining corrected occupancy.
2. Go to **Observation lab** and inspect a known image, an unfamiliar candidate and a background noise recording. Connect the ready backend, choose Use this sample in analysis, and run actual inference.
3. Inspect confidence, novelty, evidence intervals, bounding boxes and explanations. For uncertain evidence, show the closest known species alongside the candidate decision.
4. Open **Ghost Population**, compare each region and switch to the presence probability matrix.
5. Open **Field verification**. In live mode, modify the budget and minimum site count to demonstrate a new optimized field plan.
6. Finish with **Model performance** and limitations.

## Validation

```powershell
npm test
npm run build
```

The tests verify data handling, media completeness, multipart schema, all eight snapshot views, population tabs, and live-read render functions using the original backend's documented example responses (not live predictions). The production bundle includes no example-response fixtures. The frontend server also supports range requests for audio playback.

Known limitations: full browser visual/interaction testing could not be completed in the creation environment because its local Chromium executable was absent and its remote browser could not reach the local development server. Full end-to-end live model inference was not run because the matching pretrained weights and runtime were not installed in that environment. Actual live inference and CORS should be verified against the team's running backend using the provided demo files. Discovery and species screens fetch up to the documented API page limits. Snapshot results reflect the provided run, not future uploaded observations.
