# BioTrace-AI

Full-stack biodiversity and acoustic/visual species identification project, including the FastAPI backend, ML models, evaluation results, and Field Studio frontend.

## Project Structure

- `BioTrace-AI/` — Backend (FastAPI), training pipelines, inference engine, configs, and scripts
- `frontend/` — BioTrace Field Studio web interface
- `model/` — Packaged model bundle (`biotrace_bundle.zip`)
- `demo_media/` — Sample audio and image files for testing (`EXPECTED_RESULTS.csv`)
- `results/` — Model performance metrics, figures, and ghost population reports
- `FRONTEND_HANDOFF.md` — Integration guide for connecting the frontend and backend

## Running Locally

### Frontend
```powershell
cd frontend
npm run dev
