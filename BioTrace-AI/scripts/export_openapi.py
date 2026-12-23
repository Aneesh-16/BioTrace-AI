"""Write the OpenAPI contract for the frontend team.   python -m scripts.export_openapi"""
import json
from pathlib import Path

from backend.main import app

if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "docs" / "openapi.json"
    out.write_text(json.dumps(app.openapi(), indent=2) + "\n", encoding="utf-8")
    print(out)
