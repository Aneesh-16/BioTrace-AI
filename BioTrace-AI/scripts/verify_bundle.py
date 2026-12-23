"""Check a bundle's integrity and compatibility; optionally load its encoders too.

  python -m scripts.verify_bundle outputs/biotrace_bundle.zip --load
"""
import argparse
import json
import sys

from common.config import load_config
from common.io import clean
from intelligence.bundle import Bundle


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bundle")
    p.add_argument("--config", default="configs/local.yaml")
    p.add_argument("--load", action="store_true", help="also load encoders and check that they match the bundle")
    a = p.parse_args()
    try:
        b = Bundle(a.bundle)
        info = {"model_version": b.version, "synthetic_fixture": b.manifest["synthetic_fixture"], "files": len(b.manifest["files"]),
                "species": {m: len(getattr(b, m).m.species) for m in ("audio", "image") if getattr(b, m)}, "encoders": b.encoders}
        if a.load:
            from intelligence.engine import InferenceEngine
            info["limitations"] = InferenceEngine(a.bundle, load_config(a.config)).limitations
    except Exception as exc:
        print(f"INVALID: {exc}")
        return 1
    print(json.dumps(clean(info), indent=2))
    print("VALID")
    return 0


if __name__ == "__main__":
    sys.exit(main())
