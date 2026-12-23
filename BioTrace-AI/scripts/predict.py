"""Analyse one observation from the command line.

  python -m scripts.predict --audio call.wav --image a.jpg b.jpg --metadata "{\\"latitude\\": 11.4, \\"longitude\\": 76.7}"
"""
import argparse
import json

from common.config import load_config
from common.io import clean
from intelligence.engine import ASSOCIATIONS, InferenceEngine


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bundle", default="outputs/biotrace_bundle.zip")
    p.add_argument("--config", default="configs/local.yaml")
    p.add_argument("--audio")
    p.add_argument("--image", nargs="*", default=[])
    p.add_argument("--metadata", default="{}")
    p.add_argument("--association", choices=ASSOCIATIONS, default="unverified")
    a = p.parse_args()
    r = InferenceEngine(a.bundle, load_config(a.config)).analyse(a.audio, a.image, json.loads(a.metadata), a.association)
    for s in r["subjects"]:
        s.pop("embedding")
    print(json.dumps(clean(r), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
