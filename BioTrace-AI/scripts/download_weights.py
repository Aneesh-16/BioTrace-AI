"""Acquire external pretrained weights from their official sources.

  python -m scripts.download_weights                                   # required direct downloads + instructions for BEATs
  python -m scripts.download_weights --only dinov2_vitb14
  python -m scripts.download_weights --import-file beats_iter3_plus_as2m=C:\\Users\\me\\Downloads\\BEATs_iter3_plus_AS2M.pt
"""
import argparse
import shutil
import sys
from pathlib import Path

from common.config import load_config
from common.io import read_json
from data_collection.downloader import Downloader
from intelligence.weights import lock_path, record, registry, verify


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/local.yaml")
    p.add_argument("--only", nargs="+", choices=sorted(registry()))
    p.add_argument("--import-file", nargs="+", default=[], metavar="MODEL=PATH", help="register a file you downloaded yourself")
    a = p.parse_args()
    out, reg = Path(load_config(a.config).paths.weights), registry()
    out.mkdir(parents=True, exist_ok=True)
    for item in a.import_file:
        key, src = item.split("=", 1)
        dest = out / reg[key]["file"]
        shutil.copytree(src, dest, dirs_exist_ok=True) if Path(src).is_dir() else shutil.copy(src, dest)
    imported = [i.split("=", 1)[0] for i in a.import_file]
    pending = 0
    for key in a.only or imported or [k for k, e in reg.items() if not e.get("optional")]:
        e, dest = reg[key], out / reg[key]["file"]
        if not dest.exists() and e["acquisition"] == "huggingface":
            print(f"{key}: downloading from Hugging Face {e['hf_repo']}")
            try:
                from huggingface_hub import hf_hub_download, snapshot_download
                if e.get("hf_file"):
                    hf_hub_download(e["hf_repo"], e["hf_file"], local_dir=out)
                else:
                    snapshot_download(e["hf_repo"], local_dir=dest)
            except Exception as exc:
                print(f"{key}: FAILED ({type(exc).__name__}: {exc})")
                pending += 1
                continue
        if not dest.exists() and e["acquisition"] == "direct":
            print(f"{key}: downloading {e['url']}")
            res = Downloader(1, 1, timeout=120).download(e["url"], dest)
            if not res.ok:
                print(f"{key}: FAILED ({res.error}). Rerun to resume.")
                pending += 1
                continue
        if not dest.exists():
            print(f"{key}: MANUAL STEP\n  1. Open {e.get('page')}\n  2. {e['instructions']}\n"
                  f"  3. python -m scripts.download_weights --import-file {key}=<downloaded path>\n  License: {e['license']}")
            pending += 1
            continue
        lock = read_json(lock_path(out)) if lock_path(out).exists() else {}
        info = verify(dest, e, lock)
        record(out, dest.name, e, info)
        print(f"{key}: ready, sha256 {info['sha256'][:16]}..., {info['basis']}")
    return 1 if pending else 0


if __name__ == "__main__":
    sys.exit(main())
