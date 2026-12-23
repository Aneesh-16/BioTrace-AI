"""Validate media you already have: an existing manifest, the organisers' folder, or an ESC-50 copy.

  python -m scripts.prepare_data --manifest my_manifest.csv
  python -m scripts.prepare_data --organiser /kaggle/input/ooty-data --metadata metadata.csv
  python -m scripts.prepare_data --esc50-benchmark path/to/ESC-50-master
"""
import argparse
import json

from common.config import load_config, load_yaml
from common.schema import to_manifest
from data_collection.sources import ESC50, Organiser
from data_validation.audit import run_validation
from data_validation.manifests import read_manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/local.yaml")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--manifest")
    g.add_argument("--organiser")
    g.add_argument("--esc50-benchmark", help="trains on ESC-50 sound classes; a pipeline benchmark, not species identification")
    p.add_argument("--metadata", help="CSV inside the organiser folder")
    a = p.parse_args()
    cfg, src = load_config(a.config), load_yaml("configs/dataset_sources.yaml")
    if a.manifest:
        df = read_manifest(a.manifest)
    elif a.organiser:
        df = to_manifest(Organiser({**src["organiser"], "directory": a.organiser, "metadata_csv": a.metadata}).collect())
    else:
        df = to_manifest(ESC50(src["esc50"], None, ".").parse_dir(a.esc50_benchmark, include_animals_as_labels=True))
    audit = run_validation(df, cfg)
    print(json.dumps({k: audit[k] for k in ("records", "status_counts", "reasons", "splits", "modalities")}, indent=2))


if __name__ == "__main__":
    main()
