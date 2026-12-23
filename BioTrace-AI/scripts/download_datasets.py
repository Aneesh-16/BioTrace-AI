"""Collect permitted biodiversity data, then validate it.

  python -m scripts.download_datasets --profile lightweight --estimate
  python -m scripts.download_datasets --profile lightweight --max-gb 5 --max-minutes 60
"""
import argparse
import json

from common.config import load_config, load_yaml
from data_collection.collectors import CollectionRun
from data_validation.audit import run_validation


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/local.yaml")
    p.add_argument("--sources", default="configs/dataset_sources.yaml")
    p.add_argument("--profile", default="lightweight", choices=["lightweight", "standard", "extended"])
    p.add_argument("--region", help="region name from the sources file, or 'global'")
    p.add_argument("--species", nargs="*", help='override target species, e.g. "Pavo cristatus"')
    p.add_argument("--max-gb", type=float)
    p.add_argument("--max-minutes", type=float)
    p.add_argument("--estimate", action="store_true", help="query sources and estimate size without downloading media")
    p.add_argument("--no-validate", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config)
    run = CollectionRun(load_yaml(a.sources), cfg.paths.datasets, a.profile, a.region, a.species, a.max_gb, a.max_minutes)
    manifest = run.run(estimate_only=a.estimate)
    print(json.dumps(run.report, indent=2, default=str))
    if not a.estimate and not a.no_validate and len(manifest):
        print(json.dumps(run_validation(manifest, cfg)["status_counts"], indent=2))


if __name__ == "__main__":
    main()
