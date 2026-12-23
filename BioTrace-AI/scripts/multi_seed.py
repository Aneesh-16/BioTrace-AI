"""Repeat training and evaluation with different seeds (different withheld species and splits), then summarise.
Embeddings are cached, so extra seeds cost only head training.

  python -m scripts.multi_seed --config configs/kaggle.yaml --seeds 42 1 2
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import load_config
from common.io import clean, write_json


def headline(report: dict) -> list[dict]:
    rows = []
    for m, r in report["modalities"].items():
        o, k = r["open_set"], r.get("known_species") or {}
        t = o.get("test_methods") or {}
        rows.append({"modality": m, "withheld_test_species": ", ".join(o.get("withheld_test_species", [])), "head": r["selected_head"],
                     "known_macro_f1": k.get("f1_macro"), "known_accuracy": k.get("accuracy"), "mAP": (r.get("multilabel") or {}).get("mAP"),
                     "unknown_auroc_hybrid": (t.get("hybrid") or {}).get("auroc"), "unknown_auroc_confidence": (t.get("confidence_only") or {}).get("auroc"),
                     "unknown_method": (o.get("method_selection") or {}).get("chosen"),
                     "unknown_false_acceptance": o.get("unknown_false_acceptance_rate"), "known_rejection": o.get("known_species_rejection_rate"),
                     "false_biological_detection": (r.get("noise") or {}).get("false_biological_detection_rate")})
    return rows


def main() -> None:
    from training.pipeline import run
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/local.yaml")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    a = p.parse_args()
    base = load_config(a.config)
    out_root, rows = Path(base.paths.outputs), []
    for seed in a.seeds:
        cfg = copy.deepcopy(base)
        cfg.project["seed"], cfg.splits["resplit"] = seed, True
        cfg.evaluation["stress_tests"] = seed == a.seeds[0]
        cfg.paths.update(outputs=str(out_root / f"seed_{seed}"), checkpoints=str(Path(base.paths.checkpoints) / f"seed_{seed}"))
        rows += [{"seed": seed, **r} for r in headline(run(cfg))]
    df = pd.DataFrame(rows)
    num = df.select_dtypes("number").columns.drop("seed")
    summary = df.groupby("modality")[num].agg(["mean", "std", "min", "max"]).round(4)
    df.to_csv(out_root / "multi_seed_runs.csv", index=False)
    summary.to_csv(out_root / "multi_seed_summary.csv")
    write_json(out_root / "multi_seed_summary.json", clean({m: {c: summary.loc[m, c].to_dict() for c in num} for m in summary.index}))
    print(df.to_string(index=False))
    print(json.dumps(clean({m: {c: f"{summary.loc[m, (c, 'mean')]:.3f} ± {summary.loc[m, (c, 'std')]:.3f}" for c in num
                                if not np.isnan(summary.loc[m, (c, 'mean')])} for m in summary.index}), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
