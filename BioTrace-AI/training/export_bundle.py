"""Stage 16: deployment bundle and model card."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from common.config import Config
from common.io import clean, get_logger, is_missing, write_json
from intelligence.bundle import PREFIX, finalise, zip_bundle
from intelligence.heads import save_head
from intelligence.weights import registry

log = get_logger(__name__)
SECTIONS = ("project", "audio", "image", "open_set", "fusion", "ecology", "discovery", "priority")


def export_bundle(results: dict, manifest: pd.DataFrame, reference: pd.DataFrame, clusters: list[dict], fusion_cfg: dict, cfg: Config,
                  work: Path, target: Path) -> dict:
    """`work` must already contain ecological_model.cbm when one was trained."""
    synthetic = bool((manifest["source"] == "synthetic").any())
    calib, mapping, thresholds, novelty, encoders = {}, {"modalities": {}, "names": {}, "taxonomy": {}}, {}, {}, {}
    prototypes, references = {}, {}
    for m, r in results.items():
        mod, o = r.model, r.model.open_set
        save_head(mod.head, work / f"{PREFIX[m]}_classifier.pt", classes=mod.species, mode=r.mode, selected=r.selected)
        calib[m] = {"species": mod.calibrator.to_dict()}
        if mod.presence:
            save_head(mod.presence.head, work / f"biological_detector_{m}.pt")
            calib[m]["presence"] = mod.presence.calibrator.to_dict()
        if mod.noise:
            save_head(mod.noise.head, work / "noise_classifier.pt", classes=mod.noise.classes)
            calib[m]["noise"] = mod.noise.calibrator.to_dict()
        if r.finetuned_path:
            shutil.copy(r.finetuned_path, work / f"encoder_finetuned_{m}.pt")
        mapping["modalities"][m], thresholds[m], novelty[m], encoders[m] = mod.species, mod.thresholds, o.config(), r.pipeline.spec()
        prototypes |= {f"{m}_prototypes": o.prototypes, f"{m}_mean": o.mean, f"{m}_std": o.std}
        if o.maha_precision is not None:
            prototypes |= {f"{m}_maha_means": o.maha_means, f"{m}_maha_precision": o.maha_precision}
        if o.whiten is not None:
            prototypes[f"{m}_whiten"] = o.whiten
        references |= {f"{m}_refs": o.refs, f"{m}_labels": o.ref_labels, f"{m}_groups": o.ref_groups, f"{m}_ids": o.ref_ids}
    known = manifest[manifest["species_id"].notna()].drop_duplicates("species_id")
    for sid, name, tax in zip(known["species_id"], known["scientific_name"], known["taxonomy"]):
        mapping["names"][sid] = sid.split(":")[-1] if is_missing(name) else name
        mapping["taxonomy"][sid] = None if is_missing(tax) else json.loads(tax) if isinstance(tax, str) else tax
    write_json(work / "class_mapping.json", mapping)
    write_json(work / "calibration.json", calib)
    write_json(work / "thresholds.json", thresholds)
    write_json(work / "novelty_model.json", novelty)
    write_json(work / "encoders.json", encoders)
    write_json(work / "fusion_config.json", fusion_cfg)
    write_json(work / "clusters.json", clusters)
    write_json(work / "config.json", {k: cfg[k] for k in SECTIONS})
    np.savez_compressed(work / "species_prototypes.npz", **prototypes)
    np.savez_compressed(work / "reference_embeddings.npz", **references)
    reference.to_parquet(work / "ecological_reference.parquet")
    names = {f.get("name") for e in encoders.values() for f in (e["encoder"], e.get("detector", {}))}
    used = {k: v for k, v in registry().items() if ("beats" in k and "beats-iter3plus" in names) or k in names or
            ("megadetector" in k and "megadetector" in names) or (k == "perch_v2" and "perch-v2" in names)}
    write_json(work / "external_dependencies.json", {
        "note": "These pretrained files are not inside the bundle. Acquire them from the official source; "
                "encoders.json lists the SHA-256 of the exact files used in training.", "weights": used})
    manifest_info = finalise(work, synthetic)
    zip_bundle(work, target)
    log.info("bundle %s written to %s", manifest_info["model_version"], target)
    return manifest_info


def model_card(report: dict, audit: dict | None, results: dict, manifest: pd.DataFrame, bundle: dict, eco: dict) -> str:
    def fmt(v):
        return "n/a" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)

    lines = ["# BioTrace AI model card", "", f"Model version `{bundle['model_version']}`, created {bundle['created']}.", ""]
    if bundle["synthetic_fixture"]:
        lines += ["> **Synthetic software fixture.** The numbers below only show that the code runs. They are not biodiversity results.", ""]
    lines += ["## Intended use", "", "Decision support that helps experts triage wildlife recordings and camera-trap images. "
              "`POTENTIALLY_UNKNOWN` marks a candidate for investigation. It never establishes a new species.", "", "## Data", ""]
    src = manifest[manifest["split"] != "excluded"].groupby(["source", "modality"]).size()
    lines += [f"- {s} ({m}): {n} files" for (s, m), n in src.items()]
    lines += ["", "Splits (files): " + ", ".join(f"{k} {v}" for k, v in manifest["split"].value_counts().items()), "", "## Results on held-out data", ""]
    for m, r in report["modalities"].items():
        k, o = r["known_species"] or {}, r["open_set"]
        h = (o["test_methods"] or {}).get("hybrid") or {}
        c = (o["test_methods"] or {}).get("confidence_only") or {}
        lines += [f"### {m.capitalize()}", "", f"Encoder `{r['encoder']}`, head `{r['selected_head']}`.", "", "| Measure | Value |", "|---|---|",
                  f"| Known-species macro-F1 (n={k.get('n', 0)}) | {fmt(k.get('f1_macro'))} {k.get('f1_macro_ci95') and [round(x, 3) for x in k['f1_macro_ci95']] or ''} |",
                  f"| Known-species accuracy | {fmt(k.get('accuracy'))} |", f"| Unknown AUROC, hybrid | {fmt(h.get('auroc'))} |",
                  f"| Unknown AUROC, confidence only | {fmt(c.get('auroc'))} |",
                  f"| Unknown false acceptance rate | {fmt(o.get('unknown_false_acceptance_rate'))} |",
                  f"| Known-species rejection rate | {fmt(o.get('known_species_rejection_rate'))} |",
                  f"| False biological detection rate | {fmt((r.get('noise') or {}).get('false_biological_detection_rate'))} |",
                  f"| Expected calibration error | {fmt(r.get('calibration_ece'))} |", ""]
    f = report["fusion"]
    lines += ["## Fusion", "", f"Evaluated on paired events: {f['evaluated']}. {f.get('reason', '')} {f.get('note', '')}", "", "## Ecology", "",
              f"CatBoost model used: {eco['trained']}. {eco.get('reason', '')}", "", "## Limitations", "",
              "- Withheld species were excluded from project training, but pretrained encoders may have seen them.",
              "- Wildlife and noise recordings come from different collections, so presence detection can partly learn recording style.",
              "- Xeno-canto lists only some background species. Unlisted species are weak negatives.",
              "- Few withheld species means unknown-detection estimates vary strongly with the species chosen.",
              "- Occurrence records reflect observer effort. A missing record is not evidence of absence.",
              "- Scores are calibrated for data resembling the calibration split, and will drift at new sites.", ""]
    return "\n".join(lines)


def write_reports(report: dict, table: list[dict], pred: pd.DataFrame, out: Path) -> None:
    write_json(out / "metrics.json", clean(report))
    pd.DataFrame(table).assign(params=lambda d: [json.dumps(p) for p in d["params"]]).to_csv(out / "experiment_comparison.csv", index=False)
    pred.to_parquet(out / "predictions.parquet")
