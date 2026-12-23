"""Runs every training stage and exports the deployment bundle.

  python -m training.pipeline --config configs/local.yaml
  python -m training.pipeline --config configs/fixture.yaml      # synthetic software check
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from common.config import Config, load_config
from common.hardware import hardware_report, resolve_device
from common.io import clean, get_logger, read_json, seed_everything, write_json
from data_validation.manifests import read_manifest
from intelligence.ecological_engine import EcologicalEngine
from preprocessing.integration import occurrence_reference
from preprocessing.splits import assert_no_leakage, make_splits, save_split_manifest

from .evaluate import discover, plots, run_evaluation
from .export_bundle import export_bundle, model_card, write_reports
from .modality import train_modality
from .train_ecological import train_ecological

log = get_logger(__name__)


def prefill_cache_on_two_gpus(config_path: str, modalities: list[str]) -> None:
    """One worker per GPU. Each holds its own encoder; memory is not shared between the devices."""
    if torch.cuda.device_count() < 2 or len(modalities) < 2:
        return
    log.info("two GPUs found: audio embeddings on cuda:0, image embeddings on cuda:1")
    procs = [subprocess.Popen([sys.executable, "-m", "training.extract_embeddings", "--config", config_path, "--modality", m,
                               "--device", f"cuda:{i}"], cwd=Path(__file__).resolve().parents[1]) for i, m in enumerate(modalities[:2])]
    if any([p.wait() for p in procs]):
        log.warning("an embedding worker failed; the missing files are extracted in the main process")


def run(cfg: Config, config_path: str | None = None, modalities: tuple[str, ...] = ("audio", "image")) -> dict:
    t0 = time.perf_counter()
    seed_everything(cfg.project.seed)
    if cfg.runtime.torch_threads:
        torch.set_num_threads(cfg.runtime.torch_threads)
    out, hardware = Path(cfg.paths.outputs), hardware_report()
    out.mkdir(parents=True, exist_ok=True)
    log.info("device %s, GPUs %s", resolve_device(cfg.runtime.device), hardware["gpus"] or "none")
    if not Path(cfg.paths.manifest).exists():
        raise FileNotFoundError(f"{cfg.paths.manifest} not found. Run scripts.download_datasets, or scripts.prepare_data for local files.")
    manifest = read_manifest(cfg.paths.manifest)
    if cfg.splits.get("resplit", False):
        manifest = make_splits(manifest, cfg.splits, cfg.project.seed)
    assert_no_leakage(manifest)
    save_split_manifest(manifest, out / "split_manifest.parquet")
    present = [m for m in modalities if (manifest["modality"] == m).any()]
    if config_path and cfg.runtime.device == "auto":
        prefill_cache_on_two_gpus(config_path, present)

    results = {m: r for m in present if (r := train_modality(cfg, manifest, m)) is not None}
    if not results:
        raise RuntimeError("no modality had enough verified data to train")

    work = Path(cfg.paths.checkpoints) / "bundle"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    reference = occurrence_reference(manifest, cfg.paths.occurrences)
    eco = train_ecological(manifest, cfg, work)
    reference.to_parquet(work / "ecological_reference.parquet")
    engine = EcologicalEngine.load(work, cfg.ecology)
    fusion_cfg = {**cfg.fusion.to_dict(), "reliability": {m: r.model.reliability for m, r in results.items()},
                  "ecology_adjustment_enabled": False, "validated_on_paired_data": False}
    report, pred = run_evaluation(results, manifest, engine, cfg, fusion_cfg)
    enabled = [r["ecological_adjustment"]["adjustment_enabled"] for r in report["modalities"].values()]
    fusion_cfg.update(ecology_adjustment_enabled=all(enabled), validated_on_paired_data=report["fusion"]["evaluated"])

    clusters, projections = [], {}
    for m, r in results.items():
        found, projections[m] = discover(r, cfg)
        clusters += found
    info = export_bundle(results, manifest, reference, clusters, fusion_cfg, cfg, work, out / "biotrace_bundle.zip")

    audit_path = Path(cfg.paths.manifest).parent / "dataset_audit.json"
    audit = read_json(audit_path) if audit_path.exists() else None
    excluded = manifest[manifest["split_reason"].eq("species has too few independent groups")]
    report["species_left_out"] = {m: g.groupby("species_id")["group_id"].nunique().to_dict() for m, g in excluded.groupby("modality")}
    report.update(model_version=info["model_version"], synthetic_fixture=info["synthetic_fixture"], hardware=hardware, ecological_model=eco,
                  candidate_clusters=len(clusters), total_seconds=round(time.perf_counter() - t0, 1),
                  config={"audio_encoder": cfg.audio.encoder, "image_encoder": cfg.image.encoder, "detector": cfg.image.detector})
    table = [row for r in results.values() for row in r.table]
    write_reports(report, table, pred, out)
    (out / "model_card.md").write_text(model_card(report, audit, results, manifest, info, eco), encoding="utf-8")
    plots(results, pred, projections, out)
    (out / "checkpoints").mkdir(exist_ok=True)
    for p in work.glob("*.pt"):
        shutil.copy(p, out / "checkpoints" / p.name)
    write_json(out / "run_config.json", cfg.to_dict())
    log.info("finished in %.0f s; bundle: %s", report["total_seconds"], out / "biotrace_bundle.zip")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/local.yaml")
    p.add_argument("--modalities", nargs="+", default=["audio", "image"], choices=["audio", "image"])
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="e.g. training.finetune_encoder=true")
    a = p.parse_args()
    overrides: dict = {}
    for item in a.set:
        import yaml
        key, value = item.split("=", 1)
        node = overrides
        *path, last = key.split(".")
        for k in path:
            node = node.setdefault(k, {})
        node[last] = yaml.safe_load(value)
    report = run(load_config(a.config, overrides), a.config, tuple(a.modalities))
    brief = {m: {"known_species": r["known_species"], "open_set": r["open_set"]["test_methods"]} for m, r in report["modalities"].items()}
    print(json.dumps(clean(brief), indent=2))


if __name__ == "__main__":
    main()
