"""Stages 13-16: final evaluation through the same analysis code that serves predictions."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from common.hardware import gpu_memory_mb
from common.io import get_logger, is_missing
from common.schema import Decision
from intelligence.clustering import build_clusters, hdbscan_labels, project_2d
from intelligence.ecological_engine import EcologicalEngine
from intelligence.fusion import ecological_adjustment, fuse
from preprocessing.audio import Audio, load_audio, mix_noise, resample
from preprocessing.ecological import build_context
from preprocessing.image import blur_image, load_image
from preprocessing.integration import paired_events
from preprocessing.splits import assert_no_leakage

from . import metrics as M
from .calibrate import bag_components, pooled_logits
from .modality import ModalityResult
from .targets import species_targets

log = get_logger(__name__)
KNOWN, UNKNOWN, NOISE = Decision.KNOWN.value, Decision.UNKNOWN.value, Decision.NOISE.value


def analyse_evidence(r: ModalityResult, ev) -> dict:
    return r.classifier.analyse(ev.embeddings, ev.intervals, ev.quality["quality_score"]) if r.modality == "audio" else r.classifier.analyse(ev)


def headline(res: dict) -> dict:
    """One subject per file for file-level scoring: the most certain accepted species, else the most novel subject."""
    subjects = res["subjects"]
    known = [s for s in subjects if s["decision"] == KNOWN]
    return max(known, key=lambda s: s["confidence"]) if known else max(subjects, key=lambda s: s["novelty"] or 0)


def predict_split(r: ModalityResult, *splits: str) -> pd.DataFrame:
    fs, rows = r.data.split(*splits), []
    for rec, ev in zip(fs.rows.to_dict("records"), fs.evidence):
        res = analyse_evidence(r, ev)
        s = headline(res)
        pooled = res["pooled_species"]
        rows.append({"media_id": rec["media_id"], "group_id": rec["group_id"], "modality": r.modality, "split": rec["split"],
                     "true_species_id": None if is_missing(rec["species_id"]) else rec["species_id"],
                     "noise_label": None if is_missing(rec["noise_label"]) else rec["noise_label"], "decision": s["decision"],
                     "species_id": s["species_id"], "closed_set_species_id": max(pooled, key=pooled.get) if pooled else None,
                     "closed_set_confidence": max(pooled.values()) if pooled else None, "confidence": s["confidence"],
                     "novelty": s["novelty"], "presence": res["presence"], "noise": res.get("noise"), "quality": s["quality"],
                     "subjects": len(res["subjects"]), "top_noise_label": (res.get("noise_labels") or [{}])[0].get("label")})
    return pd.DataFrame(rows)


def evaluate_modality(r: ModalityResult, cfg) -> tuple[dict, pd.DataFrame]:
    n_boot, t = cfg.evaluation.bootstrap, r.model.thresholds
    pred = predict_split(r, "test", "unknown_test")
    out: dict = {"encoder": r.pipeline.encoder.name, "selected_head": r.selected, "mode": r.mode, "training_seconds": round(r.seconds, 1)}
    known = pred[(pred["split"] == "test") & pred["true_species_id"].isin(r.model.species)]
    unk = pred[pred["split"] == "unknown_test"]
    noise = pred[pred["noise_label"].notna() & (pred["split"] == "test")]
    seen = known[known["closed_set_species_id"].notna()]
    out["known_species"] = M.classification(seen["true_species_id"].to_numpy(), seen["closed_set_species_id"].to_numpy(), n_boot)
    if out["known_species"]:
        out["known_species"]["files_without_detected_animal"] = len(known) - len(seen)
        out["per_species"] = per_species(seen, r)
    test = r.data.split("test").nonempty()
    if r.mode == "sigmoid" and len(test.rows):
        Y, W = species_targets(test.rows, r.model.species, cfg.training.presumed_negative_weight)
        P = r.model.calibrator(pooled_logits(r.model.head, test))
        out["multilabel"] = M.multilabel(Y, P, W, t["accept_confidence"])
        out["calibration_ece_all_labels"] = M.ece(P[W > 0], Y[W > 0])     # dominated by easy negatives
    if len(seen):
        out["calibration_ece"] = M.ece(seen["closed_set_confidence"].to_numpy(), (seen["closed_set_species_id"] == seen["true_species_id"]).to_numpy())

    out["open_set"] = _open_set(r, cfg, known, unk, n_boot)
    has_presence = pred["presence"].notna()
    if len(noise) and has_presence.any():
        both = pred[has_presence]
        bio, hit = both["noise_label"].isna().to_numpy(), (both["presence"] >= t["min_presence"]).to_numpy()
        out["noise"] = {
            "noise_detection": M.binary(~bio, (both["decision"] == NOISE).to_numpy()), "biological_presence": M.binary(bio, hit),
            "false_biological_detection_rate": float(hit[~bio].mean()) if (~bio).any() else None,
            "noise_called_potentially_unknown_rate": float((noise["decision"] == UNKNOWN).mean()),
            "noise_called_known_species_rate": float((noise["decision"] == KNOWN).mean())}
        if r.model.noise:
            n = noise[noise["noise_label"].isin(r.model.noise.classes)]
            out["noise"]["noise_class"] = M.classification(n["noise_label"].to_numpy(), n["top_noise_label"].fillna("none").to_numpy())
    pred["truth_group"] = np.where(pred["noise_label"].notna(), "noise", np.where(pred["split"] == "unknown_test", "withheld species",
                                   np.where(pred["true_species_id"].notna(), "known species", "animal, species not labelled")))
    out["decision_table"] = {g: {k: int(v) for k, v in d["decision"].value_counts().items()} for g, d in pred.groupby("truth_group")}
    correct = known[known["decision"] == KNOWN]
    out["known_decision"] = {"accepted_fraction": float(len(correct) / len(known)) if len(known) else None,
                             "accuracy_when_accepted": float((correct["species_id"] == correct["true_species_id"]).mean()) if len(correct) else None}
    return out, pred


def _open_set(r: ModalityResult, cfg, known: pd.DataFrame, unk: pd.DataFrame, n_boot: int) -> dict:
    k = r.data.split("test")
    k = k.subset(k.rows["species_id"].isin(r.model.species)).nonempty()
    u = r.data.split("unknown_test").nonempty()
    out: dict = {"withheld_test_species": sorted(u.rows["species_id"].unique()), "thresholds": r.model.thresholds,
                 "weights": r.model.open_set.weights, "learned_model": r.open_set_report["learned"],
                 "space": r.open_set_report.get("space"), "method_selection": r.open_set_report.get("method_selection"), "space_development_auroc": r.open_set_report.get("space_dev_auroc"),
                 "development_methods": r.open_set_report["methods"], "test_methods": {}}
    if not len(u.rows) or not len(k.rows):
        out["note"] = "no withheld species in the test data: unknown detection could not be evaluated"
        return out
    norm = [r.model.open_set.normalise(bag_components(r.model, fs, r.model.thresholds["min_presence"])) for fs in (k, u)]
    for c in norm[0]:
        out["test_methods"][{"confidence": "confidence_only", "prototype": "prototype_distance", "knn": "knn_distance"}.get(c, c)] = \
            M.ranking(norm[0][c], norm[1][c], n_boot)
    out["test_methods"]["hybrid"] = M.ranking(r.model.open_set.combine(norm[0]), r.model.open_set.combine(norm[1]), n_boot)
    accept = r.model.thresholds["accept_confidence"]
    out.update(
        unknown_false_acceptance_rate=float((unk["decision"] == KNOWN).mean()),
        unknown_flagged_rate=float((unk["decision"] == UNKNOWN).mean()),
        known_species_rejection_rate=float((known["decision"] == UNKNOWN).mean()) if len(known) else None,
        confidence_only_unknown_false_acceptance_rate=float((unk["closed_set_confidence"].fillna(0) >= accept).mean()),
        pretraining_note="Withheld species were excluded from project training. A pretrained encoder may have met them before.")
    return out


def per_species(seen: pd.DataFrame, r: ModalityResult) -> list[dict]:
    """Precision, recall and F1 per species on the test split, with training counts, so weak species are visible."""
    from sklearn.metrics import precision_recall_fscore_support
    labels = sorted(seen["true_species_id"].unique())
    p, rc, f, n = precision_recall_fscore_support(seen["true_species_id"], seen["closed_set_species_id"], labels=labels, zero_division=0)
    train = r.data.split("train").rows
    groups = train.groupby("species_id")["group_id"].nunique()
    return sorted([{"species_id": s, "test_files": int(k), "train_files": int((train["species_id"] == s).sum()), "train_groups": int(groups.get(s, 0)),
                    "precision": float(a), "recall": float(b), "f1": float(c)} for s, a, b, c, k in zip(labels, p, rc, f, n)], key=lambda x: x["f1"])


def evaluate_clustering(r: ModalityResult, cfg) -> dict:
    """Do recordings of the same withheld species fall together? Species labels are used for scoring only."""
    out = {}
    for name, splits in (("withheld_species", ("unknown_dev", "unknown_test")), ("all_evaluation_species", ("test", "unknown_dev", "unknown_test"))):
        fs = r.data.split(*splits).nonempty()
        fs = fs.subset(fs.rows["species_id"].notna())
        if len(fs.rows) < cfg.discovery.min_cluster_size * 2:
            out[name] = None
            continue
        labels, _ = hdbscan_labels(r.model.open_set.transform(fs.bag_means()), cfg.discovery)
        out[name] = {"species": int(fs.rows["species_id"].nunique()), **M.clustering(labels, fs.rows["species_id"].to_numpy(), fs.rows["group_id"].to_numpy())}
    return out


def discover(r: ModalityResult, cfg) -> tuple[list[dict], pd.DataFrame]:
    """Stage 14: clusters of POTENTIALLY_UNKNOWN subjects among unlabelled observations."""
    fs, items, E = r.data.split("discovery"), [], []
    for rec, ev in zip(fs.rows.to_dict("records"), fs.evidence):
        for i, s in enumerate(analyse_evidence(r, ev)["subjects"]):
            if s["decision"] == UNKNOWN:
                items.append({"item_id": f"{rec['media_id']}#{i}", "noise_score": s["noise_score"], "novelty": s["novelty"], "quality": s["quality"],
                              "closest_species_id": s["closest_species_id"],
                              **{k: rec[k] for k in ("event_id", "site_id", "latitude", "longitude", "timestamp", "habitat")}})
                E.append(r.model.open_set.transform(s["embedding"][None])[0])
    if not items:
        return [], pd.DataFrame()
    df, E = pd.DataFrame(items), np.stack(E)
    clusters, labels = build_clusters(df, E, r.modality, cfg.discovery)
    xy, method = project_2d(E, cfg.project.seed)
    return clusters, df.assign(cluster=labels, x=xy[:, 0], y=xy[:, 1], projection=method)


def stress_tests(r: ModalityResult, cfg) -> dict:
    """Controlled degradations of real test files. Mixtures are stress inputs only, never training data."""
    rng, limit = np.random.default_rng(cfg.project.seed), cfg.evaluation.stress_max_samples
    fs = r.data.split("test")
    rows = fs.rows[fs.rows["species_id"].isin(r.model.species)]
    rows = rows.sample(min(limit, len(rows)), random_state=cfg.project.seed).to_dict("records")
    if len(rows) < 4:
        return {"note": "too few test files"}

    def score(results: list[dict]) -> dict:
        pairs = [(a["species_id"], max(b["pooled_species"], key=b["pooled_species"].get)) for a, b in zip(rows, results) if b["pooled_species"]]
        dec = [headline(x)["decision"] for x in results]
        return {"n": len(results), "accuracy": float(np.mean([a == b for a, b in pairs])) if pairs else None,
                **{f"{d.lower()}_rate": float(np.mean([x == d for x in dec])) for d in (KNOWN, UNKNOWN, NOISE, Decision.AMBIGUOUS.value)}}

    out: dict = {}
    if r.modality == "audio":
        clips = [load_audio(x["file_path"], cfg.audio.max_seconds) for x in rows]

        def run(samples):
            return [analyse_evidence(r, r.pipeline.process_samples(Audio(s, c.sample_rate))) for s, c in zip(samples, clips)]
        out["clean"] = score(run([c.samples for c in clips]))
        noise = fs.rows[fs.rows["noise_label"].notna()].to_dict("records")
        if noise:
            picks = [noise[int(i)] for i in rng.integers(0, len(noise), len(clips))]
            for snr in (10, 0):
                mixed = [mix_noise(c.samples, resample((n := load_audio(p["file_path"], 30)).samples, n.sample_rate, c.sample_rate), snr, rng)
                         for c, p in zip(clips, picks)]
                out[f"environmental_noise_{snr}db"] = score(run(mixed))
        hits, both, count, t = 0, 0, 0, r.model.thresholds["accept_confidence"]
        for i in range(len(clips) - 1):
            j = next((j for j in range(i + 1, len(clips)) if rows[j]["species_id"] != rows[i]["species_id"]), None)
            if j is None:
                continue
            b = resample(clips[j].samples, clips[j].sample_rate, clips[i].sample_rate)
            res = analyse_evidence(r, r.pipeline.process_samples(Audio(mix_noise(clips[i].samples, b, 0, rng), clips[i].sample_rate)))
            found = [res["pooled_species"][rows[k]["species_id"]] >= t for k in (i, j)]
            hits, both, count = hits + sum(found), both + all(found), count + 1
        if count:
            out["overlapping_calls"] = {"mixtures": count, "species_recall": hits / (2 * count), "both_species_found": both / count,
                                        "note": "synthetic 0 dB mixtures of two real test recordings"}
    else:
        images = [load_image(x["file_path"]) for x in rows]
        for name, radius in (("clean", 0), ("blur_radius_1pct", 0.01), ("blur_radius_3pct", 0.03)):
            out[name] = score([analyse_evidence(r, r.pipeline.process_image(blur_image(im, radius * max(im.size)) if radius else im)) for im in images])
    return out


def latency(r: ModalityResult, cfg, n: int = 10) -> dict | None:
    rows = r.data.split("test").rows.head(n + 1).to_dict("records")
    times = []
    for x in rows:
        t0 = time.perf_counter()
        src = load_audio(x["file_path"], cfg.audio.max_seconds) if r.modality == "audio" else load_image(x["file_path"])
        analyse_evidence(r, r.pipeline.process_samples(src) if r.modality == "audio" else r.pipeline.process_image(src))
        times.append(time.perf_counter() - t0)
    times = times[1:]                   # the first call includes warm-up
    return {"files": len(times), "median_seconds": float(np.median(times)), "p95_seconds": float(np.quantile(times, 0.95)),
            "device": cfg.runtime.device, "includes": "decode, features, all heads, open-set scoring"} if times else None


def evaluate_ecology(r: ModalityResult, engine: EcologicalEngine, cfg) -> dict:
    """Unimodal scores with and without the bounded ecological adjustment."""
    out = {}
    for split in ("validation", "test"):
        fs = r.data.split(split).nonempty()
        fs = fs.subset(fs.rows["species_id"].isin(r.model.species))
        if not len(fs.rows):
            out[split] = None
            continue
        P = r.model.calibrator(pooled_logits(r.model.head, fs))
        ctx = [build_context(x) for x in fs.rows.to_dict("records")]
        pl = [[engine.assess(s, c)["plausibility"] for s in r.model.species] for c in ctx]
        A = np.array([[ecological_adjustment(p, q, cfg.fusion.ecology_max_adjustment, True) for p, q in zip(a, b)] for a, b in zip(P, pl)])
        use = np.array([any(v is not None for v in row) for row in pl])
        y = fs.rows["species_id"].map({s: i for i, s in enumerate(r.model.species)}).to_numpy().astype(int)
        out[split] = {"files_with_ecological_evidence": int(use.sum()),
                      "f1_macro_without": (M.classification(y[use], P[use].argmax(1)) or {}).get("f1_macro"),
                      "f1_macro_with": (M.classification(y[use], A[use].argmax(1)) or {}).get("f1_macro")}
    v = out["validation"]
    out["adjustment_enabled"] = bool(v and v["files_with_ecological_evidence"] >= 30 and v["f1_macro_with"] >= v["f1_macro_without"] + 0.005)
    return out


def evaluate_fusion(results: dict[str, ModalityResult], manifest: pd.DataFrame, fusion_cfg: dict, splits=("test",)) -> dict:
    """Only genuinely paired events are scored. Nothing is paired by species label."""
    note = "Fusion weights are a heuristic (quality x development reliability) and are not validated on paired data."
    if len(results) < 2:
        return {"evaluated": False, "reason": "only one modality was trained", "note": note}
    pairs = paired_events(manifest[manifest["split"].isin(splits)])
    shared = set(results["audio"].model.species) & set(results["image"].model.species)
    lookup = {m: {x: (rec, ev) for x, rec, ev in zip(r.data.rows["media_id"], r.data.rows.to_dict("records"), r.data.evidence)} for m, r in results.items()}
    y, preds = [], {"audio": [], "image": [], "fusion": []}
    for p in pairs:
        a, i = (lookup[m].get(manifest.loc[p[m][0], "media_id"]) for m in ("audio", "image"))
        if not a or not i or a[0]["species_id"] != i[0]["species_id"] or a[0]["species_id"] not in shared:
            continue
        res = {"audio": analyse_evidence(results["audio"], a[1]), "image": analyse_evidence(results["image"], i[1])}
        if not all(x["pooled_species"] for x in res.values()):
            continue
        mods = {m: {"species": res[m]["pooled_species"], "quality": ev.quality["quality_score"], "reliability": results[m].model.reliability,
                    "subjects": res[m]["subjects"]} for m, ev in (("audio", a[1]), ("image", i[1]))}
        w = {m: v["quality"] * v["reliability"] for m, v in mods.items()}
        f = fuse(mods, "verified_event", fusion_cfg)
        best = f["fused_species"][0]["species_id"] if f["applied"] else max(shared, key=lambda s: sum(w[m] * mods[m]["species"][s] for m in mods))
        y.append(a[0]["species_id"])
        preds["fusion"].append(best)
        for m in mods:
            preds[m].append(max(shared, key=mods[m]["species"].get))
    if len(y) < 10:
        return {"evaluated": False, "paired_events": len(y), "note": note,
                "reason": f"only {len(y)} verified audio-image events in the evaluation data; none were constructed artificially"}
    return {"evaluated": True, "paired_events": len(y), **{k: M.classification(np.array(y), np.array(v)) for k, v in preds.items()}}


def run_evaluation(results: dict[str, ModalityResult], manifest: pd.DataFrame, engine: EcologicalEngine, cfg, fusion_cfg: dict) -> tuple[dict, pd.DataFrame]:
    assert_no_leakage(manifest)
    report, preds = {"modalities": {}}, []
    for m, r in results.items():
        res, p = evaluate_modality(r, cfg)
        res["clustering"], res["latency"] = evaluate_clustering(r, cfg), latency(r, cfg)
        res["ecological_adjustment"] = evaluate_ecology(r, engine, cfg)
        res["fine_tuning"] = {k: v for k, v in r.finetune.items() if k != "history"}
        if cfg.evaluation.stress_tests:
            res["stress_tests"] = stress_tests(r, cfg)
        report["modalities"][m] = res
        preds.append(p)
    report["fusion"] = evaluate_fusion(results, manifest, fusion_cfg)
    report["gpu_peak_memory_mb"] = gpu_memory_mb() or "CPU run: not applicable"
    return report, pd.concat(preds, ignore_index=True)


def plots(results: dict[str, ModalityResult], pred: pd.DataFrame, projections: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    for d in ("training_curves", "confusion_matrices", "cluster_visualizations"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for m, r in results.items():
        for name, h in r.histories.items():
            if not h:
                continue
            fig, ax = plt.subplots(figsize=(6, 4))
            for key, colour, label in (("train_loss", "#2563eb", "training"), ("val_loss", "#d97706", "validation")):
                ax.plot([x["epoch"] for x in h], [x[key] for x in h], color=colour, label=label, marker="o", ms=3)
            ax.set(xlabel="Epoch", ylabel="Loss", title=f"{m}: {name.replace('_', ' ')}")
            ax.legend(frameon=False)
            fig.tight_layout(), fig.savefig(out / "training_curves" / f"{m}_{name}.png", dpi=130), plt.close(fig)
        k = pred[(pred["modality"] == m) & (pred["split"] == "test") & pred["true_species_id"].isin(r.model.species) & pred["closed_set_species_id"].notna()]
        if len(k):
            names = {s: str(n) if not is_missing(n) else s for s, n in zip(r.data.rows["species_id"], r.data.rows["scientific_name"])}
            cm = confusion_matrix(k["true_species_id"], k["closed_set_species_id"], labels=r.model.species)
            share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            size = max(5, 0.45 * len(r.model.species) + 2)
            fig, ax = plt.subplots(figsize=(size + 1, size))
            im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
            ticks = [names.get(s, s) for s in r.model.species]
            ax.set_xticks(range(len(ticks)), ticks, rotation=60, ha="right", fontsize=8), ax.set_yticks(range(len(ticks)), ticks, fontsize=8)
            for i, j in zip(*np.nonzero(cm)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if share[i, j] > 0.5 else "#1e293b")
            ax.set(xlabel="Predicted", ylabel="Verified label", title=f"{m}: known species, test split")
            fig.colorbar(im, label="Share of verified label", shrink=0.8), fig.tight_layout()
            fig.savefig(out / "confusion_matrices" / f"{m}_species.png", dpi=130), plt.close(fig)
        rows = pred[pred["modality"] == m]
        table = pd.crosstab(rows["truth_group"], rows["decision"]).reindex(columns=[d.value for d in Decision], fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 1.2 + 0.6 * len(table)))
        share = table.div(table.sum(1), axis=0).to_numpy()
        ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                ax.text(j, i, f"{table.iat[i, j]} ({share[i, j]:.0%})", ha="center", va="center", fontsize=9, color="white" if share[i, j] > 0.5 else "#1e293b")
        ax.set_xticks(range(4), [c.replace("_", " ").lower() for c in table.columns], fontsize=9), ax.set_yticks(range(len(table)), table.index, fontsize=9)
        ax.set_title(f"{m}: decisions on held-out files"), fig.tight_layout()
        fig.savefig(out / "confusion_matrices" / f"{m}_decisions.png", dpi=130), plt.close(fig)
    for m, df in projections.items():
        if not len(df):
            continue
        fig, ax = plt.subplots(figsize=(6, 5))
        off = df["cluster"] < 0
        ax.scatter(df.loc[off, "x"], df.loc[off, "y"], s=16, color="#cbd5e1", label="unassigned candidate")
        if (~off).any():
            ax.scatter(df.loc[~off, "x"], df.loc[~off, "y"], s=22, c=df.loc[~off, "cluster"], cmap="tab10", label="clustered")
        ax.set(title=f"{m}: unfamiliar patterns ({df['projection'].iloc[0]})", xticks=[], yticks=[])
        ax.legend(frameon=False), fig.tight_layout()
        fig.savefig(out / "cluster_visualizations" / f"{m}_candidates.png", dpi=130), plt.close(fig)
        df.to_csv(out / "cluster_visualizations" / f"{m}_candidates.csv", index=False)
