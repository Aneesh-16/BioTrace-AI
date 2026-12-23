"""Head training on cached embeddings with bag pooling, early stopping and resumption."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from common.io import get_logger, stable_hash
from intelligence.heads import HEADS, KNNHead, LinearHead, segment_lse

from .extract_embeddings import FeatureSet

log = get_logger(__name__)


def bag_loss(pooled, Y, M, mode: str, pos_weight=None, smoothing: float = 0.0):
    if mode == "softmax":
        return nn.functional.cross_entropy(pooled, Y.argmax(1), label_smoothing=smoothing)
    loss = nn.functional.binary_cross_entropy_with_logits(pooled, Y, reduction="none", pos_weight=pos_weight)
    return (loss * M).sum() / M.sum().clamp(min=1)


class BagBatches:
    """Batches of whole bags, so pooling always sees every window of a recording."""

    def __init__(self, fs: FeatureSet, Y, M, device):
        order = np.argsort(fs.bag, kind="stable")
        self.E = torch.as_tensor(fs.E[order], device=device)
        counts = np.bincount(fs.bag, minlength=len(fs.rows))
        self.offsets = np.r_[0, np.cumsum(counts)]
        self.Y, self.M = torch.as_tensor(Y, device=device), torch.as_tensor(M, device=device)
        self.bags = np.flatnonzero((counts > 0) & (np.asarray(M).sum(1) > 0))
        self.device = device

    def iterate(self, size: int, rng=None, balanced: bool = False):
        ids = rng.permutation(self.bags) if rng is not None else self.bags
        if balanced and rng is not None:
            # Each bag drawn with probability inversely proportional to its class frequency (same epoch length).
            Y = self.Y.cpu().numpy()[self.bags]
            cls = np.where(Y.max(1) > 0, Y.argmax(1), -1)              # -1: verified non-biological bag
            _, inv, counts = np.unique(cls, return_inverse=True, return_counts=True)
            w = 1.0 / counts[inv]
            ids = rng.choice(self.bags, len(self.bags), replace=True, p=w / w.sum())
        for s in range(0, len(ids), size):
            b = ids[s:s + size]
            idx = np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in b])
            bag = np.repeat(np.arange(len(b)), self.offsets[b + 1] - self.offsets[b])
            t = torch.as_tensor(b, device=self.device)
            yield self.E[torch.as_tensor(idx, device=self.device)], torch.as_tensor(bag, device=self.device), self.Y[t], self.M[t]


def train_torch_head(kind: str, train: FeatureSet, Y, M, val: FeatureSet, Yv, Mv, mode: str, cfg, checkpoint: Path,
                     device: str = "cpu", balanced: bool = False, smoothing: float = 0.0) -> tuple[nn.Module, list[dict], float]:
    """Returns the best head (by validation loss), the learning curve and seconds spent."""
    t = cfg.training
    torch.manual_seed(cfg.project.seed)
    head = HEADS[kind](train.E.shape[1], Y.shape[1], hidden=t.hidden_dim, dropout=t.dropout)
    head.scale.fit(train.E)
    head.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=t.learning_rate, weight_decay=t.weight_decay)
    tr, va = BagBatches(train, Y, M, device), BagBatches(val, Yv, Mv, device)
    pos_weight = None
    if mode == "sigmoid":
        p, n = (Y * M).sum(0), ((1 - Y) * M).sum(0)
        pos_weight = torch.as_tensor(np.clip(np.sqrt(n / np.maximum(p, 1)), 1, 10), dtype=torch.float32, device=device)
    tag = stable_hash({"kind": kind, "balanced": balanced, "smoothing": smoothing, "mode": mode, "n": len(train.E), "sum": float(np.abs(train.E).sum()), "y": float(Y.sum()),
                       "cfg": t.to_dict(), "seed": cfg.project.seed})
    state = {"epoch": 0, "best": float("inf"), "best_state": None, "bad": 0, "history": [], "seconds": 0.0}
    checkpoint = Path(checkpoint)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["tag"] == tag:           # same data and settings: continue where training stopped
            head.load_state_dict(saved["head"]), opt.load_state_dict(saved["opt"])
            state = saved["state"]
    while state["epoch"] < t.max_epochs and state["bad"] < t.patience:
        t0, rng = time.perf_counter(), np.random.default_rng([cfg.project.seed, state["epoch"]])
        head.train()
        total = count = 0.0
        for x, bag, y, m in tr.iterate(t.batch_size, rng, balanced):
            opt.zero_grad()
            loss = bag_loss(segment_lse(head(x), bag, len(y)), y, m, mode, pos_weight, smoothing)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            opt.step()
            total, count = total + float(loss.detach()) * len(y), count + len(y)
        head.eval()
        with torch.inference_mode():
            losses = [(float(bag_loss(segment_lse(head(x), bag, len(y)), y, m, mode, pos_weight)), len(y))
                      for x, bag, y, m in va.iterate(256)]
        vloss = sum(a * b for a, b in losses) / max(1, sum(b for _, b in losses)) if losses else total / count
        state["epoch"] += 1
        state["seconds"] += time.perf_counter() - t0
        state["history"].append({"epoch": state["epoch"], "train_loss": total / count, "val_loss": vloss})
        if vloss < state["best"] - 1e-5:
            state.update(best=vloss, bad=0, best_state={k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
        else:
            state["bad"] += 1
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"tag": tag, "head": head.state_dict(), "opt": opt.state_dict(), "state": state}, checkpoint)
    if state["best_state"] is None:
        last = state["history"][-1] if state["history"] else {}
        raise FloatingPointError(f"{kind} head ({checkpoint.name}): no epoch gave a finite validation loss (last: {last}). "
                                 f"Non-finite training embeddings: {int((~np.isfinite(train.E)).any(1).sum())} of {len(train.E)}. "
                                 "Delete this checkpoint and the embeddings folder if they came from an older version.")
    head.load_state_dict(state["best_state"])
    return head.cpu().eval(), state["history"], state["seconds"]


def fit_logistic(train: FeatureSet, Y, M, mode: str, C: float, seed: int) -> LinearHead:
    """Regularised logistic regression on recording means, stored as an ordinary linear head."""
    from sklearn.linear_model import LogisticRegression
    X = train.bag_means()
    head = LinearHead(X.shape[1], Y.shape[1])
    head.scale.fit(train.E)
    Z = ((X - head.scale.mean.numpy()) / head.scale.std.numpy()).astype(np.float64)
    W, b = np.zeros((Y.shape[1], X.shape[1])), np.zeros(Y.shape[1])
    if mode == "softmax":
        lr = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Z, Y.argmax(1))
        if len(lr.classes_) == 2:
            W[lr.classes_], b[lr.classes_] = np.r_[-lr.coef_ / 2, lr.coef_ / 2], np.r_[-lr.intercept_ / 2, lr.intercept_ / 2]
        else:
            W[lr.classes_], b[lr.classes_] = lr.coef_, lr.intercept_
    else:
        for c in range(Y.shape[1]):
            use = M[:, c] > 0
            y = Y[use, c]
            if 0 < y.sum() < len(y):
                balance = np.where(y > 0, np.sqrt((y == 0).sum() / y.sum()), 1.0)
                lr = LogisticRegression(C=C, max_iter=2000, random_state=seed).fit(Z[use], y, sample_weight=M[use, c] * balance)
                W[c], b[c] = lr.coef_[0], lr.intercept_[0]
            else:
                b[c] = -10.0
    with torch.no_grad():
        head.fc.weight.copy_(torch.as_tensor(W, dtype=torch.float32))
        head.fc.bias.copy_(torch.as_tensor(b, dtype=torch.float32))
    return head.eval()


def fit_knn(train: FeatureSet, Y, mode: str, k: int) -> KNNHead:
    X = train.bag_means().astype(np.float32)
    head = KNNHead(X.shape[1], Y.shape[1], n_refs=len(X), k=k, mode=mode)
    head.scale.fit(train.E)
    with torch.no_grad():
        head.refs.copy_(nn.functional.normalize(head.scale(torch.as_tensor(X)), dim=-1))
        head.labels.copy_(torch.as_tensor(Y))
    return head.eval()


def fit_extratrees(train: FeatureSet, Y, seed: int):
    """Comparison model only: it would need pickle to deploy, so it is never exported."""
    from sklearn.ensemble import ExtraTreesClassifier
    return ExtraTreesClassifier(400, class_weight="balanced", random_state=seed, n_jobs=-1).fit(train.bag_means(), Y.argmax(1))
