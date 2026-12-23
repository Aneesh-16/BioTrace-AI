"""False-positive dynamic occupancy model.

Survey level: P(detector output | present) and P(detector output | absent), multinomial logistic models over score
categories, learned on CAL sites whose true occupancy is known. Covariates capture effort, noise, rain, obstruction,
modality, firmware, time of day by guild and species suitability, so changes in the observation system are explained
by detection rather than by occupancy.
Site-species level: a hidden Markov model over waves. Initial occupancy, persistence and colonisation are logistic
functions of habitat and habitat change. Forward-backward gives P(present) per wave; constrained forward passes give
P(loss) exactly; forward-filter backward-sample gives joint draws for uncertainty."""

from __future__ import annotations

from dataclasses import dataclass, field

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)

BINS = [-0.001, 0.2, 0.4, 0.55, 0.7, 0.85, 1.0]
FLAG_CATS = (3, 4, 5)  # categories at or above the detector's 0.55 reporting threshold
HABITAT = ["canopy_fraction", "fragmentation", "disturbance_index", "water_availability"]


@dataclass
class Options:
    use_score: bool = True
    use_firmware: bool = True
    use_effort: bool = True
    dynamic: bool = True
    C: float = 0.5

    @classmethod
    def from_cfg(cls, cfg: dict) -> "Options":
        return cls(cfg["use_score"], cfg["use_firmware"], cfg["use_effort"], cfg["dynamic"], cfg.get("regularisation_c", 0.5))


def detection_frame(tb: dict) -> pd.DataFrame:
    """One row per survey and species, joined with survey conditions. Zero-effort surveys carry no information."""
    d = tb["detections"].merge(tb["surveys"], on="survey_id").merge(tb["species"], on="species_id")
    return d[d.effort > 0].reset_index(drop=True)


def habitat_frame(tb: dict) -> pd.DataFrame:
    waves = sorted(tb["surveys"].wave.unique())
    grid = tb["sites"][["site_id"]].merge(pd.DataFrame({"wave": waves}), how="cross")
    h = grid.merge(tb["habitat"], on=["site_id", "wave"], how="left").merge(tb["sites"], on="site_id").sort_values(["site_id", "wave"])
    for c in HABITAT:
        h[c] = h.groupby("site_id")[c].transform(lambda s: s.interpolate(limit_direction="both"))
        h[c] = h[c].fillna(h.initial_canopy if c == "canopy_fraction" else h[c].median())
        h["d_" + c] = h.groupby("site_id")[c].diff().fillna(0)
    return h.reset_index(drop=True)


def survey_features(d: pd.DataFrame, o: Options, guilds: list[str]) -> pd.DataFrame:
    f = pd.DataFrame(index=d.index)
    if o.use_effort:
        f["log_effort"] = np.log(d.effort.clip(lower=0.02))
        f["effort_imputed"] = d.effort_raw.isna()
    for c in ["noise_index", "rain_index", "obstruction_index"]:
        f[c] = d[c].fillna(d[c].median())
        f[c + "_missing"] = d[c].isna()
    audio = d.modality.eq("audio")
    f["audio"] = audio
    if o.use_firmware:
        for fw in sorted(d.firmware.unique())[1:]:
            f["fw_" + fw] = d.firmware.eq(fw)
            f[f"fw_{fw}_audio"] = d.firmware.eq(fw) & audio
    f["suitability"] = np.where(audio, d.audio_suitability, d.camera_suitability)
    f["noise_x_audio"] = f.noise_index * audio
    f["obstruction_x_camera"] = f.obstruction_index * ~audio
    f["rain_x_camera"] = f.rain_index * ~audio
    for t in ("dawn", "night"):
        f[t] = d.time_of_day.eq(t)
        for g in guilds:
            f[f"{g}_{t}"] = d.guild.eq(g) & d.time_of_day.eq(t)
    return f.astype(float)


def observation(d: pd.DataFrame, o: Options) -> pd.Series:
    """Score category 0-5 when the score is known; -1 / -2 = only the flag (0 / 1) is known; NaN = nothing known."""
    flag = d.reported_detection
    if not o.use_score:
        return flag.astype(float)
    cat = pd.Series(pd.cut(d.model_score, BINS, labels=False), index=d.index).astype(float)
    return cat.where(cat.notna(), np.where(flag == 1, -2.0, np.where(flag == 0, -1.0, np.nan)))


def _lr(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=4000))


class DetectionModel:
    def __init__(self, o: Options):
        self.o, self.m = o, {}

    def fit(self, X: pd.DataFrame, obs: pd.Series, z: np.ndarray) -> "DetectionModel":
        for state in (0, 1):
            k = (z == state) & (obs >= 0).to_numpy()
            self.m[state] = _lr(self.o.C).fit(X[k], obs[k].astype(int))
        return self

    def _probs(self, state: int, X: pd.DataFrame) -> pd.DataFrame:
        m = self.m[state]
        return pd.DataFrame(m.predict_proba(X), columns=m.classes_, index=X.index)

    def loglik_ratio(self, X: pd.DataFrame, obs: pd.Series) -> np.ndarray:
        """log P(obs | present) - log P(obs | absent) per row; 0 when nothing was observed."""
        out = np.zeros(len(X))
        known = obs.notna().to_numpy()
        if not known.any():
            return out
        Xk, ok = X[known], obs[known].to_numpy()
        for state, sign in ((1, 1.0), (0, -1.0)):
            P = self._probs(state, Xk)
            lik = np.zeros(len(Xk))
            for v in np.unique(ok):
                rows = ok == v
                if v == -2:
                    cols = [c for c in P.columns if c in FLAG_CATS]
                elif v == -1:
                    cols = [c for c in P.columns if c not in FLAG_CATS]
                else:
                    cols = [int(v)] if int(v) in P.columns else []
                lik[rows] = P.loc[rows, cols].sum(1).to_numpy() if cols else 1e-6
            out[known] += sign * np.log(np.clip(lik, 1e-6, 1.0))
        return out

    def detection_rates(self, X: pd.DataFrame) -> pd.DataFrame:
        """P(reported detection | present) and P(reported detection | absent) per row."""
        cols = {1: "p_detect_if_present", 0: "p_false_alarm_if_absent"}
        out = pd.DataFrame(index=X.index)
        for state, name in cols.items():
            P = self._probs(state, X)
            out[name] = P[[c for c in P.columns if c in FLAG_CATS]].sum(1) if self.o.use_score else P[1]
        return out


def cell_features(keys: pd.DataFrame, h: pd.DataFrame, species: pd.DataFrame) -> pd.DataFrame:
    x = keys.merge(h, on=["site_id", "wave"], how="left").merge(species, on="species_id", how="left")
    f = x[HABITAT + ["elevation_m", "initial_isolation"] + ["d_" + c for c in HABITAT]].copy()
    f["elevation_sq"] = ((x.elevation_m - 1300) / 400) ** 2
    for s in species.species_id:
        f["sp_" + s] = x.species_id.eq(s)
    for g in species.guild.unique():
        is_g = x.guild.eq(g)
        for c in ("canopy_fraction", "water_availability", "disturbance_index", "d_canopy_fraction"):
            f[f"{g}_{c}"] = is_g * x[c]
    return f.astype(float).fillna(0.0)


@dataclass
class Prediction:
    cells: pd.DataFrame  # site_id, species_id, p_<wave>..., p_loss, evidence
    alpha: np.ndarray = field(repr=False)  # filtered state probabilities (n, T, 2)
    trans: list = field(repr=False)  # transition matrices per step (n, 2, 2)


class GhostModel:
    def __init__(self, options: Options | None = None):
        self.o = options or Options()

    def fit(self, tb: dict, d: pd.DataFrame, h: pd.DataFrame, truth: pd.DataFrame) -> "GhostModel":
        self.waves = sorted(d.wave.unique())
        self.guilds = sorted(tb["species"].guild.unique())
        self.species = tb["species"]
        z = d[["site_id", "species_id", "wave"]].merge(truth, on=["site_id", "species_id", "wave"], how="left").occupied.to_numpy()
        lab = ~np.isnan(z)
        X = survey_features(d, self.o, self.guilds)
        self.det = DetectionModel(self.o).fit(X[lab], observation(d, self.o)[lab], z[lab])
        t = truth.pivot_table("occupied", ["site_id", "species_id"], "wave").dropna().reset_index()
        keys = t[["site_id", "species_id"]]
        if self.o.dynamic:
            self.init = _lr(0.3).fit(cell_features(keys.assign(wave=self.waves[0]), h, self.species), t[self.waves[0]])
            steps = [keys.assign(wave=b, prev=t[a].to_numpy(), now=t[b].to_numpy()) for a, b in zip(self.waves, self.waves[1:])]
            tr = pd.concat(steps, ignore_index=True)
            F = cell_features(tr[["site_id", "species_id", "wave"]], h, self.species)
            self.persist = _lr(0.3).fit(F[tr.prev.to_numpy() == 1], tr.now[tr.prev == 1])
            self.colonise = _lr(0.3).fit(F[tr.prev.to_numpy() == 0], tr.now[tr.prev == 0])
        else:
            long = t.melt(["site_id", "species_id"], self.waves, "wave", "occ")
            self.psi = _lr(0.3).fit(cell_features(long[["site_id", "species_id", "wave"]], h, self.species), long.occ)
        return self

    def evidence(self, d: pd.DataFrame) -> pd.DataFrame:
        X = survey_features(d, self.o, self.guilds)
        llr = d[["site_id", "species_id", "wave"]].assign(llr=self.det.loglik_ratio(X, observation(d, self.o)))
        return llr.groupby(["site_id", "species_id", "wave"]).llr.sum().unstack().reindex(columns=self.waves).fillna(0.0)

    def predict(self, d: pd.DataFrame, h: pd.DataFrame) -> Prediction:
        E = self.evidence(d)
        keys = E.index.to_frame(index=False)
        n, T = len(keys), len(self.waves)
        L = np.stack([np.ones((n, T)), np.exp(np.clip(E.to_numpy(), -40, 40))], -1)  # (n, T, 2), relative
        if self.o.dynamic:
            pi = self.init.predict_proba(cell_features(keys.assign(wave=self.waves[0]), h, self.species))[:, 1]
            trans = []
            for w in self.waves[1:]:
                F = cell_features(keys.assign(wave=w), h, self.species)
                p, c = self.persist.predict_proba(F)[:, 1], self.colonise.predict_proba(F)[:, 1]
                trans.append(np.stack([np.c_[1 - c, c], np.c_[1 - p, p]], 1))
        else:
            psi = np.stack([self.psi.predict_proba(cell_features(keys.assign(wave=w), h, self.species))[:, 1] for w in self.waves], 1)
            pi = psi[:, 0]
            trans = [np.stack([np.c_[1 - psi[:, t], psi[:, t]]] * 2, 1) for t in range(1, T)]
        alpha, ll = forward(pi, trans, L)
        beta = backward(trans, L)
        post = alpha * beta
        post /= post.sum(2, keepdims=True)
        cells = keys.copy()
        for i, w in enumerate(self.waves):
            cells["p_" + w] = post[:, i, 1]
            cells["llr_" + w] = E[w].to_numpy()
        early = list(range(max(1, T // 2)))
        cells["p_loss"] = loss_probability(pi, trans, L, ll, early)
        cells["p_gain"] = loss_probability(pi, trans, L, ll, early, gain=True)
        return Prediction(cells, alpha, trans)


def forward(pi, trans, L):
    n, T, _ = L.shape
    a = np.zeros((n, T, 2))
    ll = np.zeros(n)
    a[:, 0] = np.c_[1 - pi, pi] * L[:, 0]
    s = a[:, 0].sum(1)
    a[:, 0] /= s[:, None]
    ll += np.log(s)
    for t in range(1, T):
        a[:, t] = np.einsum("nf,nft->nt", a[:, t - 1], trans[t - 1]) * L[:, t]
        s = a[:, t].sum(1)
        a[:, t] /= s[:, None]
        ll += np.log(s)
    return a, ll


def backward(trans, L):
    n, T, _ = L.shape
    b = np.ones((n, T, 2))
    for t in range(T - 2, -1, -1):
        b[:, t] = np.einsum("nft,nt->nf", trans[t], b[:, t + 1] * L[:, t + 1])
        b[:, t] /= b[:, t].sum(1, keepdims=True)
    return b


def loss_probability(pi, trans, L, ll, early: list[int], gain: bool = False) -> np.ndarray:
    """Loss: present in at least one early wave and absent in the last. Gain: absent in all early waves, present in the last.
    Computed exactly with forward passes in which some states are forbidden."""
    T = L.shape[1]

    def constrained(mask: dict[int, int]) -> np.ndarray:
        M = L.copy()
        for t, keep in mask.items():
            M[:, t, 1 - keep] = 0
        _, ll_constrained = forward(pi, trans, M + 1e-300)
        return np.exp(ll_constrained - ll)

    last = T - 1
    none_early = {t: 0 for t in early}
    if gain:
        return np.clip(constrained({**none_early, last: 1}), 0, 1)
    p_last_absent = constrained({last: 0})
    return np.clip(p_last_absent - constrained({**none_early, last: 0}), 0, 1)


def sample_paths(alpha: np.ndarray, trans: list, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Forward-filter backward-sample: joint posterior draws of occupancy paths, shape (draws, n, T)."""
    n, T, _ = alpha.shape
    Z = np.zeros((draws, n, T), np.int8)
    Z[:, :, -1] = rng.random((draws, n)) < alpha[:, -1, 1]
    idx = np.arange(n)
    for t in range(T - 2, -1, -1):
        nxt = Z[:, :, t + 1]
        w1 = alpha[:, t, 1] * trans[t][idx, 1, nxt]
        w0 = alpha[:, t, 0] * trans[t][idx, 0, nxt]
        Z[:, :, t] = rng.random((draws, n)) < w1 / (w0 + w1)
    return Z
