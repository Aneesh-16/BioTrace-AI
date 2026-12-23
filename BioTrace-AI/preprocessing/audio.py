"""Audio preprocessing shared by training and inference. Raw files are never modified."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

AUDIO_PREPROCESS_VERSION = "audio-1"
EPS = 1e-10


class MediaError(ValueError):
    """File cannot be decoded or is unusable."""


@dataclass
class Audio:
    samples: np.ndarray            # mono float32 at the native rate
    sample_rate: int
    path: str | None = None
    truncated: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate


@dataclass
class Windows:
    samples: np.ndarray            # (n, length)
    valid: np.ndarray              # valid samples per window; the rest is padding
    starts: np.ndarray             # seconds
    sample_rate: int
    duration: float
    time_scale: int = 1            # >1 when the signal was time-expanded

    @property
    def padding_mask(self) -> np.ndarray:
        """True where a sample is padding."""
        return np.arange(self.samples.shape[1])[None, :] >= self.valid[:, None]

    def intervals(self) -> list[tuple[float, float]]:
        return [(float(s), float(min(s + v / self.sample_rate / self.time_scale, self.duration))) for s, v in zip(self.starts, self.valid)]


def load_audio(path: str | Path, max_seconds: float | None = None) -> Audio:
    try:
        with sf.SoundFile(str(path)) as f:
            sr, total = f.samplerate, f.frames
            frames = -1 if max_seconds is None else int(max_seconds * sr)
            data = f.read(frames, dtype="float32", always_2d=True)
            meta = {"channels": f.channels, "subtype": f.subtype, "format": f.format}
    except Exception as exc:
        raise MediaError(f"cannot decode audio: {exc}") from exc
    if data.size == 0:
        raise MediaError("audio file contains no samples")
    mono = data.mean(axis=1)
    if not np.isfinite(mono).all():
        raise MediaError("audio contains NaN or infinite samples")
    return Audio(mono, sr, str(path), truncated=0 < len(mono) < total, meta=meta)


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    return x if src == dst else librosa.resample(x, orig_sr=src, target_sr=dst, res_type="soxr_hq").astype(np.float32)


def dbfs(x: np.ndarray) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + EPS))


def normalise(x: np.ndarray, cfg) -> np.ndarray:
    """RMS normalisation with a gain ceiling, so silence stays quiet, and a peak limit."""
    level = dbfs(x)
    if level < cfg.silence_dbfs:
        return x
    gain = 10 ** (min(cfg.target_rms_dbfs - level, cfg.max_gain_db) / 20)
    y = x * gain
    peak = float(np.abs(y).max())
    return (y / peak * 0.99 if peak > 0.99 else y).astype(np.float32)


def high_band_fraction(x: np.ndarray, sr: int, cutoff_hz: float) -> float:
    """Share of spectral energy above cutoff (what a lower-rate encoder cannot see)."""
    if sr / 2 <= cutoff_hz:
        return 0.0
    S = np.abs(librosa.stft(x, n_fft=1024, hop_length=512)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    keep = f > 100     # ignore DC / handling rumble
    return float(S[f > cutoff_hz].sum() / (S[keep].sum() + EPS))


def assess_audio(audio: Audio, cfg) -> dict:
    """Signal-level quality only. It says nothing about whether the sound is biological."""
    x, sr = audio.samples, audio.sample_rate
    frame = max(256, int(0.025 * sr))
    n = max(1, len(x) // frame)
    rms = np.sqrt(np.mean(librosa.util.fix_length(x, size=n * frame).reshape(n, frame) ** 2, axis=1) + EPS**2)
    db = 20 * np.log10(rms + EPS)
    clipping = float(np.mean(np.abs(x) >= cfg.clipping_level))
    silent = float(np.mean(db < cfg.silence_dbfs))
    spectrum = np.abs(librosa.stft(x, n_fft=1024, hop_length=512)) ** 2
    mean_spec = spectrum.mean(axis=1)[4:] + EPS
    temporal = float(np.percentile(db, 95) - np.percentile(db, 10)) if n > 4 else 0.0
    # Steady narrow-band callers (e.g. insects) have little temporal contrast but strong spectral contrast.
    spectral = float(10 * np.log10(np.percentile(mean_spec, 99) / np.median(mean_spec)))
    contrast = max(min(temporal, 60.0), spectral)
    is_silent = bool(silent > 0.98)
    score = 0.0 if is_silent else (0.3 + 0.7 * np.clip(contrast / 25, 0, 1)) * (1 - min(1.0, clipping * 10)) \
        * min(1.0, audio.duration / 1.0)
    return {"quality_score": round(float(score), 4), "duration_seconds": round(audio.duration, 3),
            "native_sample_rate": sr, "rms_dbfs": round(dbfs(x), 2), "clipping_fraction": round(clipping, 5),
            "silence_fraction": round(silent, 4), "contrast_db": round(contrast, 2), "is_silent": is_silent}


def segment(x: np.ndarray, sr: int, window_s: float, overlap: float) -> Windows:
    size, hop = int(round(window_s * sr)), max(1, int(round(window_s * sr * (1 - overlap))))
    starts = [0]
    while starts[-1] + size < len(x):
        starts.append(starts[-1] + hop)
    out, valid = np.zeros((len(starts), size), np.float32), np.zeros(len(starts), np.int64)
    for i, s in enumerate(starts):
        chunk = x[s:s + size]
        out[i, :len(chunk)], valid[i] = chunk, len(chunk)
    return Windows(out, valid, np.array(starts) / sr, sr, len(x) / sr)


def prepare_windows(audio: Audio, cfg, target_sr: int) -> tuple[Windows, dict]:
    """Native recording -> normalised, encoder-rate windows. Returns the windows and their provenance."""
    hf = high_band_fraction(audio.samples, audio.sample_rate, target_sr / 2)
    policy, info = cfg.high_frequency, {"version": AUDIO_PREPROCESS_VERSION, "native_sample_rate": audio.sample_rate,
                                        "target_sample_rate": target_sr, "high_band_energy_fraction": round(hf, 4),
                                        "high_frequency_policy": "none", "time_scale": 1}
    x = audio.samples
    window_s = cfg.window_seconds
    if hf >= policy.energy_fraction:
        info["high_frequency_policy"] = policy.policy
        if policy.policy == "time_expand":
            # Slow playback: frequencies divide by the factor, keeping ultrasonic structure in band.
            k = int(policy.time_expand_factor)
            x = resample(x, audio.sample_rate, target_sr * k)
            w = segment(normalise(x, cfg), target_sr, window_s, cfg.overlap)
            w.starts, w.duration, w.time_scale, info["time_scale"] = w.starts / k, audio.duration, k, k
            return w, info
    x = normalise(resample(x, audio.sample_rate, target_sr), cfg)
    return segment(x, target_sr, window_s, cfg.overlap), info


def log_mel(x: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 320, n_mels: int = 64) -> np.ndarray:
    return librosa.power_to_db(librosa.feature.melspectrogram(y=x, sr=sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels) + EPS)


def acoustic_features(x: np.ndarray, sr: int, mel_cfg) -> np.ndarray:
    """Handcrafted descriptor: MFCC + deltas, log-mel statistics, RMS and spectral shape (mean/std/percentiles)."""
    n_fft, hop = mel_cfg.n_fft, mel_cfg.hop
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop))
    P = S**2
    mel = librosa.power_to_db(librosa.feature.melspectrogram(S=P, sr=sr, n_mels=mel_cfg.n_mels) + EPS)
    mfcc = librosa.feature.mfcc(S=mel, n_mfcc=20)
    delta = np.diff(mfcc, axis=1) if mfcc.shape[1] > 1 else np.zeros((20, 1))
    nyq = sr / 2
    shape = np.vstack([
        librosa.feature.spectral_centroid(S=S, sr=sr) / nyq, librosa.feature.spectral_bandwidth(S=S, sr=sr) / nyq,
        librosa.feature.spectral_rolloff(S=S, sr=sr) / nyq, librosa.feature.spectral_flatness(S=S),
        np.log10(librosa.feature.rms(S=S, frame_length=n_fft) + EPS),
    ])
    contrast = np.percentile(mel, 95, axis=1) - np.percentile(mel, 25, axis=1)
    mel_shape = mel.mean(axis=1) - mel.mean()
    flux = np.abs(np.diff(mel, axis=1)).mean(axis=1) if mel.shape[1] > 1 else np.zeros(mel.shape[0])
    v = np.concatenate([mfcc[1:].mean(1), mfcc.std(1), delta.std(1), mel_shape, contrast, flux,
                        shape.mean(1), shape.std(1), np.percentile(shape, 90, axis=1)])
    return np.nan_to_num(v).astype(np.float32)


def fingerprint(audio: Audio) -> np.ndarray:
    """Coarse time-frequency signature for near-duplicate detection (robust to gain and re-encoding)."""
    x = resample(audio.samples[: audio.sample_rate * 30], audio.sample_rate, 16000)
    if len(x) < 2048:
        x = np.pad(x, (0, 2048 - len(x)))
    mel = log_mel(x, 16000, 1024, 512, 32)
    mel = np.maximum(mel, mel.max() - 50)
    cols = np.array_split(np.arange(mel.shape[1]), min(24, mel.shape[1]))
    sig = np.stack([mel[:, c].mean(1) for c in cols], 1)
    sig = np.pad(sig, ((0, 0), (0, 24 - sig.shape[1]))).ravel()
    sig = sig - sig.mean()
    return (sig / (np.linalg.norm(sig) + EPS)).astype(np.float32)


def spectrogram_png(path: str | Path, out: str | Path, max_seconds: float = 60, intervals=None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    audio = load_audio(path, max_seconds)
    mel = log_mel(audio.samples, audio.sample_rate, 2048, 512, 128)
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(mel - mel.max(), sr=audio.sample_rate, hop_length=512, x_axis="time", y_axis="mel",
                                   ax=ax, vmin=-80, vmax=0, cmap="magma")
    for start, end in intervals or []:
        ax.axvspan(start, end, fill=False, edgecolor="cyan", linewidth=1.5)
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title("Log-mel spectrogram (native sampling rate)")
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return Path(out)


# --- training-only augmentation -------------------------------------------------------------------------------------

def mix_noise(x: np.ndarray, noise: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    if len(noise) < len(x):
        noise = np.tile(noise, int(np.ceil(len(x) / len(noise))))
    start = int(rng.integers(0, len(noise) - len(x) + 1))
    n = noise[start:start + len(x)]
    ps, pn = np.mean(x**2) + EPS, np.mean(n**2) + EPS
    return (x + n * np.sqrt(ps / (pn * 10 ** (snr_db / 10)))).astype(np.float32)


def augment(x: np.ndarray, sr: int, cfg, rng: np.random.Generator, noise: np.ndarray | None = None) -> tuple[np.ndarray, bool]:
    """Returns the augmented signal and whether background noise was added."""
    y, mixed = x.copy(), False
    if noise is not None and rng.random() < cfg.noise_mix_prob:
        y, mixed = mix_noise(y, noise, rng.uniform(*cfg.snr_db), rng), True
    y = y * 10 ** (rng.uniform(*cfg.gain_db) / 20)
    y = np.roll(y, int(rng.uniform(-1, 1) * cfg.max_shift_seconds * sr))
    if rng.random() < cfg.time_mask_prob:
        n = int(rng.uniform(0, cfg.max_time_mask_seconds) * sr)
        s = int(rng.integers(0, max(1, len(y) - n)))
        y[s:s + n] = 0
    if rng.random() < cfg.freq_mask_prob:
        S = librosa.stft(y)
        width = max(1, int(rng.uniform(0, cfg.max_freq_mask_hz) / (sr / 2) * S.shape[0]))
        s = int(rng.integers(0, S.shape[0] - width))
        S[s:s + width] = 0
        y = librosa.istft(S, length=len(y))
    return np.clip(y, -1, 1).astype(np.float32), mixed
