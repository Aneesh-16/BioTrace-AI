"""Image preprocessing shared by training and inference."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .audio import MediaError

IMAGE_PREPROCESS_VERSION = "image-1"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)
Image.MAX_IMAGE_PIXELS = 120_000_000


def load_image(path: str | Path) -> Image.Image:
    """Decode fully, apply EXIF orientation and return RGB."""
    try:
        with Image.open(path) as im:
            im.load()
            return ImageOps.exif_transpose(im).convert("RGB")
    except Exception as exc:
        raise MediaError(f"cannot decode image: {exc}") from exc


def assess_image(img: Image.Image, cfg) -> dict:
    """Blur, exposure and contrast. Thresholds are heuristics, configurable and not species-specific."""
    g = np.asarray(img.convert("L"))
    scale = 512 / max(g.shape)
    if scale < 1:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    blur = float(cv2.Laplacian(g, cv2.CV_64F).var())
    mean, dark, bright = float(g.mean()), float((g < 10).mean()), float((g > 245).mean())
    sharp = np.clip((np.log(blur + 1) - np.log(cfg.blur_low + 1)) / (np.log(cfg.blur_good + 1) - np.log(cfg.blur_low + 1)), 0, 1)
    exposure = np.clip(1 - max(0.0, dark - 0.4) * 1.6 - max(0.0, bright - 0.2) * 1.5, 0, 1) * np.clip(mean / 40, 0.2, 1)
    return {"quality_score": round(float((0.25 + 0.75 * sharp) * exposure), 4), "blur_variance": round(blur, 2),
            "is_blurred": bool(blur < cfg.blur_low), "mean_brightness": round(mean, 2), "dark_fraction": round(dark, 4),
            "bright_fraction": round(bright, 4), "width": img.width, "height": img.height}


def valid_box(box, min_side: float = 0.01) -> list[float] | None:
    """Clip a normalised [x, y, w, h] box to the image; None when degenerate."""
    if box is None or len(box) != 4 or not np.isfinite(np.asarray(box, float)).all():
        return None
    x, y, w, h = map(float, box)
    x0, y0, x1, y1 = max(0.0, x), max(0.0, y), min(1.0, x + w), min(1.0, y + h)
    return None if x1 - x0 < min_side or y1 - y0 < min_side else [x0, y0, x1 - x0, y1 - y0]


def iou(a, b) -> float:
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    inter = max(0.0, w) * max(0.0, h)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-12)


def crop_box(img: Image.Image, box, padding: float = 0.1) -> Image.Image:
    """Square-ish crop around the animal, so later resizing does not distort its proportions."""
    W, H = img.size
    x, y, w, h = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    side = max(w, h) * (1 + 2 * padding)
    cx, cy = x + w / 2, y + h / 2
    sw, sh = min(side, W), min(side, H)
    left, top = min(max(0, cx - sw / 2), W - sw), min(max(0, cy - sh / 2), H - sh)
    return img.crop((int(left), int(top), int(np.ceil(left + sw)), int(np.ceil(top + sh))))


def to_tensor_array(img: Image.Image, size: int) -> np.ndarray:
    """Short side to `size` (bicubic), centre crop, ImageNet normalisation: the DINOv2 evaluation transform shape."""
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.Resampling.BICUBIC)
    left, top = (img.width - size) // 2, (img.height - size) // 2
    a = np.asarray(img.crop((left, top, left + size, top + size)), np.float32) / 255
    return ((a - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)


def hog(gray: np.ndarray, cell: int = 16, bins: int = 8) -> np.ndarray:
    """Histogram of oriented gradients with 2x2-cell block normalisation."""
    g = gray.astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)
    mag, ang = np.hypot(gx, gy), np.mod(np.arctan2(gy, gx), np.pi)
    b = np.minimum((ang / np.pi * bins).astype(int), bins - 1)
    rows, cols = np.indices(g.shape) // cell
    H, W = g.shape[0] // cell, g.shape[1] // cell
    hist = np.bincount(((rows * W + cols) * bins + b).ravel(), mag.ravel(), H * W * bins).reshape(H, W, bins)
    blocks = np.concatenate([hist[:-1, :-1], hist[1:, :-1], hist[:-1, 1:], hist[1:, 1:]], -1)
    blocks = np.minimum(blocks / (np.linalg.norm(blocks, axis=-1, keepdims=True) + 1e-3), 0.2)
    return blocks.ravel()


def handcrafted_features(img: Image.Image) -> np.ndarray:
    """HOG shape plus HSV colour histogram and colour moments."""
    small = np.asarray(img.resize((96, 96), Image.Resampling.BILINEAR))
    h = hog(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    hist = [np.histogram(hsv[..., c], bins=b, range=(0, r))[0] / hsv[..., 0].size
            for c, b, r in ((0, 18, 180), (1, 8, 256), (2, 8, 256))]
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).reshape(-1, 3) / 255.0
    return np.concatenate([h, *hist, lab.mean(0), lab.std(0)]).astype(np.float32)


def phash(img: Image.Image) -> int:
    """64-bit DCT perceptual hash."""
    g = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.LANCZOS), np.float32)
    d = cv2.dct(g)[:8, :8].ravel()
    bits = d > np.median(d[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def camera_trap_augment(img: Image.Image, cfg, rng: np.random.Generator) -> Image.Image:
    """Training-only degradation towards camera-trap conditions: infrared night, darkness, motion blur, partial view, sensor noise."""
    from PIL import ImageEnhance, ImageFilter
    out = img
    if rng.random() < cfg.partial_crop_prob:
        w, h = out.size
        keep = rng.uniform(0.6, 0.9)
        cw, ch = int(w * (keep if rng.random() < 0.5 else 1)), int(h * (keep if rng.random() < 0.5 else 1))
        x, y = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
        out = out.crop((x, y, x + cw, y + ch))
    if rng.random() < cfg.night_ir_prob:
        out = ImageEnhance.Contrast(out.convert("L").convert("RGB")).enhance(rng.uniform(0.5, 0.9))
    elif rng.random() < cfg.dark_prob:
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.25, 0.6))
    if rng.random() < cfg.blur_prob:
        out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0) * cfg.max_blur_fraction * max(out.size)))
    if rng.random() < cfg.noise_prob:
        a = np.asarray(out, np.int16) + rng.normal(0, rng.uniform(4, 14), (out.size[1], out.size[0], 3)).astype(np.int16)
        out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return out


def blur_image(img: Image.Image, radius: float) -> Image.Image:
    from PIL import ImageFilter
    return img.filter(ImageFilter.GaussianBlur(radius))
