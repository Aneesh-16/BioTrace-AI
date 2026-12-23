"""File-level integrity: existence, format, decoding and measured quality."""
from __future__ import annotations

from pathlib import Path

from common.io import sha256_file
from common.schema import AUDIO_EXT, IMAGE_EXT
from preprocessing.audio import MediaError, assess_audio, fingerprint, load_audio
from preprocessing.image import assess_image, load_image, phash

MAGIC = {".wav": (b"RIFF", b"RF64"), ".flac": (b"fLaC",), ".ogg": (b"OggS",), ".png": (b"\x89PNG",),
         ".jpg": (b"\xff\xd8\xff",), ".jpeg": (b"\xff\xd8\xff",), ".mp3": (b"ID3", b"\xff\xfb", b"\xff\xf3", b"\xff\xf2", b"\xff\xfa")}


def signature_ok(path: str | Path) -> bool:
    """File content must match its extension."""
    with open(path, "rb") as fh:
        head = fh.read(16)
    return head.startswith(MAGIC.get(Path(path).suffix.lower(), ()))


def inspect_media(path: str | None, modality: str, cfg) -> dict:
    """Never raises. `error` is set when the file is unusable."""
    out: dict = {"error": None, "checksum": None, "metrics": {}, "signature": None}
    if not path or not Path(path).is_file():
        return {**out, "error": "file missing"}
    ext = Path(path).suffix.lower()
    if ext not in (AUDIO_EXT if modality == "audio" else IMAGE_EXT):
        return {**out, "error": f"unsupported {modality} format {ext}"}
    out["checksum"] = sha256_file(path)
    if not signature_ok(path):
        return {**out, "error": "file content does not match its extension"}
    try:
        if modality == "audio":
            audio = load_audio(path, cfg.audio.max_seconds)
            out["metrics"], out["signature"] = assess_audio(audio, cfg.audio), fingerprint(audio)
        else:
            img = load_image(path)
            out["metrics"], out["signature"] = assess_image(img, cfg.image), phash(img)
    except MediaError as exc:
        out["error"] = str(exc)
    return out
