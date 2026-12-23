"""Upload validation and storage. Client file names are never used as paths."""
from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

from backend.errors import ApiError
from common.schema import AUDIO_EXT, IMAGE_EXT
from data_validation.integrity import signature_ok
from preprocessing.audio import MediaError, load_audio
from preprocessing.image import load_image

MIME = {".wav": "audio/wav", ".flac": "audio/flac", ".mp3": "audio/mpeg", ".ogg": "audio/ogg", ".png": "image/png",
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


@dataclass
class StoredFile:
    modality: str
    path: str
    original_name: str
    content_type: str
    size_bytes: int
    sha256: str


class MediaStore:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def resolve(self, relative: str) -> Path:
        p = (self.root / relative).resolve()
        if not p.is_relative_to(self.root):
            raise ApiError(400, "INVALID_PATH", "invalid media path")
        return p

    def delete(self, files: list[StoredFile]) -> None:
        for f in files:
            self.resolve(f.path).unlink(missing_ok=True)

    async def save(self, upload: UploadFile, modality: str, max_mb: int) -> StoredFile:
        name = Path((upload.filename or "upload").replace("\\", "/")).name[:200]
        ext, allowed = Path(name).suffix.lower(), AUDIO_EXT if modality == "audio" else IMAGE_EXT
        if ext not in allowed:
            raise ApiError(415, "UNSUPPORTED_FORMAT", f"{name}: allowed {modality} formats are {', '.join(sorted(allowed))}")
        rel = f"{modality}/{uuid.uuid4().hex}{ext}"
        path, digest, size = self.resolve(rel), hashlib.sha256(), 0
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(path, "wb") as fh:
                while chunk := await upload.read(1 << 20):
                    size += len(chunk)
                    if size > max_mb * 2**20:
                        raise ApiError(413, "FILE_TOO_LARGE", f"{name} exceeds the {max_mb} MB limit")
                    digest.update(chunk)
                    fh.write(chunk)
            if size == 0:
                raise ApiError(422, "EMPTY_FILE", f"{name} is empty")
            if not signature_ok(path):
                raise ApiError(415, "CONTENT_MISMATCH", f"{name}: the content does not match the {ext} extension")
            try:
                load_audio(path, 1.0) if modality == "audio" else load_image(path)
            except MediaError as exc:
                raise ApiError(422, "UNREADABLE_MEDIA", f"{name}: {exc}") from exc
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return StoredFile(modality, rel, name, MIME[ext], size, digest.hexdigest())
