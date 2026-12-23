"""Backend settings from environment variables (prefix BIOTRACE_) or a .env file."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from common.config import ROOT


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BIOTRACE_", env_file=ROOT / ".env", extra="ignore", protected_namespaces=())

    database_url: str = f"sqlite:///{(ROOT / 'outputs' / 'biotrace.db').as_posix()}"
    bundle: Path = ROOT / "outputs" / "biotrace_bundle.zip"
    config: str = "configs/local.yaml"           # weights folder and device only; model settings come from the bundle
    media_dir: Path = ROOT / "outputs" / "media"
    max_audio_mb: int = 100
    max_image_mb: int = 25
    max_images: int = 20
    cors_origins: str = "http://localhost:3000,http://localhost:5173"
    api_key: str | None = None                   # when set, writing endpoints need the X-API-Key header
    workers: int = 1
    recluster_every: int = 25                    # new unfamiliar subjects before automatic reclustering; 0 = never
    coordinate_decimals: int = 2                 # rounding in map output, to protect sensitive species locations
    population_config: str = "configs/population.yaml"   # Ghost Population analysis (works without a model bundle)


@lru_cache
def get_settings() -> Settings:
    return Settings()
