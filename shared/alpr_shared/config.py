import logging
import os
from pathlib import Path
from typing import Optional
import yaml
from pydantic import BaseModel, Field


class TripwireConfig(BaseModel):
    start: list[float]
    end: list[float]
    direction: str = "in"


class CameraConfig(BaseModel):
    id: str
    name: str
    enabled: bool = True
    source: str
    detect_fps: int = 5
    reconnect_delay_sec: int = 5
    min_plate_confidence: float = 0.45
    roi: list[list[float]] = Field(default_factory=list)
    tripwire: Optional[TripwireConfig] = None


def load_cameras_config(path: str = "/app/config/cameras.yaml") -> list[CameraConfig]:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Camera config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    defaults = raw.get("defaults", {})
    cameras: list[CameraConfig] = []

    for cam in raw.get("cameras", []):
        merged = {**defaults, **cam}
        cfg = CameraConfig.model_validate(merged)
        if cfg.enabled:
            cameras.append(cfg)

    return cameras


def setup_logger(service_name: str) -> logging.Logger:
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    logging.basicConfig(
        level=level,
        format=f"%(asctime)s | %(levelname)-7s | {service_name} | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger(service_name)