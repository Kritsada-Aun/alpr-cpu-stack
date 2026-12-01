from datetime import datetime, timezone
from typing import Optional
from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class FrameMessage(BaseModel):
    """ส่งจาก ingest -> detector"""
    camera_id: str
    frame_id: int
    timestamp: datetime = Field(default_factory=utc_now)
    width: int
    height: int
    image_b64: str  # ภาพ JPEG เข้ารหัส base64


class PlateCropMessage(BaseModel):
    """ส่งจาก detector -> ocr"""
    camera_id: str
    track_id: int
    timestamp: datetime = Field(default_factory=utc_now)
    det_confidence: float
    vehicle_type: str = "unknown"
    direction: str = "unknown"
    bbox: list[int]  # [x1, y1, x2, y2]
    snapshot_path: str
    plate_crop_path: str
    crop_b64: str  # ภาพครอปเฉพาะป้ายทะเบียน (JPEG base64)


class PlateEventMessage(BaseModel):
    """ส่งจาก ocr -> api / แจ้งเตือน และบันทึกลง PostgreSQL"""
    camera_id: str
    track_id: int
    plate_text: str
    plate_province: Optional[str] = None
    confidence: float
    vehicle_type: str = "unknown"
    direction: str = "unknown"
    snapshot_path: Optional[str] = None
    plate_crop_path: Optional[str] = None
    detected_at: datetime = Field(default_factory=utc_now)