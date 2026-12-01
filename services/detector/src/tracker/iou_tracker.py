from dataclasses import dataclass, field
from typing import Optional

from src.analytics.geometry import bbox_center
from src.engines.base import Detection


def compute_iou(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter = inter_w * inter_h
    if inter == 0:
        return 0.0

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    bbox: tuple[int, int, int, int]
    confidence: float
    prev_center: Optional[tuple[float, float]] = None
    center: tuple[float, float] = field(init=False)
    hits: int = 1
    missed: int = 0
    emitted: bool = False

    def __post_init__(self) -> None:
        self.center = bbox_center(self.bbox)

    def update(self, det: Detection) -> None:
        self.prev_center = self.center
        self.bbox = det.bbox
        self.confidence = det.confidence
        self.center = bbox_center(det.bbox)
        self.hits += 1
        self.missed = 0


class IoUTracker:
    def __init__(self, iou_threshold: float = 0.25, max_missed: int = 8) -> None:
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: dict[int, Track] = {}

    def update(self, detections: list[Detection]) -> list[Track]:
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        pairs: list[tuple[float, int, int]] = []
        for tid, track in self._tracks.items():
            for idx, det in enumerate(detections):
                iou = compute_iou(track.bbox, det.bbox)
                if iou >= self.iou_threshold:
                    pairs.append((iou, tid, idx))

        pairs.sort(key=lambda x: x[0], reverse=True)
        for _iou, tid, idx in pairs:
            if tid in matched_tracks or idx in matched_dets:
                continue
            self._tracks[tid].update(detections[idx])
            matched_tracks.add(tid)
            matched_dets.add(idx)

        # อัปเดต track ที่หายไปและลบตัวที่หมดอายุ
        expired: list[int] = []
        for tid, track in self._tracks.items():
            if tid not in matched_tracks:
                track.missed += 1
                if track.missed > self.max_missed:
                    expired.append(tid)
        for tid in expired:
            del self._tracks[tid]

        # สร้าง track ใหม่ให้ detection ที่ยังไม่จับคู่
        for idx, det in enumerate(detections):
            if idx not in matched_dets:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = Track(
                    track_id=tid, bbox=det.bbox, confidence=det.confidence
                )
                matched_tracks.add(tid)

        return [self._tracks[tid] for tid in matched_tracks]