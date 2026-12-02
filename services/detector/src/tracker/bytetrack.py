from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..engines.vehicle_engine import VehicleDetection


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def greedy_match(
    iou_mat: np.ndarray, iou_thresh: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    matches: list[tuple[int, int]] = []
    unmatched_a = set(range(iou_mat.shape[0]))
    unmatched_b = set(range(iou_mat.shape[1]))
    if iou_mat.size == 0:
        return matches, sorted(unmatched_a), sorted(unmatched_b)

    flat_indices = np.argsort(iou_mat, axis=None)[::-1]
    cols = iou_mat.shape[1]
    for flat_idx in flat_indices:
        val = float(iou_mat.flat[flat_idx])
        if val < iou_thresh:
            break
        r, c = divmod(int(flat_idx), cols)
        if r in unmatched_a and c in unmatched_b:
            matches.append((r, c))
            unmatched_a.remove(r)
            unmatched_b.remove(c)
    return matches, sorted(unmatched_a), sorted(unmatched_b)


def score_plate_quality(
    plate_bgr: np.ndarray,
    plate_conf: float,
    plate_bbox: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
) -> tuple[float, float]:
    ph, pw = plate_bgr.shape[:2]
    if pw < 20 or ph < 10:
        return 0.0, 0.0

    gray = cv2.cvtColor(plate_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    sharp_norm = min(1.0, sharpness / 350.0)
    area_norm = min(1.0, (pw * ph) / 4500.0)

    x1, y1, x2, y2 = plate_bbox
    margin = 6
    near_border = x1 <= margin or y1 <= margin or x2 >= frame_w - margin or y2 >= frame_h - margin
    border_factor = 0.60 if near_border else 1.0

    score = plate_conf * (0.40 + 0.60 * sharp_norm) * (0.40 + 0.60 * area_norm) * border_factor
    return float(score), sharpness


@dataclass
class VehicleTrack:
    track_id: int
    camera_id: str
    bbox: np.ndarray
    conf: float
    first_seen_ts: float
    last_seen_ts: float
    first_frame_id: str
    last_frame_id: str
    hits: int = 1
    missed: int = 0
    vx: float = 0.0
    vy: float = 0.0
    class_votes: Counter = field(default_factory=Counter)

    # สถานะ Best-Shot ป้ายทะเบียน
    best_plate_score: float = 0.0
    best_plate_conf: float = 0.0
    best_plate_sharpness: float = 0.0
    best_plate_frame_id: str = ""
    best_plate_ts: float = 0.0
    best_plate_bbox: tuple[int, int, int, int] | None = None
    best_vehicle_bbox: tuple[int, int, int, int] | None = None
    best_plate_crop: np.ndarray | None = None
    plate_hits: int = 0
    emitted: bool = False

    @property
    def vehicle_type(self) -> str:
        return self.class_votes.most_common(1)[0][0] if self.class_votes else "car"

    def predict(self, frame_w: int, frame_h: int) -> None:
        damp = 0.85 ** self.missed
        self.bbox[0] = np.clip(self.bbox[0] + self.vx * damp, 0, frame_w - 1)
        self.bbox[1] = np.clip(self.bbox[1] + self.vy * damp, 0, frame_h - 1)
        self.bbox[2] = np.clip(self.bbox[2] + self.vx * damp, 1, frame_w)
        self.bbox[3] = np.clip(self.bbox[3] + self.vy * damp, 1, frame_h)

    def update(self, det: VehicleDetection, frame_id: str, ts: float) -> None:
        nb = np.array(det.bbox, dtype=np.float32)
        old_cx = (self.bbox[0] + self.bbox[2]) * 0.5
        old_cy = (self.bbox[1] + self.bbox[3]) * 0.5
        new_cx = (nb[0] + nb[2]) * 0.5
        new_cy = (nb[1] + nb[3]) * 0.5

        self.vx = 0.65 * self.vx + 0.35 * (new_cx - old_cx)
        self.vy = 0.65 * self.vy + 0.35 * (new_cy - old_cy)

        self.bbox = nb
        self.conf = det.confidence
        self.last_seen_ts = ts
        self.last_frame_id = frame_id
        self.hits += 1
        self.missed = 0
        self.class_votes[det.label] += 1


class ByteTrackLite:
    def __init__(
        self,
        camera_id: str,
        high_conf: float = 0.35,
        low_conf: float = 0.15,
        iou_high: float = 0.30,
        iou_low: float = 0.20,
        min_hits: int = 3,
        max_age: int = 25,
    ) -> None:
        self.camera_id = camera_id
        self.high_conf = high_conf
        self.low_conf = low_conf
        self.iou_high = iou_high
        self.iou_low = iou_low
        self.min_hits = min_hits
        self.max_age = max_age

        self.next_id = 1
        self.active_tracks: list[VehicleTrack] = []
        self.last_activity_ts = time.time()

    def is_confirmed(self, trk: VehicleTrack) -> bool:
        return trk.hits >= self.min_hits

    def update(
        self,
        detections: list[VehicleDetection],
        frame_id: str,
        ts: float,
        frame_w: int,
        frame_h: int,
    ) -> list[VehicleTrack]:
        self.last_activity_ts = ts
        for trk in self.active_tracks:
            trk.predict(frame_w, frame_h)

        high_dets = [d for d in detections if d.confidence >= self.high_conf]
        low_dets = [d for d in detections if self.low_conf <= d.confidence < self.high_conf]

        trk_boxes = (
            np.array([t.bbox for t in self.active_tracks], dtype=np.float32)
            if self.active_tracks
            else np.empty((0, 4), dtype=np.float32)
        )
        high_boxes = (
            np.array([d.bbox for d in high_dets], dtype=np.float32)
            if high_dets
            else np.empty((0, 4), dtype=np.float32)
        )

        # รอบที่ 1: จับคู่ High-Confidence Detections
        iou_high = compute_iou_matrix(trk_boxes, high_boxes)
        matches_h, unm_trks, unm_high = greedy_match(iou_high, self.iou_high)
        for t_idx, d_idx in matches_h:
            self.active_tracks[t_idx].update(high_dets[d_idx], frame_id, ts)

        # รอบที่ 2 (ByteTrack): จับคู่ Track ที่เหลือกับ Low-Confidence Detections
        still_unm_trks = list(unm_trks)
        if unm_trks and low_dets:
            rem_trk_boxes = np.array([self.active_tracks[i].bbox for i in unm_trks], dtype=np.float32)
            low_boxes = np.array([d.bbox for d in low_dets], dtype=np.float32)
            iou_low = compute_iou_matrix(rem_trk_boxes, low_boxes)
            matches_l, unm_trks_rel, _ = greedy_match(iou_low, self.iou_low)
            for rel_t, d_idx in matches_l:
                t_idx = unm_trks[rel_t]
                self.active_tracks[t_idx].update(low_dets[d_idx], frame_id, ts)
            still_unm_trks = [unm_trks[i] for i in unm_trks_rel]

        # ปิด Track ที่พ้นจอนานเกิน max_age
        expired_indices: set[int] = set()
        for t_idx in still_unm_trks:
            trk = self.active_tracks[t_idx]
            trk.missed += 1
            if trk.missed > self.max_age:
                expired_indices.add(t_idx)

        expired_confirmed: list[VehicleTrack] = []
        if expired_indices:
            kept: list[VehicleTrack] = []
            for idx, trk in enumerate(self.active_tracks):
                if idx in expired_indices:
                    if self.is_confirmed(trk):
                        expired_confirmed.append(trk)
                else:
                    kept.append(trk)
            self.active_tracks = kept

        # เปิด Track ใหม่เฉพาะจาก High-Conf ที่ไม่มีคู่
        for d_idx in unm_high:
            d = high_dets[d_idx]
            trk = VehicleTrack(
                track_id=self.next_id,
                camera_id=self.camera_id,
                bbox=np.array(d.bbox, dtype=np.float32),
                conf=d.confidence,
                first_seen_ts=ts,
                last_seen_ts=ts,
                first_frame_id=frame_id,
                last_frame_id=frame_id,
            )
            trk.class_votes[d.label] += 1
            self.active_tracks.append(trk)
            self.next_id += 1

        return expired_confirmed

    def flush_all(self) -> list[VehicleTrack]:
        confirmed = [t for t in self.active_tracks if self.is_confirmed(t)]
        self.active_tracks.clear()
        return confirmed