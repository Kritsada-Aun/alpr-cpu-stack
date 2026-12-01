from typing import Optional
import cv2
import numpy as np

from alpr_shared import TripwireConfig


def bbox_center(bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def point_in_roi(
    point: tuple[float, float],
    roi_norm: list[list[float]],
    frame_w: int,
    frame_h: int,
) -> bool:
    if len(roi_norm) < 3:
        return True
    polygon = np.array(
        [[int(px * frame_w), int(py * frame_h)] for px, py in roi_norm],
        dtype=np.int32,
    )
    return cv2.pointPolygonTest(polygon, point, False) >= 0


def _cross(
    o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def check_tripwire_crossing(
    prev_pt: Optional[tuple[float, float]],
    curr_pt: tuple[float, float],
    tripwire: Optional[TripwireConfig],
    frame_w: int,
    frame_h: int,
) -> Optional[str]:
    if prev_pt is None or tripwire is None:
        return None

    a = (tripwire.start[0] * frame_w, tripwire.start[1] * frame_h)
    b = (tripwire.end[0] * frame_w, tripwire.end[1] * frame_h)

    s1 = _cross(a, b, prev_pt)
    s2 = _cross(a, b, curr_pt)
    s3 = _cross(prev_pt, curr_pt, a)
    s4 = _cross(prev_pt, curr_pt, b)

    if (s1 * s2 <= 0) and (s3 * s4 <= 0) and (s1 != s2):
        primary = tripwire.direction
        opposite = "out" if primary == "in" else "in"
        return primary if (s1 < 0 and s2 >= 0) else opposite

    return None