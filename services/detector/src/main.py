import base64
import os
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from alpr_shared import (
    CameraConfig,
    FrameMessage,
    PlateCropMessage,
    RedisStreamClient,
    STREAM_FRAMES,
    STREAM_PLATES,
    load_cameras_config,
    setup_logger,
)
from src.analytics.geometry import bbox_center, check_tripwire_crossing, point_in_roi
from src.engines.base import BaseDetector
from src.engines.heuristic_engine import HeuristicPlateDetector
from src.engines.onnx_engine import OnnxPlateDetector
from src.tracker.iou_tracker import IoUTracker

CONSUMER_GROUP = "detector-group"
CONSUMER_NAME = "detector-1"


def build_detector(logger) -> BaseDetector:
    engine_name = os.getenv("INFERENCE_ENGINE", "onnx").lower()
    model_path = os.getenv("DETECTOR_MODEL_PATH", "/app/models/detector/plate_det.onnx")

    if engine_name == "onnx" and Path(model_path).is_file():
        logger.info("Loading ONNX detector model: %s", model_path)
        return OnnxPlateDetector(model_path)

    logger.warning(
        "Model file not found at '%s' (or engine='%s'). "
        "Using HeuristicPlateDetector for pipeline testing.",
        model_path,
        engine_name,
    )
    return HeuristicPlateDetector()


def decode_frame(image_b64: str) -> np.ndarray | None:
    raw = base64.b64decode(image_b64)
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def save_snapshots(
    snapshot_root: Path,
    camera_id: str,
    track_id: int,
    frame: np.ndarray,
    crop: np.ndarray,
    ts: datetime,
) -> tuple[str, str]:
    day_folder = ts.astimezone(timezone.utc).strftime("%Y-%m-%d")
    out_dir = snapshot_root / day_folder
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{camera_id}_t{track_id}_{int(ts.timestamp() * 1000)}"
    full_rel = f"{day_folder}/{stem}_full.jpg"
    crop_rel = f"{day_folder}/{stem}_plate.jpg"

    cv2.imwrite(str(snapshot_root / full_rel), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    cv2.imwrite(str(snapshot_root / crop_rel), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return full_rel, crop_rel


def crop_with_padding(
    frame: np.ndarray, bbox: tuple[int, int, int, int], pad: int = 6
) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    cx1 = max(0, x1 - pad)
    cy1 = max(0, y1 - pad)
    cx2 = min(w, x2 + pad)
    cy2 = min(h, y2 + pad)
    return frame[cy1:cy2, cx1:cx2]


def main() -> None:
    logger = setup_logger("detector")
    config_path = os.getenv("CAMERAS_CONFIG_PATH", "/app/config/cameras.yaml")
    snapshot_root = Path(os.getenv("SNAPSHOT_DIR", "/app/data/snapshots"))
    snapshot_root.mkdir(parents=True, exist_ok=True)

    cameras: dict[str, CameraConfig] = {
        cam.id: cam for cam in load_cameras_config(config_path)
    }
    trackers: dict[str, IoUTracker] = {cam_id: IoUTracker() for cam_id in cameras}
    detector = build_detector(logger)

    redis_client = RedisStreamClient()
    while True:
        try:
            if redis_client.ping():
                break
        except Exception as exc:
            logger.warning("Waiting for Redis (%s)...", exc)
        time.sleep(2)

    redis_client.ensure_group(STREAM_FRAMES, CONSUMER_GROUP, start_id="$")
    logger.info("Detector ready, consuming from %s", STREAM_FRAMES)

    running = True

    def _stop(signum, _frame) -> None:
        nonlocal running
        logger.info("Received signal %s, shutting down...", signum)
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    while running:
        messages = redis_client.read_group(
            stream=STREAM_FRAMES,
            group=CONSUMER_GROUP,
            consumer=CONSUMER_NAME,
            model_cls=FrameMessage,
            count=5,
            block_ms=1000,
        )
        for msg_id, frame_msg in messages:
            try:
                cam = cameras.get(frame_msg.camera_id)
                if cam is None:
                    continue

                frame = decode_frame(frame_msg.image_b64)
                if frame is None:
                    continue

                h, w = frame.shape[:2]
                raw_dets = detector.detect(frame, conf_threshold=cam.min_plate_confidence)
                roi_dets = [
                    d for d in raw_dets if point_in_roi(bbox_center(d.bbox), cam.roi, w, h)
                ]

                active_tracks = trackers[cam.id].update(roi_dets)
                for track in active_tracks:
                    if track.emitted:
                        continue

                    direction = "unknown"
                    should_emit = False

                    if cam.tripwire is not None:
                        crossed = check_tripwire_crossing(
                            track.prev_center, track.center, cam.tripwire, w, h
                        )
                        if crossed is not None:
                            direction = crossed
                            should_emit = True
                    elif track.hits >= 2:
                        should_emit = True

                    if not should_emit:
                        continue

                    crop = crop_with_padding(frame, track.bbox)
                    if crop.size == 0:
                        continue

                    ok, encoded_crop = cv2.imencode(
                        ".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
                    )
                    if not ok:
                        continue

                    full_rel, crop_rel = save_snapshots(
                        snapshot_root,
                        cam.id,
                        track.track_id,
                        frame,
                        crop,
                        frame_msg.timestamp,
                    )
                    plate_msg = PlateCropMessage(
                        camera_id=cam.id,
                        track_id=track.track_id,
                        timestamp=frame_msg.timestamp,
                        det_confidence=round(track.confidence, 4),
                        direction=direction,
                        bbox=list(track.bbox),
                        snapshot_path=full_rel,
                        plate_crop_path=crop_rel,
                        crop_b64=base64.b64encode(encoded_crop.tobytes()).decode("ascii"),
                    )
                    redis_client.publish(STREAM_PLATES, plate_msg)
                    track.emitted = True

                    logger.info(
                        "[%s] Track #%d crossed (%s) conf=%.2f -> saved %s",
                        cam.id,
                        track.track_id,
                        direction,
                        track.confidence,
                        crop_rel,
                    )
            except Exception as exc:
                logger.exception("Error processing frame %s: %s", msg_id, exc)
            finally:
                redis_client.ack(STREAM_FRAMES, CONSUMER_GROUP, msg_id)

    logger.info("Detector service exited cleanly")


if __name__ == "__main__":
    main()