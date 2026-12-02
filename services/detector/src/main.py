from __future__ import annotations

import base64
import json
import logging
import os
import signal
import socket
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import redis

from .engines.base import BaseDetector
from .engines.onnx_engine import OnnxPlateDetector
from .engines.vehicle_engine import YoloxVehicleDetector
from .tracker import ByteTrackLite, VehicleTrack, score_plate_quality

RUNNING = True


def _handle_signal(signum: int, _frame) -> None:
    global RUNNING
    logging.getLogger("detector").info("Received signal %s, shutting down...", signum)
    RUNNING = False


def setup_logger() -> logging.Logger:
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, level_name, logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("detector")


def connect_redis(logger: logging.Logger) -> redis.Redis:
    redis_url = os.getenv("REDIS_URL")
    if not redis_url:
        host = os.getenv("REDIS_HOST", "redis")
        port = int(os.getenv("REDIS_PORT", "6379"))
        db = int(os.getenv("REDIS_DB", "0"))
        redis_url = f"redis://{host}:{port}/{db}"

    client = redis.Redis.from_url(redis_url, decode_responses=False)
    client.ping()
    logger.info("Connected to Redis at %s", redis_url)
    return client


def build_plate_detector(logger: logging.Logger) -> BaseDetector:
    model_path = os.getenv("DETECTOR_MODEL_PATH", "/app/models/detector/plate_det.onnx")
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Plate ONNX model not found at '{model_path}'")
    logger.info("Loading ONNX detector model: %s", model_path)
    return OnnxPlateDetector(model_path)


def build_vehicle_detector(logger: logging.Logger) -> YoloxVehicleDetector | None:
    enabled = os.getenv("ENABLE_TWO_STAGE", "true").lower() in ("1", "true", "yes")
    if not enabled:
        logger.info("Two-stage vehicle detection disabled via ENABLE_TWO_STAGE=false")
        return None

    model_path = os.getenv("VEHICLE_MODEL_PATH", "/app/models/detector/vehicle_det.onnx")
    if not Path(model_path).is_file():
        logger.warning(
            "Vehicle model not found at '%s'. Falling back to full-frame plate detection.",
            model_path,
        )
        return None

    min_w = int(os.getenv("MIN_VEHICLE_W", "45"))
    min_h = int(os.getenv("MIN_VEHICLE_H", "45"))
    nms_iou = float(os.getenv("VEHICLE_NMS_IOU", "0.45"))
    logger.info("Loading vehicle ONNX model: %s", model_path)
    return YoloxVehicleDetector(model_path, nms_threshold=nms_iou, min_width=min_w, min_height=min_h)


def _decode_str(raw: bytes | str | None, default: str = "") -> str:
    if raw is None:
        return default
    return raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)


def decode_frame(fields: dict[bytes, bytes]) -> np.ndarray | None:
    # รองรับทั้ง image_b64, frame_b64, image หรือ frame_path จาก Ingest Service
    for key in (b"image_b64", b"frame_b64", b"image"):
        if key in fields and fields[key]:
            raw_bytes = base64.b64decode(fields[key])
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if b"frame_path" in fields and fields[b"frame_path"]:
        fpath = _decode_str(fields[b"frame_path"])
        if Path(fpath).is_file():
            return cv2.imread(fpath, cv2.IMREAD_COLOR)

    return None


class TwoStageAlprPipeline:
    def __init__(
        self,
        rdb: redis.Redis,
        plate_detector: BaseDetector,
        vehicle_detector: YoloxVehicleDetector | None,
        output_stream: str,
        logger: logging.Logger,
    ) -> None:
        self.rdb = rdb
        self.plate_detector = plate_detector
        self.vehicle_detector = vehicle_detector
        self.output_stream = output_stream
        self.logger = logger

        # ค่าปรับจูนจาก Environment Variables
        self.track_high_conf = float(os.getenv("TRACK_HIGH_CONF", "0.35"))
        self.track_low_conf = float(os.getenv("TRACK_LOW_CONF", "0.15"))
        self.track_min_hits = int(os.getenv("TRACK_MIN_HITS", "3"))
        self.track_max_age = int(os.getenv("TRACK_MAX_AGE", "25"))

        self.plate_conf = float(os.getenv("PLATE_CONF_THRESHOLD", "0.20"))
        self.crop_pad_ratio = float(os.getenv("VEHICLE_CROP_PAD", "0.08"))
        self.emit_score_thresh = float(os.getenv("PLATE_EMIT_SCORE", "0.55"))
        self.good_shot_score = float(os.getenv("GOOD_SHOT_SCORE", "0.72"))
        self.jpeg_quality = int(os.getenv("PLATE_CROP_JPEG_QUALITY", "92"))
        self.stream_maxlen = int(os.getenv("REDIS_PLATES_MAXLEN", "5000"))

        self.trackers: dict[str, ByteTrackLite] = {}
        self.frame_counters: dict[str, int] = {}

    def _get_tracker(self, camera_id: str) -> ByteTrackLite:
        trk = self.trackers.get(camera_id)
        if trk is None:
            trk = ByteTrackLite(
                camera_id=camera_id,
                high_conf=self.track_high_conf,
                low_conf=self.track_low_conf,
                min_hits=self.track_min_hits,
                max_age=self.track_max_age,
            )
            self.trackers[camera_id] = trk
        return trk

    def _emit_best_shot(self, trk: VehicleTrack, reason: str) -> None:
        if trk.emitted or trk.best_plate_crop is None or trk.best_plate_crop.size == 0:
            return

        ok, buf = cv2.imencode(
            ".jpg",
            trk.best_plate_crop,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            return

        plate_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        event_id = str(uuid.uuid4())
        payload: dict[str, str] = {
            "event_id": event_id,
            "camera_id": trk.camera_id,
            "track_id": str(trk.track_id),
            "vehicle_type": trk.vehicle_type,
            "vehicle_conf": f"{trk.conf:.4f}",
            "plate_conf": f"{trk.best_plate_conf:.4f}",
            "plate_quality": f"{trk.best_plate_score:.4f}",
            "plate_sharpness": f"{trk.best_plate_sharpness:.1f}",
            "plate_bbox": json.dumps(list(trk.best_plate_bbox or [])),
            "vehicle_bbox": json.dumps(list(trk.best_vehicle_bbox or [])),
            "frame_id": trk.best_plate_frame_id,
            "captured_at": f"{trk.best_plate_ts:.3f}",
            "emit_reason": reason,
            "plate_image_b64": plate_b64,
        }
        self.rdb.xadd(
            self.output_stream,
            payload,
            maxlen=self.stream_maxlen,
            approximate=True,
        )
        trk.emitted = True
        self.logger.info(
            "Queued plate -> cam=%s track=#%d type=%s q=%.2f conf=%.2f reason=%s",
            trk.camera_id,
            trk.track_id,
            trk.vehicle_type,
            trk.best_plate_score,
            trk.best_plate_conf,
            reason,
        )

    def process_frame(self, camera_id: str, frame_id: str, ts: float, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        f_num = self.frame_counters.get(camera_id, 0) + 1
        self.frame_counters[camera_id] = f_num

        # กรณีไม่มีโมเดลจับรถ ให้ทำงานโหมดเต็มเฟรม
        if self.vehicle_detector is None:
            plates = self.plate_detector.detect(frame, conf_threshold=self.plate_conf)
            for idx, det in enumerate(plates):
                x1, y1, x2, y2 = det.bbox
                crop = frame[max(0, y1 - 4) : min(h, y2 + 4), max(0, x1 - 4) : min(w, x2 + 4)]
                if crop.size == 0:
                    continue
                q_score, sharp = score_plate_quality(crop, det.confidence, det.bbox, w, h)
                pseudo = VehicleTrack(
                    track_id=f_num * 100 + idx,
                    camera_id=camera_id,
                    bbox=np.array([0, 0, w, h], dtype=np.float32),
                    conf=1.0,
                    first_seen_ts=ts,
                    last_seen_ts=ts,
                    first_frame_id=frame_id,
                    last_frame_id=frame_id,
                    best_plate_score=q_score,
                    best_plate_conf=det.confidence,
                    best_plate_sharpness=sharp,
                    best_plate_frame_id=frame_id,
                    best_plate_ts=ts,
                    best_plate_bbox=det.bbox,
                    best_vehicle_bbox=(0, 0, w, h),
                    best_plate_crop=crop,
                )
                self._emit_best_shot(pseudo, reason="full_frame")
            return

        # Stage 1: จับรถ + ByteTrack
        veh_dets = self.vehicle_detector.detect(frame, min_conf=self.track_low_conf)
        tracker = self._get_tracker(camera_id)
        expired_tracks = tracker.update(veh_dets, frame_id=frame_id, ts=ts, frame_w=w, frame_h=h)

        for done_trk in expired_tracks:
            self._emit_best_shot(done_trk, reason="track_exit")

        # Stage 2: ครอปเฉพาะรถที่มองเห็นในเฟรมนี้ไปตรวจหาป้ายทะเบียน
        for trk in tracker.active_tracks:
            if trk.missed > 0 or trk.hits < 2:
                continue

            # ถ้าได้ภาพคมชัดมากแล้ว ลดความถี่การรัน Stage 2 เพื่อประหยัด CPU
            if trk.best_plate_score >= self.good_shot_score and trk.plate_hits >= 5 and (f_num % 3 != 0):
                continue

            vx1, vy1, vx2, vy2 = [int(v) for v in trk.bbox]
            pad_x = int((vx2 - vx1) * self.crop_pad_ratio)
            pad_y = int((vy2 - vy1) * self.crop_pad_ratio)
            cx1, cy1 = max(0, vx1 - pad_x), max(0, vy1 - pad_y)
            cx2, cy2 = min(w, vx2 + pad_x), min(h, vy2 + pad_y)

            veh_crop = frame[cy1:cy2, cx1:cx2]
            if veh_crop.size == 0:
                continue

            plates = self.plate_detector.detect(veh_crop, conf_threshold=self.plate_conf)
            for det in plates:
                px1, py1, px2, py2 = det.bbox
                fx1, fy1, fx2, fy2 = cx1 + px1, cy1 + py1, cx1 + px2, cy1 + py2
                plate_img = frame[fy1:fy2, fx1:fx2]
                q_score, sharp = score_plate_quality(
                    plate_img, det.confidence, (fx1, fy1, fx2, fy2), w, h
                )
                trk.plate_hits += 1

                if q_score > trk.best_plate_score:
                    trk.best_plate_score = q_score
                    trk.best_plate_conf = det.confidence
                    trk.best_plate_sharpness = sharp
                    trk.best_plate_frame_id = frame_id
                    trk.best_plate_ts = ts
                    trk.best_plate_bbox = (fx1, fy1, fx2, fy2)
                    trk.best_vehicle_bbox = (vx1, vy1, vx2, vy2)

                    ox1, oy1 = max(0, fx1 - 4), max(0, fy1 - 4)
                    ox2, oy2 = min(w, fx2 + 4), min(h, fy2 + 4)
                    trk.best_plate_crop = frame[oy1:oy2, ox1:ox2].copy()

            # ส่งคิว OCR ทันทีเมื่อยืนยันตัวรถได้แล้วและภาพป้ายชัดถึงเกณฑ์
            if (
                not trk.emitted
                and tracker.is_confirmed(trk)
                and trk.plate_hits >= 2
                and trk.best_plate_score >= self.emit_score_thresh
            ):
                self._emit_best_shot(trk, reason="high_quality")

    def flush_idle_and_all(self, force_all: bool = False) -> None:
        now = time.time()
        idle_sec = float(os.getenv("TRACKER_IDLE_FLUSH_SEC", "2.5"))
        for cam_id, trk in list(self.trackers.items()):
            if force_all or (now - trk.last_activity_ts) >= idle_sec:
                for done_trk in trk.flush_all():
                    self._emit_best_shot(done_trk, reason="shutdown" if force_all else "idle_flush")


def main() -> None:
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    logger = setup_logger()
    rdb = connect_redis(logger)
    plate_detector = build_plate_detector(logger)
    vehicle_detector = build_vehicle_detector(logger)

    input_stream = os.getenv("REDIS_STREAM_FRAMES", "alpr:frames")
    output_stream = os.getenv("REDIS_STREAM_PLATES", "alpr:plates")
    group_name = os.getenv("DETECTOR_CONSUMER_GROUP", "detector_group")
    consumer_name = os.getenv("DETECTOR_CONSUMER_NAME", socket.gethostname())

    try:
        rdb.xgroup_create(input_stream, group_name, id="0", mkstream=True)
    except redis.exceptions.ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise

    pipeline = TwoStageAlprPipeline(
        rdb=rdb,
        plate_detector=plate_detector,
        vehicle_detector=vehicle_detector,
        output_stream=output_stream,
        logger=logger,
    )

    logger.info("Detector ready, consuming from %s -> publishing to %s", input_stream, output_stream)

    while RUNNING:
        try:
            entries = rdb.xreadgroup(
                groupname=group_name,
                consumername=consumer_name,
                streams={input_stream: ">"},
                count=1,
                block=500,
            )
        except redis.exceptions.RedisError as exc:
            logger.error("Redis read error: %s", exc)
            time.sleep(1.0)
            continue

        if not entries:
            pipeline.flush_idle_and_all(force_all=False)
            continue

        for _stream_name, messages in entries:
            for msg_id, fields in messages:
                try:
                    camera_id = _decode_str(fields.get(b"camera_id"), "cam_default")
                    frame_id = _decode_str(
                        fields.get(b"frame_id") or fields.get(b"timestamp"),
                        _decode_str(msg_id),
                    )
                    ts_raw = _decode_str(fields.get(b"captured_at") or fields.get(b"timestamp"), "")
                    try:
                        ts = float(ts_raw)
                    except ValueError:
                        ts = time.time()

                    frame = decode_frame(fields)
                    if frame is not None:
                        pipeline.process_frame(camera_id=camera_id, frame_id=frame_id, ts=ts, frame=frame)
                except Exception:
                    logger.exception("Failed processing frame message %s", msg_id)
                finally:
                    rdb.xack(input_stream, group_name, msg_id)

    pipeline.flush_idle_and_all(force_all=True)
    logger.info("Detector service exited cleanly")


if __name__ == "__main__":
    main()