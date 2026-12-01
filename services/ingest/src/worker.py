import base64
import logging
import os
import threading
import time
import cv2

from alpr_shared import (
    CameraConfig,
    FrameMessage,
    RedisStreamClient,
    STREAM_FRAMES,
)


class CameraWorker(threading.Thread):
    def __init__(
        self,
        camera: CameraConfig,
        redis_client: RedisStreamClient,
        stop_event: threading.Event,
        logger: logging.Logger,
    ) -> None:
        super().__init__(name=f"worker-{camera.id}", daemon=True)
        self.camera = camera
        self.redis_client = redis_client
        self.stop_event = stop_event
        self.logger = logger
        self.frame_id = 0
        self.jpeg_quality = int(os.getenv("INGEST_JPEG_QUALITY", "80"))

    @property
    def is_network_stream(self) -> bool:
        src = self.camera.source.lower()
        return src.startswith(("rtsp://", "http://", "https://"))

    def _open_capture(self) -> cv2.VideoCapture | None:
        if not self.is_network_stream and not os.path.exists(self.camera.source):
            self.logger.warning(
                "[%s] Video file not found: %s (retrying in %ss)",
                self.camera.id,
                self.camera.source,
                self.camera.reconnect_delay_sec,
            )
            return None

        cap = cv2.VideoCapture(self.camera.source, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            self.logger.warning(
                "[%s] Failed to open source: %s (retrying in %ss)",
                self.camera.id,
                self.camera.source,
                self.camera.reconnect_delay_sec,
            )
            return None

        # ลดบัฟเฟอร์ภายในสำหรับกล้องสด เพื่อลดอาการภาพหน่วง
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.logger.info("[%s] Connected to %s", self.camera.id, self.camera.source)
        return cap

    def run(self) -> None:
        interval = 1.0 / max(self.camera.detect_fps, 1)

        while not self.stop_event.is_set():
            cap = self._open_capture()
            if cap is None:
                self.stop_event.wait(self.camera.reconnect_delay_sec)
                continue

            src_fps = cap.get(cv2.CAP_PROP_FPS)
            file_frame_delay = (1.0 / src_fps) if (not self.is_network_stream and src_fps > 1) else 0.04
            last_publish = 0.0

            try:
                while not self.stop_event.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        if not self.is_network_stream:
                            # ไฟล์วิดีโอเล่นจบแล้ว ให้วนกลับไปเฟรมแรก
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        self.logger.warning(
                            "[%s] Stream dropped. Reconnecting...", self.camera.id
                        )
                        break

                    now = time.monotonic()
                    if now - last_publish >= interval:
                        self._publish_frame(frame)
                        last_publish = now

                    if not self.is_network_stream:
                        time.sleep(file_frame_delay)
            finally:
                cap.release()

            if not self.stop_event.is_set():
                self.stop_event.wait(self.camera.reconnect_delay_sec)

        self.logger.info("[%s] Worker stopped", self.camera.id)

    def _publish_frame(self, frame) -> None:
        ok, encoded = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        )
        if not ok:
            self.logger.error("[%s] Failed to encode JPEG frame", self.camera.id)
            return

        self.frame_id += 1
        height, width = frame.shape[:2]
        msg = FrameMessage(
            camera_id=self.camera.id,
            frame_id=self.frame_id,
            width=width,
            height=height,
            image_b64=base64.b64encode(encoded.tobytes()).decode("ascii"),
        )
        self.redis_client.publish(STREAM_FRAMES, msg)

        if self.frame_id == 1 or self.frame_id % 25 == 0:
            self.logger.info(
                "[%s] Published frame #%d (%dx%d) to %s",
                self.camera.id,
                self.frame_id,
                width,
                height,
                STREAM_FRAMES,
            )