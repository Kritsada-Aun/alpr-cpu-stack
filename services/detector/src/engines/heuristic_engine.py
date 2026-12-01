import cv2
import numpy as np

from .base import BaseDetector, Detection


class HeuristicPlateDetector(BaseDetector):
    """Fallback detector สำหรับทดสอบ pipeline เมื่อยังไม่มีไฟล์โมเดล .onnx"""

    def detect(self, frame: np.ndarray, conf_threshold: float = 0.45) -> list[Detection]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 225, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections: list[Detection] = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 60 or h < 18:
                continue
            aspect_ratio = w / float(h)
            if 1.5 <= aspect_ratio <= 6.0 and (w * h) >= 1200:
                detections.append(
                    Detection(
                        bbox=(x, y, x + w, y + h),
                        confidence=0.92,
                        label="plate",
                    )
                )
        return detections