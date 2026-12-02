import os
import cv2
import numpy as np
import onnxruntime as ort

from .base import BaseDetector, Detection


class OnnxPlateDetector(BaseDetector):
    def __init__(self, model_path: str, iou_threshold: float = 0.45) -> None:
        self.model_path = model_path
        self.iou_threshold = iou_threshold

        opts = ort.SessionOptions()
        threads = int(os.getenv("ORT_INTRA_OP_NUM_THREADS", "2"))
        opts.intra_op_num_threads = max(threads, 1)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_type = inp.type
        shape = inp.shape
        self.input_h = int(shape[2]) if isinstance(shape[2], int) else 640
        self.input_w = int(shape[3]) if isinstance(shape[3], int) else 640

    def _letterbox(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, float, tuple[int, int]]:
        h, w = image.shape[:2]
        scale = min(self.input_w / w, self.input_h / h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_w = (self.input_w - new_w) // 2
        pad_h = (self.input_h - new_h) // 2
        canvas = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        canvas[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized
        return canvas, scale, (pad_w, pad_h)

    def detect(self, frame: np.ndarray, conf_threshold: float = 0.45) -> list[Detection]:
        orig_h, orig_w = frame.shape[:2]
        padded, scale, (pad_w, pad_h) = self._letterbox(frame)

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        if "uint8" in self.input_type:
            blob = np.transpose(rgb, (2, 0, 1))[np.newaxis, ...].astype(np.uint8)
        else:
            blob = rgb.astype(np.float32) / 255.0
            blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

        outputs = self.session.run(None, {self.input_name: blob})
        pred = np.asarray(outputs[0])
        if pred.ndim == 3 and pred.shape[0] == 1:
            pred = pred[0]
        if pred.size == 0 or pred.ndim != 2:
            return []

        # รูปแบบ 1: End-to-End 7 คอลัมน์ [batch_id, x1, y1, x2, y2, class_id, score]
        if pred.shape[1] == 7:
            results: list[Detection] = []
            for row in pred:
                conf = float(row[6])
                if conf < conf_threshold:
                    continue
                x1, y1, x2, y2 = self._rescale_box(
                    row[1], row[2], row[3], row[4], scale, pad_w, pad_h, orig_w, orig_h
                )
                if x2 > x1 and y2 > y1:
                    results.append(Detection(bbox=(x1, y1, x2, y2), confidence=conf))
            return results

        # รูปแบบ 2: End-to-End 6 คอลัมน์ [x1, y1, x2, y2, score, class_id]
        if pred.shape[1] == 6 and pred.shape[0] != 6:
            results = []
            for row in pred:
                conf = float(row[4])
                if conf < conf_threshold:
                    continue
                x1, y1, x2, y2 = self._rescale_box(
                    row[0], row[1], row[2], row[3], scale, pad_w, pad_h, orig_w, orig_h
                )
                if x2 > x1 and y2 > y1:
                    results.append(Detection(bbox=(x1, y1, x2, y2), confidence=conf))
            return results

        # รูปแบบ 3: มาตรฐาน YOLOv8/v11 [4+nc, N]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T

        boxes_xywh: list[list[int]] = []
        scores: list[float] = []
        for row in pred:
            class_scores = row[4:]
            conf = float(np.max(class_scores))
            if conf < conf_threshold:
                continue

            cx, cy, bw, bh = row[:4]
            x1, y1, x2, y2 = self._rescale_box(
                cx - bw / 2,
                cy - bh / 2,
                cx + bw / 2,
                cy + bh / 2,
                scale,
                pad_w,
                pad_h,
                orig_w,
                orig_h,
            )
            if x2 > x1 and y2 > y1:
                boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
                scores.append(conf)

        if not boxes_xywh:
            return []

        indices = cv2.dnn.NMSBoxes(
            boxes_xywh, scores, conf_threshold, self.iou_threshold
        )
        detections: list[Detection] = []
        for idx in np.array(indices).flatten():
            x, y, w, h = boxes_xywh[int(idx)]
            detections.append(
                Detection(bbox=(x, y, x + w, y + h), confidence=scores[int(idx)])
            )
        return detections

    @staticmethod
    def _rescale_box(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        scale: float,
        pad_w: int,
        pad_h: int,
        orig_w: int,
        orig_h: int,
    ) -> tuple[int, int, int, int]:
        rx1 = max(0, min(orig_w - 1, int(round((x1 - pad_w) / scale))))
        ry1 = max(0, min(orig_h - 1, int(round((y1 - pad_h) / scale))))
        rx2 = max(0, min(orig_w, int(round((x2 - pad_w) / scale))))
        ry2 = max(0, min(orig_h, int(round((y2 - pad_h) / scale))))
        return rx1, ry1, rx2, ry2