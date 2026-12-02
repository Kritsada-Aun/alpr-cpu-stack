from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass(slots=True)
class VehicleDetection:
    bbox: tuple[int, int, int, int]
    label: str
    confidence: float


class YoloxVehicleDetector:
    def __init__(
        self,
        model_path: str,
        nms_threshold: float = 0.45,
        min_width: int = 45,
        min_height: int = 45,
    ) -> None:
        self.model_path = model_path
        self.nms_threshold = nms_threshold
        self.min_width = min_width
        self.min_height = min_height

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
        self.input_h = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 640
        self.input_w = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 640
        self.grids, self.expanded_strides = self._build_grids((self.input_h, self.input_w))

    @staticmethod
    def _build_grids(img_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        grids: list[np.ndarray] = []
        strides: list[np.ndarray] = []
        for stride in (8, 16, 32):
            hsize, wsize = img_size[0] // stride, img_size[1] // stride
            xv, yv = np.meshgrid(np.arange(wsize), np.arange(hsize))
            grid = np.stack((xv, yv), 2).reshape(-1, 2)
            grids.append(grid)
            strides.append(np.full((grid.shape[0], 1), stride, dtype=np.float32))
        return (
            np.concatenate(grids, axis=0).astype(np.float32),
            np.concatenate(strides, axis=0),
        )

    def detect(self, frame_bgr: np.ndarray, min_conf: float = 0.15) -> list[VehicleDetection]:
        h, w = frame_bgr.shape[:2]
        ratio = min(self.input_h / h, self.input_w / w)
        new_w, new_h = int(w * ratio), int(h * ratio)
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        padded = np.full((self.input_h, self.input_w, 3), 114, dtype=np.uint8)
        padded[:new_h, :new_w] = resized
        blob = np.ascontiguousarray(padded.transpose(2, 0, 1), dtype=np.float32)[None, ...]

        preds = self.session.run(None, {self.input_name: blob})[0][0].copy()
        preds[:, :2] = (preds[:, :2] + self.grids) * self.expanded_strides
        preds[:, 2:4] = np.exp(preds[:, 2:4]) * self.expanded_strides

        scores = preds[:, 5:] * preds[:, 4:5]
        cls_ids = np.argmax(scores, axis=1)
        confs = scores[np.arange(len(preds)), cls_ids]

        valid_ids = list(VEHICLE_CLASSES.keys())
        mask = (confs >= min_conf) & np.isin(cls_ids, valid_ids)
        if not np.any(mask):
            return []

        boxes = preds[mask, :4]
        sel_confs = confs[mask]
        sel_cls = cls_ids[mask]

        x1 = (boxes[:, 0] - boxes[:, 2] / 2.0) / ratio
        y1 = (boxes[:, 1] - boxes[:, 3] / 2.0) / ratio
        bw = boxes[:, 2] / ratio
        bh = boxes[:, 3] / ratio

        nms_boxes = np.stack([x1, y1, bw, bh], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, sel_confs.tolist(), min_conf, self.nms_threshold)
        if len(indices) == 0:
            return []

        results: list[VehicleDetection] = []
        for idx in np.array(indices).flatten():
            bx1 = max(0, min(w - 1, int(round(x1[idx]))))
            by1 = max(0, min(h - 1, int(round(y1[idx]))))
            bx2 = max(0, min(w, int(round(x1[idx] + bw[idx]))))
            by2 = max(0, min(h, int(round(y1[idx] + bh[idx]))))
            if (bx2 - bx1) >= self.min_width and (by2 - by1) >= self.min_height:
                results.append(
                    VehicleDetection(
                        bbox=(bx1, by1, bx2, by2),
                        label=VEHICLE_CLASSES[int(sel_cls[idx])],
                        confidence=float(sel_confs[idx]),
                    )
                )
        return results