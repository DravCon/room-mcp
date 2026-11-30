"""COCO object detection (YOLOX-S from opencv_zoo) with OpenCV DNN. Used for person + tv."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent / "models" / "object_detection_yolox_2022nov.onnx"
COCO = {0: "person", 56: "chair", 57: "couch", 59: "bed", 62: "tv", 63: "laptop", 67: "cell phone"}


class Detector:
    def __init__(self, size: int = 640) -> None:
        self.size = size
        self.net = cv2.dnn.readNet(str(MODEL))
        self.lock = threading.Lock()
        grids, strides = [], []
        for s in (8, 16, 32):
            n = size // s
            xv, yv = np.meshgrid(np.arange(n), np.arange(n))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), s))
        self.grids = np.concatenate(grids).astype(np.float32)
        self.strides = np.concatenate(strides).astype(np.float32)

    def detect(self, bgr: np.ndarray, conf: float = 0.35) -> list[dict]:
        """Return [{label, score, box:(x0,y0,x1,y1) normalised 0-1}] for classes in COCO."""
        h, w = bgr.shape[:2]
        r = min(self.size / h, self.size / w)
        img = np.full((self.size, self.size, 3), 114, np.uint8)
        img[: int(h * r), : int(w * r)] = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                                                    (int(w * r), int(h * r)))
        blob = cv2.dnn.blobFromImage(img)
        with self.lock:
            self.net.setInput(blob)
            out = self.net.forward()[0]
        xy = (out[:, :2] + self.grids) * self.strides
        wh = np.exp(out[:, 2:4]) * self.strides
        scores = out[:, 4:5] * out[:, 5:]
        cls = scores.argmax(1)
        best = scores[np.arange(len(cls)), cls]
        keep = (best > conf) & np.isin(cls, list(COCO))
        if not keep.any():
            return []
        xy, wh, cls, best = xy[keep], wh[keep], cls[keep], best[keep]
        boxes = np.concatenate([xy - wh / 2, wh], 1) / r
        idx = cv2.dnn.NMSBoxesBatched(boxes.tolist(), best.tolist(), cls.tolist(), conf, 0.45)
        res = []
        for i in np.array(idx).flatten():
            x, y, bw, bh = boxes[i]
            res.append({"label": COCO[int(cls[i])], "score": round(float(best[i]), 2),
                        "box": tuple(round(float(v), 3) for v in
                                     (max(0, x / w), max(0, y / h), min(1, (x + bw) / w), min(1, (y + bh) / h)))})
        return sorted(res, key=lambda d: -d["score"])
