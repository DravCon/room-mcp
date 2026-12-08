"""Fast appearance check with CLIP (quantized ViT-B/32, onnxruntime): scores a person crop
against short text phrases. Used to tell "bald man with a white beard" (Avinash) from other
people without needing a face match. Text embeddings are computed once and cached.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models" / "clip"
CACHE = MODEL_DIR / "text_embeds.json"

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

# label -> phrases (averaged). The first label is the one we look for.
PROMPTS = {
    "Avinash": ["a photo of a bald man with a white beard",
                "a photo of an older bald man with a grey beard",
                "a photo of the back of a bald man's head"],
    "woman": ["a photo of a woman", "a photo of a woman with long dark hair"],
    "girl": ["a photo of a young girl", "a photo of a teenage girl"],
    "other man": ["a photo of a young man with dark hair", "a photo of a man with short black hair",
                  "a photo of a clean-shaven man"],
    "nobody": ["a photo of an empty room", "a photo of furniture"],
}

# Where someone is looking, for the mood readings: a face looking down (phone, desk) reads as sad
# to expression models. Tested 2026-12-08 on 71 saved face photos: down >= 0.45 caught the clear
# looking-down ones with about one false hit.
GAZE_PROMPTS = {
    "camera": ["a photo of a man looking straight at the camera",
               "a face looking directly at the viewer, eyes open"],
    "down": ["a photo of a man looking down", "a man looking down at his phone, eyes lowered",
             "a man reading with his head bowed"],
    "side": ["a photo of a man's face in profile", "a man looking to the side, away from the camera"],
}
GAZE_CACHE = MODEL_DIR / "gaze_embeds.json"


class ClipID:
    def __init__(self) -> None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2  # leave cores for the rest of the server
        self.vision = ort.InferenceSession(str(MODEL_DIR / "vision_model_quantized.onnx"), so,
                                           providers=["CPUExecutionProvider"])
        self.labels = list(PROMPTS)
        self.text = self._text_embeds(PROMPTS, CACHE)
        self.gaze_labels = list(GAZE_PROMPTS)
        self.gaze_text = self._text_embeds(GAZE_PROMPTS, GAZE_CACHE)

    def _text_embeds(self, prompts: dict, cache: Path) -> np.ndarray:
        key = json.dumps(prompts, sort_keys=True)
        try:
            c = json.loads(cache.read_text())
            if c["key"] == key:
                return np.array(c["embeds"], np.float32)
        except (FileNotFoundError, ValueError, KeyError):
            pass
        tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        sess = ort.InferenceSession(str(MODEL_DIR / "text_model_quantized.onnx"),
                                    providers=["CPUExecutionProvider"])
        names = {i.name for i in sess.get_inputs()}
        out = []
        for label in prompts:
            vs = []
            for p in prompts[label]:
                ids = np.array([tok.encode(p).ids], np.int64)
                feed = {"input_ids": ids}
                if "attention_mask" in names:
                    feed["attention_mask"] = np.ones_like(ids)
                v = sess.run(["text_embeds"], feed)[0][0]
                vs.append(v / np.linalg.norm(v))
            m = np.mean(vs, axis=0)
            out.append(m / np.linalg.norm(m))
        emb = np.stack(out).astype(np.float32)
        cache.write_text(json.dumps({"key": key, "embeds": emb.tolist()}))
        return emb

    @staticmethod
    def _prep(bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        s = max(h, w)  # pad to square (keeps the whole head; CLIP would centre-crop)
        sq = np.zeros((s, s, 3), np.uint8)
        sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = bgr
        rgb = cv2.cvtColor(cv2.resize(sq, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255 - MEAN) / STD
        return x.transpose(2, 0, 1)[None]

    def gaze(self, bgr: np.ndarray) -> dict:
        """{'camera'|'down'|'side': probability} for a head-and-shoulders crop."""
        v = self.vision.run(["image_embeds"], {"pixel_values": self._prep(bgr)})[0][0]
        v = v / np.linalg.norm(v)
        logits = 100.0 * (self.gaze_text @ v)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        return {k: round(float(x), 3) for k, x in zip(self.gaze_labels, p)}

    def score(self, bgr: np.ndarray) -> dict:
        """{label: probability} for a crop, plus 'ms'."""
        t = time.time()
        v = self.vision.run(["image_embeds"], {"pixel_values": self._prep(bgr)})[0][0]
        v = v / np.linalg.norm(v)
        logits = 100.0 * (self.text @ v)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        out = {k: round(float(x), 3) for k, x in zip(self.labels, p)}
        out["ms"] = round((time.time() - t) * 1000)
        return out


def head_crop(bgr: np.ndarray, box) -> np.ndarray:
    """Top part of a person box (normalised x0,y0,x1,y1): head and shoulders, a little padded."""
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = box
    bh = y1 - y0
    X0, X1 = max(0, int((x0 - 0.05 * (x1 - x0)) * w)), min(w, int((x1 + 0.05 * (x1 - x0)) * w))
    Y0, Y1 = max(0, int((y0 - 0.03) * h)), min(h, int((y0 + 0.45 * bh) * h))
    return bgr[Y0:Y1, X0:X1]
