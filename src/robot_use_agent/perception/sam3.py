"""SAM3: find an object in an image from words ("the red block") or from a pixel.

SAM3 (Meta's Segment Anything 3) returns candidate masks with scores; we keep the
best one if it reaches `min_score`. Two things worth knowing:

- It always returns its best guess, even when the object isn't there or is hidden:
  then it's another object with a low score. Scores under ~0.4 are suspicious.
- The expensive part is encoding the image; prompts on an already-encoded image are
  cheap. So we cache the encoding per image (keyed by a hash of the pixels):
  `locate` asks several prompts of the same three pictures.

Needs: torch with CUDA, the `sam3` package, and the gated checkpoint `facebook/sam3`
(sam3.pt, 3.4 GB; `hf auth login` after accepting its licence). About 8-10 GB of GPU
memory. Usage follows PyRUA-Lean's hosts/sam3_local.py.
"""

from __future__ import annotations

import hashlib
import os
import threading
import warnings
from pathlib import Path

import numpy as np


def _array(value) -> np.ndarray:
    return value if isinstance(value, np.ndarray) else value.detach().float().cpu().numpy()


def select_top(masks, scores, min_score: float):
    """(found, score, mask) of the best-scoring candidate."""
    if masks is None or scores is None:
        return False, None, None
    masks, scores = _array(masks), _array(scores).reshape(-1)
    if masks.size == 0 or scores.size == 0:
        return False, None, None
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim == 2:
        masks = masks[None]
    i = int(np.argmax(scores))
    score = float(scores[i])
    mask = np.asarray(masks[i]) > 0
    if score < min_score or not mask.any():
        return False, score, None
    return True, score, mask


class Sam3Segmenter:
    def __init__(self, checkpoint: str | None = None, device: str = "cuda"):
        checkpoint = checkpoint or os.environ.get("SAM3_CHECKPOINT_PATH")
        if not checkpoint or not Path(checkpoint).is_file():
            raise FileNotFoundError(f"SAM3 checkpoint not found: {checkpoint!r} "
                                    "(set SAM3_CHECKPOINT_PATH)")
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self._torch = torch
        self._device = device
        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._model = build_sam3_image_model(device=device, checkpoint_path=str(checkpoint),
                                                 load_from_HF=False,
                                                 enable_inst_interactivity=True)
        # keep every candidate: our min_score decides
        self._processor = Sam3Processor(self._model, device=device, confidence_threshold=0.0)
        self._lock = threading.Lock()
        self._digest = None
        self._state = None

    def _autocast(self):
        return self._torch.autocast(self._device, dtype=self._torch.bfloat16)

    def _encoded(self, pixels: np.ndarray):
        from PIL import Image

        digest = hashlib.sha256(repr(pixels.shape).encode() + pixels.tobytes()).hexdigest()
        if digest != self._digest:
            with self._autocast():
                self._state = self._processor.set_image(Image.fromarray(pixels, mode="RGB"))
            self._digest = digest
        return self._state

    def segment(self, image, text: str | None = None, point=None, min_score: float = 0.2):
        """(found, score, mask) for a text prompt, or a point prompt given as (row, col)."""
        if (text is None) == (point is None):
            raise ValueError("give exactly one of text or point")
        pixels = np.ascontiguousarray(np.asarray(image)[..., :3].astype(np.uint8))
        with self._lock, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            state = self._encoded(pixels)
            with self._autocast():
                if text is not None:
                    out = self._processor.set_text_prompt(prompt=text.strip(), state=state)
                    return select_top(out.get("masks"), out.get("scores"), min_score)
                row, col = int(point[0]), int(point[1])
                masks, scores, _ = self._model.predict_inst(
                    state, point_coords=np.asarray([[col, row]], dtype=np.float32),  # (x, y)!
                    point_labels=np.asarray([1], dtype=np.int64), multimask_output=True)
            return select_top(masks, scores, min_score)
