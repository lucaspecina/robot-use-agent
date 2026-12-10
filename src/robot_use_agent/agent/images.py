"""Turning camera arrays into what the chat API accepts (PNG, base64 data URI)."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image


def to_png(image) -> bytes:
    """An HxWx3 uint8 array (or a PIL image, or PNG bytes) as PNG bytes."""
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    if isinstance(image, Image.Image):
        pil = image
    else:
        array = np.asarray(image)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        pil = Image.fromarray(array)
    buffer = io.BytesIO()
    pil.save(buffer, format="PNG")
    return buffer.getvalue()


def png_data_uri(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")
