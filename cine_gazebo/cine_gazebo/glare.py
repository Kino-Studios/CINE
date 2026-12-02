"""The glare measurement the scorer reads: the share of camera pixels that are blown out.

A pixel counts when every channel reaches the cost node's `light_saturation_threshold`.
"""

import numpy as np

GLARE_TOPIC = '/cine/eval/saturated_fraction'
SATURATED_LEVEL = 250
_COLOUR_CHANNELS = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4}


def saturated_fraction(data: bytes, width: int, height: int, step: int, encoding: str) -> float:
    """Share of the width x height pixels whose three colour channels are all saturated."""

    channels = _COLOUR_CHANNELS.get(encoding)
    if channels is None:
        raise ValueError(f'glare needs a colour image; {encoding} has no colour channels')

    rows = np.frombuffer(data, dtype=np.uint8, count=height * step).reshape(height, step)
    pixels = rows[:, : width * channels].reshape(height, width, channels)[..., :3]

    return float(np.all(pixels >= SATURATED_LEVEL, axis=2).mean())
