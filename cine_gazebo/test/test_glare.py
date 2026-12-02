"""The glare measurement: the share of camera pixels whose every colour channel is at least 250."""

import numpy as np
import pytest
from cine_gazebo.glare import saturated_fraction


def _measure(pixels, encoding, padding=0):
    height, width, channels = pixels.shape
    rows = np.zeros((height, width * channels + padding), dtype=np.uint8)
    rows[:, : width * channels] = pixels.reshape(height, width * channels)

    return saturated_fraction(rows.tobytes(), width, height, width * channels + padding, encoding)


def test_a_white_frame_is_all_glare():
    assert _measure(np.full((4, 6, 3), 255, dtype=np.uint8), 'rgb8') == 1.0


def test_a_pixel_with_one_channel_below_250_is_not_glare():
    pixels = np.full((4, 6, 3), 255, dtype=np.uint8)
    pixels[..., 1] = 249

    assert _measure(pixels, 'rgb8') == 0.0


def test_a_pixel_with_every_channel_at_250_is_glare():
    assert _measure(np.full((4, 6, 3), 250, dtype=np.uint8), 'bgr8') == 1.0


def test_the_fraction_counts_glare_pixels_over_all_pixels():
    pixels = np.zeros((4, 6, 3), dtype=np.uint8)
    pixels[:1] = 255

    assert _measure(pixels, 'rgb8') == pytest.approx(0.25)


def test_the_alpha_channel_never_counts_as_a_colour():
    pixels = np.full((4, 6, 4), 255, dtype=np.uint8)
    pixels[..., 3] = 0

    assert _measure(pixels, 'rgba8') == 1.0


def test_row_padding_past_the_image_width_is_ignored():
    assert _measure(np.full((4, 6, 3), 255, dtype=np.uint8), 'rgb8', padding=6) == 1.0


def test_a_grey_image_is_refused_since_it_has_no_colour_channels():
    with pytest.raises(ValueError, match='mono8'):
        _measure(np.full((4, 6, 1), 255, dtype=np.uint8), 'mono8')
