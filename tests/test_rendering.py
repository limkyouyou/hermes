"""Render live and playback images without a desktop or serial port."""
import unittest

import numpy as np

from src.playback import render_playback
from src.protocol import DepthFrame
from src.visualizer import render


def sample(n):
    return DepthFrame(1, 0, np.full((n, n), 2100, np.float32),
                      np.full((n, n), 55, np.uint8), np.ones((n, n), bool))


class RenderingTests(unittest.TestCase):
    def test_live_layouts(self):
        for n, height in [(8, 554), (16, 618)]:
            for mode in range(1, 5):
                self.assertEqual(render(sample(n), 30, mode).shape, (height, 480, 3))

    def test_playback_layouts(self):
        for n, height in [(8, 640), (16, 704)]:
            for mode in range(1, 5):
                image = render_playback(sample(n), 30, mode, 0, 2, 0, 1, True)
                self.assertEqual(image.shape, (height, 480, 3))

    def test_rotated_invalid_corner(self):
        frame = sample(16)
        frame.valid[0, 0] = False
        image = render(frame, 30, 1)
        np.testing.assert_array_equal(image[111, 462], [110, 110, 110])
        self.assertNotEqual(image[111, 17].tolist(), [110, 110, 110])

    def test_numbers_stay_inside_cells(self):
        frame = sample(16)
        frame.distance_mm[0, 0] = 11000
        plain = render(frame, 30, 1)[110:558, 16:464]
        numbers = render(frame, 30, 2)[110:558, 16:464]
        changed = np.any(plain != numbers, axis=-1).reshape(16, 28, 16, 28)
        self.assertTrue(changed.any(axis=(1, 3)).all())
        self.assertFalse(changed[:, :, :, [0, -1]].any())

    def test_grid_32(self):
        frame = sample(32)
        frame.valid[0, 0] = False
        frame.distance_mm[31, 31] = 11000
        for mode in range(1, 5):
            image = render(frame, 8, mode)
            self.assertEqual(image.shape, (682, 512, 3))
            playback = render_playback(frame, 8, mode, 0, 2, 0, 1, True)
            self.assertEqual(playback.shape, (768, 512, 3))
        plain = render(frame, 8, 1)
        np.testing.assert_array_equal(plain[111, 511], [110]*3)
        diff = (render(frame, 8, 2) != plain)[110:622]
        self.assertTrue(diff.reshape(32, 16, 32, 16, 3).any((1, 3, 4)).all())
