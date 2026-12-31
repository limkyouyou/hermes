import unittest

import numpy as np

from src.benchmark import analyze, sequence, timing
from src.protocol import DepthFrame


def frame(i, mm=1000):
    return DepthFrame(i, i * 33000, np.full((8, 8), mm, np.float32),
                      np.full((8, 8), 50, np.uint8), np.ones((8, 8), bool))


class BenchmarkTests(unittest.TestCase):
    def test_gap_duplicate_and_wrap(self):
        s = sequence([2**32 - 1, 0, 0, 2])
        self.assertEqual(s, dict(missing=1, duplicates=1, backward=0, missing_pct=25))

    def test_restart(self):
        self.assertIsNone(sequence([900, 1])["missing_pct"])
        self.assertIsNone(timing([900, 1], 1000))

    def test_batched_host_times(self):
        stats = timing([0, 0, 100000000], 1000000)
        self.assertEqual(stats["shared"], 1)
        self.assertEqual(stats["fps"], 20)
        self.assertEqual(stats["sd_ms"], 50)
        self.assertIsNone(timing([1, 1], 1000)["fps"])

    def test_empty_zones(self):
        f = frame(0)
        f.valid[:] = False
        result, grid = analyze([f], np.array([0]), {})
        self.assertEqual(result["invalid_pct"], 100)
        self.assertIsNone(result["confidence"])
        self.assertIsNone(result["Host reception"])
        self.assertTrue(np.isnan(grid["Mean mm"]).all())

    def test_invalid_excluded(self):
        f = frame(1, 0)
        f.valid[0, 0] = False
        result, grid = analyze([frame(0), f], np.array([0, 1]), {})
        self.assertEqual(grid["Mean mm"][0, 0], 1000)
        self.assertEqual(result["invalid"], 1)

    def test_rotation_and_threshold(self):
        frames = [frame(i) for i in range(3)]
        frames[1].distance_mm[0, 7] = 550
        frames[1].distance_mm[0, 0] = 980
        result, grid = analyze(frames, np.arange(3), {"rotation_k": -1})
        self.assertEqual(result["examples"], [(2, 0.0, 8, 8, 550, 50)])
        self.assertEqual(grid["Mean mm"][7, 7], 850)
        self.assertIsNone(result["last minus first 5s mm"])

    def test_drift_and_rejection(self):
        frames = [frame(1), frame(2, 997)]
        times = np.array([0, 10000000000], dtype=np.int64)
        result, _ = analyze(frames, times, {"rejected": 1})
        self.assertEqual(result["last minus first 5s mm"]["mean"], -3)
        self.assertEqual(result["sequence"]["missing"], 0)
        self.assertEqual(result["recorder"]["rejected"], 1)

    def test_bad_threshold(self):
        with self.assertRaises(ValueError):
            analyze([frame(1)], np.array([0]), {}, np.nan)
