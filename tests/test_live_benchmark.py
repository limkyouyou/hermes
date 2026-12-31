import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from src.live_benchmark import measure, rate


class LiveBenchmarkTests(unittest.TestCase):
    def test_rate(self):
        self.assertAlmostEqual(rate([0, 0, 100_000_000]), 20)
        self.assertIsNone(rate([0]))
        self.assertIsNone(rate([4, 4]))

    def run_capture(self, times, key, batch):
        cv = Mock(WND_PROP_VISIBLE=4)
        cv.waitKey.return_value = key
        cv.getWindowProperty.return_value = 1
        port = Mock(in_waiting=100)
        with patch('src.live_benchmark.FrameReceiver') as receiver:
            receiver.return_value.feed.return_value = batch
            output = io.StringIO()
            with redirect_stdout(output):
                complete = measure(port, 2, 1, cv, Mock(), 'test', iter(times).__next__)
        return complete, output.getvalue(), cv

    def test_batch_and_deadline(self):
        complete, text, cv = self.run_capture(
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1_000_000_001], -1, [1, 2])
        self.assertTrue(complete)
        self.assertEqual(cv.imshow.call_count, 2)
        self.assertIn('Shared reception timestamps: 1', text)
        self.assertIn('Host reception FPS N/A', text)

    def test_quit(self):
        complete, text, _ = self.run_capture(range(7), ord('q'), [1])
        self.assertFalse(complete)
        self.assertIn('interrupted', text)

    def test_stall(self):
        with self.assertRaises(TimeoutError):
            self.run_capture([0, 15_000_000_000], -1, [])
