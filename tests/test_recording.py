import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.protocol import DepthFrame
from src.recording import VERSION, load_recording, save_recording


class RecordingTests(unittest.TestCase):

    # ==================================================
    # Test preparation
    # ==================================================

    def setUp(self):
        """Create temporary storage and synthetic measurements."""

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)

        self.path = Path(tmp.name) / "trial.npz"

        self.info = {
            "name": "wall",
            "height_mm": 850,
        }

        self.times = [
            10_000_000_000,
            10_066_666_667,
        ]

        grid = np.arange(64).reshape(8, 8)

        self.frames = [
            DepthFrame(
                frame_id=i,
                timestamp_us=5_000_000_000 + i * 33333,

                distance_mm=(
                    500 + grid / 4 + i
                ).astype(np.float32),

                confidence=(
                    grid + i
                ).astype(np.uint8),

                valid=(grid != i),
            )
            for i in (7, 9)
        ]

    def save(self):
        """Save the synthetic recording."""

        save_recording(
            self.path,
            self.frames,
            self.times,
            self.info,
        )

    # ==================================================
    # Data integrity
    # ==================================================

    def test_round_trip(self):
        """Verify exact preservation of measurements and metadata."""

        self.save()

        frames, times, info = load_recording(self.path)

        self.assertEqual(len(frames), 2)

        np.testing.assert_array_equal(
            times,
            self.times,
            strict=True,
        )

        # Verify metadata
        self.assertEqual(info["format_version"], VERSION)
        self.assertEqual(info["orientation"], "raw")
        self.assertEqual(info["resolution"], [8, 8])
        self.assertEqual(info["name"], "wall")
        self.assertEqual(info["height_mm"], 850)

        # Verify every individual frame
        for original, restored in zip(self.frames, frames):

            self.assertEqual(
                restored.frame_id,
                original.frame_id,
            )

            self.assertEqual(
                restored.timestamp_us,
                original.timestamp_us,
            )

            for field in ("distance_mm", "confidence", "valid"):

                np.testing.assert_array_equal(
                    getattr(restored, field),
                    getattr(original, field),
                    strict=True,
                )

    # ==================================================
    # File protection
    # ==================================================

    def test_no_overwrite(self):
        """Ensure existing recordings cannot be overwritten."""

        self.save()

        before = self.path.read_bytes()

        with self.assertRaises(FileExistsError):
            self.save()

        self.assertEqual(
            self.path.read_bytes(),
            before,
        )

    # ==================================================
    # Input validation
    # ==================================================

    def test_empty_recording(self):
        """Reject recordings containing zero frames."""

        with self.assertRaises(ValueError):

            save_recording(
                self.path,
                [],
                [],
                self.info,
            )

    def test_bad_host_times(self):
        """Reject incorrect timestamp counts and decreasing times."""

        for times in (self.times[:1], self.times[::-1]):

            with (
                self.subTest(times=times),
                self.assertRaises(ValueError),
            ):

                save_recording(
                    self.path,
                    self.frames,
                    times,
                    self.info,
                )

    def test_bad_frame_arrays(self):
        """Reject confidence arrays with incorrect data types."""

        for frame in self.frames:

            frame.confidence = frame.confidence.astype(
                np.float32
            )

        with self.assertRaisesRegex(ValueError, "confidence"):
            self.save()

    # ==================================================
    # Recording file validation
    # ==================================================

    def test_missing_fields(self):
        """Reject incomplete recording files."""

        np.savez(
            self.path,
            frame_id=np.array([7]),
        )

        with self.assertRaisesRegex(ValueError, "Incomplete"):
            load_recording(self.path)

    def test_unsupported_version(self):
        """Reject incompatible recording format versions."""

        self.save()

        with np.load(self.path, allow_pickle=False) as archive:
            data = dict(archive)

        info = json.loads(data["metadata"].item())

        info["format_version"] = VERSION + 1

        data["metadata"] = json.dumps(info)

        np.savez(self.path, **data)

        with self.assertRaisesRegex(ValueError, "Unsupported"):
            load_recording(self.path)

    def test_wrong_shape_on_load(self):
        """Reject recordings with incorrect matrix dimensions."""

        self.save()

        with np.load(self.path, allow_pickle=False) as archive:
            data = dict(archive)

        # Deliberately change 8x8 matrices into 7x8 matrices
        data["distance_mm"] = data["distance_mm"][:, :7, :]

        np.savez(self.path, **data)

        with self.assertRaisesRegex(ValueError, "distance_mm"):
            load_recording(self.path)


if __name__ == "__main__":
    unittest.main()