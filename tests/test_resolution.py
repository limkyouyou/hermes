"""Hardware-independent tests for mixed Hermes packet sizes."""

import json
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

import numpy as np

from src.benchmark import analyze
from src.protocol import decode_packet
from src.receiver import FrameReceiver
from src.recording import load_recording, save_recording


def packet(n, seq=1):
    header = struct.pack("<4sBBBBIQI", b"HRMS", 1, n, n, 0, seq,
                         seq * 33500, n * n * 4)
    body = header + b"".join(struct.pack("<HBB", 4000 + i, i % 256, 1)
                             for i in range(n * n))
    return body + struct.pack("<I", zlib.crc32(body))


class ResolutionTests(unittest.TestCase):
    def test_layout(self):
        data = packet(16)
        self.assertEqual(len(data), 1052)
        f = decode_packet(data)
        self.assertEqual(f.distance_mm.shape, (16, 16))
        self.assertEqual(f.distance_mm[1, 0], 1004)
        self.assertEqual(f.distance_mm[-1, -1], 1063.75)
        self.assertEqual(f.confidence[-1, -1], 255)
        self.assertTrue(f.valid.all())

    def test_every_split(self):
        data = packet(16)
        for split in range(len(data)):
            rx = FrameReceiver()
            self.assertFalse(rx.feed(data[:split]))
            self.assertEqual(len(rx.feed(data[split:])), 1)
            self.assertEqual(rx.rejected, 0)

    def test_mixed_packets(self):
        rx = FrameReceiver()
        frames = rx.feed(b"noise" + packet(8) + packet(16, 2) + packet(8, 3))
        self.assertEqual([f.distance_mm.shape[0] for f in frames], [8, 16, 8])
        self.assertEqual(rx.missing, 0)

    def test_invalid_header_recovers(self):
        bad = bytearray(packet(16)[:24])
        struct.pack_into("<I", bad, 20, 0xffffffff)
        rx = FrameReceiver()
        self.assertEqual(rx.feed(bad + packet(8, 2))[0].frame_id, 2)
        self.assertEqual(rx.rejected, 1)
        with self.assertRaises(ValueError):
            decode_packet(packet(12))

    def test_crc_recovery(self):
        bad = bytearray(packet(16, 2))
        bad[999] ^= 1
        rx = FrameReceiver()
        frames = rx.feed(packet(8) + bad + packet(16, 3))
        self.assertEqual([f.frame_id for f in frames], [1, 3])
        self.assertEqual((rx.rejected, rx.missing), (1, 1))

    def test_record_and_analyze(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.npz"
            frames = [decode_packet(packet(16, i)) for i in (1, 2)]
            save_recording(path, frames, [0, 33500000], {"rotation_k": -1})
            loaded, times, info = load_recording(path)
            self.assertEqual(info["resolution"], [16, 16])
            stats, grids = analyze(loaded, times, info)
            self.assertEqual(stats["zones_total"], 512)
            self.assertEqual(grids["Mean mm"][0, -1], 1000)
            with np.load(path, allow_pickle=False) as archive:
                data = dict(archive)
            info["resolution"] = [8, 8]
            data["metadata"] = json.dumps(info)
            invalid = path.with_name("bad.npz")
            np.savez(invalid, **data)
            with self.assertRaises(ValueError):
                load_recording(invalid)

    def test_no_mixed_recording(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mixed.npz"
            with self.assertRaises(ValueError):
                save_recording(path, [decode_packet(packet(n)) for n in (8, 16)],
                               [0, 1], {})
            self.assertFalse(path.exists())


class Grid32Tests(unittest.TestCase):
    def test_every_split_32(self):
        data = packet(32)
        self.assertEqual(len(data), 4124)
        for split in range(len(data)):
            rx = FrameReceiver()
            self.assertFalse(rx.feed(data[:split]))
            frame, = rx.feed(data[split:])
            self.assertEqual(frame.distance_mm[31, 31], 1255.75)
            self.assertEqual(rx.rejected, 0)

    def test_stream_32(self):
        rx = FrameReceiver()
        bad = bytearray(packet(32, 3))
        bad[4100] ^= 1
        frames = rx.feed(packet(8) + packet(32, 2) + bad + packet(16, 4))
        self.assertEqual([f.distance_mm.shape[0] for f in frames], [8, 32, 16])
        self.assertEqual((rx.rejected, rx.missing), (1, 1))

    def test_record_32(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.npz"
            frames = [decode_packet(packet(32, i)) for i in (1, 2)]
            save_recording(path, frames, [0, 125000000], {"rotation_k": -1})
            loaded, times, meta = load_recording(path)
            self.assertEqual(meta["resolution"], [32, 32])
            stats, grids = analyze(loaded, times, meta)
            self.assertEqual(stats["zones_total"], 2048)
            self.assertEqual(grids["Mean mm"][0, -1], 1000)
