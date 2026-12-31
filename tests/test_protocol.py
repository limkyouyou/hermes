import struct
import unittest
import zlib

import numpy as np

from src.protocol import decode_packet


def seal(body):
    """Append a CRC-32 checksum to a packet body."""
    return bytes(body) + struct.pack("<I", zlib.crc32(body))


def make_packet():
    """Generate a synthetic 8x8 sensor packet."""

    # Construct header independently of decoder constants
    body = bytearray(b"HRMS\x01\x08\x08\x00")

    body += struct.pack("<I", 42)
    body += struct.pack("<Q", 5_000_000_000)
    body += struct.pack("<I", 256)

    # Generate 64 synthetic measurement zones
    for i in range(64):
        distance = 0 if i == 63 else 2000 + 4 * i

        body += struct.pack(
            "<HBB",
            distance,
            i,
            int(0 < i < 63)
        )

    return seal(body)


class ProtocolTests(unittest.TestCase):

    def setUp(self):
        self.packet = make_packet()

    def test_frame(self):
        """Verify successful decoding of a valid frame."""

        f = decode_packet(self.packet)

        self.assertEqual(f.frame_id, 42)
        self.assertEqual(f.timestamp_us, 5_000_000_000)

        self.assertEqual(f.distance_mm.dtype, np.float32)
        self.assertEqual(f.confidence.dtype, np.uint8)
        self.assertEqual(f.valid.dtype, np.bool_)

        i = np.arange(64).reshape(8, 8)

        np.testing.assert_array_equal(
            f.distance_mm,
            np.where(i == 63, 0, 500 + i)
        )

        np.testing.assert_array_equal(
            f.confidence,
            i
        )

        np.testing.assert_array_equal(
            f.valid,
            (i > 0) & (i < 63)
        )

    def test_wrong_length(self):
        """Reject empty, incomplete and oversized packets."""

        for packet in (
            b"",
            self.packet[:-1],
            self.packet + b"x"
        ):
            with self.assertRaisesRegex(ValueError, "size"):
                decode_packet(packet)

    def test_bad_header_with_valid_crc(self):
        """Reject incorrect metadata even with a valid CRC."""

        for offset in (0, 4, 5, 6, 7, 20):
            body = bytearray(self.packet[:-4])
            body[offset] ^= 1

            with self.subTest(offset=offset):
                with self.assertRaisesRegex(ValueError, "header"):
                    decode_packet(seal(body))

    def test_crc(self):
        """Detect corruption in metadata, payload and checksum."""

        for offset in (8, 12, 24, 279, 283):
            packet = bytearray(self.packet)
            packet[offset] ^= 1

            with self.subTest(offset=offset):
                with self.assertRaisesRegex(ValueError, "CRC"):
                    decode_packet(bytes(packet))

    def test_bad_validity_with_valid_crc(self):
        """Reject validity flags other than zero or one."""

        body = bytearray(self.packet[:-4])
        body[27] = 2

        with self.assertRaisesRegex(ValueError, "validity"):
            decode_packet(seal(body))