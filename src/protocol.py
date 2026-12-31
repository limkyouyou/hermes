import struct
import zlib
from dataclasses import dataclass

import numpy as np


# ==================================================
# Protocol configuration
# ==================================================

MAGIC = b"HRMS"

HEADER = struct.Struct("<4sBBBBIQI")
CRC = struct.Struct("<I")

ZONE = np.dtype([
    ("q2", "<u2"),
    ("confidence", "u1"),
    ("valid", "u1"),
])

PAYLOAD_SIZE = 8 * 8 * ZONE.itemsize
PACKET_SIZE = HEADER.size + PAYLOAD_SIZE + CRC.size


# ==================================================
# Depth frame representation
# ==================================================

@dataclass
class DepthFrame:
    frame_id: int
    timestamp_us: int
    distance_mm: np.ndarray
    confidence: np.ndarray
    valid: np.ndarray


# ==================================================
# Binary packet decoder
# ==================================================

def decode_packet(packet: bytes) -> DepthFrame:

    # Validate total packet size
    if len(packet) != PACKET_SIZE:
        raise ValueError("Incorrect packet size")

    # Decode header
    magic, version, rows, cols, flags, seq, timestamp, size = (
        HEADER.unpack_from(packet)
    )

    # Validate protocol configuration
    if (magic, version, rows, cols, flags, size) != (
        MAGIC, 1, 8, 8, 0, PAYLOAD_SIZE
    ):
        raise ValueError("Unexpected frame header")

    # Extract transmitted checksum
    expected = CRC.unpack_from(
        packet, PACKET_SIZE - CRC.size
    )[0]

    # Independently calculate checksum
    if zlib.crc32(packet[:-CRC.size]) != expected:
        raise ValueError("CRC mismatch")

    # Decode measurement payload
    zones = np.frombuffer(
        packet,
        dtype=ZONE,
        count=rows * cols,
        offset=HEADER.size
    ).reshape(rows, cols)

    # Validate validity flags
    if np.any(zones["valid"] > 1):
        raise ValueError("Invalid validity byte")

    # Construct depth frame
    return DepthFrame(
        frame_id=seq,
        timestamp_us=timestamp,
        distance_mm=zones["q2"].astype(np.float32) / 4.0,
        confidence=zones["confidence"].copy(),
        valid=zones["valid"].astype(bool),
    )