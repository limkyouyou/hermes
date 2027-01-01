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

SUPPORTED_SHAPES = ((8, 8), (16, 16), (32, 32))

# Legacy 8x8 sizes retained for callers that import these constants.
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

def packet_size(buffer):
    """Validate the fixed header before waiting for a variable payload."""
    if len(buffer) < HEADER.size:
        raise ValueError("Incorrect packet size")
    magic, version, rows, cols, flags, _, _, size = HEADER.unpack_from(buffer)
    if (magic, version, flags) != (MAGIC, 1, 0):
        raise ValueError("Unexpected frame header")
    if (rows, cols) not in SUPPORTED_SHAPES or size != rows * cols * ZONE.itemsize:
        raise ValueError("Invalid header dimensions or payload length")
    return HEADER.size + size + CRC.size


def decode_packet(packet: bytes) -> DepthFrame:
    if len(packet) != packet_size(packet):
        raise ValueError("Incorrect packet size")
    _, _, rows, cols, _, seq, timestamp, _ = HEADER.unpack_from(packet)

    # Extract transmitted checksum
    expected = CRC.unpack_from(
        packet, len(packet) - CRC.size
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