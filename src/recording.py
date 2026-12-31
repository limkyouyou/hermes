import json
from pathlib import Path

import numpy as np

from .protocol import DepthFrame, SUPPORTED_SHAPES


# ==================================================
# Recording format
# ==================================================

VERSION = 1

FIELDS = {
    "frame_id": np.uint32,
    "timestamp_us": np.uint64,
    "host_ns": np.int64,
    "distance_mm": np.float32,
    "confidence": np.uint8,
    "valid": np.bool_,
}


# ==================================================
# Recording validation
# ==================================================

def _validate(data):
    """Validate array dimensions, types and host timestamps."""

    ids = data["frame_id"]

    if ids.ndim != 1 or ids.size == 0:
        raise ValueError("Expected at least one frame")

    grid = data["distance_mm"].shape[1:]
    if grid not in SUPPORTED_SHAPES:
        raise ValueError("Unsupported distance_mm shape")

    for name, dtype in FIELDS.items():

        shape = (ids.size,) if name in (
            "frame_id",
            "timestamp_us",
            "host_ns",
        ) else (ids.size, *grid)

        if data[name].shape != shape or data[name].dtype != dtype:
            raise ValueError(
                f"Invalid shape or dtype for {name}"
            )

    times = data["host_ns"]

    if np.any(times[1:] < times[:-1]):
        raise ValueError(
            "Host timestamps must be nondecreasing"
        )


# ==================================================
# Save recording
# ==================================================

def save_recording(path, frames, host_ns, metadata):
    """Save unrotated DepthFrames with one host timestamp per frame."""

    path = Path(path)

    if path.suffix != ".npz" or not len(frames):
        raise ValueError(
            "Provide a .npz path and at least one frame"
        )

    if not isinstance(metadata, dict):
        raise TypeError(
            "Metadata must be a dictionary"
        )

    # Store frame identifiers and timestamps
    data = {
        "frame_id": np.array(
            [f.frame_id for f in frames],
            dtype=np.uint32,
        ),

        "timestamp_us": np.array(
            [f.timestamp_us for f in frames],
            dtype=np.uint64,
        ),

        "host_ns": np.asarray(
            host_ns,
            dtype=np.int64,
        ),
    }

    # Require a single grid shape throughout each recording
    for name in ("distance_mm", "confidence", "valid"):

        data[name] = np.stack(
            [getattr(f, name) for f in frames]
        )

    # Validate before writing
    _validate(data)

    # Add recording format information
    info = dict(
        metadata,
        format_version=VERSION,
        resolution=list(data["distance_mm"].shape[1:]),
        orientation="raw",
        host_clock="perf_counter_ns",
    )

    encoded = json.dumps(
        info,
        allow_nan=False,
    )

    # Create destination directory if necessary
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Exclusive creation prevents accidental overwriting
    with path.open("xb") as out:

        np.savez_compressed(
            out,
            metadata=encoded,
            **data,
        )


# ==================================================
# Load recording
# ==================================================

def load_recording(path):
    """Return frames, host timestamps and experiment metadata."""

    with np.load(path, allow_pickle=False) as archive:

        required = set(FIELDS) | {"metadata"}

        if not required.issubset(archive.files):
            raise ValueError(
                "Incomplete recording"
            )

        # Decode experiment metadata
        info = json.loads(
            archive["metadata"].item()
        )

        # Verify recording format compatibility
        if (
            not isinstance(info, dict)
            or info.get("format_version") != VERSION
            or info.get("orientation") != "raw"
            or info.get("host_clock") != "perf_counter_ns"
        ):
            raise ValueError(
                "Unsupported recording format"
            )

        # Load measurement arrays
        data = {
            name: archive[name]
            for name in FIELDS
        }

    # Validate after loading
    _validate(data)

    if info.get("resolution") != list(data["distance_mm"].shape[1:]):
        raise ValueError("Resolution metadata disagrees with frame arrays")

    # Reconstruct original DepthFrame objects
    frames = [
        DepthFrame(
            int(fid),
            int(data["timestamp_us"][i]),
            data["distance_mm"][i],
            data["confidence"][i],
            data["valid"][i],
        )
        for i, fid in enumerate(data["frame_id"])
    ]

    return frames, data["host_ns"], info