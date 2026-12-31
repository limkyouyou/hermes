import argparse
import time

from datetime import datetime, timezone
from pathlib import Path

from .receiver import FrameReceiver, open_serial_port
from .recording import save_recording


# ==================================================
# Sensor acquisition
# ==================================================

def capture(port, duration):
    """Capture raw depth frames for a specified duration."""

    rx = FrameReceiver()

    frames = []
    times = []

    # Discard measurements accumulated during preparation
    port.reset_input_buffer()

    opened = time.perf_counter_ns()
    limit = duration * 1_000_000_000

    print("Waiting for first valid frame...")

    while True:

        # Read available serial data
        chunk = port.read(
            min(port.in_waiting, 4096) or 1
        )

        # Timestamp immediately after the serial read
        now = time.perf_counter_ns()

        # Stop when the recording duration expires
        if times and now - times[0] >= limit:
            break

        # Detect communication stalls
        if now - (times[-1] if times else opened) >= 15_000_000_000:
            raise TimeoutError(
                "No valid frame for 15 seconds"
            )

        # Decode incoming packets
        batch = rx.feed(chunk)

        if not batch:
            continue

        # Start timing from the first valid frame
        if not frames:

            started = datetime.now(
                timezone.utc
            ).isoformat()

            print("Recording...")

        # Preserve original measurements
        frames.extend(batch)

        # Frames received in the same serial read
        # share the same host reception timestamp
        times.extend([now] * len(batch))

    # ==================================================
    # Calculate reception statistics
    # ==================================================

    span = (times[-1] - times[0]) / 1e9

    stats = {
        "started_utc": started,

        "span_s": span,

        "frames": len(frames),

        "end_gap_s": (now - times[-1]) / 1e9,

        "fps": (
            round((len(frames) - 1) / span, 2)
            if span else None
        ),

        "missing": rx.missing,

        "rejected": rx.rejected,

        "duplicates": rx.duplicates,

        "restarts": rx.restarts,
    }

    return frames, times, stats


# ==================================================
# Command-line application
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="Record Hermes depth frames"
    )

    parser.add_argument(
        "--name",
        required=True,
    )

    parser.add_argument(
        "--port",
        default="COM10",
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=15,
    )

    parser.add_argument(
        "--delay",
        type=int,
        default=5,
    )

    parser.add_argument("--target")

    parser.add_argument(
        "--i2c-hz",
        type=int,
        choices=(100000, 400000, 1000000),
        default=None,
        help="Configured firmware I2C frequency in Hz",
    )

    parser.add_argument(
        "--distance-mm",
        type=int,
    )

    parser.add_argument(
        "--height-mm",
        type=int,
    )

    parser.add_argument(
        "--pitch-deg",
        type=float,
    )

    parser.add_argument(
        "--notes",
        default="",
    )

    args = parser.parse_args()

    # ==================================================
    # Validate arguments
    # ==================================================

    if args.duration < 1 or args.delay < 0:
        parser.error(
            "Duration must be positive and delay nonnegative"
        )

    if not args.name.replace("_", "").replace("-", "").isalnum():
        parser.error(
            "Use letters, numbers, underscores or hyphens for name"
        )

    path = Path("data") / f"{args.name}.npz"

    if path.exists():
        parser.error(
            f"{path} already exists. Choose a different name."
        )

    # ==================================================
    # Connect and record
    # ==================================================

    with open_serial_port(
        args.port,
        timeout=0.02,
    ) as port:

        # Preparation countdown
        for seconds in range(args.delay, 0, -1):

            print(
                f"Prepare target: {seconds}",
                flush=True,
            )

            time.sleep(1)

        frames, times, stats = capture(
            port,
            args.duration,
        )

    # Serial port is now closed

    # ==================================================
    # Construct experimental metadata
    # ==================================================

    metadata = {
        **vars(args),

        "sensor": "TMF8829",
        "baudrate": 115200,

        "rotation_k": -1,

        **stats,
    }

    # ==================================================
    # Save recording
    # ==================================================

    save_recording(
        path,
        frames,
        times,
        metadata,
    )

    # Display recording summary
    print(f"Saved {path}")

    for key, value in stats.items():
        print(f"{key}: {value}")


# ==================================================
# Application entry point
# ==================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        raise SystemExit(
            "Interrupted. Check whether a recording was saved."
        )

    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"Recording failed: {exc}"
        ) from exc