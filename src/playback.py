import argparse
import time

from pathlib import Path

import cv2
import numpy as np

from .recording import load_recording
from .visualizer import (
    render,
    CELL,
    HEADER_HEIGHT,
    FOOTER_HEIGHT,
    SIDE_PADDING,
)


# ==================================================
# Playback configuration
# ==================================================

WINDOW_NAME = "Hermes Recording Playback"

PLAYBACK_HEADER = 55
PLAYBACK_FOOTER = 31


# ==================================================
# Playback interface
# ==================================================

def render_playback(
    frame,
    fps,
    mode,
    index,
    total,
    elapsed,
    duration,
    paused,
):
    """Render a recorded frame with playback information."""

    # Reuse the live visualization pipeline
    image = render(frame, fps, mode)

    # Add playback information
    image = cv2.copyMakeBorder(
        image,
        PLAYBACK_HEADER,
        PLAYBACK_FOOTER,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(25, 25, 25),
    )

    status = "PAUSED" if paused else "PLAYING"

    colour = (
        (0, 200, 255)
        if paused
        else (80, 220, 80)
    )

    cv2.putText(
        image,
        f"{status}    Frame {index + 1}/{total}",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        colour,
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        image,
        f"Time {elapsed:.3f} / {duration:.3f} s",
        (12, 49),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        image,
        "Space Pause   A Previous   D Next   R Restart",
        (12, image.shape[0] - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    return image


# ==================================================
# Recording playback
# ==================================================

def playback(path):
    """Replay recorded frames using host reception timing."""

    frames, host_ns, metadata = load_recording(path)

    total = len(frames)

    # Convert absolute timestamps into relative seconds
    timestamps = (
        host_ns - host_ns[0]
    ).astype(np.float64) / 1e9

    duration = float(timestamps[-1])

    fps = (
        (total - 1) / duration
        if duration > 0
        else 0.0
    )

    # Display recording information
    print("\n=== Hermes Playback ===")

    print(f"Recording: {path}")
    print(f"Frames: {total}")
    print(f"Duration: {duration:.3f} seconds")
    print(f"Recorded FPS: {fps:.2f}")

    print(f"Target: {metadata.get('target')}")
    print(f"Notes: {metadata.get('notes')}")

    print("\nControls:")
    print("1-4     Visualization mode")
    print("Space   Pause / Resume")
    print("A       Previous frame")
    print("D       Next frame")
    print("R       Restart")
    print("Q       Quit")

    # ==================================================
    # Initial playback state
    # ==================================================

    index = 0
    mode = 1
    paused = True

    anchor_time = time.perf_counter()
    anchor_position = 0.0

    # Create a manually resizable window
    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO,
    )

    # Set initial window dimensions
    cv2.resizeWindow(
        WINDOW_NAME,
        8 * CELL + 2 * SIDE_PADDING,
        8 * CELL + HEADER_HEIGHT + FOOTER_HEIGHT
        + PLAYBACK_HEADER + PLAYBACK_FOOTER,
    )

    # Position window near the upper-left corner
    cv2.moveWindow(
        WINDOW_NAME,
        50,
        30,
    )

    # ==================================================
    # Main playback loop
    # ==================================================

    while True:

        if not paused:

            elapsed = (
                anchor_position
                + time.perf_counter()
                - anchor_time
            )

            # Select the frame corresponding to elapsed time
            index = int(
                np.searchsorted(
                    timestamps,
                    elapsed,
                    side="right",
                )
            ) - 1

            index = max(0, min(index, total - 1))

            # Automatically pause at the final frame
            if elapsed >= duration:
                index = total - 1
                paused = True

        # Render selected frame
        image = render_playback(
            frame=frames[index],
            fps=fps,
            mode=mode,
            index=index,
            total=total,
            elapsed=timestamps[index],
            duration=duration,
            paused=paused,
        )

        cv2.imshow(WINDOW_NAME, image)

        key = cv2.waitKey(10) & 0xFF

        # Exit
        if key in (27, ord("q"), ord("Q")):
            break

        # Handle window close button
        if cv2.getWindowProperty(
            WINDOW_NAME,
            cv2.WND_PROP_VISIBLE,
        ) < 1:
            break

        # ==================================================
        # Visualization controls
        # ==================================================

        if key in (
            ord("1"),
            ord("2"),
            ord("3"),
            ord("4"),
        ):
            mode = int(chr(key))

        # Pause or resume
        elif key == 32:

            if paused:

                if index == total - 1:
                    index = 0

                anchor_position = float(timestamps[index])
                anchor_time = time.perf_counter()

                paused = False

            else:
                paused = True

        # Previous frame
        elif key in (ord("a"), ord("A")):

            paused = True

            index = max(0, index - 1)

        # Next frame
        elif key in (ord("d"), ord("D")):

            paused = True

            index = min(total - 1, index + 1)

        # Restart recording
        elif key in (ord("r"), ord("R")):

            index = 0

            anchor_position = 0.0
            anchor_time = time.perf_counter()

            paused = False

    print("\nPlayback closed.")


# ==================================================
# Command-line application
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="Replay Hermes depth recordings"
    )

    parser.add_argument(
        "recording",
        type=Path,
        help="Path to a recorded NPZ file",
    )

    args = parser.parse_args()

    playback(args.recording)


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        pass

    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(
            f"Playback failed: {exc}"
        ) from exc

    finally:
        cv2.destroyAllWindows()