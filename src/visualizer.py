import time

import cv2
import numpy as np
import serial

from .receiver import FrameReceiver, open_serial_port


# ==================================================
# Visualization configuration
# ==================================================

ROTATION = -1
MAX_MM = 3000
CELL = 72


def render(frame, fps):
    """Convert a depth frame into an OpenCV image."""

    # Apply orientation correction
    depth = np.rot90(frame.distance_mm, ROTATION)
    valid = np.rot90(frame.valid, ROTATION)

    rows, cols = depth.shape

    # Normalize using a fixed distance scale
    t = np.clip(depth / MAX_MM, 0, 1)

    # OpenCV colour order: Blue, Green, Red
    blue = np.maximum(2 * t - 1, 0)
    green = 1 - np.abs(2 * t - 1)
    red = 1 - blue

    pixels = (
        255 * np.stack([blue, green, red], axis=-1)
    ).astype(np.uint8)

    # Invalid measurements appear grey
    pixels[~valid] = (110, 110, 110)

    # Enlarge without interpolating sensor measurements
    grid = cv2.resize(
        pixels,
        (cols * CELL, rows * CELL),
        interpolation=cv2.INTER_NEAREST
    )

    # Allocate space for information and legend
    image = cv2.copyMakeBorder(
        grid,
        70,
        44,
        0,
        0,
        cv2.BORDER_CONSTANT
    )

    # Calculate nearest valid measurement
    nearest = (
        f"{depth[valid].min():.0f} mm"
        if valid.any()
        else "N/A"
    )

    def label(text, y):
        cv2.putText(
            image,
            text,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    # Display frame information
    label(
        f"Hermes   {cols}x{rows}   "
        f"ID {frame.frame_id}   {fps:.1f} FPS",
        25
    )

    label(
        f"Valid {valid.sum()}/{valid.size}   "
        f"Nearest {nearest}",
        53
    )

    # Display colour legend
    label(
        f"Red 0   Yellow {MAX_MM // 2}   "
        f"Blue {MAX_MM}+ mm   Grey invalid",
        image.shape[0] - 15
    )

    return image


def main():

    rx = FrameReceiver()

    with open_serial_port("COM10") as port:

        start = None
        count = 0
        fps = 0.0

        for frame in rx.stream(port):

            now = time.monotonic()

            # Calculate processing frame rate
            if start is None:
                start = now

            else:
                count += 1

                if now - start >= 1:
                    fps = count / (now - start)
                    start, count = now, 0

            # Generate and display heatmap
            cv2.imshow(
                "Hermes Depth",
                render(frame, fps)
            )

            # Exit with Q or Escape
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        pass

    except OSError as exc:
        raise SystemExit(
            f"Stream stopped: {exc}"
        ) from exc

    finally:
        cv2.destroyAllWindows()