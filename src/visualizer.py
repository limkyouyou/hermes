import time

import cv2
import numpy as np

from .receiver import FrameReceiver, open_serial_port


# ==================================================
# Visualization configuration
# ==================================================

ROTATION = -1
MAX_MM = 3000
CELL_SIZES = {(8, 8): 48, (16, 16): 28}

HEADER_HEIGHT = 110
FOOTER_HEIGHT = 60
CANVAS_WIDTH = 480

WINDOW_NAME = "Hermes Sensor Monitor"

MODES = {
    1: "Depth",
    2: "Numerical Depth",
    3: "Confidence",
    4: "Validity",
}


# ==================================================
# Orientation correction
# ==================================================

def correct_orientation(frame):
    """Convert sensor coordinates to wearer coordinates."""

    depth = np.rot90(frame.distance_mm, ROTATION)
    confidence = np.rot90(frame.confidence, ROTATION)
    valid = np.rot90(frame.valid, ROTATION)

    return depth, confidence, valid


# ==================================================
# Colour mapping
# ==================================================

def depth_colours(depth, valid):
    """Convert distances into a fixed-scale depth heatmap."""

    t = np.clip(depth / MAX_MM, 0, 1)

    blue = np.maximum(2 * t - 1, 0)
    green = 1 - np.abs(2 * t - 1)
    red = 1 - blue

    pixels = (
        255 * np.stack([blue, green, red], axis=-1)
    ).astype(np.uint8)

    pixels[~valid] = (110, 110, 110)

    return pixels


def confidence_colours(confidence):
    """Display raw confidence using a fixed 0-255 scale."""

    values = np.ascontiguousarray(
        confidence,
        dtype=np.uint8,
    )

    return cv2.applyColorMap(
        values,
        cv2.COLORMAP_VIRIDIS,
    )


def validity_colours(valid):
    """Display valid zones in green and invalid zones in red."""

    pixels = np.zeros(
        (*valid.shape, 3),
        dtype=np.uint8,
    )

    pixels[valid] = (40, 170, 40)
    pixels[~valid] = (40, 40, 210)

    return pixels


# ==================================================
# Text rendering
# ==================================================

def draw_label(image, text, position, scale=0.55):
    """Draw white information text."""

    cv2.putText(
        image,
        text,
        position,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_cell_values(grid, values, pixels):
    """Draw a centred numerical value inside every cell."""

    rows, cols = values.shape

    font = cv2.FONT_HERSHEY_SIMPLEX
    cell = CELL_SIZES[rows, cols]
    digits = max(len(str(v)) for v in values.flat)
    scale = min(0.45, (cell - 4) / (20 * digits))
    thickness = 1

    for row in range(rows):
        for col in range(cols):

            text = str(values[row, col])

            (width, height), _ = cv2.getTextSize(
                text,
                font,
                scale,
                thickness,
            )

            x = col * cell + (cell - width) // 2
            y = row * cell + (cell + height) // 2

            # Select contrasting text colour
            b, g, r = pixels[row, col]

            brightness = (
                0.114 * b
                + 0.587 * g
                + 0.299 * r
            )

            colour = (
                (0, 0, 0)
                if brightness > 140
                else (255, 255, 255)
            )

            cv2.putText(
                grid,
                text,
                (x, y),
                font,
                scale,
                colour,
                thickness,
                cv2.LINE_AA,
            )


# ==================================================
# Frame rendering
# ==================================================

def render(frame, fps, mode=1):
    """Render a sensor frame using the selected display mode."""

    depth, confidence, valid = correct_orientation(frame)

    rows, cols = depth.shape

    values = None

    # Select visualization mode
    if mode == 1:
        pixels = depth_colours(depth, valid)
        legend = (
            f"Red 0    Yellow {MAX_MM // 2}    "
            f"Blue {MAX_MM}+ mm    Grey invalid"
        )

    elif mode == 2:
        pixels = depth_colours(depth, valid)

        values = np.where(
            valid,
            np.rint(depth).astype(np.int32).astype(str),
            "--",
        )

        legend = "Distance in mm    -- Invalid measurement"

    elif mode == 3:
        pixels = confidence_colours(confidence)
        values = confidence

        legend = "Raw confidence    Purple 0    Yellow 255"

    elif mode == 4:
        pixels = validity_colours(valid)
        values = valid.astype(np.uint8)

        legend = "Green 1 = Valid    Red 0 = Invalid"

    else:
        raise ValueError(f"Unknown display mode: {mode}")

    cell = CELL_SIZES[rows, cols]
    padding = (CANVAS_WIDTH - cols * cell) // 2

    # Preserve discrete sensor zones
    grid = cv2.resize(
        pixels,
        (cols * cell, rows * cell),
        interpolation=cv2.INTER_NEAREST,
    )

    # Draw numerical overlays when requested
    if values is not None:
        draw_cell_values(grid, values, pixels)

    # Allocate space for information and controls
    image = cv2.copyMakeBorder(
        grid,
        HEADER_HEIGHT,
        FOOTER_HEIGHT,
        padding,
        padding,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )

    # ==================================================
    # Measurement statistics
    # ==================================================

    valid_count = int(valid.sum())
    valid_percentage = 100 * valid_count / valid.size

    if valid_count > 0:

        valid_depth = depth[valid]
        valid_confidence = confidence[valid]

        nearest = f"{valid_depth.min():.0f} mm"

        confidence_stats = (
            f"Confidence    "
            f"Min {valid_confidence.min()}    "
            f"Mean {valid_confidence.mean():.1f}    "
            f"Max {valid_confidence.max()}"
        )

    else:
        nearest = "N/A"
        confidence_stats = "Confidence    N/A"

    # ==================================================
    # Header
    # ==================================================

    draw_label(
        image,
        f"Hermes    {cols}x{rows}    "
        f"ID {frame.frame_id}    {fps:.1f} FPS",
        (12, 23),
    )

    draw_label(
        image,
        f"Mode {mode} - {MODES[mode]}",
        (12, 48),
    )

    draw_label(
        image,
        f"Valid {valid_count}/{valid.size} "
        f"({valid_percentage:.1f}%)    "
        f"Nearest {nearest}",
        (12, 73),
    )

    draw_label(
        image,
        confidence_stats,
        (12, 98),
    )

    # ==================================================
    # Footer
    # ==================================================

    draw_label(
        image,
        legend,
        (12, image.shape[0] - 35),
    )

    draw_label(
        image,
        "1 Depth   2 Numbers   3 Confidence   "
        "4 Validity   Q Quit",
        (12, image.shape[0] - 15),
        scale=0.50,
    )

    return image


# ==================================================
# Live visualization
# ==================================================

def main():

    rx = FrameReceiver()

    mode = 1

    # Create a manually resizable window
    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO,
    )

    last_shape = None

    cv2.moveWindow(
        WINDOW_NAME,
        50,
        30,
    )

    with open_serial_port("COM10") as port:

        start = None
        count = 0
        fps = 0.0

        for frame in rx.stream(port):

            now = time.monotonic()

            # Calculate frame processing rate
            if start is None:
                start = now

            else:
                count += 1

                if now - start >= 1:
                    fps = count / (now - start)
                    start = now
                    count = 0

            # Render the current frame
            image = render(frame, fps, mode)

            if image.shape != last_shape:
                cv2.resizeWindow(WINDOW_NAME, image.shape[1], image.shape[0])
                last_shape = image.shape
            cv2.imshow(WINDOW_NAME, image)

            # Keyboard controls
            key = cv2.waitKey(1) & 0xFF

            if key in (27, ord("q"), ord("Q")):
                break

            if key in (
                ord("1"),
                ord("2"),
                ord("3"),
                ord("4"),
            ):
                mode = int(chr(key))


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