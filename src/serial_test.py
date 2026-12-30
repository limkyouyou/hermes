"""Read one complete report from the Phase 2 TMF8829DepthTest sketch."""

import argparse
import re
import time

import serial


def complete(lines):
    if len(lines) != 21 or lines[1:3] != ["Resolution: 8 x 8", "Distance (mm):"]:
        return False
    if lines[11] != "Confidence:":
        return False
    valid = 0
    for row in lines[3:11]:
        cells = row.split()
        if len(cells) != 8 or any(v != "-" and not v.isdigit() for v in cells):
            return False
        valid += 8 - cells.count("-")
    for row in lines[12:20]:
        cells = row.split()
        if len(cells) != 8 or not all(v.isdigit() for v in cells):
            return False
    return lines[20] == f"Valid zones: {valid} / 64"


def read_report(port, timeout=15):
    deadline = time.monotonic() + timeout
    lines = []
    while time.monotonic() < deadline:
        line = port.readline().decode("ascii", errors="replace").strip()
        if re.fullmatch(r"Frame: \d+", line):
            lines = [line]
        elif line.startswith(("ERROR", "WARNING", "Frame read error")):
            raise RuntimeError(line)
        elif lines and line:
            lines.append(line)
            if line.startswith("Valid zones:"):
                if complete(lines):
                    return "\n".join(lines)
                lines = []
    raise TimeoutError("No complete 8x8 report before timeout.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM10")
    args = parser.parse_args()
    try:
        with serial.Serial(args.port, 115200, timeout=0.25) as port:
            print(f"Listening on {port.name} at 115200...")
            print(read_report(port))
        print("PASS: Received a complete 8x8 report. Port closed.")
    except (serial.SerialException, RuntimeError, TimeoutError) as exc:
        raise SystemExit(f"Serial test failed: {exc}") from exc


if __name__ == "__main__":
    main()
