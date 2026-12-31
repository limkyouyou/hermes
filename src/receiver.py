import argparse
import time
from collections.abc import Iterator

import serial

from .protocol import (
    MAGIC,
    HEADER,
    packet_size,
    DepthFrame,
    decode_packet,
)


def open_serial_port(
    port_name: str = "COM10",
    baudrate: int = 115200,
    timeout: float = 0.1,
) -> serial.Serial:
    """Open a serial connection with DTR and RTS disabled."""

    port = serial.Serial(
        port=None,
        baudrate=baudrate,
        timeout=timeout,
    )

    port.dtr = False
    port.rts = False
    port.port = port_name

    port.open()

    return port


class FrameReceiver:

    def __init__(self):
        self.buffer = bytearray()

        # Communication statistics
        self.received = 0
        self.rejected = 0
        self.missing = 0
        self.restarts = 0
        self.duplicates = 0

        # Previous frame information
        self.last_id = None
        self.last_us = None

    def feed(self, chunk: bytes) -> list[DepthFrame]:
        """Extract complete frames from incoming bytes."""

        self.buffer.extend(chunk)
        frames = []

        while True:

            # Search for the beginning of a packet
            start = self.buffer.find(MAGIC)

            if start < 0:
                # Preserve a possible partial HRMS marker
                keep = len(MAGIC) - 1

                if len(self.buffer) > keep:
                    del self.buffer[:-keep]

                break

            # Discard bytes before the magic identifier
            del self.buffer[:start]

            # Wait for a complete packet
            if len(self.buffer) < HEADER.size:
                break

            try:
                size = packet_size(self.buffer)
                if len(self.buffer) < size:
                    break
                frame = decode_packet(
                    bytes(self.buffer[:size])
                )

            except ValueError:
                self.rejected += 1

                # Advance one byte and resynchronize
                del self.buffer[:1]
                continue

            # Remove successfully decoded packet
            del self.buffer[:size]

            # Check frame sequence
            if self.last_id is not None:

                delta = (
                    frame.frame_id - self.last_id
                ) & 0xFFFFFFFF

                if (
                    frame.timestamp_us < self.last_us
                    or delta >= 0x80000000
                ):
                    self.restarts += 1

                elif delta == 0:
                    self.duplicates += 1
                    continue

                else:
                    self.missing += delta - 1

            self.last_id = frame.frame_id
            self.last_us = frame.timestamp_us

            self.received += 1
            frames.append(frame)

        return frames

    def stream(
        self,
        port,
        timeout=15.0
    ) -> Iterator[DepthFrame]:
        """Continuously yield valid depth frames."""

        last_good = time.monotonic()

        while True:

            chunk = port.read(
                min(port.in_waiting, 4096) or 1
            )

            for frame in self.feed(chunk):
                last_good = time.monotonic()
                yield frame

            if time.monotonic() - last_good > timeout:
                raise TimeoutError(
                    f"No valid binary frame for "
                    f"{timeout:g} seconds."
                )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--port",
        default="COM10"
    )

    args = parser.parse_args()

    rx = FrameReceiver()

    try:
        with open_serial_port(args.port) as port:

            print(
                f"Listening on {port.name}. "
                "Press Ctrl+C to stop."
            )

            start = None
            count = 0

            for frame in rx.stream(port):

                now = time.monotonic()

                # Begin timing after receiving first frame
                if start is None:
                    start = now

                    print(
                        f"First frame: {frame.frame_id}"
                    )

                    continue

                count += 1
                elapsed = now - start

                # Report performance approximately once per second
                if elapsed >= 1.0:

                    print(
                        f"ID={frame.frame_id} "
                        f"FPS={count / elapsed:.1f} "
                        f"Valid={frame.valid.sum()}/{frame.valid.size} "
                        f"Missing={rx.missing} "
                        f"Rejected={rx.rejected} "
                        f"Duplicates={rx.duplicates} "
                        f"Restarts={rx.restarts}"
                    )

                    start = now
                    count = 0

    except KeyboardInterrupt:
        print("Stopped.")

    except (OSError, TimeoutError) as exc:
        raise SystemExit(
            f"Receiver stopped: {exc}"
        ) from exc


if __name__ == "__main__":
    main()