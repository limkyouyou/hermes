import time

import serial

from .receiver import FrameReceiver


PORT = "COM10"
BAUD_RATE = 115200
TEST_DURATION = 10

DISCONNECT_INTERVALS = [1, 6, 1, 6, 1, 6]


def main():
    for attempt, interval in enumerate(DISCONNECT_INTERVALS, start=1):

        print(f"\n=== Connection {attempt} ===")
        print(f"Waiting {interval} seconds before opening...")

        time.sleep(interval)

        receiver = FrameReceiver()
        raw = bytearray()

        first_frame = None
        last_frame = None
        first_delay = None
        last_delay = None

        port = serial.Serial(
            port=None,
            baudrate=BAUD_RATE,
            timeout=0.1,
        )

        port.dtr = False
        port.rts = False
        port.port = PORT

        with port:
            start = time.monotonic()

            while time.monotonic() - start < TEST_DURATION:

                chunk = port.read(min(port.in_waiting, 4096) or 1)

                if not chunk:
                    continue

                raw.extend(chunk)

                for frame in receiver.feed(chunk):
                    elapsed = time.monotonic() - start

                    if first_frame is None:
                        first_frame = frame
                        first_delay = elapsed

                    last_frame = frame
                    last_delay = elapsed

        print(f"Bytes received: {len(raw)}")
        print(f"Valid frames: {receiver.received}")
        print(f"Rejected packets: {receiver.rejected}")
        print(f"Missing frames: {receiver.missing}")
        print(f"Detected restarts: {receiver.restarts}")
        print(f"Sensor errors: {raw.count(b'ERROR: sensor')}")

        if first_frame is None:
            print("No valid frames received.")
            print(f"Raw output: {bytes(raw[:150])}")
            continue

        first_uptime = first_frame.timestamp_us / 1_000_000
        last_uptime = last_frame.timestamp_us / 1_000_000

        estimated_uptime = last_uptime - last_delay

        print(f"First frame ID: {first_frame.frame_id}")
        print(f"Last frame ID: {last_frame.frame_id}")
        print(f"First frame delay: {first_delay:.3f} seconds")
        print(f"First uptime: {first_uptime:.3f} seconds")
        print(f"Last uptime: {last_uptime:.3f} seconds")
        print(
            f"Estimated uptime at port opening: "
            f"{estimated_uptime:.3f} seconds"
        )


if __name__ == "__main__":
    main()