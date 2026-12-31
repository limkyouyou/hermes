import serial
import time
from collections import Counter

from .protocol import MAGIC, PACKET_SIZE, decode_packet
from .receiver import FrameReceiver


def main():

    rx = FrameReceiver()

    data = bytearray()
    errors = Counter()

    with serial.Serial(
        "COM10",
        115200,
        timeout=0.1
    ) as port:

        print("Serial connection established.")

        start = time.monotonic()

        while time.monotonic() - start < 15:

            chunk = port.read(
                min(port.in_waiting, 4096) or 1
            )

            if chunk:
                data.extend(chunk)
                rx.feed(chunk)

    print("\n=== Raw Reception ===")

    print("Total bytes:", len(data))
    print("HRMS headers:", data.count(MAGIC))
    print("Arduino errors:", data.count(b"ERROR"))

    print("\n=== FrameReceiver Statistics ===")

    print("Received:", rx.received)
    print("Rejected:", rx.rejected)
    print("Missing:", rx.missing)
    print("Duplicates:", rx.duplicates)
    print("Restarts:", rx.restarts)
    print("Remaining buffer:", len(rx.buffer))

    print("\n=== Independent Packet Inspection ===")

    position = 0
    valid_packets = 0
    header_positions = []

    while True:

        position = data.find(MAGIC, position)

        if position == -1:
            break

        header_positions.append(position)

        if position + PACKET_SIZE > len(data):
            break

        packet = bytes(
            data[position:position + PACKET_SIZE]
        )

        try:
            frame = decode_packet(packet)
            valid_packets += 1

            if valid_packets == 1:
                print("First valid frame:", frame.frame_id)
                print("First timestamp:", frame.timestamp_us)
                print("Depth shape:", frame.distance_mm.shape)

        except ValueError as exc:
            errors[str(exc)] += 1

        position += 1

    print("Valid packets:", valid_packets)
    print("Decoding errors:", dict(errors))

    if len(header_positions) >= 2:

        spacing = [
            b - a
            for a, b in zip(
                header_positions,
                header_positions[1:]
            )
        ]

        print("\n=== Header Spacing ===")
        print(Counter(spacing))

    print("\n=== End Diagnostics ===")


if __name__ == "__main__":
    main()