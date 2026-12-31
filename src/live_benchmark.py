"""Time the live Hermes receiver and OpenCV event loop on one host clock."""

import argparse
from time import perf_counter_ns

import numpy as np

from .receiver import FrameReceiver, open_serial_port


def rate(times):
    span = int(times[-1]) - int(times[0])
    return (len(times) - 1) * 1e9 / span if span > 0 else None


def report(rows, feeds, rx, mode, complete):
    print(f"\nMode {mode} | {'complete' if complete else 'interrupted'}")
    print(f"Frames {len(rows)}  missing {rx.missing}  rejected {rx.rejected}"
          f"  duplicates {rx.duplicates}  restarts {rx.restarts}")
    if not rows:
        return
    read, start, drawn, shown, done = np.asarray(rows, dtype=np.int64).T
    for label, stamps in [('Host reception', read), ('GUI loop', done)]:
        fps = rate(stamps)
        print(label, 'FPS', 'N/A' if fps is None else f'{fps:.3f}')
    print('Shared reception timestamps:', int(np.sum(np.diff(read) == 0)))
    print('Receiver feed calls:', len(feeds))
    print(f'{"Milliseconds":29} {"mean":>8} {"p50":>8} {"p95":>8} {"max":>8}')
    for label, ns in [
        ('Receiver feed per chunk', feeds),
        ('Render', drawn - start),
        ('imshow', shown - drawn),
        ('waitKey', done - shown),
        ('Read return to GUI loop end', done - read),
        ('GUI loop intervals', np.diff(done)),
    ]:
        if len(ns):
            ms = np.asarray(ns) / 1e6
            print(f'{label:29} {ms.mean():8.3f} {np.median(ms):8.3f}'
                  f' {np.percentile(ms, 95):8.3f} {ms.max():8.3f}')
    print('Read-to-loop times over 33.33 ms:', int(np.sum(done - read > 1e9 / 30)))


def measure(port, mode, seconds, cv, render, name, clock=perf_counter_ns):
    rx = FrameReceiver()
    rows, feeds = [], []
    first = None
    last = clock()
    complete = False
    try:
        while True:
            chunk = port.read(min(port.in_waiting, 4096) or 1)
            read = clock()
            if read - last >= 15_000_000_000:
                raise TimeoutError('No valid frame for 15 seconds')
            if first is not None and read - first >= seconds * 1_000_000_000:
                complete = True
                return True
            batch = rx.feed(chunk)
            feeds.append(clock() - read)
            if not batch:
                continue
            last = read
            if first is None:
                first = read
            for frame in batch:
                fps = len(rows) * 1e9 / (read - first) if read > first else 0
                start = clock()
                image = render(frame, fps, mode)
                drawn = clock()
                cv.imshow(name, image)
                shown = clock()
                key = cv.waitKey(1) & 255
                rows.append((read, start, drawn, shown, clock()))
                if key in (27, ord('q'), ord('Q')):
                    return False
                if cv.getWindowProperty(name, cv.WND_PROP_VISIBLE) < 1:
                    return False
    finally:
        report(rows, feeds, rx, mode, complete)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', default='COM10')
    parser.add_argument('--duration', type=int, default=30, help='Seconds per mode')
    parser.add_argument('--modes', nargs='+', type=int, choices=range(1, 5),
                        default=[1, 2, 3, 4])
    args = parser.parse_args()
    if args.duration < 1:
        parser.error('Duration must be positive')
    import cv2
    from . import visualizer as v

    name = 'Hermes live benchmark'
    try:
        cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        last_shape = None
        cv2.moveWindow(name, 50, 30)
        with open_serial_port(args.port) as port:
            for mode in args.modes:
                print(f'Preparing {v.MODES[mode]} (Q to stop)', flush=True)
                # Exercise the renderer and window before collecting timed samples.
                port.reset_input_buffer()
                for i, frame in enumerate(FrameReceiver().stream(port)):
                    image = v.render(frame, 0, mode)
                    if image.shape != last_shape:
                        cv2.resizeWindow(name, image.shape[1], image.shape[0])
                        last_shape = image.shape
                    cv2.imshow(name, image)
                    if cv2.waitKey(1) & 255 in (27, 81, 113):
                        return
                    if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                        return
                    if i >= 59:
                        break
                port.reset_input_buffer()
                if not measure(port, mode, args.duration, cv2, v.render, name):
                    break
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Stopped.')
    except OSError as exc:
        raise SystemExit(f'Live benchmark stopped: {exc}') from exc
