"""Offline Hermes recording benchmarks. No serial connection required."""

import argparse
from pathlib import Path

import numpy as np

from .recording import load_recording


def timing(ticks, per_ms):
    """Saved frame intervals on one clock. Equal host times indicate batching."""
    delta = np.array([int(b) - int(a) for a, b in zip(ticks, ticks[1:])])
    if not delta.size or np.any(delta < 0):
        return None
    ms = delta / per_ms
    return dict(
        fps=1000 / ms.mean() if ms.mean() else None,
        span_s=ms.sum() / 1000, shared=int((ms == 0).sum()),
        mean_ms=ms.mean(), sd_ms=ms.std(), min_ms=ms.min(),
        p95_ms=np.percentile(ms, 95), p99_ms=np.percentile(ms, 99),
        max_ms=ms.max(),
    )


def sequence(ids):
    """Count forward gaps modulo uint32. Flag backward jumps as ambiguous."""
    steps = np.diff(np.asarray(ids, dtype=np.int64)) % (2**32)
    forward = steps[(steps > 0) & (steps < 2**31)]
    missing = int((forward - 1).sum())
    duplicates = int((steps == 0).sum())
    backward = int((steps >= 2**31).sum())
    expected = len(ids) - duplicates + missing
    return dict(missing=missing, duplicates=duplicates, backward=backward,
                missing_pct=None if backward else 100 * missing / expected)


def describe(x):
    if not x.size:
        return None
    return dict(mean=x.mean(), sd=x.std(), minimum=x.min(),
                median=np.median(x), p95=np.percentile(x, 95),
                p99=np.percentile(x, 99), maximum=x.max())


def zones(x):
    # Empty zones remain NaN, including zones absent in either drift window.
    data = np.ma.masked_invalid(x)
    return tuple(stat.filled(np.nan) for stat in (
        data.mean(axis=0), np.ma.median(data, axis=0), data.std(axis=0)
    ))


def analyze(frames, host_ns, meta, threshold=20.0):
    """All grid statistics use valid samples only and population SD."""
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Deviation threshold must be finite and nonnegative")
    k = meta.get("rotation_k", 0)
    if type(k) is not int:
        raise ValueError("Expected integer rotation_k")

    def stack(field):
        raw = np.stack([getattr(f, field) for f in frames])
        return np.rot90(raw, k, axes=(1, 2))

    valid = stack("valid")
    depth = np.where(valid, stack("distance_mm").astype(float), np.nan)
    conf = np.where(valid, stack("confidence"), np.nan)
    if not np.isfinite(depth[valid]).all():
        raise ValueError("Nonfinite distance marked valid")
    ids = [f.frame_id for f in frames]
    ticks = [f.timestamp_us for f in frames]
    t = (host_ns - host_ns[0]) / 1e9
    mean, median, sd = zones(depth)
    conf_mean = zones(conf)[0]
    grids = {"Valid %": 100 * valid.mean(axis=0), "Mean mm": mean,
             "Median mm": median, "SD mm": sd, "Mean confidence": conf_mean}
    result = {
        "frames": len(ids), "first_id": ids[0], "last_id": ids[-1],
        "first_mcu_s": int(ticks[0]) / 1e6,
        "rotation_k": meta.get("rotation_k", "unknown (raw grid)"),
        "sequence": sequence(ids),
        "recorder": {key: meta.get(key) for key in
                     ("missing", "duplicates", "restarts", "rejected")},
        "MCU saved frames": timing(ticks, 1000),
        "Host reception": timing(host_ns, 1_000_000),
        "zones_total": valid.size, "invalid": int((~valid).sum()),
        "invalid_pct": 100 * (~valid).mean(),
        "confidence": describe(conf[valid]),
        "per-zone SD mm": describe(sd[np.isfinite(sd)]),
    }
    usable = (valid.sum(axis=0) >= 2) & np.isfinite(sd)
    x, y = conf_mean[usable], sd[usable]
    result["confidence vs SD r"] = (
        np.corrcoef(x, y)[0, 1] if x.size > 1 and x.std() and y.std() else None
    )
    err = np.abs(depth - median)
    result["absolute deviation mm"] = describe(err[valid])
    flags = err > threshold
    result["threshold_mm"] = threshold
    result["flagged_samples"] = int(flags.sum())
    result["flagged_frames"] = int(flags.any(axis=(1, 2)).sum())
    result["examples"] = [
        (int(i + 1), round(float(t[i]), 4), int(r + 1), int(c + 1),
         float(depth[i, r, c]), int(conf[i, r, c]))
        for i, r, c in np.argwhere(flags)[:10]
    ]
    result["last minus first 5s mm"] = None
    if t[-1] >= 10:
        for name, data in (("mm", depth), ("confidence", conf)):
            shift = zones(data[t >= t[-1] - 5])[0] - zones(data[t < 5])[0]
            grids["Shift " + name] = shift
            result["last minus first 5s " + name] = describe(shift[np.isfinite(shift)])
    return result, grids


def display(value):
    if value is None:
        return "N/A"
    if isinstance(value, dict):
        return "  ".join(f"{k}={display(v)}" for k, v in value.items())
    if isinstance(value, (float, np.floating)):
        return f"{value:.5f}"
    return str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path, nargs="+")
    parser.add_argument("--grids", action="store_true", help="Print per-zone tables")
    parser.add_argument("--threshold-mm", type=float, default=20,
                        help="Flag absolute deviations above this value for review")
    args = parser.parse_args()
    for path in args.recordings:
        try:
            frames, times, meta = load_recording(path)
            result, grids = analyze(frames, times, meta, args.threshold_mm)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"{path}: {exc}")
        print(f"\n=== {path} | {meta.get('target', 'unknown')} ===")
        for key, value in result.items():
            if key != "examples":
                print(f"{key}: {display(value)}")
        if result["examples"]:
            print("First flags (playback frame, seconds, row, column, mm, confidence)")
            for row in result["examples"]:
                print(row)
        print("Deviation and drift assume a stationary scene. No samples removed by flags.")
        if args.grids:
            for label, grid in grids.items():
                print(label)
                print(np.array2string(grid, precision=2, suppress_small=True))


if __name__ == "__main__":
    main()
