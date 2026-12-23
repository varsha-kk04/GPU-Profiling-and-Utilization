
"""
Experiment 7: Analyze PyTorch GPU profiler traces
"""

import collections
import json
import sys

GAP_US = 50

COMPUTE_HINTS = (
    "gemm", "sgemm", "cutlass",
    "cublas", "conv", "wmma"
)


def merge(intervals):
    intervals = sorted(intervals)
    result = []

    for start, end in intervals:
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])

    return result


def total(intervals):
    return sum(end - start for start, end in intervals)


def overlap(a, b):
    i = j = t = 0

    while i < len(a) and j < len(b):
        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])

        if end > start:
            t += end - start

        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1

    return t


def label(name):
    low = name.lower()

    if any(hint in low for hint in COMPUTE_HINTS):
        return "compute-bound"

    return "memory-bound"


def analyze(path):
    with open(path) as f:
        data = json.load(f)

    events = (
        data["traceEvents"]
        if isinstance(data, dict)
        else data
    )

    kernels = []
    copies = []

    kernel_names = collections.defaultdict(
        lambda: [0, 0.0]
    )

    copy_names = collections.defaultdict(
        lambda: [0, 0.0]
    )

    for event in events:
        if event.get("ph") != "X":
            continue

        category = event.get("cat", "")
        start = event["ts"]
        duration = event.get("dur", 0)

        if category == "kernel":
            kernels.append([start, start + duration])

            name = event["name"][:60]
            kernel_names[name][0] += 1
            kernel_names[name][1] += duration

        elif category in ("gpu_memcpy", "gpu_memset"):
            copies.append([start, start + duration])

            name = event["name"][:60]
            copy_names[name][0] += 1
            copy_names[name][1] += duration

    if not kernels:
        print(f"{path}: no GPU kernels found in trace")
        return None

    k = merge(kernels)
    c = merge(copies)

    start = min(
        k[0][0],
        c[0][0] if c else k[0][0]
    )

    end = max(
        k[-1][1],
        c[-1][1] if c else k[-1][1]
    )

    span = end - start
    busy = total(k)

    gaps = [
        k[i + 1][0] - k[i][1]
        for i in range(len(k) - 1)
    ]

    big_gaps = [
        gap for gap in gaps
        if gap > GAP_US
    ]

    print("=" * 72)
    print(path)
    print("=" * 72)

    print(f"Profiled window            : {span / 1000:9.2f} ms")
    print(f"Kernel busy time           : {busy / 1000:9.2f} ms")
    print(f"GPU utilization (busy/span): {100 * busy / span:9.1f} %")
    print(f"Copy (memcpy) busy time    : {total(c) / 1000:9.2f} ms")
    print(f"Copy overlapped with kernel: {overlap(k, c) / 1000:9.2f} ms")

    print(
        f"Idle gaps > {GAP_US} us        : "
        f"{len(big_gaps):9d} "
        f"(total {sum(big_gaps) / 1000:.2f} ms)"
    )

    print("\nKernels")
    print(f"{'calls':>6} {'total ms':>10} {'label':<14} name")

    for name, (count, duration) in sorted(
        kernel_names.items(),
        key=lambda x: -x[1][1]
    ):
        print(
            f"{count:6d} {duration / 1000:10.2f} "
            f"{label(name):<14} {name}"
        )

    print("\nMemory copies")
    print(f"{'calls':>6} {'total ms':>10} name")

    for name, (count, duration) in sorted(
        copy_names.items(),
        key=lambda x: -x[1][1]
    ):
        print(
            f"{count:6d} {duration / 1000:10.2f} {name}"
        )

    print()

    return span, busy, total(c), overlap(k, c), len(big_gaps)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(
            "Usage: python analyze_trace.py trace_*.json"
        )

    rows = []

    for path in sys.argv[1:]:
        result = analyze(path)

        if result:
            rows.append((path, result))

    if len(rows) > 1:
        print("SUMMARY")
        print(
            f"{'file':<24}{'window ms':>10}"
            f"{'util %':>8}{'overlap ms':>12}{'gaps':>6}"
        )

        for path, (span, busy, _, ov, gaps) in rows:
            print(
                f"{path:<24}{span / 1000:10.1f}"
                f"{100 * busy / span:8.1f}"
                f"{ov / 1000:12.1f}{gaps:6d}"
            )


if __name__ == "__main__":
    main()
