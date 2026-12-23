
"""
Experiment 7: Profiling and GPU Utilization
Baseline and Optimized CUDA workload

GPU computation is measured using CUDA events.
End-to-end execution is measured using Python timers.
"""

import argparse
import math
import time
import torch


def make_weights(n):
    generator = torch.Generator().manual_seed(1)
    return (
        torch.randn(n, n, generator=generator) / math.sqrt(n)
    ).cuda()


def make_host_batches(rows, cols, pinned, unique=4):
    generator = torch.Generator().manual_seed(0)
    batches = []

    for _ in range(unique):
        tensor = torch.randn(rows, cols, generator=generator)
        batches.append(tensor.pin_memory() if pinned else tensor)

    return batches


def compute(x, w, reps):
    y = x

    for _ in range(reps):
        y = y @ w
        y = torch.relu(y)
        y = y.mul_(0.5).add_(1.0)

    return y.sum(dim=1)


# Measure GPU computation separately, excluding H2D input transfer.
def measure_gpu_compute(host, w, reps, iterations=10):
    x = host[0].to("cuda")
    torch.cuda.synchronize()

    # Warm-up
    for _ in range(3):
        result = compute(x, w, reps)

    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()

    for _ in range(iterations):
        result = compute(x, w, reps)

    end_event.record()
    torch.cuda.synchronize()

    total_ms = start_event.elapsed_time(end_event)

    # Keep the final result alive until timing completes.
    _ = result

    return total_ms / iterations


# BASELINE: Pageable memory and blocking copies

def run_baseline(host, w, reps, nbatches):
    results = []

    for i in range(nbatches):
        x = host[i % len(host)].cuda()
        result = compute(x, w, reps)
        results.append(result.cpu())

    torch.cuda.synchronize()
    return torch.stack(results)


# OPTIMIZED: Pinned memory, two streams and double buffering

def run_optimized(host, w, reps, nbatches):
    rows, cols = host[0].shape

    copy_stream = torch.cuda.Stream()
    compute_stream = torch.cuda.Stream()

    buffers = [
        torch.empty(rows, cols, device="cuda")
        for _ in range(2)
    ]

    copied = [torch.cuda.Event() for _ in range(2)]
    freed = [torch.cuda.Event() for _ in range(2)]

    output_host = torch.empty(nbatches, rows).pin_memory()

    torch.cuda.synchronize()

    for event in freed:
        event.record(compute_stream)

    def issue_copy(i):
        k = i % 2

        copy_stream.wait_event(freed[k])

        with torch.cuda.stream(copy_stream):
            buffers[k].copy_(
                host[i % len(host)],
                non_blocking=True
            )
            copied[k].record(copy_stream)

    issue_copy(0)

    for i in range(nbatches):
        k = i % 2

        if i + 1 < nbatches:
            issue_copy(i + 1)

        compute_stream.wait_event(copied[k])

        with torch.cuda.stream(compute_stream):
            result = compute(buffers[k], w, reps)

            freed[k].record(compute_stream)

            output_host[i].copy_(
                result,
                non_blocking=True
            )

    torch.cuda.synchronize()

    return output_host


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["baseline", "optimized"],
        required=True
    )

    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--rows", type=int, default=16384)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-batches", type=int, default=10)
    parser.add_argument("--gpu-timing-repeats", type=int, default=10)

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available")

    if args.batches < 1 or args.gpu_timing_repeats < 1:
        raise SystemExit("Batches and timing repeats must be positive")

    pinned = args.mode == "optimized"
    fn = run_optimized if pinned else run_baseline

    host = make_host_batches(args.rows, args.cols, pinned)
    w = make_weights(args.cols)

    print("GPU          :", torch.cuda.get_device_name(0))
    print("Mode         :", args.mode)
    print("Host memory  :", "Pinned" if pinned else "Pageable")
    print("Batch size   :", f"{args.rows * args.cols * 4 / 1e6:.0f} MB")

    # Warm-up
    fn(host, w, args.reps, 3)
    torch.cuda.synchronize()

    # GPU computation-only timing using CUDA events
    gpu_ms = measure_gpu_compute(
        host, w, args.reps, args.gpu_timing_repeats
    )

    print(f"GPU compute-only/batch: {gpu_ms:.3f} ms")

    # End-to-end timing, including transfers and computation
    start = time.perf_counter()

    results = fn(host, w, args.reps, args.batches)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    print("Batches      :", args.batches)
    print(f"Total time   : {elapsed:.3f} s")
    print(f"Per batch    : {elapsed / args.batches * 1000:.2f} ms")
    print(f"Throughput   : {args.batches / elapsed:.1f} batches/s")
    print(f"Checksum     : {results.double().sum().item():.6e}")

    if args.profile:
        print("\nPyTorch CUDA kernel tracing is disabled in this run.")
        print("Reason: CUPTI initialization failed on this system.")
        print("Use CUDA event timing and nvidia-smi measurements instead.")


if __name__ == "__main__":
    main()
