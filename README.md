# Experiment 7: Profiling and GPU Utilization

**Course:** Cloud / GPU Computing Laboratory  
**Experiment Number:** 7  
**Experiment Title:** Profiling and GPU Utilization

---

## 1. Aim

To analyze GPU workload performance and improve execution efficiency using CUDA optimization techniques such as pinned host memory, asynchronous memory transfers, CUDA streams, and double buffering.

## 2. Objectives

- Develop a baseline GPU workload for performance measurement.
- Measure workload execution time and GPU computation time.
- Monitor GPU utilization and memory consumption.
- Compare pageable and pinned host memory.
- Understand CUDA streams and asynchronous memory transfers.
- Optimize workload execution using double buffering.
- Compare baseline and optimized performance.
- Verify computational correctness using checksums.

## 3. Hardware and Software Requirements

| Component | Configuration |
|---|---|
| Operating System | Windows 11 |
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU Memory | 16 GB |
| Python | 3.12.10 |
| PyTorch | 2.12.0 development build |
| CUDA Runtime | 12.8 |
| CUDA Toolkit | 13.4 |

## 4. Experiment Overview

This experiment implements and compares two GPU workload execution approaches:

1. **Baseline implementation:** Uses pageable host memory and sequential data transfers and computation.
2. **Optimized implementation:** Uses pinned host memory, asynchronous transfers, two CUDA streams, and double buffering.

Both implementations execute the same workload so that their performance can be compared under identical workload settings.

### 4.1 Baseline Implementation

The baseline implementation uses:

- Pageable host memory.
- Sequential memory transfers.
- Blocking host-to-device and device-to-host operations.
- GPU matrix multiplication and additional tensor operations.

**Source file:** `gpu_workload.py`

**Execution command:**

```bash
python gpu_workload.py --mode baseline --batches 20 --rows 4096 --cols 1024 --reps 3
```

### 4.2 Optimized Implementation

The optimized implementation uses:

- Pinned host memory to support efficient asynchronous transfers.
- Two CUDA streams to schedule operations.
- Double buffering to prepare data while other operations are being processed.
- Asynchronous memory transfers.
- CUDA events for synchronization and timing.

These techniques help reduce data-transfer and scheduling overhead and allow transfer and computation operations to overlap where possible.

**Source file:** `gpu_workload.py`

**Execution command:**

```bash
python gpu_workload.py --mode optimized --batches 20 --rows 4096 --cols 1024 --reps 3
```

## 5. Workload Configuration

The same workload configuration was used for both implementations.

| Parameter | Value |
|---|---:|
| Number of batches | 20 |
| Matrix rows | 4096 |
| Matrix columns | 1024 |
| Repetitions | 3 |

## 6. Performance Measurement and Results

Both implementations were executed three times. The total execution time was recorded for each run.

### 6.1 Baseline Execution Results

| Run | Execution Time |
|---|---:|
| Run 1 | 0.093 s |
| Run 2 | 0.092 s |
| Run 3 | 0.097 s |
| **Average** | **0.094 s** |

### 6.2 Optimized Execution Results

| Run | Execution Time |
|---|---:|
| Run 1 | 0.044 s |
| Run 2 | 0.045 s |
| Run 3 | 0.044 s |
| **Average** | **0.0443 s** |

### 6.3 Baseline vs. Optimized Comparison

| Performance Metric | Baseline | Optimized |
|---|---:|---:|
| Average execution time | 0.094 s | 0.0443 s |
| Throughput | 212.9 batches/s | 452.9 batches/s |
| GPU compute-only time per batch | 1.952 ms | 1.954 ms |
| Checksum | 1.049723e+08 | 1.049723e+08 |

### 6.4 Speedup Calculation

Speedup is calculated using:

\[
\text{Speedup} =
\frac{\text{Baseline Execution Time}}
{\text{Optimized Execution Time}}
\]

\[
= \frac{0.094}{0.0443}
\]

\[
\boxed{\text{Speedup} \approx 2.12\times}
\]

### 6.5 Execution Time Reduction

\[
\text{Reduction} =
\frac{0.094-0.0443}{0.094}\times100
\]

\[
\boxed{\text{Execution Time Reduction} \approx 52.8\%}
\]

**Observation:** The optimized implementation completed the workload in less time and achieved approximately 2.12 times the baseline throughput. The matching checksums indicate that both implementations produced matching computational results.

## 7. GPU Utilization Monitoring

GPU utilization and memory consumption were monitored using NVIDIA System Management Interface (`nvidia-smi`).

**Monitoring command:**

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100
```

### 7.1 Baseline GPU Monitoring

| Metric | Result |
|---|---:|
| Number of samples | 1,142 |
| Average GPU utilization | 1.70% |
| Maximum GPU utilization | 81% |
| Average GPU memory usage | 1533.8 MiB |
| Maximum GPU memory usage | 1757 MiB |

### 7.2 Optimized GPU Monitoring

| Metric | Result |
|---|---:|
| Number of samples | 700 |
| Average GPU utilization | 2.00% |
| Maximum GPU utilization | 72% |
| Average GPU memory usage | 1558.5 MiB |
| Maximum GPU memory usage | 1902 MiB |

**Observation:** The optimized run showed a slightly higher average GPU utilization. However, the two monitoring runs had different sample counts and durations. Therefore, the utilization values alone do not establish a significant improvement. The execution-time measurements provide the clearer performance comparison.

## 8. Profiling and Performance Analysis

PyTorch Profiler was initially used in an attempt to capture CPU and GPU activity and generate a profiling trace.

However, CUPTI initialization encountered an invalid-device error. As a result, a reliable GPU kernel timeline could not be captured using this attempt.

Alternative measurement methods were used:

- CUDA events measured GPU computation time.
- `nvidia-smi` monitored GPU utilization and memory consumption.
- Repeated workload executions measured total execution time.

The files `trace_baseline.json` and `profiler_test.json` are retained as profiling-attempt artifacts. They should not be interpreted as complete GPU kernel timelines.

## 9. Arithmetic Intensity Analysis

Arithmetic intensity represents the ratio of floating-point operations to the amount of data transferred from memory.

| Operation | Approximate Arithmetic Intensity | Classification |
|---|---:|---|
| Matrix multiplication (GEMM) | 227.6 FLOP/byte | Compute-bound |
| ReLU / Multiply / Add | 0.125 FLOP/byte | Memory-bound |
| Sum reduction | 0.25 FLOP/byte | Memory-bound |

These values are analytical estimates based on the workload and memory-traffic model, not measurements obtained from a GPU profiler.

## 10. Bottlenecks and Optimization Techniques

| Identified Bottleneck | Optimization Technique |
|---|---|
| Pageable host memory transfer overhead | Pinned host memory |
| Sequential transfer and computation scheduling | CUDA streams |
| Reuse of a single buffer | Double buffering |
| Synchronous data transfers | Asynchronous memory transfers |
| Safe ordering of asynchronous operations | CUDA event synchronization |

### How the Optimizations Help

**Pinned Host Memory:** Allows the host memory to be used for asynchronous transfers and can reduce transfer overhead.

**CUDA Streams:** Allow multiple GPU operations to be scheduled independently.

**Asynchronous Transfers:** Allow the CPU to continue executing while eligible memory transfers are in progress.

**Double Buffering:** Uses two buffers so that data preparation and processing can be scheduled to overlap.

**CUDA Events:** Help synchronize operations and measure GPU execution time.

## 11. Project Files

| File / Folder | Description |
|---|---|
| `gpu_workload.py` | Baseline and optimized GPU workload implementations |
| `analyze_trace.py` | Trace analysis script |
| `smi_baseline.csv` | Baseline GPU monitoring data |
| `trace_baseline.json` | Baseline profiling-attempt trace |
| `profiler_test.json` | Additional profiler test output |
| `screenshots/` | Captured experiment screenshot |
| `.gitignore` | Excludes generated Python cache files |

## 12. Experiment Screenshot

The following screenshot shows the captured experiment output.

![Experiment execution screenshot](screenshots/Screenshot%202026-11-28%20100105.png)

## 13. Result

The GPU profiling and optimization experiment was implemented successfully.

The optimized implementation achieved approximately **2.12× speedup** compared with the baseline implementation. Average execution time decreased from approximately **0.094 seconds to 0.0443 seconds**, representing an execution-time reduction of approximately **52.8%**.

Both implementations produced the same checksum, confirming matching computational results.

## 14. Conclusion

This experiment demonstrated how GPU workload performance can be analyzed and improved using CUDA optimization techniques.

The comparison showed that pinned host memory, asynchronous memory transfers, CUDA streams, and double buffering can help reduce execution overhead.

The optimized implementation achieved better overall execution time and throughput than the baseline implementation. GPU monitoring and CUDA event measurements also provided useful information about workload performance.

The experiment provided practical experience with GPU profiling, performance measurement, memory optimization, and CUDA execution techniques.
