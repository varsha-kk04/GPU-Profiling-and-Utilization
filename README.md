\# Experiment 7: Profiling and GPU Utilization



\*\*Course:\*\* Cloud / GPU Computing Laboratory  

\*\*Experiment No.:\*\* 7  

\*\*Experiment Title:\*\* Profiling and GPU Utilization



\## 1. Aim



To analyze GPU performance using profiling techniques and improve GPU workload execution by using pinned host memory, CUDA streams, asynchronous memory transfers and double buffering.



\## 2. Objectives



\- Measure GPU computation and execution time.

\- Compare pageable and pinned host memory.

\- Understand CUDA streams and asynchronous memory transfers.

\- Monitor GPU utilization and memory consumption.

\- Compare baseline and optimized implementations.

\- Verify the correctness of both implementations using checksums.



\## 3. Hardware and Software Requirements



| Component | Configuration |

|---|---|

| Operating System | Windows 11 |

| GPU | NVIDIA GeForce RTX 5060 Ti |

| GPU Memory | 16 GB |

| Python | 3.12.10 |

| PyTorch | 2.12.0 development build |

| CUDA Runtime | 12.8 |

| CUDA Toolkit | 13.4 |



\## 4. Experiment Description



Two implementations were developed to compare GPU workload execution.



\### 4.1 Baseline Implementation



The baseline implementation uses:



\- Pageable host memory.

\- Sequential data transfers.

\- Blocking host-to-device and device-to-host operations.

\- GPU computation using matrix multiplication and additional operations.



\*\*File:\*\* `gpu\_workload.py`



\*\*Execution command:\*\*



```cmd

python gpu\_workload.py --mode baseline --batches 20 --rows 4096 --cols 1024 --reps 3

```



\### 4.2 Optimized Implementation



The optimized implementation uses:



\- Pinned host memory.

\- Two CUDA streams.

\- Double buffering.

\- Asynchronous memory transfers.

\- CUDA events for synchronization.



These techniques help reduce transfer and execution overhead and allow operations to be scheduled for possible overlap.



\*\*File:\*\* `gpu\_workload.py`



\*\*Execution command:\*\*



```cmd

python gpu\_workload.py --mode optimized --batches 20 --rows 4096 --cols 1024 --reps 3

```



\## 5. Performance Measurement



Both implementations were executed multiple times using the same workload.



\*\*Workload configuration:\*\*



| Parameter | Value |

|---|---:|

| Number of batches | 20 |

| Matrix rows | 4096 |

| Matrix columns | 1024 |

| Repetitions | 3 |

| Batch size | Approximately 17 MB |



\### 5.1 Baseline Results



| Run | Total Time |

|---|---:|

| 1 | 0.093 s |

| 2 | 0.092 s |

| 3 | 0.097 s |

| \*\*Average\*\* | \*\*0.094 s\*\* |



\### 5.2 Optimized Results



| Run | Total Time |

|---|---:|

| 1 | 0.044 s |

| 2 | 0.045 s |

| 3 | 0.044 s |

| \*\*Average\*\* | \*\*0.0443 s\*\* |



\### 5.3 Performance Comparison



| Metric | Baseline | Optimized |

|---|---:|---:|

| Average total time | 0.094 s | 0.0443 s |

| Throughput | 212.9 batches/s | 452.9 batches/s |

| GPU compute-only time/batch | 1.952 ms | 1.954 ms |

| Checksum | 1.049723e+08 | 1.049723e+08 |



\*\*Speedup calculation:\*\*



Speedup = Baseline execution time / Optimized execution time



= 0.094 / 0.0443



= \*\*Approximately 2.12×\*\*



\*\*Execution time reduction:\*\*



= ((0.094 − 0.0443) / 0.094) × 100



= \*\*Approximately 52.8%\*\*



\## 6. GPU Utilization Monitoring



GPU utilization and memory consumption were monitored using NVIDIA System Management Interface (`nvidia-smi`).



\*\*Monitoring command:\*\*



```cmd

nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100

```



\### 6.1 Baseline Monitoring



| Metric | Result |

|---|---:|

| Average GPU utilization | 1.70% |

| Maximum GPU utilization | 81% |

| Average GPU memory | 1533.8 MiB |

| Maximum GPU memory | 1757 MiB |



\### 6.2 Optimized Monitoring



| Metric | Result |

|---|---:|

| Average GPU utilization | 2.00% |

| Maximum GPU utilization | 72% |

| Average GPU memory | 1558.5 MiB |

| Maximum GPU memory | 1902 MiB |



\*\*Observation:\*\* The average GPU utilization was slightly higher in the optimized monitoring run. The monitoring sample counts and durations differed, so this does not establish a significant utilization improvement.



\## 7. Profiling and Analysis



PyTorch profiler was initially attempted to capture GPU activity and export a trace.



However, CUPTI initialization returned an invalid-device error, preventing reliable GPU kernel timeline capture.



CUDA events were therefore used to measure GPU computation time, and `nvidia-smi` was used to monitor GPU utilization and memory consumption.



The trace files generated during the profiling attempt are retained for reference.



\## 8. Arithmetic Intensity Analysis



Arithmetic intensity is the ratio of floating-point operations performed to the bytes transferred from memory.



| Operation | Approximate Arithmetic Intensity | Classification |

|---|---:|---|

| Matrix multiplication (GEMM) | 227.6 FLOP/byte | Compute-bound |

| ReLU / Multiply / Add | 0.125 FLOP/byte | Memory-bound |

| Sum reduction | 0.25 FLOP/byte | Memory-bound |



These are analytical estimates based on the workload and the manual's memory-traffic model, not profiler-measured values.



\## 9. Bottlenecks and Optimizations



| Bottleneck | Optimization |

|---|---|

| Pageable host memory transfer overhead | Pinned host memory |

| Sequential scheduling of transfer and computation | Two CUDA streams |

| Reuse of a single device buffer | Double buffering |

| Need for safe operation ordering | CUDA event synchronization |



\## 10. Screenshots



The `screenshots` folder contains the captured experiment screenshot.



!\[Experiment screenshot](screenshots/Screenshot%202026-11-28%20100105.png)



\## 11. Conclusion



The experiment compared baseline and optimized GPU workload execution on an NVIDIA GeForce RTX 5060 Ti.



The optimized implementation achieved approximately 2.12× speedup and reduced average total execution time by approximately 52.8%.



Both implementations produced the same checksum, confirming matching computational results.



The experiment demonstrated the usefulness of pinned memory, CUDA streams, asynchronous transfers, double buffering and CUDA events in improving GPU workload execution.

