# Single-pass detection on Google Colab

These tests use the earlier [`models` release](https://github.com/himent12/folo/releases/tag/models).
See the [current CPU comparison](../BENCHMARKS.md#prediction-latency) and
[FOLO timings on Blackwell](../BENCHMARKS.md#gpu-results) for `models-v2`.

Pick Small for the higher COCO score. Pick Nano for lower latency and fewer
weights. Both downloads are smaller than `yolo26n.pt`. Only Nano also has
fewer fused parameters than YOLO26n. [LUT1](../FORMAT.md#training-initializers)
expands the weights when loading the model.

The [measurement file](../../bench/baselines/results-colab.json) includes
image IDs, SHA-256 digests, per-round latency summaries, peak memory,
training runs and paired accuracy comparisons. The runs used Google Colab
in December 2026. A Tesla T4 hosted both GPU predictors, and a separate
two-vCPU runtime hosted both CPU predictors. For each workload the models
took turns on one machine. Colab hardware and scheduling can vary.

## What a prediction costs

We timed one call from decoded RGB images to host boxes. FOLO ran the Rust
predictor. Ultralytics 8.4.198 ran its Python predictor with PyTorch eager.
The times include square resizing, normalization, any transfers to or from
the GPU, the forward pass and postprocessing. They exclude loading the
model, reading and decoding JPEGs, and writing results. The output of
either predictor was available on the CPU before the clock stopped.

| 640 × 640, batch 1 | FOLO-n | YOLO26n NMS | YOLO26n end-to-end | FOLO-s | YOLO26s NMS | YOLO26s end-to-end |
|---|---:|---:|---:|---:|---:|---:|
| T4 FP16, ms | 3.76 | 23.07 | 22.52 | 6.07 | 21.82 | 23.10 |
| T4 FP32, ms | 5.01 | 27.09 | 23.96 | 12.48 | 22.66 | 16.38 |
| CPU FP32, ms | 132.29 | 164.80 | 165.83 | 394.65 | 510.56 | 513.67 |

FOLO used SEBF, DFL-Rank and an IoU threshold of 0.78. The NMS head of YOLO26
used IoU 0.70. Its end-to-end head has its own selection step. Both families
used confidence 0.25, at most 300 boxes, one forward per image and no test-time
augmentation. On the T4, FOLO enabled tensor cores for eligible FP16 operations
and used Vulkan. Ultralytics used PyTorch 2.14.1+cu130 and CUDA. The CPU run
used two threads for Rayon and PyTorch.

We drew 64 paths from the sorted COCO val2017 JPEGs with
`random.Random(2316).sample`. The Rust worker saved the decoded RGB bytes for
both predictors. We prepared the BGR arrays for Ultralytics outside the timer.
After 25 warm-up calls per configuration on the T4 and 20 on CPU, we rotated
the starting model across eight rounds. Each round had 64 calls per
configuration. In round `r` the first batch started at batch index `11 × r`
modulo the number of batches. The tables give medians across the 512 calls.
The same photographs recur, so the call count measures timing repetitions.

The [optional RGB correction](box-edges.md) costs extra host work. With
that option the T4 FP16 medians were 4.78 ms for Nano and 7.05 ms for Small.
The timing builds used the original coordinate conversion, before the
[two-pixel cutoff fix](https://github.com/himent12/folo/pull/1196).
The main tables use ordinary DFL-Rank with the correction off.
The GPU build included the [coarse projection](../GPU.md#projecting-coarse-detector-features)
before its F32 autocast guard. We set each inference precision explicitly.
The measurement file identifies the actual CPU and GPU executables by
SHA-256. Use these numbers as a record of those runs. Repeating the
benchmark on a newer build can give different timings.

### Batches and memory

| T4, milliseconds per batch of 8 | FOLO-n | YOLO26n NMS | YOLO26n end-to-end | FOLO-s | YOLO26s NMS | YOLO26s end-to-end |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 14.74 | 43.93 | 37.20 | 31.58 | 51.71 | 47.01 |
| FP32 | 34.38 | 48.77 | 41.58 | 83.10 | 89.72 | 82.59 |

At batch eight in FP32, the pooled median for YOLO26s end-to-end was
0.52 ms below Small's, using unrounded times. Each led in four of the
eight rounds. Use `images_per_s` in the measurement file for throughput.
It divides the number of images by the total time of all timed calls.

Separate memory runs used two fresh processes per configuration, one at
a time, with 16 calls per process at batch one. The table gives the higher
of the two peaks in MiB, rounded to the nearest MiB. The CPU row uses the
Linux process high-water mark after prediction. The T4 rows use the maximum
sampled NVML process memory. Runtime libraries, allocator pools and the GPU
context contribute to these totals. Sampling can miss short spikes.

| Peak process memory | FOLO-n | YOLO26n NMS | YOLO26n end-to-end | FOLO-s | YOLO26s NMS | YOLO26s end-to-end |
|---|---:|---:|---:|---:|---:|---:|
| T4 FP16, GPU MiB | 206 | 246 | 226 | 212 | 256 | 254 |
| T4 FP32, GPU MiB | 203 | 262 | 244 | 466 | 314 | 300 |
| CPU FP32, RSS MiB | 134 | 482 | 398 | 310 | 581 | 493 |

Small used more GPU memory in FP32 than either YOLO26s head, despite its
smaller download. Its FP16 peak was lower than either head.

## Comparing the networks in the same engine

The preceding measurements include framework overhead. To isolate the
network we also exported static 640-pixel graphs, used the same preprocessed
inputs for both families, and excluded image preparation and host
postprocessing. The one-to-many graphs produce decoded candidates before
NMS. YOLO26 end-to-end graphs include their own output selection.

| Batch 1, ms | FOLO-n | YOLO26n one-to-many | YOLO26n end-to-end | FOLO-s | YOLO26s one-to-many | YOLO26s end-to-end |
|---|---:|---:|---:|---:|---:|---:|
| ONNX Runtime, CPU FP32 | 116.830 | 116.914 | 118.127 | 353.088 | 378.023 | 379.744 |
| TensorRT, T4 FP16 | 2.116 | 2.116 | 1.984 | 2.682 | 3.223 | 3.117 |

Nano and YOLO26n one-to-many were effectively tied on both engines.
YOLO26n end-to-end ran faster on TensorRT. Small ran faster than both
YOLO26s exports on both engines. Each cell is a pooled median.

- ONNX Runtime 1.32.0 used its CPU provider, two intra-op threads, one
  inter-op thread and sequential graph execution. We timed session calls
  with a host clock, 16 warm-ups and eight rounds of 48 calls.
- TensorRT 10.16.1.11 used optimization level 3 and allowed FP16.
  Inputs and output buffers stayed on device. We used CUDA events in
  one stream, 32 warm-ups and eight rounds of 128 calls.
- The start image changed by 17 positions per round, with wraparound
  through the same 64 inputs. The engine order rotated each round.
  The file records the graph and engine hashes. These are the ordinary
  exports. The [projected ONNX graphs](../VISION.md#project-before-upsampling)
  have a separate timing comparison. The COCO scores below come from the
  native predictors.

## One training step

Each process started from the published weights. We held one batch of 16
COCO train2017 images with 125 labeled boxes in memory. Both training loops
read the same resized RGB bytes and box labels. Each step included the
forward pass, assignment, native loss, backward pass, SGD update and device
synchronization. The learning rate was 0.0001 with momentum 0.937 and zero
weight decay. Both frameworks used FP16 automatic mixed precision with an
initial loss scale of 128 for the mixed-precision runs. FOLO used Vulkan
with `FOLO_GPU_TENSOR_CORES=1` for eligible operations. Ultralytics used
PyTorch on CUDA.
We excluded the data loader, augmentation, EMA and checkpoint writes.

| T4, batch 16 | FOLO-n | YOLO26n | FOLO-s | YOLO26s |
|---|---:|---:|---:|---:|
| Mixed precision, images/s | 154.2–159.5 | 90.7–91.8 | 69.7–72.8 | 51.9 |
| FP32, images/s | 62.4–62.9 | 51.3–52.8 | 26.4–26.5 | 25.2–25.4 |
| Mixed precision, MiB | 2,517 | 3,053 | 3,803 | 5,129 |
| FP32, MiB | 4,049 | 5,049 | 7,128 | 9,467 |

Throughput shows the range across two runs. Both mixed-precision YOLO26s
runs rounded to 51.9 images/s. We reversed the model order for the second run.
Each used 12 warm-up updates followed by 32 timed updates. Memory is the
larger sampled increase in total device usage over the pre-launch baseline
across the two runs, rounded to MiB. We sampled at nominal 10 ms intervals.
The loss definitions, training heads and label assignment differ. These
measurements say how fast the steps ran. They do not establish time to a
target accuracy or a result on a new dataset.

## How much the COCO scores changed

The [COCO protocol](../BENCHMARKS.md#one-pass-at-640-pixels) uses the
5,000 val2017 images, FP32, square 640-pixel inputs, confidence 0.001
and a 300-box limit. The [RGB adjustment](box-edges.md) uses the same
predictions and changes the box coordinates. Each row below compares
two settings on the same images, in AP points.

| Comparison | Change | Paired 95% interval |
|---|---:|---:|
| Add edge refinement to Nano | +0.22 | +0.18 to +0.27 |
| Add edge refinement to Small | +0.11 | +0.04 to +0.18 |
| Nano minus YOLO26n NMS | −2.22 | −2.63 to −1.78 |
| Refined Nano minus YOLO26n NMS | −2.00 | −2.41 to −1.55 |
| Small minus YOLO26s NMS | −4.93 | −5.41 to −4.36 |
| Refined Small minus YOLO26s NMS | −4.82 | −5.29 to −4.26 |
| Small minus YOLO26n NMS | +2.67 | +2.24 to +3.20 |
| Refined Small minus YOLO26n NMS | +2.78 | +2.36 to +3.31 |

For each of 2,000 bootstrap samples we drew 5,000 image IDs with
replacement using seed 2316 and kept the same multiplicities for both
methods. We recomputed AP from COCO matches and took the 2.5th and
97.5th percentiles of the differences. The unresampled calculation
matched the official evaluator class by class. These intervals reflect
image sampling only. They keep the fitted models and earlier decisions
on val2017 fixed. See [checkpoint selection](../BENCHMARKS.md#current-detector-downloads)
before interpreting the accuracy gap.
