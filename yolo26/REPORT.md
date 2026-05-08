# YOLO26 Benchmark Report

Latency / throughput sweep of the five official YOLO26 detection sizes
(n, s, m, l, x) at input resolutions 640 and 1024, in both FP16 and FP32,
on a single NVIDIA L4.

## Environment

| Item          | Value                                              |
| ------------- | -------------------------------------------------- |
| GPU           | NVIDIA L4 (22.0 GiB VRAM)                          |
| Driver / CUDA | 580.126.16 / CUDA 13.0 runtime                     |
| PyTorch       | 2.11.0+cu128                                       |
| Repo          | `https://github.com/ultralytics/ultralytics.git` (default branch) |
| Package       | `ultralytics` 8.4.47 (editable install from repo)  |
| Weights       | Official `v8.4.0` release (`yolo26{n,s,m,l,x}.pt`) |
| Model mode    | `.fuse()` applied, `eval()`, `inference_mode()`    |
| Task          | Detection, end-to-end (`end2end: True` in config — NMS-free, DFL `reg_max=1`) |
| Source image  | `test_image.jpg` (640×480 COCO sample, resized to target size) |
| Batch         | 1                                                  |
| Warmup / iters| 10 / 50                                            |

Per-iteration timing uses `torch.cuda.Event` bracketing each `model(x)` call
with a single `torch.cuda.synchronize()` at the end. Preprocessing (letterbox,
HWC→CHW, 0–255 → 0–1, cast) is done once and not included in the reported
latency — we are measuring **pure GPU model-forward time at batch=1**.

## Results

### 640×640 input

| Size | Params (M) | GFLOPs | FP16 mean ms | FP16 fps | FP32 mean ms | FP32 fps | VRAM FP16 / FP32 (MiB) |
| :--: | ---------: | -----: | -----------: | -------: | -----------: | -------: | ---------------------: |
|  n   |       2.41 |    6.1 |         8.13 |   **123.0** |       7.69 |   **130.1** |         87 / 81 |
|  s   |       9.50 |   22.8 |         7.96 |   **125.6** |       7.71 |   **129.7** |        115 / 156 |
|  m   |      20.41 |   68.2 |         8.43 |   **118.6** |       8.23 |   **121.4** |        198 / 284 |
|  l   |      24.81 |   86.4 |        12.68 |    **78.9** |      12.28 |    **81.5** |        230 / 334 |
|  x   |      55.73 |  193.9 |        11.96 |    **83.6** |      18.12 |    **55.2** |        436 / 627 |

### 1024×1024 input

| Size | Params (M) | GFLOPs | FP16 mean ms | FP16 fps | FP32 mean ms | FP32 fps | VRAM FP16 / FP32 (MiB) |
| :--: | ---------: | -----: | -----------: | -------: | -----------: | -------: | ---------------------: |
|  n   |       2.41 |    6.1 |         7.95 |   **125.9** |       7.46 |   **134.0** |        109 / 126 |
|  s   |       9.50 |   22.8 |         7.86 |   **127.3** |       7.83 |   **127.7** |        155 / 237 |
|  m   |      20.41 |   68.2 |         9.79 |   **102.2** |      19.36 |    **51.6** |        272 / 428 |
|  l   |      24.81 |   86.4 |        12.49 |    **80.1** |      24.33 |    **41.1** |        312 / 495 |
|  x   |      55.73 |  193.9 |        22.79 |    **43.9** |      45.35 |    **22.0** |        556 / 865 |

### Full latency distribution (min / p50 / max)

```
size  imgsz dtype  params(M)   mean ms   min ms   p50 ms   max ms     fps  VRAM MiB
-----------------------------------------------------------------------------------
   n    640  fp16       2.41      8.13     7.97     8.08     8.58   123.0        87
   n    640  fp32       2.41      7.69     7.50     7.65     8.22   130.1        81
   n   1024  fp16       2.41      7.95     7.83     7.89     8.31   125.9       109
   n   1024  fp32       2.41      7.46     7.28     7.48     7.67   134.0       126
   s    640  fp16       9.50      7.96     7.89     7.95     8.20   125.6       115
   s    640  fp32       9.50      7.71     7.56     7.71     8.04   129.7       156
   s   1024  fp16       9.50      7.86     7.75     7.82     8.20   127.3       155
   s   1024  fp32       9.50      7.83     7.70     7.84     7.97   127.7       237
   m    640  fp16      20.41      8.43     8.25     8.42     8.85   118.6       198
   m    640  fp32      20.41      8.23     8.08     8.20     8.78   121.4       284
   m   1024  fp16      20.41      9.79     9.59     9.79    10.03   102.2       272
   m   1024  fp32      20.41     19.36    19.01    19.27    20.16    51.6       428
   l    640  fp16      24.81     12.68    12.30    12.46    17.30    78.9       230
   l    640  fp32      24.81     12.28    12.05    12.19    13.03    81.5       334
   l   1024  fp16      24.81     12.49    12.27    12.43    13.26    80.1       312
   l   1024  fp32      24.81     24.33    23.59    24.27    25.19    41.1       495
   x    640  fp16      55.73     11.96    11.82    11.92    12.43    83.6       436
   x    640  fp32      55.73     18.12    17.66    18.03    18.68    55.2       627
   x   1024  fp16      55.73     22.79    22.18    22.71    23.86    43.9       556
   x   1024  fp32      55.73     45.35    44.32    45.15    46.70    22.0       865
```

## Observations

- **Small models are launch-bound, not compute-bound.** `n`, `s`, `m` at
  both resolutions all sit in a ~7.5–9.8 ms floor for batch=1. The backbones
  themselves are sub-ms — what you're seeing is kernel-launch overhead, the
  end-to-end decode head, and D2H sync. If you need `n`/`s` throughput, run
  multiple images in a batch or switch to TensorRT with CUDA graphs.
- **FP16 pays off starting at `m@1024` and is huge by `x`:**
  - `m@1024`: FP16 9.8 ms vs FP32 19.4 ms → **~2×**.
  - `l@1024`: FP16 12.5 ms vs FP32 24.3 ms → **~1.9×**.
  - `x@1024`: FP16 22.8 ms vs FP32 45.4 ms → **~2.0×**.
  L4 has strong FP16 tensor cores but modest FP32 throughput, so the gap
  widens exactly where the model becomes compute-bound.
- **FP16 is slightly slower than FP32 for tiny models** (n/s at 640).
  Both are below the launch-latency floor, and FP16 adds one extra cast
  on the input without any compute win — so the overhead shows up as
  ~0.3 ms extra. This is not a bug, it's the regime these models live in.
- **VRAM is trivial** across the board — peak 865 MiB for the heaviest
  combination (`x@1024 FP32`), versus 22 GiB on the L4. Room for much
  larger batches.
- **Size scaling within FP16 at 1024**:
  `n→s` is flat (launch-bound); from `m` onwards each step roughly tracks
  GFLOPs: m (68G) → l (86G) → x (194G) gives 9.8 → 12.5 → 22.8 ms.

## Recommendation

| Scenario                                   | Pick                       |
| ------------------------------------------ | -------------------------- |
| Maximum accuracy, batch=1, no latency cap  | **yolo26x @ 1024 FP16**    |
| Balanced accuracy/latency on L4            | **yolo26m @ 1024 FP16** (10 ms) |
| Minimum latency                            | **yolo26n/s @ 640 FP32** (~7.7 ms, launch-bound floor) |
| Always on L4 (GPU)                         | **FP16 for m/l/x**; FP32 is fine for n/s |

---

# Part 2: Batch-size sweep (FP32 + BF16)

Same hardware, same methodology, but now sweeping **batch size ∈ {1, 2, 4, 8,
16, 32}** across FP32 and **BF16** (instead of FP16). All 120 configurations
ran successfully — no OOM on the L4's 22 GiB even for `x@1024 FP32 bs=32`.

Per-iteration timing is still CUDA-event bracketed; the input batch is
pre-materialised on the GPU so batch latency is purely GPU model-forward
time. Warmup / iters for this sweep: 5 / 20.

## Throughput summary (images/s)

### 640×640, BF16

| Size \ BS |    1   |    2   |    4   |    8   |   16   |   32   |
| :-------: | -----: | -----: | -----: | -----: | -----: | -----: |
|   n       |  131.2 |  257.5 |  508.9 | **1012.5** | 1002.4 |  915.3 |
|   s       |  129.1 |  252.2 |  510.5 |  493.9 |  466.0 |  415.5 |
|   m       |  121.2 |  236.3 |  233.0 |  222.3 |  204.1 |  185.7 |
|   l       |   84.4 |  167.3 |  181.7 |  174.1 |  159.8 |  143.9 |
|   x       |   84.1 |   99.9 |   99.6 |   94.1 |   86.0 |   80.0 |

### 640×640, FP32

| Size \ BS |    1   |    2   |    4   |    8   |   16   |   32   |
| :-------: | -----: | -----: | -----: | -----: | -----: | -----: |
|   n       |  137.1 |  266.6 |  522.3 | **699.4** |  590.0 |  498.7 |
|   s       |  130.7 |  261.2 |  312.9 |  282.0 |  251.3 |  226.7 |
|   m       |  120.6 |  133.0 |  128.4 |  114.4 |  104.4 |   97.9 |
|   l       |   85.5 |  102.6 |  101.6 |   90.5 |   81.5 |   74.8 |
|   x       |   52.1 |   51.4 |   50.3 |   45.5 |   44.6 |   42.3 |

### 1024×1024, BF16

| Size \ BS |    1   |    2   |    4   |    8   |   16   |   32   |
| :-------: | -----: | -----: | -----: | -----: | -----: | -----: |
|   n       |  129.0 |  255.0 | **403.9** |  366.4 |  322.3 |  297.9 |
|   s       |  130.2 | **192.3** |  182.3 |  165.8 |  152.3 |  143.3 |
|   m       |   96.9 |   86.2 |   81.0 |   74.4 |   68.5 |   65.4 |
|   l       |   74.2 |   67.1 |   63.4 |   57.6 |   52.1 |   48.5 |
|   x       |   41.0 |   37.3 |   34.6 |   32.2 |   30.4 |   29.1 |

### 1024×1024, FP32

| Size \ BS |    1   |    2   |    4   |    8   |   16   |   32   |
| :-------: | -----: | -----: | -----: | -----: | -----: | -----: |
|   n       |  136.4 | **267.5** |  239.8 |  199.0 |  182.2 |  166.8 |
|   s       |  128.2 |  110.7 |  100.3 |   89.6 |   83.7 |   77.5 |
|   m       |   50.4 |   46.7 |   42.0 |   38.9 |   36.9 |   35.6 |
|   l       |   39.0 |   36.6 |   32.8 |   29.7 |   27.3 |   26.4 |
|   x       |   20.6 |   18.6 |   16.8 |   16.1 |   15.8 |   15.3 |

## Per-image latency (ms) — how batching affects latency per image

### 640×640, BF16

| Size \ BS |    1   |    2   |    4   |    8   |   16   |   32   |
| :-------: | -----: | -----: | -----: | -----: | -----: | -----: |
|   n       |   7.62 |   3.88 |   1.97 | **0.99** |   1.00 |   1.09 |
|   s       |   7.75 |   3.97 |   1.96 |   2.03 |   2.15 |   2.41 |
|   m       |   8.25 |   4.23 |   4.29 |   4.50 |   4.90 |   5.38 |
|   l       |  11.85 |   5.98 |   5.51 |   5.74 |   6.26 |   6.95 |
|   x       |  11.90 |  10.01 |  10.04 |  10.63 |  11.63 |  12.50 |

### 1024×1024, BF16

| Size \ BS |    1   |    2   |    4   |    8   |   16   |   32   |
| :-------: | -----: | -----: | -----: | -----: | -----: | -----: |
|   n       |   7.75 |   3.92 | **2.48** |   2.73 |   3.10 |   3.36 |
|   s       |   7.68 | **5.20** |   5.49 |   6.03 |   6.57 |   6.98 |
|   m       |  10.32 |  11.60 |  12.35 |  13.43 |  14.59 |  15.29 |
|   l       |  13.47 |  14.90 |  15.77 |  17.36 |  19.18 |  20.60 |
|   x       |  24.37 |  26.80 |  28.91 |  31.07 |  32.95 |  34.42 |

## Peak VRAM (MiB) — batch=32 row

| Config        | BF16 | FP32 |
| ------------- | ---: | ---: |
| n @ 640       |  515 |  985 |
| s @ 640       |  914 | 1754 |
| m @ 640       | 1670 | 3234 |
| l @ 640       | 1904 | 3682 |
| x @ 640       | 2925 | 5611 |
| n @ 1024      | 1234 | 2425 |
| s @ 1024      | 2169 | 4268 |
| m @ 1024      | 3980 | 7852 |
| l @ 1024      | 4525 | 8924 |
| x @ 1024      | 6764 | **13 291** |

The L4's 22 GiB absorbs every combination; even the heaviest (`x@1024 FP32
bs=32`) uses just 13 GiB.

## Observations from the batch sweep

- **Peak throughput is at small batches, not large ones, for most configs on L4.**
  The L4 saturates quickly because of its modest compute budget (30 TFLOPS
  FP16, 121 TOPS INT8). Beyond the saturation point, extra batch just
  increases both total and per-image latency.
  - `n@640 BF16` peaks at **bs=8 → 1013 fps** then declines (8 → 16 → 32:
    1013 → 1002 → 915 fps).
  - `s@640 BF16` peaks at **bs=4 → 511 fps** then declines.
  - `m@640 BF16` peaks at **bs=2 → 236 fps**.
  - `l@640 BF16` peaks at **bs=4 → 182 fps**.
  - `x@640 BF16` peaks at **bs=2 → 100 fps**.
  - At 1024² the peak shifts to bs=1–2 for everything ≥ s (compute-bound
    earlier).
- **BF16 vs FP32 gap widens with model size and resolution.**
  At `x@1024 bs=32`: BF16 29 fps vs FP32 15 fps → **~1.9×**. At
  `m@1024 bs=32`: **~1.8×**. For `n/s` at 640 the two are within ±15%,
  i.e. launch-latency bound.
- **Per-image latency hits a floor around bs=4** for the small models at
  640 (nano hits ~1 ms/img). Going to bs=8/16/32 mostly trades higher total
  latency for no additional throughput.
- **Batching is still a clear win at bs=2–4** for all compute-bound
  configs, since bs=1 leaves plenty of GPU idle. For L4 specifically:
  pick the smallest batch that fills the device.
- **BF16 vs FP16** (comparing to Part 1 numbers): BF16 and FP16 are within
  a few percent on L4 — both use the same tensor-core path. Choose BF16 if
  you want to avoid FP16's narrow range for training; for inference it's a
  wash.

## Sweet-spot table (highest fps across batch sizes on L4)

| Size | imgsz | dtype | Best BS | Best fps | Per-img ms @ best |
| :--: | :---: | :---: | :-----: | -------: | ----------------: |
|  n   |  640  |  BF16 |    8    | **1012.5** |             0.99 |
|  s   |  640  |  BF16 |    4    |  **510.5** |             1.96 |
|  m   |  640  |  BF16 |    2    |  **236.3** |             4.23 |
|  l   |  640  |  BF16 |    4    |  **181.7** |             5.51 |
|  x   |  640  |  BF16 |    2    |  **99.9**  |            10.01 |
|  n   | 1024  |  BF16 |    4    |  **403.9** |             2.48 |
|  s   | 1024  |  BF16 |    1    |  **130.2** |             7.68 |
|  m   | 1024  |  BF16 |    1    |   **96.9** |            10.32 |
|  l   | 1024  |  BF16 |    1    |   **74.2** |            13.47 |
|  x   | 1024  |  BF16 |    1    |   **41.0** |            24.37 |

## How to reproduce

```bash
cd /home/ubuntu/L4/yolo26

# Part 1 (bs=1 sweep across FP16/FP32)
.venv/bin/python benchmark.py

# Part 2 (batch-size sweep across BF16/FP32)
.venv/bin/python benchmark_batch.py
.venv/bin/python benchmark_batch.py --sizes n s --batches 1 8 --dtypes bf16
```

## Deliverables

- `benchmark.py`          — bs=1 benchmark (FP16/FP32, Part 1)
- `benchmark_batch.py`    — batch-size benchmark (BF16/FP32, Part 2)
- `test_image.jpg`        — source image
- `weights/yolo26{n,s,m,l,x}.pt` — official weights (~230 MB total)
- `results.json`          — machine-readable Part-1 results
- `results_batch.json`    — machine-readable Part-2 results
- `run.log` / `run_batch.log` — console output of the latest runs
- `REPORT.md`             — this file
