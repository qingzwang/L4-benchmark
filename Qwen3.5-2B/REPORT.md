# Qwen/Qwen3.5-2B Benchmark Report

Measurement of **TTFT** (time-to-first-token) and **throughput** when feeding
a single image at 512×512 and 1024×1024 to `Qwen/Qwen3.5-2B` via
🤗 Transformers on a single NVIDIA L4.

## Environment

| Item                | Value                                              |
| ------------------- | -------------------------------------------------- |
| GPU                 | NVIDIA L4 (22.0 GiB VRAM)                          |
| Driver / CUDA       | 580.126.16 / CUDA 13.0 runtime                     |
| PyTorch             | 2.11.0+cu128                                       |
| Transformers        | 5.8.0                                              |
| Model               | `Qwen/Qwen3.5-2B` (arch `Qwen3_5ForConditionalGeneration`, ~2.27 B params) |
| dtype               | bfloat16                                           |
| Precision / KV cache| default `use_cache=True`, `do_sample=False` (greedy) |
| Fast linear-attn    | **not installed** — Transformers fell back to the torch reference path (note: `fla` / `causal-conv1d` not installed) |
| Prompt              | `"Describe this image in detail."`                 |
| Image               | `test_image.jpg` (COCO `val2017/000000039769.jpg`, 640×480, two tabby cats on a pink couch) |
| Max new tokens      | 128                                                |
| Warmup / bench iters| 1 / 3                                              |

Peak allocated VRAM during the run: **≈ 4.32 GiB** (`peak_vram_mib = 4418.6`).

## Methodology

- The source image is a real photograph from the COCO val2017 split
  (`000000039769.jpg`, two tabby cats on a pink couch, 640×480). It is loaded
  once and resized with Lanczos to each tested size, so every iteration sees
  identical pixels.
- The chat template adds `<|vision_start|><|image_pad|><|vision_end|>` and the
  prompt; the processor turns the image into vision tokens internally.
- The image patch grid is 16×16 per patch with a spatial merge of 2, so the
  vision token count scales with (W/32) · (H/32):
  - 512×512  → 256 image tokens  (→ **276 prompt tokens** total)
  - 1024×1024 → 1024 image tokens (→ **1044 prompt tokens** total)
- `TextIteratorStreamer` is used to pick up the *first* generated token
  from a background `generate()` thread.
  - **TTFT** = `t_first_token − t_generate_call` (prefill + first decode step).
  - **Decode throughput** = `generated_tokens / (t_end − t_first_token)`
    — i.e. tokens per second during the decode phase only, excluding prefill.
  - **End-to-end throughput** = `generated_tokens / (t_end − t_start)`
    — includes prefill time.
- `torch.cuda.synchronize()` bookends the measurement; each size runs 1
  un-measured warmup iteration followed by 3 measured iterations.

## Results

### TTFT

| Image size  | Prompt tokens | TTFT (mean) | TTFT (min → max)          | Std dev |
| ----------- | ------------: | ----------: | ------------------------- | ------: |
| 512×512     |           276 | **164.7 ms** | 161.5 → 167.7 ms        |  3.1 ms |
| 1024×1024   |          1044 | **303.3 ms** | 299.4 → 305.7 ms        |  3.4 ms |

### Throughput

| Image size  | Decode throughput (mean) | End-to-end throughput (mean) |
| ----------- | -----------------------: | ---------------------------: |
| 512×512     |         **32.01 tok/s** |                 30.75 tok/s |
| 1024×1024   |         **32.14 tok/s** |                 29.87 tok/s |

(Decode throughput = tokens/sec during generation only; end-to-end includes
prefill.)

### Raw per-iteration numbers

```
512x512:
  iter 1/3: prompt_tokens=276, gen=128, ttft=167.7 ms, decode=4.02 s, 31.80 tok/s
  iter 2/3: prompt_tokens=276, gen=128, ttft=161.5 ms, decode=3.99 s, 32.07 tok/s
  iter 3/3: prompt_tokens=276, gen=128, ttft=164.8 ms, decode=3.98 s, 32.16 tok/s

1024x1024:
  iter 1/3: prompt_tokens=1044, gen=128, ttft=305.7 ms, decode=4.02 s, 31.83 tok/s
  iter 2/3: prompt_tokens=1044, gen=128, ttft=304.8 ms, decode=3.95 s, 32.44 tok/s
  iter 3/3: prompt_tokens=1044, gen=128, ttft=299.4 ms, decode=3.98 s, 32.16 tok/s
```

### Sample output (512×512, real image)

> This is a cozy, high-angle photograph capturing two tabby cats lounging on
> a bright pink couch or sofa. The scene is relaxed and domestic, with the
> cats appearing to be asleep or resting peacefully.

## Observations

- **TTFT roughly doubles from 512×512 to 1024×1024** (165 ms → 303 ms).
  This is dominated by the vision encoder and the prefill pass over the
  longer sequence — 1024² yields 4× more image tokens than 512².
- **Decode throughput is nearly flat** across the two image sizes
  (~32 tok/s in both cases). Decoding is dominated by the text side of the
  model, which only sees the larger KV cache (1044 vs 276 entries). Qwen3.5
  uses a mostly-linear-attention backbone with full-attention layers every
  4th layer, so the extra context costs relatively little during decoding.
- **VRAM headroom is ample**: peak ≈ 4.3 GiB on a 22 GiB L4 — plenty of room
  for longer contexts, batching, or larger images.
- **Fast linear-attention kernels are not installed.** The log printed
  `The fast path is not available because one of the required library is not installed.`
  Installing `flash-linear-attention` and `causal-conv1d` would likely reduce
  both TTFT and decode latency — the current numbers should therefore be
  read as a **reference/torch-fallback baseline**, not the optimised ceiling.

## How to reproduce

```bash
cd /home/ubuntu/L4/Qwen3.5-2B
./.venv/bin/python benchmark.py                          # default: warmup=1, iters=3, 128 tokens
./.venv/bin/python benchmark.py --max-new-tokens 256     # longer generation
./.venv/bin/python benchmark.py --dtype float16          # fp16 instead of bf16
```

Outputs:

- `benchmark.py`  — benchmark script (`--image PATH` to swap in a different image)
- `test_image.jpg` — source image (COCO val2017 sample, two tabby cats)
- `results.json`  — machine-readable results (overwritten each run)
- `run.log`       — full console output from the latest run
