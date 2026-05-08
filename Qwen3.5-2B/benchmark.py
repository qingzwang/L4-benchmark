"""
Benchmark Qwen/Qwen3.5-2B on image inputs.

Measures:
  - TTFT  (time from calling generate() to the first generated token arriving)
  - Throughput  (generated tokens per second over the decoding phase,
                 i.e. excluding the prefill / TTFT portion)

Image sizes tested: 512x512 and 1024x1024.
"""

import argparse
import gc
import json
import statistics
import threading
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    TextIteratorStreamer,
)

MODEL_ID = "Qwen/Qwen3.5-2B"
PROMPT = "Describe this image in detail."
IMAGE_SIZES = [(512, 512), (1024, 1024)]
WARMUP_ITERS = 1
BENCH_ITERS = 3
MAX_NEW_TOKENS = 128
DEFAULT_IMAGE = Path(__file__).parent / "test_image.jpg"


def load_image(path, size):
    """Load the source image and resize (with Lanczos) to the requested size."""
    img = Image.open(path).convert("RGB")
    return img.resize(size, Image.LANCZOS)


def build_inputs(processor, image, device):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    return inputs


def run_single(model, processor, image, device, max_new_tokens):
    """Single generation pass. Returns (ttft_s, decode_s, generated_tokens, prompt_tokens)."""
    inputs = build_inputs(processor, image, device)
    prompt_tokens = int(inputs["input_ids"].shape[-1])

    streamer = TextIteratorStreamer(
        processor.tokenizer, skip_prompt=True, skip_special_tokens=True
    )

    gen_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        streamer=streamer,
        use_cache=True,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t_start = time.perf_counter()
    t_first = None
    generated_text_parts = []
    num_text_chunks = 0

    def _run():
        with torch.inference_mode():
            model.generate(**gen_kwargs)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    for chunk in streamer:
        if t_first is None:
            t_first = time.perf_counter()
        generated_text_parts.append(chunk)
        num_text_chunks += 1

    thread.join()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_end = time.perf_counter()

    generated_text = "".join(generated_text_parts)
    # Re-tokenise the generated text to count tokens accurately (streamer yields
    # decoded strings, not token ids).
    generated_tokens = len(
        processor.tokenizer(generated_text, add_special_tokens=False)["input_ids"]
    )

    if t_first is None:
        # Model produced nothing (e.g. emitted only special tokens that were skipped).
        ttft = t_end - t_start
        decode_time = 0.0
    else:
        ttft = t_first - t_start
        decode_time = t_end - t_first

    return {
        "ttft_s": ttft,
        "decode_s": decode_time,
        "total_s": t_end - t_start,
        "generated_tokens": generated_tokens,
        "prompt_tokens": prompt_tokens,
        "text_preview": generated_text[:200],
    }


def bench_size(model, processor, device, image_size, warmup, iters, max_new_tokens, image_path):
    image = load_image(image_path, image_size)
    # Warmup (not counted)
    for _ in range(warmup):
        run_single(model, processor, image, device, max_new_tokens)

    runs = []
    for i in range(iters):
        r = run_single(model, processor, image, device, max_new_tokens)
        print(
            f"  iter {i + 1}/{iters}: "
            f"prompt_tokens={r['prompt_tokens']}, gen_tokens={r['generated_tokens']}, "
            f"ttft={r['ttft_s'] * 1000:.1f} ms, "
            f"decode={r['decode_s']:.2f} s, "
            f"throughput={r['generated_tokens'] / r['decode_s']:.2f} tok/s"
            if r["decode_s"] > 0
            else "  decode_s == 0"
        )
        runs.append(r)

    ttfts = [r["ttft_s"] for r in runs]
    decode_tps = [
        r["generated_tokens"] / r["decode_s"] for r in runs if r["decode_s"] > 0
    ]
    total_tps = [
        r["generated_tokens"] / r["total_s"] for r in runs if r["total_s"] > 0
    ]
    prompt_tokens = runs[0]["prompt_tokens"]
    gen_tokens = [r["generated_tokens"] for r in runs]

    return {
        "image_size": f"{image_size[0]}x{image_size[1]}",
        "iters": iters,
        "prompt_tokens": prompt_tokens,
        "generated_tokens_mean": statistics.mean(gen_tokens),
        "ttft_ms_mean": statistics.mean(ttfts) * 1000,
        "ttft_ms_min": min(ttfts) * 1000,
        "ttft_ms_max": max(ttfts) * 1000,
        "ttft_ms_stdev": (statistics.stdev(ttfts) * 1000) if len(ttfts) > 1 else 0.0,
        "decode_throughput_tps_mean": statistics.mean(decode_tps) if decode_tps else 0.0,
        "decode_throughput_tps_min": min(decode_tps) if decode_tps else 0.0,
        "decode_throughput_tps_max": max(decode_tps) if decode_tps else 0.0,
        "end_to_end_throughput_tps_mean": statistics.mean(total_tps) if total_tps else 0.0,
        "sample_output": runs[-1]["text_preview"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--warmup", type=int, default=WARMUP_ITERS)
    parser.add_argument("--iters", type=int, default=BENCH_ITERS)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).parent / "results.json"),
    )
    parser.add_argument(
        "--image",
        default=str(DEFAULT_IMAGE),
        help="Path to source image; it will be resized to each tested size.",
    )
    args = parser.parse_args()

    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU:    {torch.cuda.get_device_name(0)}")
        print(
            f"VRAM:   {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GiB"
        )
    print(f"dtype:  {args.dtype}")
    print(f"Model:  {args.model}")

    print("\nLoading processor and model...")
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=dtype,
        device_map=device,
    )
    model.eval()
    load_s = time.perf_counter() - t0
    print(f"Loaded in {load_s:.1f} s")

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    env = {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "dtype": args.dtype,
        "torch_version": torch.__version__,
        "model_id": args.model,
        "image_path": args.image,
        "max_new_tokens": args.max_new_tokens,
        "warmup_iters": args.warmup,
        "bench_iters": args.iters,
        "load_time_s": load_s,
    }

    print(f"Image:  {args.image}")

    all_results = []
    for size in IMAGE_SIZES:
        print(f"\n=== Benchmarking image size {size[0]}x{size[1]} ===")
        r = bench_size(
            model,
            processor,
            device,
            size,
            args.warmup,
            args.iters,
            args.max_new_tokens,
            args.image,
        )
        all_results.append(r)

        if device == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

    if device == "cuda":
        env["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 1024 ** 2

    report = {"env": env, "results": all_results}
    out_path = Path(args.output)
    out_path.write_text(json.dumps(report, indent=2))

    print("\n\n=== Summary ===")
    print(json.dumps(report, indent=2))
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
