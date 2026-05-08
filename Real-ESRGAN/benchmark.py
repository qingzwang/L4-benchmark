"""
Real-ESRGAN benchmark.

Sweeps tile sizes {128, 256} across input sizes {1K, 2K, 4K} and reports:
  - per-image total latency (end-to-end model time, prep + tile loop + merge)
  - per-tile latency  (model forward on a single padded tile, GPU-synced)

Uses RealESRGAN_x4plus (fp16) on CUDA. We call the underlying
RealESRGANer.tile_process() directly and hook torch.cuda.Event around each
tile's forward pass so we isolate per-tile GPU time from CPU overhead.
"""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from basicsr.archs.rrdbnet_arch import RRDBNet

from realesrgan import RealESRGANer


MODEL_NAME = "RealESRGAN_x4plus"
WEIGHTS = Path(__file__).parent / "weights" / "RealESRGAN_x4plus.pth"
NETSCALE = 4
INPUT_IMAGE = Path(__file__).parent / "benchmark_input.jpg"
# (label, size_px). "1K" = 1024, "2K" = 2048, "4K" = 4096 (square).
INPUT_SIZES = [("1K", 1024), ("2K", 2048), ("4K", 4096)]
TILE_SIZES = [128, 256]
TILE_PAD = 10
WARMUP_ITERS = 1
BENCH_ITERS = 3


def prepare_input(img_path, size):
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(img_path)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LANCZOS4)
    return img


def build_upsampler(tile):
    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=NETSCALE,
    )
    return RealESRGANer(
        scale=NETSCALE,
        model_path=str(WEIGHTS),
        model=model,
        tile=tile,
        tile_pad=TILE_PAD,
        pre_pad=0,
        half=True,
    )


def run_once(upsampler, img_bgr, collect_tile_times):
    """
    Run one enhance() pass and return:
      - total_s: wall-clock end-to-end time (excluding numpy-to-tensor prep? we include it)
      - tile_forward_times_s: list of per-tile GPU forward times (seconds)
      - tile_count: number of tiles actually processed
    Mirrors RealESRGANer.enhance()'s fp16 path but calls tile_process() with
    instrumentation injected.
    """
    img = img_bgr.astype(np.float32) / 255.0  # Real-ESRGAN assumes max 255 for 8-bit
    img_t = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()
    img_t = img_t.unsqueeze(0).to(upsampler.device)
    if upsampler.half:
        img_t = img_t.half()

    upsampler.img = img_t
    # Mirror pre_process logic only for what tile_process() needs.
    upsampler.mod_scale = None  # scale=4 -> mod_scale remains None

    # Swap in an instrumented model forward that records per-tile GPU time.
    tile_times = []
    original_model = upsampler.model

    class _Timed(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            start_evt.record()
            y = self.m(x)
            end_evt.record()
            torch.cuda.synchronize()
            tile_times.append(start_evt.elapsed_time(end_evt) / 1000.0)
            return y

    upsampler.model = _Timed(original_model)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            upsampler.tile_process()
        upsampler.post_process()
    finally:
        upsampler.model = original_model
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    # Free the upscaled output tensor early — 4K input at 4x scale = 16K x 16K
    # x 3 channels x 2 bytes ≈ 1.5 GiB in fp16. Decisively release it.
    del upsampler.output
    del upsampler.img
    torch.cuda.empty_cache()

    return t1 - t0, tile_times


def bench(input_size_label, input_size_px, tile):
    print(f"\n=== input={input_size_label} ({input_size_px}x{input_size_px}), tile={tile} ===")
    upsampler = build_upsampler(tile=tile)
    img = prepare_input(INPUT_IMAGE, input_size_px)

    # Warmup
    for _ in range(WARMUP_ITERS):
        run_once(upsampler, img, collect_tile_times=True)

    total_times = []
    tile_times_all = []
    tile_count = None
    for i in range(BENCH_ITERS):
        total_s, tt = run_once(upsampler, img, collect_tile_times=True)
        total_times.append(total_s)
        tile_times_all.extend(tt)
        if tile_count is None:
            tile_count = len(tt)
        expected = math.ceil(input_size_px / tile) ** 2
        assert len(tt) == expected, (len(tt), expected)
        print(
            f"  iter {i + 1}/{BENCH_ITERS}: total={total_s * 1000:.1f} ms, "
            f"tiles={len(tt)}, "
            f"per-tile mean={statistics.mean(tt) * 1000:.2f} ms "
            f"(min={min(tt) * 1000:.2f}, max={max(tt) * 1000:.2f})"
        )

    # Release upsampler VRAM
    del upsampler
    torch.cuda.empty_cache()

    return {
        "input_size_label": input_size_label,
        "input_size_px": input_size_px,
        "tile": tile,
        "tiles_per_image": tile_count,
        "iters": BENCH_ITERS,
        "total_ms_mean": statistics.mean(total_times) * 1000,
        "total_ms_min": min(total_times) * 1000,
        "total_ms_max": max(total_times) * 1000,
        "total_ms_stdev": statistics.stdev(total_times) * 1000 if len(total_times) > 1 else 0.0,
        "tile_ms_mean": statistics.mean(tile_times_all) * 1000,
        "tile_ms_min": min(tile_times_all) * 1000,
        "tile_ms_max": max(tile_times_all) * 1000,
        "tile_ms_p50": statistics.median(tile_times_all) * 1000,
    }


def main():
    global WARMUP_ITERS, BENCH_ITERS
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(Path(__file__).parent / "results.json"))
    parser.add_argument("--warmup", type=int, default=WARMUP_ITERS)
    parser.add_argument("--iters", type=int, default=BENCH_ITERS)
    args = parser.parse_args()

    WARMUP_ITERS = args.warmup
    BENCH_ITERS = args.iters

    assert torch.cuda.is_available(), "CUDA required"
    torch.cuda.reset_peak_memory_stats()

    print(f"GPU:    {torch.cuda.get_device_name(0)}")
    print(f"VRAM:   {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GiB")
    print(f"torch:  {torch.__version__}")
    print(f"Model:  {MODEL_NAME} (x{NETSCALE}, fp16)")
    print(f"Tile pad: {TILE_PAD}")
    print(f"Input image: {INPUT_IMAGE}")

    env = {
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "model_name": MODEL_NAME,
        "netscale": NETSCALE,
        "precision": "fp16",
        "tile_pad": TILE_PAD,
        "warmup_iters": args.warmup,
        "bench_iters": args.iters,
    }

    results = []
    for label, px in INPUT_SIZES:
        for tile in TILE_SIZES:
            r = bench(label, px, tile)
            results.append(r)

    env["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 1024 ** 2

    report = {"env": env, "results": results}
    out_path = Path(args.output)
    out_path.write_text(json.dumps(report, indent=2))

    print("\n\n=== Summary ===")
    print(json.dumps(report, indent=2))
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
