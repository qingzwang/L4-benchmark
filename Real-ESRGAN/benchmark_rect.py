"""
Real-ESRGAN rectangular-tile benchmark.

Reimplements tile_process() to support independent tile width and tile height,
then sweeps (tile_w x tile_h) = {128x256, 256x128, 128x512, 512x128} across
input sizes {1K, 2K, 4K} on RealESRGAN_x4plus (fp16).

Reports per image: total latency, per-tile latency (GPU forward only), tile
count.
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
INPUT_SIZES = [("1K", 1024), ("2K", 2048), ("4K", 4096)]
# (tile_w, tile_h)
TILE_SHAPES = [(128, 256), (256, 128), (128, 512), (512, 128)]
TILE_PAD = 10
WARMUP_ITERS = 1
BENCH_ITERS = 3


def prepare_input(img_path, size):
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(img_path)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LANCZOS4)
    return img


def build_upsampler():
    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=NETSCALE,
    )
    # tile=0 — we're replacing tile_process ourselves, so just use the class
    # as a convenient weight loader / preprocessor holder.
    return RealESRGANer(
        scale=NETSCALE,
        model_path=str(WEIGHTS),
        model=model,
        tile=0,
        tile_pad=TILE_PAD,
        pre_pad=0,
        half=True,
    )


def rect_tile_process(img_t, model, tile_w, tile_h, tile_pad, scale, record_tile_times):
    """
    Rectangular-tile variant of RealESRGANer.tile_process().
    Behaviour matches the original exactly except that tile width and height
    are independent.

    Returns (output_tensor, tile_times_seconds).
    """
    batch, channel, height, width = img_t.shape
    output = img_t.new_zeros((batch, channel, height * scale, width * scale))
    tiles_x = math.ceil(width / tile_w)
    tiles_y = math.ceil(height / tile_h)
    tile_times = []

    for y in range(tiles_y):
        for x in range(tiles_x):
            ofs_x = x * tile_w
            ofs_y = y * tile_h
            input_start_x = ofs_x
            input_end_x = min(ofs_x + tile_w, width)
            input_start_y = ofs_y
            input_end_y = min(ofs_y + tile_h, height)

            input_start_x_pad = max(input_start_x - tile_pad, 0)
            input_end_x_pad = min(input_end_x + tile_pad, width)
            input_start_y_pad = max(input_start_y - tile_pad, 0)
            input_end_y_pad = min(input_end_y + tile_pad, height)

            input_tile_width = input_end_x - input_start_x
            input_tile_height = input_end_y - input_start_y
            input_tile = img_t[
                :, :, input_start_y_pad:input_end_y_pad, input_start_x_pad:input_end_x_pad
            ]

            if record_tile_times:
                start_evt = torch.cuda.Event(enable_timing=True)
                end_evt = torch.cuda.Event(enable_timing=True)
                start_evt.record()
                with torch.no_grad():
                    output_tile = model(input_tile)
                end_evt.record()
                torch.cuda.synchronize()
                tile_times.append(start_evt.elapsed_time(end_evt) / 1000.0)
            else:
                with torch.no_grad():
                    output_tile = model(input_tile)

            output_start_x = input_start_x * scale
            output_end_x = input_end_x * scale
            output_start_y = input_start_y * scale
            output_end_y = input_end_y * scale

            output_start_x_tile = (input_start_x - input_start_x_pad) * scale
            output_end_x_tile = output_start_x_tile + input_tile_width * scale
            output_start_y_tile = (input_start_y - input_start_y_pad) * scale
            output_end_y_tile = output_start_y_tile + input_tile_height * scale

            output[:, :, output_start_y:output_end_y, output_start_x:output_end_x] = (
                output_tile[
                    :, :, output_start_y_tile:output_end_y_tile,
                    output_start_x_tile:output_end_x_tile,
                ]
            )

    return output, tile_times


def run_once(upsampler, img_bgr, tile_w, tile_h):
    img = img_bgr.astype(np.float32) / 255.0
    t = torch.from_numpy(np.transpose(img, (2, 0, 1))).float()
    t = t.unsqueeze(0).to(upsampler.device)
    if upsampler.half:
        t = t.half()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    output, tile_times = rect_tile_process(
        t, upsampler.model, tile_w, tile_h, TILE_PAD, NETSCALE, record_tile_times=True
    )
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    del output, t
    torch.cuda.empty_cache()
    return t1 - t0, tile_times


def bench(input_label, input_px, tile_w, tile_h):
    print(f"\n=== input={input_label} ({input_px}x{input_px}), tile={tile_w}x{tile_h} (WxH) ===")
    upsampler = build_upsampler()
    img = prepare_input(INPUT_IMAGE, input_px)

    for _ in range(WARMUP_ITERS):
        run_once(upsampler, img, tile_w, tile_h)

    total_times = []
    tile_times_all = []
    tile_count = None
    for i in range(BENCH_ITERS):
        total_s, tt = run_once(upsampler, img, tile_w, tile_h)
        total_times.append(total_s)
        tile_times_all.extend(tt)
        if tile_count is None:
            tile_count = len(tt)
        expected = math.ceil(input_px / tile_w) * math.ceil(input_px / tile_h)
        assert len(tt) == expected, (len(tt), expected)
        print(
            f"  iter {i + 1}/{BENCH_ITERS}: total={total_s * 1000:.1f} ms, "
            f"tiles={len(tt)}, "
            f"per-tile mean={statistics.mean(tt) * 1000:.2f} ms "
            f"(min={min(tt) * 1000:.2f}, max={max(tt) * 1000:.2f})",
            flush=True,
        )

    del upsampler
    torch.cuda.empty_cache()

    return {
        "input_label": input_label,
        "input_px": input_px,
        "tile_w": tile_w,
        "tile_h": tile_h,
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
    parser.add_argument("--output", default=str(Path(__file__).parent / "results_rect.json"))
    parser.add_argument("--warmup", type=int, default=WARMUP_ITERS)
    parser.add_argument("--iters", type=int, default=BENCH_ITERS)
    args = parser.parse_args()
    WARMUP_ITERS = args.warmup
    BENCH_ITERS = args.iters

    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()

    print(f"GPU:    {torch.cuda.get_device_name(0)}")
    print(f"torch:  {torch.__version__}")
    print(f"Model:  {MODEL_NAME} (x{NETSCALE}, fp16)")
    print(f"Tile pad: {TILE_PAD}")
    print(f"Warmup/iters: {WARMUP_ITERS}/{BENCH_ITERS}")

    env = {
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "model_name": MODEL_NAME,
        "netscale": NETSCALE,
        "precision": "fp16",
        "tile_pad": TILE_PAD,
        "warmup_iters": WARMUP_ITERS,
        "bench_iters": BENCH_ITERS,
    }

    results = []
    for label, px in INPUT_SIZES:
        for tw, th in TILE_SHAPES:
            r = bench(label, px, tw, th)
            results.append(r)

    env["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 1024 ** 2

    report = {"env": env, "results": results}
    Path(args.output).write_text(json.dumps(report, indent=2))

    print("\n\n=== Summary (rectangular tiles) ===")
    hdr = f"{'input':>5} {'tile WxH':>10} {'tiles':>6} {'total ms':>9} {'tile ms':>9} {'tile min':>9} {'tile p50':>9} {'tile max':>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        print(
            f"{r['input_label']:>5} {f'{r['tile_w']}x{r['tile_h']}':>10} "
            f"{r['tiles_per_image']:>6} "
            f"{r['total_ms_mean']:>9.1f} "
            f"{r['tile_ms_mean']:>9.2f} "
            f"{r['tile_ms_min']:>9.2f} "
            f"{r['tile_ms_p50']:>9.2f} "
            f"{r['tile_ms_max']:>9.2f}"
        )
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
