"""
Real-ESRGAN tile-batching benchmark.

Takes a single 2K image, tiles it, and feeds `batch_size` tiles to the model
in one forward pass (instead of one-at-a-time). Reports:

  - per-image total latency   (time to finish upscaling the whole image)
  - per-batch latency          (time per forward call)
  - per-tile amortised latency (batch_ms / batch_size)

Padded tiles at image borders are smaller than interior tiles, so to keep a
clean fixed-shape batch we pad each tile out to the full interior size
(tile + 2*tile_pad) and mask off the useless rows/cols when writing back —
this is exactly what a production batched implementation would do.

Model: RealESRGAN_x4plus fp16 on CUDA. 2K input, tile sizes {128, 256},
batch sizes {1, 2, 4, 8, 16, 32}.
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
INPUT_PX = 2048  # "2K"
TILE_SIZES = [128, 256]
BATCH_SIZES = [1, 2, 4, 8, 16, 32]
TILE_PAD = 10
WARMUP_ITERS = 1
BENCH_ITERS = 3


def prepare_input(img_path, size):
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LANCZOS4)
    img = img.astype(np.float32) / 255.0
    t = torch.from_numpy(np.transpose(img, (2, 0, 1))).float().unsqueeze(0)
    return t  # CPU, fp32, 1,3,H,W


def build_upsampler():
    model = RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=NETSCALE,
    )
    return RealESRGANer(
        scale=NETSCALE, model_path=str(WEIGHTS), model=model,
        tile=0, tile_pad=TILE_PAD, pre_pad=0, half=True,
    )


def collect_tile_specs(height, width, tile_size, tile_pad):
    """Same tile grid logic as RealESRGANer.tile_process(). Returns list of dicts."""
    tiles_x = math.ceil(width / tile_size)
    tiles_y = math.ceil(height / tile_size)
    specs = []
    for y in range(tiles_y):
        for x in range(tiles_x):
            ofs_x = x * tile_size
            ofs_y = y * tile_size
            input_start_x = ofs_x
            input_end_x = min(ofs_x + tile_size, width)
            input_start_y = ofs_y
            input_end_y = min(ofs_y + tile_size, height)

            input_start_x_pad = max(input_start_x - tile_pad, 0)
            input_end_x_pad = min(input_end_x + tile_pad, width)
            input_start_y_pad = max(input_start_y - tile_pad, 0)
            input_end_y_pad = min(input_end_y + tile_pad, height)

            specs.append(
                dict(
                    input_start_x=input_start_x,
                    input_end_x=input_end_x,
                    input_start_y=input_start_y,
                    input_end_y=input_end_y,
                    input_start_x_pad=input_start_x_pad,
                    input_end_x_pad=input_end_x_pad,
                    input_start_y_pad=input_start_y_pad,
                    input_end_y_pad=input_end_y_pad,
                    input_tile_width=input_end_x - input_start_x,
                    input_tile_height=input_end_y - input_start_y,
                )
            )
    return specs, tiles_x, tiles_y


def run_batched(img_t, model, tile_size, batch_size, tile_pad, scale):
    """
    Batched tile processing. Pads every cropped tile to the full interior
    shape (tile + 2*pad) so we get a fixed-shape batch. When writing back,
    we use each tile's original dimensions, so the output is identical to
    the unbatched path at the pixel level.

    Returns (output_tensor, batch_call_times_seconds, total_tiles, n_calls).
    """
    _, _, height, width = img_t.shape
    specs, tiles_x, tiles_y = collect_tile_specs(height, width, tile_size, tile_pad)
    n_tiles = len(specs)
    padded_shape = (tile_size + 2 * tile_pad, tile_size + 2 * tile_pad)

    output = img_t.new_zeros((1, 3, height * scale, width * scale))
    call_times = []

    for start in range(0, n_tiles, batch_size):
        end = min(start + batch_size, n_tiles)
        chunk = specs[start:end]
        b = len(chunk)

        # Gather padded tiles into a fixed-shape batch
        batch = img_t.new_zeros((b, 3, padded_shape[0], padded_shape[1]))
        for i, s in enumerate(chunk):
            tile_in = img_t[
                :, :,
                s["input_start_y_pad"]:s["input_end_y_pad"],
                s["input_start_x_pad"]:s["input_end_x_pad"],
            ]
            th, tw = tile_in.shape[-2], tile_in.shape[-1]
            batch[i:i + 1, :, :th, :tw] = tile_in

        # Forward pass, timed with CUDA events
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        start_evt.record()
        with torch.no_grad():
            out_batch = model(batch)
        end_evt.record()
        torch.cuda.synchronize()
        call_times.append(start_evt.elapsed_time(end_evt) / 1000.0)

        # Scatter results back into the full output
        for i, s in enumerate(chunk):
            # Compute the valid region of the unpadded tile inside the
            # original (un-fixed-shape) padded crop.
            output_start_x = s["input_start_x"] * scale
            output_end_x = s["input_end_x"] * scale
            output_start_y = s["input_start_y"] * scale
            output_end_y = s["input_end_y"] * scale

            output_start_x_tile = (s["input_start_x"] - s["input_start_x_pad"]) * scale
            output_end_x_tile = output_start_x_tile + s["input_tile_width"] * scale
            output_start_y_tile = (s["input_start_y"] - s["input_start_y_pad"]) * scale
            output_end_y_tile = output_start_y_tile + s["input_tile_height"] * scale

            output[:, :, output_start_y:output_end_y, output_start_x:output_end_x] = (
                out_batch[
                    i:i + 1, :,
                    output_start_y_tile:output_end_y_tile,
                    output_start_x_tile:output_end_x_tile,
                ]
            )

    return output, call_times, n_tiles, len(call_times)


def run_once(upsampler, img_t_gpu, tile_size, batch_size):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    output, call_times, n_tiles, n_calls = run_batched(
        img_t_gpu, upsampler.model, tile_size, batch_size, TILE_PAD, NETSCALE
    )
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    del output
    torch.cuda.empty_cache()
    return t1 - t0, call_times, n_tiles, n_calls


def bench(tile_size, batch_size, upsampler, img_t_gpu, warmup, iters):
    print(f"\n--- tile={tile_size}, bs={batch_size} ---", flush=True)
    for _ in range(warmup):
        run_once(upsampler, img_t_gpu, tile_size, batch_size)

    total_times = []
    call_times_all = []
    n_tiles = n_calls = None
    for i in range(iters):
        total_s, call_times, nt, nc = run_once(upsampler, img_t_gpu, tile_size, batch_size)
        total_times.append(total_s)
        call_times_all.extend(call_times)
        n_tiles = nt
        n_calls = nc
        print(
            f"  iter {i + 1}/{iters}: total={total_s * 1000:.1f} ms, "
            f"n_tiles={nt}, n_calls={nc}, "
            f"batch call mean={statistics.mean(call_times) * 1000:.2f} ms",
            flush=True,
        )

    mean_total = statistics.mean(total_times)
    mean_call = statistics.mean(call_times_all)
    per_tile_amortised = mean_call / batch_size  # assumes all batches full; final batch may be short

    return {
        "tile_size": tile_size,
        "batch_size": batch_size,
        "tiles_per_image": n_tiles,
        "forward_calls_per_image": n_calls,
        "iters": iters,
        "total_ms_mean": mean_total * 1000,
        "total_ms_min": min(total_times) * 1000,
        "total_ms_max": max(total_times) * 1000,
        "total_ms_stdev": statistics.stdev(total_times) * 1000 if len(total_times) > 1 else 0.0,
        "batch_call_ms_mean": mean_call * 1000,
        "batch_call_ms_min": min(call_times_all) * 1000,
        "batch_call_ms_p50": statistics.median(call_times_all) * 1000,
        "batch_call_ms_max": max(call_times_all) * 1000,
        "per_tile_amortised_ms": per_tile_amortised * 1000,
    }


def main():
    global WARMUP_ITERS, BENCH_ITERS
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(Path(__file__).parent / "results_batch.json"))
    parser.add_argument("--warmup", type=int, default=WARMUP_ITERS)
    parser.add_argument("--iters", type=int, default=BENCH_ITERS)
    parser.add_argument("--tiles", nargs="+", type=int, default=TILE_SIZES)
    parser.add_argument("--batches", nargs="+", type=int, default=BATCH_SIZES)
    args = parser.parse_args()
    WARMUP_ITERS = args.warmup
    BENCH_ITERS = args.iters

    assert torch.cuda.is_available()
    torch.cuda.reset_peak_memory_stats()

    print(f"GPU:      {torch.cuda.get_device_name(0)}")
    print(f"torch:    {torch.__version__}")
    print(f"Model:    {MODEL_NAME} (x{NETSCALE}, fp16)")
    print(f"Tile pad: {TILE_PAD}")
    print(f"Input:    {INPUT_PX}x{INPUT_PX}")
    print(f"Tiles:    {args.tiles}")
    print(f"Batches:  {args.batches}")
    print(f"Warmup/iters: {WARMUP_ITERS}/{BENCH_ITERS}")

    upsampler = build_upsampler()
    img_t = prepare_input(INPUT_IMAGE, INPUT_PX).to(upsampler.device)
    if upsampler.half:
        img_t = img_t.half()

    env = {
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "model_name": MODEL_NAME,
        "netscale": NETSCALE,
        "precision": "fp16",
        "tile_pad": TILE_PAD,
        "input_px": INPUT_PX,
        "warmup_iters": WARMUP_ITERS,
        "bench_iters": BENCH_ITERS,
    }

    results = []
    peak_by_config = {}
    for tile in args.tiles:
        for bs in args.batches:
            torch.cuda.reset_peak_memory_stats()
            try:
                r = bench(tile, bs, upsampler, img_t, WARMUP_ITERS, BENCH_ITERS)
            except torch.cuda.OutOfMemoryError:
                r = {"tile_size": tile, "batch_size": bs, "status": "oom"}
                torch.cuda.empty_cache()
            else:
                r["status"] = "ok"
            r["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 1024 ** 2
            results.append(r)
            peak_by_config[(tile, bs)] = r["peak_vram_mib"]

    env["peak_vram_mib_global"] = max(peak_by_config.values()) if peak_by_config else None

    report = {"env": env, "results": results}
    Path(args.output).write_text(json.dumps(report, indent=2))

    # Summary
    print("\n\n=== Summary (input=2K, RealESRGAN_x4plus fp16) ===")
    hdr = f"{'tile':>4} {'bs':>3} {'tiles':>5} {'calls':>5} {'total ms':>9} {'batch ms':>9} {'per-tile ms':>12} {'peak MiB':>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        if r["status"] == "ok":
            print(
                f"{r['tile_size']:>4} {r['batch_size']:>3} "
                f"{r['tiles_per_image']:>5} {r['forward_calls_per_image']:>5} "
                f"{r['total_ms_mean']:>9.1f} "
                f"{r['batch_call_ms_mean']:>9.2f} "
                f"{r['per_tile_amortised_ms']:>12.2f} "
                f"{r['peak_vram_mib']:>9.0f}"
            )
        else:
            print(f"{r['tile_size']:>4} {r['batch_size']:>3} OOM (peak {r['peak_vram_mib']:.0f} MiB)")
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
