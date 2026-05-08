"""
YOLO26 batch-size benchmark.

Sweeps (size, imgsz, dtype, batch_size) and reports per-config:
  - batch latency (mean ms per forward call)
  - per-image latency (ms/img = batch_latency / batch_size)
  - throughput (images/s)
  - peak VRAM (MiB)

Precisions: FP32 and BF16.
Configurations that OOM are recorded with status="oom" and we carry on.
"""

import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics import YOLO


HERE = Path(__file__).parent
WEIGHTS_DIR = HERE / "weights"
SOURCE_IMG = HERE / "test_image.jpg"

SIZES = ["n", "s", "m", "l", "x"]
IMGSZ_LIST = [640, 1024]
DTYPES = ["bf16", "fp32"]
BATCH_SIZES = [1, 2, 4, 8, 16, 32]
WARMUP_ITERS = 5
BENCH_ITERS = 20

TORCH_DTYPE = {
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "fp16": torch.float16,
}


def prepare_batch(img_path, imgsz, batch_size, dtype, device):
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    img = cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(img).to(device).float().div_(255.0)  # H, W, C
    t = t.permute(2, 0, 1).contiguous().to(TORCH_DTYPE[dtype])  # C, H, W
    t = t.unsqueeze(0).expand(batch_size, -1, -1, -1).contiguous()  # B, C, H, W
    return t


def bench_one(weights_path, imgsz, dtype, batch_size, device, warmup, iters):
    yolo = YOLO(str(weights_path))
    model = yolo.model.to(device)
    model.eval()
    try:
        model.fuse()
    except Exception:
        pass
    model = model.to(TORCH_DTYPE[dtype])

    try:
        x = prepare_batch(SOURCE_IMG, imgsz, batch_size, dtype, device)
    except torch.cuda.OutOfMemoryError:
        _cleanup(yolo, model, None)
        return {"status": "oom_input"}

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Warmup
    try:
        with torch.inference_mode():
            for _ in range(warmup):
                _ = model(x)
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        _cleanup(yolo, model, x)
        return {"status": "oom_warmup"}

    # Timed runs
    start_evt = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end_evt = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    try:
        with torch.inference_mode():
            for i in range(iters):
                start_evt[i].record()
                _ = model(x)
                end_evt[i].record()
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        _cleanup(yolo, model, x)
        return {"status": "oom_bench"}

    times_ms = [s.elapsed_time(e) for s, e in zip(start_evt, end_evt)]
    peak_vram_mib = torch.cuda.max_memory_allocated() / 1024 ** 2
    n_params = sum(p.numel() for p in model.parameters())

    _cleanup(yolo, model, x)

    mean_ms = statistics.mean(times_ms)
    return {
        "status": "ok",
        "params_m": n_params / 1e6,
        "iters": iters,
        "warmup": warmup,
        "batch_latency_ms_mean": mean_ms,
        "batch_latency_ms_min": min(times_ms),
        "batch_latency_ms_p50": statistics.median(times_ms),
        "batch_latency_ms_max": max(times_ms),
        "batch_latency_ms_stdev": statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0,
        "per_image_ms_mean": mean_ms / batch_size,
        "throughput_fps": batch_size * 1000.0 / mean_ms,
        "peak_vram_mib": peak_vram_mib,
    }


def _cleanup(*objs):
    for o in objs:
        try:
            del o
        except Exception:
            pass
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=WARMUP_ITERS)
    parser.add_argument("--iters", type=int, default=BENCH_ITERS)
    parser.add_argument("--output", default=str(HERE / "results_batch.json"))
    parser.add_argument("--sizes", nargs="+", default=SIZES)
    parser.add_argument("--imgsz", nargs="+", type=int, default=IMGSZ_LIST)
    parser.add_argument("--dtypes", nargs="+", default=DTYPES)
    parser.add_argument("--batches", nargs="+", type=int, default=BATCH_SIZES)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    device = "cuda"

    print(f"GPU:      {torch.cuda.get_device_name(0)}")
    print(f"VRAM:     {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GiB")
    print(f"torch:    {torch.__version__}")
    print(f"sizes:    {args.sizes}")
    print(f"imgsz:    {args.imgsz}")
    print(f"dtypes:   {args.dtypes}")
    print(f"batches:  {args.batches}")
    print(f"warmup/iters: {args.warmup}/{args.iters}")

    results = []
    total = len(args.sizes) * len(args.imgsz) * len(args.dtypes) * len(args.batches)
    done = 0
    t_start = time.perf_counter()
    for size in args.sizes:
        weights = WEIGHTS_DIR / f"yolo26{size}.pt"
        assert weights.exists(), weights
        for imgsz in args.imgsz:
            for dtype in args.dtypes:
                for bs in args.batches:
                    done += 1
                    tag = f"[{done}/{total}] yolo26{size} imgsz={imgsz} {dtype} bs={bs}"
                    print(f"\n--- {tag} ---", flush=True)
                    r = bench_one(weights, imgsz, dtype, bs, device, args.warmup, args.iters)
                    r.update({"size": size, "imgsz": imgsz, "dtype": dtype, "batch_size": bs})
                    results.append(r)
                    if r["status"] == "ok":
                        print(
                            f"  params={r['params_m']:.2f}M | "
                            f"batch={r['batch_latency_ms_mean']:.2f} ms "
                            f"(min {r['batch_latency_ms_min']:.2f}, max {r['batch_latency_ms_max']:.2f}) | "
                            f"per-img={r['per_image_ms_mean']:.2f} ms | "
                            f"fps={r['throughput_fps']:.1f} | "
                            f"peak VRAM={r['peak_vram_mib']:.0f} MiB",
                            flush=True,
                        )
                    else:
                        print(f"  SKIPPED: {r['status']}", flush=True)

    elapsed = time.perf_counter() - t_start
    print(f"\nTotal bench time: {elapsed:.1f} s")

    env = {
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "warmup_iters": args.warmup,
        "bench_iters": args.iters,
        "source_image": str(SOURCE_IMG),
    }
    report = {"env": env, "results": results}
    Path(args.output).write_text(json.dumps(report, indent=2))

    # Pretty summary table
    print("\n\n=== Summary ===")
    header = (
        f"{'size':>4} {'imgsz':>5} {'dtype':>5} {'bs':>3} "
        f"{'batch ms':>9} {'per-img ms':>10} {'fps':>7} {'VRAM MiB':>8} {'status':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        if r["status"] == "ok":
            print(
                f"{r['size']:>4} {r['imgsz']:>5} {r['dtype']:>5} {r['batch_size']:>3} "
                f"{r['batch_latency_ms_mean']:>9.2f} {r['per_image_ms_mean']:>10.3f} "
                f"{r['throughput_fps']:>7.1f} {r['peak_vram_mib']:>8.0f} {'ok':>8}"
            )
        else:
            print(
                f"{r['size']:>4} {r['imgsz']:>5} {r['dtype']:>5} {r['batch_size']:>3} "
                f"{'-':>9} {'-':>10} {'-':>7} {'-':>8} {r['status']:>8}"
            )
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
