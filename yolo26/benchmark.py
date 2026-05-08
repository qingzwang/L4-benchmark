"""
YOLO26 benchmark across model sizes (n / s / m / l / x), input resolutions
(640, 1024) and precisions (FP16, FP32).

Measures, per configuration:
  - mean / min / p50 / max latency (ms)  — pure model forward time
    (CUDA-event timed, post-warmup)
  - throughput (img/s)
  - peak VRAM (MiB) during that config's measured iterations

Model forward is isolated by calling model.model.forward() on a pre-made
tensor input. Preprocessing (letterbox, HWC→CHW, normalisation) is done once
up-front and not re-timed, so the reported numbers are apples-to-apples GPU
inference latency.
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
DTYPES = ["fp16", "fp32"]
WARMUP_ITERS = 10
BENCH_ITERS = 50


def prepare_tensor(img_path, imgsz, dtype, device):
    """Produce a letterboxed (imgsz, imgsz) BGR→RGB, 0..1 normalised tensor."""
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)  # H, W, 3 BGR
    if img is None:
        raise FileNotFoundError(img_path)
    # Resize to imgsz x imgsz (the image is already square-ish; keep it simple
    # so all model sizes see identical input tensors).
    img = cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(img).to(device).float().div_(255.0)  # H,W,C
    t = t.permute(2, 0, 1).unsqueeze(0).contiguous()  # 1, 3, H, W
    if dtype == "fp16":
        t = t.half()
    return t


def bench_one(weights_path, imgsz, dtype, device, warmup, iters):
    yolo = YOLO(str(weights_path))
    model = yolo.model.to(device)
    model.eval()

    # Fuse BEFORE casting — fusing a fp16 model silently no-ops for some layers.
    try:
        model.fuse()
    except Exception:
        pass

    if dtype == "fp16":
        model = model.half()
    else:
        model = model.float()

    x = prepare_tensor(SOURCE_IMG, imgsz, dtype, device)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    # Warmup
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
    torch.cuda.synchronize()

    # Timed runs with CUDA events
    start_evt = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end_evt = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    with torch.inference_mode():
        for i in range(iters):
            start_evt[i].record()
            _ = model(x)
            end_evt[i].record()
    torch.cuda.synchronize()

    times_ms = [s.elapsed_time(e) for s, e in zip(start_evt, end_evt)]
    peak_vram_mib = torch.cuda.max_memory_allocated() / 1024 ** 2

    # Count params for reference
    n_params = sum(p.numel() for p in model.parameters())

    # Cleanup
    del model, yolo, x, start_evt, end_evt
    gc.collect()
    torch.cuda.empty_cache()

    mean_ms = statistics.mean(times_ms)
    return {
        "imgsz": imgsz,
        "dtype": dtype,
        "params_m": n_params / 1e6,
        "iters": iters,
        "warmup": warmup,
        "latency_ms_mean": mean_ms,
        "latency_ms_min": min(times_ms),
        "latency_ms_p50": statistics.median(times_ms),
        "latency_ms_max": max(times_ms),
        "latency_ms_stdev": statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0,
        "throughput_fps": 1000.0 / mean_ms,
        "peak_vram_mib": peak_vram_mib,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=WARMUP_ITERS)
    parser.add_argument("--iters", type=int, default=BENCH_ITERS)
    parser.add_argument("--output", default=str(HERE / "results.json"))
    parser.add_argument("--sizes", nargs="+", default=SIZES)
    parser.add_argument("--imgsz", nargs="+", type=int, default=IMGSZ_LIST)
    parser.add_argument("--dtypes", nargs="+", default=DTYPES)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    device = "cuda"

    print(f"GPU:      {torch.cuda.get_device_name(0)}")
    print(f"VRAM:     {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GiB")
    print(f"torch:    {torch.__version__}")
    print(f"sizes:    {args.sizes}")
    print(f"imgsz:    {args.imgsz}")
    print(f"dtypes:   {args.dtypes}")
    print(f"warmup/iters: {args.warmup}/{args.iters}")

    results = []
    for size in args.sizes:
        weights = WEIGHTS_DIR / f"yolo26{size}.pt"
        assert weights.exists(), weights
        for imgsz in args.imgsz:
            for dtype in args.dtypes:
                print(f"\n--- yolo26{size}  imgsz={imgsz}  {dtype} ---")
                r = bench_one(weights, imgsz, dtype, device, args.warmup, args.iters)
                r["size"] = size
                results.append(r)
                print(
                    f"  params={r['params_m']:.2f}M | "
                    f"latency={r['latency_ms_mean']:.2f} ± {r['latency_ms_stdev']:.2f} ms "
                    f"(min {r['latency_ms_min']:.2f}, p50 {r['latency_ms_p50']:.2f}, "
                    f"max {r['latency_ms_max']:.2f}) | "
                    f"throughput={r['throughput_fps']:.1f} fps | "
                    f"peak VRAM={r['peak_vram_mib']:.0f} MiB"
                )

    env = {
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "warmup_iters": args.warmup,
        "bench_iters": args.iters,
        "source_image": str(SOURCE_IMG),
    }

    report = {"env": env, "results": results}
    out_path = Path(args.output)
    out_path.write_text(json.dumps(report, indent=2))

    # Plain-text summary table
    print("\n\n=== Summary ===")
    header = f"{'size':>4} {'imgsz':>6} {'dtype':>5} {'params(M)':>10} {'mean ms':>9} {'min ms':>8} {'p50 ms':>8} {'max ms':>8} {'fps':>7} {'VRAM MiB':>9}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['size']:>4} {r['imgsz']:>6} {r['dtype']:>5} "
            f"{r['params_m']:>10.2f} "
            f"{r['latency_ms_mean']:>9.2f} {r['latency_ms_min']:>8.2f} "
            f"{r['latency_ms_p50']:>8.2f} {r['latency_ms_max']:>8.2f} "
            f"{r['throughput_fps']:>7.1f} {r['peak_vram_mib']:>9.0f}"
        )
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
