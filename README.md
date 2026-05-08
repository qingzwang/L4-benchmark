# L4 Benchmarks

Benchmarks of several vision / detection / super-resolution models on a
single NVIDIA L4 GPU (22 GiB). Each subfolder is a self-contained benchmark
with a reproducible script, raw results, run log, and a detailed report.

| Folder            | Model                    | What it measures |
| ----------------- | ------------------------ | ---------------- |
| `Qwen3.5-2B/`     | `Qwen/Qwen3.5-2B` (VLM)  | TTFT and decode throughput for 512×512 and 1024×1024 image inputs |
| `Real-ESRGAN/`    | `RealESRGAN_x4plus`      | Per-image & per-tile latency across tile shapes (128², 256², 128×256, 128×512) and tile batching at 2K input |
| `yolo26/`         | Ultralytics YOLO26 (n/s/m/l/x) | Detection latency & throughput across sizes, image resolutions (640, 1024), precisions (FP16/BF16/FP32) and batch sizes (1–32) |

## Environment (common)

- **GPU**: NVIDIA L4 (22.0 GiB VRAM)
- **Driver / CUDA**: 580.126.16 / CUDA 13.0 runtime
- **PyTorch**: 2.11.0+cu128
- **OS**: Ubuntu 24.04, Python 3.12

Each subfolder has a `.venv/` created at benchmark time (not committed —
install your own). Each subfolder's `REPORT.md` has a "How to reproduce"
section with the exact commands used.

## Not committed

To keep the repo small, the following are **intentionally excluded** (see
`.gitignore`) and downloaded at benchmark time:

- Model weights (`weights/*.pt`, `*.pth`, etc.) — each report's reproduction
  steps show how to fetch them.
- Python virtual environments (`.venv/`).
- Clones of upstream repos (`ultralytics/`, `Real-ESRGAN/` source tree).

## Reports at a glance

- [`Qwen3.5-2B/REPORT.md`](Qwen3.5-2B/REPORT.md)
- [`Real-ESRGAN/REPORT.md`](Real-ESRGAN/REPORT.md)
- [`yolo26/REPORT.md`](yolo26/REPORT.md)
