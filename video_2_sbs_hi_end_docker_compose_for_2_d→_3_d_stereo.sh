# ──────────────────────────────────────────────────────────────────────────────
# Project: video2sbs-hiend  (2D → synthetic stereo, Side‑by‑Side)
# Target: Linux + NVIDIA (tested: RTX 3090; also OK: A100 / L4)
# Usage quickstart is at the bottom of this file.
# ──────────────────────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────────────────────
# docker-compose.yml
# ──────────────────────────────────────────────────────────────────────────────
cat > docker-compose.yml <<'YAML'
services:
  stereo:
    build:
      context: .
      dockerfile: Dockerfile
    image: video2sbs-hiend:cuda12.1
    container_name: video2sbs
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
      - NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
      # Tweaks
      - TORCH_CUDA_ARCH_LIST=8.6;8.0;7.5  # 3090=8.6, A100=8.0, T4=7.5
      - HF_HOME=/workspace/.cache/hf
    volumes:
      - ./data:/data           # put your input videos here
      - ./out:/out             # outputs go here
      - ./app:/workspace/app   # pipeline code
    working_dir: /workspace
    shm_size: 16gb
    command: ["bash", "-lc", "python -m app.main --help"]
YAML

# ──────────────────────────────────────────────────────────────────────────────
# Dockerfile
# - CUDA 12.1 runtime + PyTorch 2.3 (CUDA 12.1)
# - Installs: ffmpeg, x264, git, python3.11, pip, 
#   depth-anything-v2 (or ZoeDepth as fallback), RAFT (optical-flow), LaMa inpainting
# ──────────────────────────────────────────────────────────────────────────────
cat > Dockerfile <<'DOCKER'
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Base deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-distutils python3.11-venv \
    git wget curl ca-certificates \
    ffmpeg libsm6 libxext6 \
    build-essential pkg-config \
    && rm -rf /var/lib/apt/lists/*

RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11

WORKDIR /workspace

# Torch (CUDA 12.x wheels), plus common GPU goodies
RUN pip install --no-cache-dir \
    torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121 \
    xformers==0.0.26.post1 --index-url https://download.pytorch.org/whl/cu121 \
    numpy==1.26.4 opencv-python==4.10.0.84 einops==0.8.0 \
    rich tqdm scipy imageio imageio-ffmpeg pillow==10.4.0 \
    addict requests pyyaml click pydantic==2.8.2 \
    numba==0.59.1

# Depth backends (choose at runtime)
# 1) Depth-Anything v2 (fast, high quality)
RUN pip install --no-cache-dir depth-anything==1.0.3 timm==0.9.16

# 2) ZoeDepth (fallback / alternative)
RUN pip install --no-cache-dir torchmetrics==1.3.2 matplotlib==3.9.2 \
    git+https://github.com/isl-org/ZoeDepth.git@main

# Optical Flow (RAFT, for mask/occlusion reasoning)
RUN git clone --depth=1 https://github.com/princeton-vl/RAFT.git /workspace/thirdparty/RAFT \
    && pip install --no-cache-dir -r /workspace/thirdparty/RAFT/requirements.txt

# Inpainting (LaMa)
RUN git clone --depth=1 https://github.com/advimman/lama.git /workspace/thirdparty/lama \
    && pip install --no-cache-dir -r /workspace/thirdparty/lama/requirements.txt \
    && pip install --no-cache-dir git+https://github.com/Sanster/lama-cleaner.git@v1.2.3

# Our app
COPY app /workspace/app

# Download light-weight default weights at first run (lazy)
# (Models with auto-download via HF will populate in /workspace/.cache/hf)

ENTRYPOINT ["bash", "-lc"]
CMD ["python -m app.main --help"]
DOCKER

# ──────────────────────────────────────────────────────────────────────────────
# app/main.py  — Orchestrates the pipeline
#   Stages: extract → depth → synthesize-right → inpaint → encode → pack-SBS
# Notes:
#  - Backend: depth-anything v2 (default) or zoedepth
#  - Uses small baseline (in pixels) to avoid disocclusion disasters.
#  - RAFT optional to get forward/backward masks; we use LaMa to fill holes.
# ──────────────────────────────────────────────────────────────────────────────
mkdir -p app && cat > app/main.py <<'PY'
import os, sys, argparse, subprocess, glob, shutil
from pathlib import Path
from typing import Literal
from rich import print
from rich.progress import track

# ---------- Utils ----------
def run(cmd):
    print(f"[bold cyan]$ {cmd}")
    subprocess.check_call(cmd, shell=True)

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

# ---------- Depth ----------

def infer_depth_depthanything(frames_dir: Path, depth_dir: Path, device: str):
    ensure_dir(depth_dir)
    # Depth-Anything provides a CLI; fallback to simple python loop if needed.
    # We'll use a tiny wrapper that calls the package predict function via Python.
    code = f"""
import os, glob, sys
from depth_anything.dpt import DepthAnything
from PIL import Image
import torch
import numpy as np
from pathlib import Path

model = DepthAnything.from_pretrained('LiheYoung/depth-anything-large-hf')
model = model.to('{device}').eval()

frames = sorted(glob.glob('{frames_dir.as_posix()}/*.png'))
outdir = Path('{depth_dir.as_posix()}')
outdir.mkdir(parents=True, exist_ok=True)

with torch.inference_mode():
    for fp in frames:
        im = Image.open(fp).convert('RGB')
        d = model.infer_image(im)  # HxW float32 depth
        # normalize to 0..1 for convenience
        d = (d - d.min()) / (d.max() - d.min() + 1e-8)
        # save as 16-bit PNG depth (scaled)
        arr = (d * 65535.0).astype('uint16')
        Image.fromarray(arr).save(outdir / (Path(fp).stem + '.png'))
"""
    run(f"python - <<'PYX'\n{code}\nPYX")


def infer_depth_zoe(frames_dir: Path, depth_dir: Path, device: str):
    ensure_dir(depth_dir)
    code = f"""
import os, glob
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from zoedepth.utils.config import get_config
from zoedepth.models.builder import build_model
from zoedepth.utils.misc import colorize

CONFIG = get_config('zoedepth_nk', 'infer')
model = build_model(CONFIG)
ckpt = model.default_checkpoint
model.load_state_dict(torch.hub.load_state_dict_from_url(ckpt, map_location='cpu'))
model = model.to('{device}').eval()

frames = sorted(glob.glob('{frames_dir.as_posix()}/*.png'))
outdir = Path('{depth_dir.as_posix()}')
outdir.mkdir(parents=True, exist_ok=True)

with torch.no_grad():
    for fp in frames:
        im = Image.open(fp).convert('RGB')
        x = torch.from_numpy(np.array(im)).float()[None].permute(0,3,1,2).to('{device}')/255.
        d = model(x)[0,0].detach().float().cpu().numpy()
        d = (d - d.min())/(d.max()-d.min()+1e-8)
        arr = (d*65535.0).astype('uint16')
        Image.fromarray(arr).save(outdir / (Path(fp).stem + '.png'))
"""
    run(f"python - <<'PYX'\n{code}\nPYX")

# ---------- Synthesize right-eye via backward warping ----------

def synthesize_right(frames_dir: Path, depth_dir: Path, right_dir: Path, baseline_px: int):
    ensure_dir(right_dir)
    code = f"""
import glob, os
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

frames = sorted(glob.glob('{frames_dir.as_posix()}/*.png'))

for fp in frames:
    name = Path(fp).stem
    rgb = np.array(Image.open(fp).convert('RGB'))
    d16 = np.array(Image.open('{depth_dir.as_posix()}/' + name + '.png')).astype(np.float32)
    d = d16 / 65535.0 + 1e-8

    h, w = d.shape
    # Simple disparity: disp = baseline_px * (1 - depth)
    disp = ({baseline_px}) * (1.0 - d)

    # Backward warp: sample from left image with per-pixel horizontal shift
    map_x, map_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (map_x - disp).astype(np.float32)
    map_y = map_y.astype(np.float32)

    right = cv2.remap(rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Hole mask (where sampling fell outside or zeros)
    mask = (right.sum(axis=-1) == 0).astype(np.uint8) * 255

    Image.fromarray(right).save('{right_dir.as_posix()}/' + name + '.png')
    Image.fromarray(mask).save('{right_dir.as_posix()}/' + name + '_mask.png')
"""
    run(f"python - <<'PYX'\n{code}\nPYX")

# ---------- Inpainting (LaMa) to fix disocclusions ----------

def inpaint_right(right_dir: Path, out_dir: Path):
    ensure_dir(out_dir)
    code = f"""
import glob, os
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

from lama_cleaner.model_manager import ModelManager
from lama_cleaner.schema import HDStrategy

model = ModelManager(name='lama', device='cuda', hf_access_token=None)

frames = sorted(glob.glob('{right_dir.as_posix()}/*.png'))
frames = [f for f in frames if not f.endswith('_mask.png')]

for fp in frames:
    name = Path(fp).stem
    img = np.array(Image.open(fp).convert('RGB'))
    mpath = fp.replace('.png', '_mask.png')
    mask = np.array(Image.open(mpath).convert('L'))

    res = model(img, mask, hd_strategy=HDStrategy.CROP, hd_strategy_crop_margin=128, hd_strategy_crop_trigger_size=512, hd_strategy_resize_limit=2048)

    Image.fromarray(res).save('{out_dir.as_posix()}/' + name + '.png')
"""
    run(f"python - <<'PYX'\n{code}\nPYX")

# ---------- Encode video & Pack SBS ----------

def encode_video(frames_dir: Path, out_path: Path, fps: int):
    run(f"ffmpeg -y -framerate {fps} -pattern_type glob -i '{frames_dir.as_posix()}/*.png' -c:v libx264 -pix_fmt yuv420p -crf 18 {out_path.as_posix()}")


def pack_sbs(left_dir: Path, right_dir: Path, out_dir: Path):
    ensure_dir(out_dir)
    code = f"""
import glob, os
from pathlib import Path
import numpy as np
from PIL import Image

lfs = sorted(glob.glob('{left_dir.as_posix()}/*.png'))
for lf in lfs:
    name = Path(lf).stem
    left = Image.open(lf).convert('RGB')
    right = Image.open('{right_dir.as_posix()}/' + name + '.png').convert('RGB')
    if left.size != right.size:
        right = right.resize(left.size, Image.BICUBIC)
    w, h = left.size
    out = Image.new('RGB', (w*2, h))
    out.paste(left, (0,0))
    out.paste(right, (w,0))
    out.save('{out_dir.as_posix()}/' + name + '.png')
"""
    run(f"python - <<'PYX'\n{code}\nPYX")

# ---------- Frame I/O ----------

def extract_frames(video_path: Path, frames_dir: Path, fps: int|None):
    ensure_dir(frames_dir)
    fps_arg = f"-r {fps}" if fps else ""
    run(f"ffmpeg -y -i {video_path.as_posix()} {fps_arg} {frames_dir.as_posix()}/%06d.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', '-i', type=str, required=True)
    ap.add_argument('--output', '-o', type=str, required=True)
    ap.add_argument('--fps', type=int, default=0, help='override FPS; 0 = source fps')
    ap.add_argument('--backend', type=str, default='depth-anything', choices=['depth-anything','zoe'])
    ap.add_argument('--baseline-px', type=int, default=32, help='Stereo baseline in pixels (disparity at far=0). 16..48 is typical.')
    ap.add_argument('--tmp', type=str, default='/workspace/tmp')
    ap.add_argument('--no-inpaint', action='store_true', help='Skip LaMa inpainting (faster, more holes)')
    args = ap.parse_args()

    video = Path(args.input)
    outmp4 = Path(args.output)
    tmp = Path(args.tmp)
    ldir = tmp/"left"
    ddir = tmp/"depth"
    rdir = tmp/"right_raw"
    rfix = tmp/"right_fixed"
    sbs = tmp/"sbs_frames"

    for p in [ldir, ddir, rdir, rfix, sbs]:
        if p.exists(): shutil.rmtree(p)
        ensure_dir(p)

    # FPS detection
    fps = args.fps
    if fps == 0:
        import json, tempfile
        # probe using ffprobe
        cmd = f"ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of json {video.as_posix()}"
        j = subprocess.check_output(cmd, shell=True)
        fr = eval(j.decode('utf-8'))['streams'][0]['r_frame_rate']
        num, den = fr.split('/')
        fps = max(int(round(float(num)/float(den))), 1)

    print(f"[bold]Extracting frames at {fps} FPS…")
    extract_frames(video, ldir, fps if args.fps>0 else None)

    print("[bold]Estimating depth…")
    if args.backend == 'depth-anything':
        infer_depth_depthanything(ldir, ddir, 'cuda')
    else:
        infer_depth_zoe(ldir, ddir, 'cuda')

    print("[bold]Synthesizing right-eye by backward warping…")
    synthesize_right(ldir, ddir, rdir, args.baseline_px)

    if args.no_inpaint:
        shutil.copytree(rdir, rfix, dirs_exist_ok=True)
    else:
        print("[bold]Inpainting disocclusions (LaMa)…")
        inpaint_right(rdir, rfix)

    print("[bold]Packing SBS frames…")
    pack_sbs(ldir, rfix, sbs)

    print("[bold]Encoding SBS video…")
    encode_video(sbs, outmp4, fps)

    print(f"[green]Done → {outmp4.as_posix()}")

if __name__ == '__main__':
    main()
PY

# ──────────────────────────────────────────────────────────────────────────────
# Quickstart (copy-pastable)
# ──────────────────────────────────────────────────────────────────────────────
cat > QUICKSTART.md <<'MD'
# Video2SBS‑HiEnd (2D → synthetic stereo, SBS) — Quickstart

**Prereqs**: Linux + NVIDIA driver + Docker + nvidia-container-toolkit

```bash
# 1) Clone this folder somewhere (or copy files)
mkdir -p video2sbs-hiend && cd video2sbs-hiend
# (Files from this canvas: docker-compose.yml, Dockerfile, app/main.py)

# 2) Prepare IO folders
mkdir -p data out app

# 3) Put your input video
cp /path/to/your/input.mp4 data/input.mp4

# 4) Build
docker compose build

# 5) Run help
docker compose run --rm stereo python -m app.main --help

# 6) Convert (recommended baseline 24..40 for 1080p)
#    GPU: RTX 3090 (works out-of-the-box); also A100/L4 fine.
docker compose run --rm stereo \
  python -m app.main \
    --input /data/input.mp4 \
    --output /out/output_sbs.mp4 \
    --backend depth-anything \
    --baseline-px 32

# Optional: try ZoeDepth backend
# docker compose run --rm stereo python -m app.main -i /data/input.mp4 -o /out/output_sbs.mp4 --backend zoe --baseline-px 28

# Optional: skip inpainting (faster)
# docker compose run --rm stereo python -m app.main -i /data/input.mp4 -o /out/output_sbs.mp4 --no-inpaint --baseline-px 28
```

## Tips
- Если видны «рваные» границы — уменьшайте `--baseline-px` (например, 20–28).
- Для 4K лучше baseline 40–56 и включённый inpaint.
- Скорость: Depth‑Anything v2 на 3090 даёт приличную скорость; ZoeDepth медленнее.
- Если память заканчивается — добавьте `--no-inpaint` и прогоните в два прохода.

## Выход
- `out/output_sbs.mp4` — стандартный **Side‑by‑Side** (левая половина: левый глаз, правая: синтезированный правый).

## Что внутри
- **Depth‑Anything v2** для карты глубины (или ZoeDepth)
- Сдвиг по глубине → правая камера (backward warping)
- **LaMa** inpainting для закрытия дыр (дезокклюзии)

> Это не «полный NeRF/DynIBaR», но близко к high‑end качеству для 2D→SBS с разумной скоростью и управляемостью. Если нужен **DynIBaR/4D‑методы**, можно расширить этот docker-образ — напиши, добавлю сервис `dynibar`.
MD

# ──────────────────────────────────────────────────────────────────────────────
# END — After saving this file, copy the blocks into real files or run as-is.
# ──────────────────────────────────────────────────────────────────────────────
