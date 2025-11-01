import glob
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm

def synthesize_right_eye(frames_dir: Path, depth_dir: Path, right_dir: Path, baseline_px: int):
    """Synthesize right-eye view via backward warping"""
    right_dir.mkdir(parents=True, exist_ok=True)

    frames = sorted(glob.glob(str(frames_dir / '*.png')))
    print(f"Synthesizing {len(frames)} right-eye frames (baseline={baseline_px}px)")

    for fp in tqdm(frames, desc="Right-eye synthesis"):
        name = Path(fp).stem
        rgb = np.array(Image.open(fp).convert('RGB'))
        d16 = np.array(Image.open(depth_dir / f'{name}.png')).astype(np.float32)
        d = d16 / 65535.0 + 1e-8

        h, w = d.shape
        # Disparity: baseline_px * (1 - depth)
        disp = baseline_px * (1.0 - d)

        # Backward warp
        map_x, map_y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (map_x - disp).astype(np.float32)
        map_y = map_y.astype(np.float32)

        right = cv2.remap(rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # Hole mask
        mask = (right.sum(axis=-1) == 0).astype(np.uint8) * 255

        Image.fromarray(right).save(right_dir / f'{name}.png')
        Image.fromarray(mask).save(right_dir / f'{name}_mask.png')


def pack_sbs(left_dir: Path, right_dir: Path, out_dir: Path):
    """Pack left/right frames into side-by-side format"""
    out_dir.mkdir(parents=True, exist_ok=True)

    left_frames = sorted(glob.glob(str(left_dir / '*.png')))
    print(f"Packing {len(left_frames)} SBS frames")

    for lf in tqdm(left_frames, desc="Packing SBS"):
        name = Path(lf).stem
        left = Image.open(lf).convert('RGB')
        right = Image.open(right_dir / f'{name}.png').convert('RGB')

        if left.size != right.size:
            right = right.resize(left.size, Image.BICUBIC)

        w, h = left.size
        out = Image.new('RGB', (w * 2, h))
        out.paste(left, (0, 0))
        out.paste(right, (w, 0))
        out.save(out_dir / f'{name}.png')
