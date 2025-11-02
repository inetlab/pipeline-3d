import glob
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm

def synthesize_right_eye(frames_dir: Path, depth_dir: Path, right_dir: Path, baseline_px: int):
    """Synthesize right-eye view via backward warping with parallel processing"""
    right_dir.mkdir(parents=True, exist_ok=True)

    frames = sorted(glob.glob(str(frames_dir / '*.png')))
    print(f"Synthesizing {len(frames)} right-eye frames (baseline={baseline_px}px)")

    # Step 1: Preload all RGB frames and depth maps into RAM
    print("Preloading RGB frames and depth maps into RAM...")

    def load_frame_and_depth(fp):
        """Load RGB and depth map from disk"""
        name = Path(fp).stem
        rgb = np.array(Image.open(fp).convert('RGB'))
        d16 = np.array(Image.open(depth_dir / f'{name}.png')).astype(np.float32)
        d = d16 / 65535.0 + 1e-8
        return (name, rgb, d)

    # Parallel loading (I/O bound, threads are fine)
    with ThreadPoolExecutor(max_workers=16) as executor:
        preloaded_data = list(tqdm(
            executor.map(load_frame_and_depth, frames),
            total=len(frames),
            desc="Loading frames+depth"
        ))

    print(f"Loaded {len(preloaded_data)} frames into RAM")

    # Step 2: Process all frames (compute right-eye views)
    print("Computing right-eye views...")
    results = []

    def process_frame(item):
        """Compute right-eye view via backward warping"""
        name, rgb, d = item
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

        return (name, right, mask)

    # Parallel processing (CPU-bound cv2.remap, threads OK due to C++ backend)
    with ThreadPoolExecutor(max_workers=16) as executor:
        results = list(tqdm(
            executor.map(process_frame, preloaded_data),
            total=len(preloaded_data),
            desc="Right-eye synthesis"
        ))

    # Step 3: Save all results to disk
    print("Saving right-eye frames and masks to disk...")

    def save_result(item):
        """Save right-eye frame and mask"""
        name, right, mask = item
        Image.fromarray(right).save(right_dir / f'{name}.png', compress_level=1)
        Image.fromarray(mask).save(right_dir / f'{name}_mask.png', compress_level=1)

    # Parallel saving (I/O bound)
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(tqdm(
            executor.map(save_result, results),
            total=len(results),
            desc="Saving frames"
        ))


def pack_sbs(left_dir: Path, right_dir: Path, out_dir: Path):
    """Pack left/right frames into side-by-side format with optimized parallel processing"""
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)

    left_frames = sorted(glob.glob(str(left_dir / '*.png')))
    print(f"Packing {len(left_frames)} SBS frames")

    # Step 1: Load all frames in parallel
    print("Loading left and right frames into RAM...")

    def load_pair(lf):
        """Load left and right frames"""
        name = Path(lf).stem
        left = np.array(Image.open(lf).convert('RGB'))
        right = np.array(Image.open(right_dir / f'{name}.png').convert('RGB'))

        # Resize right if needed
        if left.shape != right.shape:
            right_img = Image.fromarray(right)
            right_img = right_img.resize((left.shape[1], left.shape[0]), Image.BICUBIC)
            right = np.array(right_img)

        return (name, left, right)

    with ThreadPoolExecutor(max_workers=16) as executor:
        loaded_frames = list(tqdm(
            executor.map(load_pair, left_frames),
            total=len(left_frames),
            desc="Loading frames"
        ))

    # Step 2: Pack frames using numpy (fast)
    print("Packing SBS frames...")
    packed_frames = []

    for name, left, right in tqdm(loaded_frames, desc="Packing"):
        # Use numpy concatenation (much faster than PIL paste)
        sbs = np.concatenate([left, right], axis=1)
        packed_frames.append((name, sbs))

    # Step 3: Save all frames in parallel
    print("Saving SBS frames...")

    def save_sbs(item):
        """Save SBS frame"""
        name, sbs = item
        Image.fromarray(sbs).save(out_dir / f'{name}.png', compress_level=1)

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(tqdm(
            executor.map(save_sbs, packed_frames),
            total=len(packed_frames),
            desc="Saving SBS"
        ))
