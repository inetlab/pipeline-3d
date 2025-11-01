import glob
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

def infer_depth_depthanything_batch(frames_dir: Path, depth_dir: Path, device: str = 'cuda', batch_size: int = 8, infer_res: int = 1024):
    """Optimized depth estimation with TRUE batching + FP16 + resolution downscaling"""
    from depth_anything_v2.dpt import DepthAnythingV2
    import torch.nn.functional as F

    depth_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
    }

    print("Loading Depth-Anything-V2 model...")
    model = DepthAnythingV2(**model_configs['vitl'])
    model.load_state_dict(torch.hub.load_state_dict_from_url(
        'https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth',
        map_location='cpu'
    ))
    model = model.to(device).eval()

    # Get all frames
    frames = sorted(glob.glob(str(frames_dir / '*.png')))
    print(f"Processing {len(frames)} frames with batch_size={batch_size}")

    # Get input size from first frame
    first_im = np.array(Image.open(frames[0]).convert('RGB'))
    orig_h, orig_w = first_im.shape[:2]

    # Downscale to infer_res for faster inference
    aspect = orig_w / orig_h
    if aspect > 1:
        # Landscape
        infer_w = infer_res
        infer_h = int(infer_res / aspect)
    else:
        # Portrait
        infer_h = infer_res
        infer_w = int(infer_res * aspect)

    # Round to nearest multiple of 14
    infer_h = ((infer_h + 6) // 14) * 14
    infer_w = ((infer_w + 6) // 14) * 14

    print(f"Original: {orig_w}x{orig_h}, Inference: {infer_w}x{infer_h} (downscaled for speed)")

    # Preload ALL images into RAM with parallel CPU resize
    print("Preloading and resizing all images in RAM (parallel CPU)...")

    def load_and_resize_image(fp):
        """Load + resize on CPU (PIL is fast with threads)"""
        im = Image.open(fp).convert('RGB')
        im = im.resize((infer_w, infer_h), Image.BILINEAR)
        im = np.array(im).astype(np.float32) / 255.0  # Normalize to [0, 1]
        # Convert to torch tensor: [H, W, 3] -> [3, H, W]
        im_tensor = torch.from_numpy(im).permute(2, 0, 1)
        return im_tensor

    # Load + resize in parallel (I/O + CPU-bound, ThreadPoolExecutor is fine due to PIL C backend)
    with ThreadPoolExecutor(max_workers=16) as executor:
        preloaded_images = list(tqdm(
            executor.map(load_and_resize_image, frames),
            total=len(frames),
            desc="Loading+resizing images"
        ))

    print(f"Loaded {len(preloaded_images)} images into RAM")

    # Store depth maps in memory during inference
    depth_results = []

    with torch.inference_mode():
        for i in tqdm(range(0, len(frames), batch_size), desc="Depth estimation"):
            iter_start = time.time()
            batch_frames = frames[i:i + batch_size]

            # Get batch from preloaded images
            load_start = time.time()
            batch_images = preloaded_images[i:i + batch_size]

            batch_tensor = torch.stack(batch_images).to(device)  # [B, 3, H, W]
            load_time = time.time() - load_start

            # Debug: print actual tensor size and timings
            if i == 0:
                print(f"DEBUG: batch_tensor.shape = {batch_tensor.shape}, dtype = {batch_tensor.dtype}, device = {batch_tensor.device}")
                print(f"DEBUG: Load time = {load_time:.3f}s")

            # Forward pass with FP16 autocast for 2x speedup
            infer_start = time.time()
            with torch.cuda.amp.autocast():
                depth_batch = model(batch_tensor)  # [B, H, W]
            torch.cuda.synchronize()
            infer_time = time.time() - infer_start

            # Store depth maps in memory (no saving yet)
            for fp, depth in zip(batch_frames, depth_batch):
                depth_results.append((fp, depth.float().cpu()))

            if i == 0:
                print(f"DEBUG: Infer time = {infer_time:.3f}s, Total = {time.time() - iter_start:.3f}s")

    # Now save all depth maps with GPU-accelerated upscaling
    print("Upscaling depth maps on GPU...")
    upscale_batch_size = 16  # Process 16 depth maps at once
    upscaled_results = []

    for i in tqdm(range(0, len(depth_results), upscale_batch_size), desc="GPU upscale"):
        batch_items = depth_results[i:i + upscale_batch_size]
        # Stack depth maps: [B, H, W]
        batch_depth = torch.stack([depth for _, depth in batch_items])
        # Add channel dimension: [B, 1, H, W]
        batch_depth = batch_depth.unsqueeze(1).to(device)

        # Upscale to original resolution on GPU
        batch_upscaled = torch.nn.functional.interpolate(
            batch_depth,
            size=(orig_h, orig_w),
            mode='bilinear',
            align_corners=False
        )

        # Normalize each depth map individually: [B, 1, H, W]
        for j, (fp, _) in enumerate(batch_items):
            d = batch_upscaled[j, 0]  # [H, W]
            # Normalize to 0..1
            d_min = d.min()
            d_max = d.max()
            d = (d - d_min) / (d_max - d_min + 1e-8)
            upscaled_results.append((fp, d.cpu()))

    # Save to disk with parallel processing + fast compression
    print("Saving depth maps to disk (parallel)...")

    def save_depth_map(item):
        """Save single depth map with minimal compression"""
        fp, d = item
        arr = (d.numpy() * 65535.0).astype('uint16')
        # compress_level=1 for faster writing (0=none, 9=max)
        Image.fromarray(arr).save(depth_dir / (Path(fp).stem + '.png'), compress_level=1)

    # Save in parallel (I/O bound, threads are fine)
    with ThreadPoolExecutor(max_workers=8) as executor:
        list(tqdm(
            executor.map(save_depth_map, upscaled_results),
            total=len(upscaled_results),
            desc="Saving depth maps"
        ))


def infer_depth_zoe_batch(frames_dir: Path, depth_dir: Path, device: str = 'cuda', batch_size: int = 8):
    """ZoeDepth with batching"""
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / 'thirdparty' / 'ZoeDepth'))

    from zoedepth.utils.config import get_config
    from zoedepth.models.builder import build_model

    depth_dir.mkdir(parents=True, exist_ok=True)

    print("Loading ZoeDepth model...")
    CONFIG = get_config('zoedepth_nk', 'infer')
    model = build_model(CONFIG)
    ckpt = model.default_checkpoint
    model.load_state_dict(torch.hub.load_state_dict_from_url(ckpt, map_location='cpu'))
    model = model.to(device).eval()

    frames = sorted(glob.glob(str(frames_dir / '*.png')))
    print(f"Processing {len(frames)} frames with batch_size={batch_size}")

    with torch.no_grad():
        for i in tqdm(range(0, len(frames), batch_size), desc="Depth estimation (ZoeDepth)"):
            batch_frames = frames[i:i + batch_size]

            for fp in batch_frames:
                im = Image.open(fp).convert('RGB')
                x = torch.from_numpy(np.array(im)).float()[None].permute(0, 3, 1, 2).to(device) / 255.
                d = model(x)[0, 0].detach().float().cpu().numpy()
                d = (d - d.min()) / (d.max() - d.min() + 1e-8)
                arr = (d * 65535.0).astype('uint16')
                Image.fromarray(arr).save(depth_dir / (Path(fp).stem + '.png'))
