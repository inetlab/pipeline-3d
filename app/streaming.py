"""
Streaming pipeline for processing long videos without storing all intermediate frames.

Key optimizations:
- Stream frames directly from ffmpeg via pipe
- Process in chunks to control memory usage
- Pipe SBS output directly to ffmpeg (no disk I/O for final frames)
- Only save depth maps to disk (needed for optional inpainting)
"""

import subprocess
import numpy as np
from pathlib import Path
from typing import Iterator, Tuple
import torch
from PIL import Image
from tqdm import tqdm


def stream_frames_from_video(video_path: Path, chunk_size: int = 200) -> Iterator[Tuple[int, np.ndarray]]:
    """
    Stream frames from video using ffmpeg pipe.

    Args:
        video_path: Path to input video
        chunk_size: Number of frames to yield per chunk

    Yields:
        (frame_index, frame_array) tuples in chunks
    """
    # Get video info
    probe_cmd = [
        'ffprobe', '-v', 'error',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,nb_frames,r_frame_rate',
        '-of', 'json',
        str(video_path)
    ]

    import json
    probe_result = subprocess.check_output(probe_cmd)
    info = json.loads(probe_result)['streams'][0]

    width = int(info['width'])
    height = int(info['height'])

    # Try to get frame count (not always available)
    try:
        total_frames = int(info['nb_frames'])
    except (KeyError, ValueError):
        total_frames = None

    # Start ffmpeg pipe
    cmd = [
        'ffmpeg', '-i', str(video_path),
        '-f', 'rawvideo',
        '-pix_fmt', 'rgb24',
        '-'
    ]

    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    frame_idx = 0
    chunk = []
    frame_size = width * height * 3

    try:
        while True:
            raw_frame = process.stdout.read(frame_size)
            if len(raw_frame) != frame_size:
                break  # End of video

            # Convert to numpy array
            frame = np.frombuffer(raw_frame, dtype=np.uint8).reshape((height, width, 3))
            chunk.append((frame_idx, frame))
            frame_idx += 1

            # Yield chunk when full
            if len(chunk) >= chunk_size:
                yield chunk
                chunk = []

        # Yield remaining frames
        if chunk:
            yield chunk

    finally:
        process.stdout.close()
        process.wait()


def stream_process_to_ffmpeg(
    video_path: Path,
    output_path: Path,
    depth_dir: Path,
    baseline_px: int,
    chunk_size: int,
    device: str,
    batch_size: int,
    infer_res: int,
    fps: int
):
    """
    Stream-process video and pipe SBS output directly to ffmpeg.

    This avoids storing intermediate frames (left, right, sbs) on disk.
    Only depth maps are saved for optional inpainting.

    Args:
        video_path: Input video file
        output_path: Output SBS video file
        depth_dir: Directory to save depth maps
        baseline_px: Stereo baseline in pixels
        chunk_size: Frames per processing chunk
        device: 'cuda' or 'cpu'
        batch_size: Batch size for depth inference
        infer_res: Inference resolution
        fps: Output video FPS
    """
    from depth_anything_v2.dpt import DepthAnythingV2
    import cv2

    depth_dir.mkdir(parents=True, exist_ok=True)

    # Load depth model
    print("Loading Depth-Anything-V2 model...")
    model_configs = {
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
    }
    model = DepthAnythingV2(**model_configs['vitl'])
    model.load_state_dict(torch.hub.load_state_dict_from_url(
        'https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth',
        map_location='cpu'
    ))
    model = model.to(device).eval()

    # Get first frame to determine dimensions
    first_chunk = next(stream_frames_from_video(video_path, chunk_size=1))
    _, first_frame = first_chunk[0]
    orig_h, orig_w = first_frame.shape[:2]

    # Calculate inference resolution
    aspect = orig_w / orig_h
    if aspect > 1:
        infer_w = infer_res
        infer_h = int(infer_res / aspect)
    else:
        infer_h = infer_res
        infer_w = int(infer_res * aspect)

    # Round to nearest multiple of 14 (ViT patch size)
    infer_h = ((infer_h + 6) // 14) * 14
    infer_w = ((infer_w + 6) // 14) * 14

    print(f"Original: {orig_w}x{orig_h}, Inference: {infer_w}x{infer_h}")
    print(f"Output SBS: {orig_w*2}x{orig_h}")

    # Start ffmpeg process for output (accept raw SBS frames via pipe)
    ffmpeg_cmd = [
        'ffmpeg', '-y',
        '-f', 'rawvideo',
        '-pix_fmt', 'rgb24',
        '-s', f'{orig_w*2}x{orig_h}',
        '-r', str(fps),
        '-i', '-',  # Read from stdin
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-crf', '18',
        str(output_path)
    ]

    ffmpeg_process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    try:
        # Process video in chunks
        for chunk in tqdm(stream_frames_from_video(video_path, chunk_size), desc="Processing chunks"):
            # Extract frames from chunk
            frame_indices = [idx for idx, _ in chunk]
            frames = [frame for _, frame in chunk]

            # Step 1: Depth estimation
            depth_maps = []

            with torch.inference_mode():
                for i in range(0, len(frames), batch_size):
                    batch_frames = frames[i:i + batch_size]

                    # Resize and convert to tensor
                    batch_tensors = []
                    for frame in batch_frames:
                        frame_pil = Image.fromarray(frame)
                        frame_resized = frame_pil.resize((infer_w, infer_h), Image.BILINEAR)
                        frame_np = np.array(frame_resized).astype(np.float32) / 255.0
                        frame_tensor = torch.from_numpy(frame_np).permute(2, 0, 1)
                        batch_tensors.append(frame_tensor)

                    batch_tensor = torch.stack(batch_tensors).to(device)

                    # Inference with FP16
                    with torch.amp.autocast('cuda'):
                        depth_batch = model(batch_tensor)

                    # Upscale to original resolution
                    depth_batch = depth_batch.unsqueeze(1)  # [B, 1, H, W]
                    depth_batch = torch.nn.functional.interpolate(
                        depth_batch,
                        size=(orig_h, orig_w),
                        mode='bilinear',
                        align_corners=False
                    )

                    # Normalize each depth map
                    for j, depth in enumerate(depth_batch):
                        d = depth[0]  # [H, W]
                        d_min = d.min()
                        d_max = d.max()
                        d = (d - d_min) / (d_max - d_min + 1e-8)
                        depth_maps.append(d.cpu())

            # Step 2: Save depth maps
            for idx, depth in zip(frame_indices, depth_maps):
                depth_np = depth.numpy()
                depth_np = np.clip(depth_np, 0.0, 1.0)  # Clamp to [0, 1]
                depth_arr = (depth_np * 65535.0).astype('uint16')
                Image.fromarray(depth_arr).save(depth_dir / f'{idx:06d}.png', compress_level=1)

            # Step 3: Synthesize right-eye views (in memory)
            for frame, depth in zip(frames, depth_maps):
                depth_np = depth.numpy().astype(np.float32) + 1e-8

                # Backward warp
                h, w = depth_np.shape
                disp = baseline_px * (1.0 - depth_np)

                map_x, map_y = np.meshgrid(np.arange(w), np.arange(h))
                map_x = (map_x - disp).astype(np.float32)
                map_y = map_y.astype(np.float32)

                right = cv2.remap(frame, map_x, map_y,
                                 interpolation=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=0)

                # Step 4: Create SBS frame (numpy concatenation)
                sbs = np.concatenate([frame, right], axis=1)

                # Step 5: Pipe to ffmpeg
                ffmpeg_process.stdin.write(sbs.tobytes())

        # Close ffmpeg stdin to signal end of input
        ffmpeg_process.stdin.close()
        ffmpeg_process.wait()

        if ffmpeg_process.returncode != 0:
            raise RuntimeError(f"ffmpeg failed with return code {ffmpeg_process.returncode}")

        print(f"\n✓ Streaming pipeline completed successfully!")
        print(f"Output: {output_path}")
        print(f"Depth maps saved to: {depth_dir}")

    except Exception as e:
        ffmpeg_process.kill()
        raise e
    finally:
        if ffmpeg_process.poll() is None:
            ffmpeg_process.terminate()
            ffmpeg_process.wait()
