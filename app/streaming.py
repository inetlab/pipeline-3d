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
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import queue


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

    # Start ffmpeg pipe (redirect stderr to avoid blocking)
    cmd = [
        'ffmpeg', '-i', str(video_path),
        '-f', 'rawvideo',
        '-pix_fmt', 'rgb24',
        '-'
    ]

    # Use DEVNULL for stderr to prevent buffer blocking
    with open('/dev/null', 'w') as devnull:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=devnull)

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
    import json

    depth_dir.mkdir(parents=True, exist_ok=True)

    # Get video info first
    probe_cmd = [
        'ffprobe', '-v', 'error',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,nb_frames',
        '-of', 'json',
        str(video_path)
    ]
    probe_result = subprocess.check_output(probe_cmd)
    info = json.loads(probe_result)['streams'][0]

    orig_w = int(info['width'])
    orig_h = int(info['height'])

    # Try to get total frames for progress bar
    try:
        total_frames = int(info['nb_frames'])
        total_chunks = (total_frames + chunk_size - 1) // chunk_size
    except (KeyError, ValueError):
        total_frames = None
        total_chunks = None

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
    if total_frames:
        print(f"Total frames: {total_frames}, Chunks: {total_chunks}")

    # Pre-compute base meshgrid (reused for all frames - major optimization!)
    print("Pre-computing base meshgrid...")
    base_map_x, base_map_y = np.meshgrid(np.arange(orig_w, dtype=np.float32),
                                         np.arange(orig_h, dtype=np.float32))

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

    # Thread to consume stderr to prevent blocking
    def consume_stderr(process):
        for line in iter(process.stderr.readline, b''):
            pass  # Discard stderr output
        process.stderr.close()

    ffmpeg_process = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=10**8)
    stderr_thread = threading.Thread(target=consume_stderr, args=(ffmpeg_process,), daemon=True)
    stderr_thread.start()

    chunk_idx = 0
    total_frames_processed = 0

    # Async depth map saving queue
    depth_save_queue = queue.Queue(maxsize=100)
    depth_saver_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="depth_saver")

    def depth_saver_worker():
        """Background thread to save depth maps asynchronously"""
        while True:
            item = depth_save_queue.get()
            if item is None:  # Poison pill to stop
                break
            idx, depth_arr = item
            Image.fromarray(depth_arr).save(depth_dir / f'{idx:06d}.png', compress_level=1)
            depth_save_queue.task_done()

    # Start depth saver threads
    depth_saver_threads = []
    for _ in range(4):
        t = threading.Thread(target=depth_saver_worker, daemon=True)
        t.start()
        depth_saver_threads.append(t)

    # cv2.remap thread pool
    remap_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="remap")

    try:
        # Process video in chunks
        for chunk in tqdm(stream_frames_from_video(video_path, chunk_size),
                         desc="Processing chunks",
                         total=total_chunks,
                         unit="chunk"):
            chunk_start_frame = chunk[0][0] if chunk else -1
            chunk_end_frame = chunk[-1][0] if chunk else -1
            print(f"\n[CHUNK {chunk_idx}] Processing frames {chunk_start_frame}-{chunk_end_frame} ({len(chunk)} frames)", flush=True)

            # Process frames in batches within the chunk
            with torch.inference_mode():
                for i in range(0, len(chunk), batch_size):
                    batch = chunk[i:i + batch_size]
                    frame_indices = [idx for idx, _ in batch]
                    frames = [frame for _, frame in batch]

                    batch_start = frame_indices[0]
                    batch_end = frame_indices[-1]
                    print(f"  [BATCH] Frames {batch_start}-{batch_end} ({len(batch)} frames)", flush=True)

                    # Step 1: Depth estimation for batch
                    print(f"    [DEPTH] Estimating depth...", flush=True)
                    # Resize and convert to tensor
                    batch_tensors = []
                    for frame in frames:
                        frame_pil = Image.fromarray(frame)
                        frame_resized = frame_pil.resize((infer_w, infer_h), Image.BILINEAR)
                        frame_np = np.array(frame_resized).astype(np.float32) / 255.0
                        frame_tensor = torch.from_numpy(frame_np).permute(2, 0, 1)
                        batch_tensors.append(frame_tensor)

                    batch_tensor = torch.stack(batch_tensors).to(device)

                    # Inference with FP16
                    with torch.amp.autocast('cuda'):
                        depth_batch = model(batch_tensor)

                    print(f"    [DEPTH] Done", flush=True)

                    # Upscale to original resolution
                    print(f"    [UPSCALE] Upscaling depth to {orig_w}x{orig_h}...", flush=True)
                    depth_batch = depth_batch.unsqueeze(1)  # [B, 1, H, W]
                    depth_batch = torch.nn.functional.interpolate(
                        depth_batch,
                        size=(orig_h, orig_w),
                        mode='bilinear',
                        align_corners=False
                    )

                    # Process each frame in the batch immediately
                    print(f"    [SYNTH] Synthesizing and piping {len(batch)} frames...", flush=True)

                    # Prepare remap tasks for parallel execution
                    def process_single_frame(j, idx, frame, depth_tensor):
                        """Process single frame: normalize, save depth async, remap"""
                        # Step 2: Normalize depth map
                        d_min = depth_tensor.min()
                        d_max = depth_tensor.max()

                        # Handle edge case where depth is constant
                        if d_max - d_min < 1e-8:
                            depth_normalized = torch.zeros_like(depth_tensor)
                        else:
                            depth_normalized = (depth_tensor - d_min) / (d_max - d_min)

                        # Convert to numpy
                        depth_np = depth_normalized.cpu().numpy()
                        # Replace any NaN/Inf with 0
                        depth_np = np.nan_to_num(depth_np, nan=0.0, posinf=1.0, neginf=0.0)
                        depth_np = np.clip(depth_np, 0.0, 1.0)

                        # Save depth map asynchronously (non-blocking)
                        depth_arr = (depth_np * 65535.0).astype('uint16')
                        depth_save_queue.put((idx, depth_arr))

                        # Step 3: Synthesize right-eye view
                        depth_np = depth_np.astype(np.float32) + 1e-8
                        disp = baseline_px * (1.0 - depth_np)

                        # Use pre-computed base_map_x/y - just subtract displacement!
                        map_x = base_map_x - disp
                        map_y = base_map_y  # No change in y

                        right = cv2.remap(frame, map_x, map_y,
                                         interpolation=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT,
                                         borderValue=0)

                        # Step 4: Create SBS frame
                        sbs = np.concatenate([frame, right], axis=1)

                        return idx, sbs

                    # Parallel remap execution
                    remap_futures = []
                    for j, (idx, frame) in enumerate(zip(frame_indices, frames)):
                        depth_tensor = depth_batch[j, 0]  # [H, W]
                        future = remap_executor.submit(process_single_frame, j, idx, frame, depth_tensor)
                        remap_futures.append(future)

                    # Collect results and pipe to ffmpeg (must be in order!)
                    for future in remap_futures:
                        idx, sbs = future.result()
                        ffmpeg_process.stdin.write(sbs.tobytes())
                        total_frames_processed += 1

                    print(f"    [SYNTH] Done, piped {len(batch)} frames", flush=True)

                    # Clear batch tensors
                    del batch_tensor, batch_tensors, depth_batch, frames

            # Flush stdin after each chunk to prevent buffering issues
            print(f"[CHUNK {chunk_idx}] Flushing ffmpeg stdin...", flush=True)
            ffmpeg_process.stdin.flush()
            print(f"[CHUNK {chunk_idx}] Done, total frames processed: {total_frames_processed}", flush=True)

            # Clear GPU cache after each chunk
            if device == 'cuda':
                torch.cuda.empty_cache()

            chunk_idx += 1

        # Wait for depth savers to finish
        print(f"\n[FINALIZE] Waiting for depth map saving to complete...", flush=True)
        depth_save_queue.join()  # Wait for all depth saves to complete

        # Stop depth saver threads
        for _ in range(4):
            depth_save_queue.put(None)  # Poison pill
        for t in depth_saver_threads:
            t.join()

        # Shutdown executors
        remap_executor.shutdown(wait=True)
        depth_saver_executor.shutdown(wait=True)

        # Close ffmpeg stdin to signal end of input
        print(f"[FINALIZE] Closing ffmpeg stdin...", flush=True)
        ffmpeg_process.stdin.close()
        print(f"[FINALIZE] Waiting for ffmpeg to finish encoding...", flush=True)
        ffmpeg_process.wait()

        if ffmpeg_process.returncode != 0:
            raise RuntimeError(f"ffmpeg failed with return code {ffmpeg_process.returncode}")

        print(f"\n✓ Streaming pipeline completed successfully!")
        print(f"Output: {output_path}")
        print(f"Depth maps saved to: {depth_dir}")
        print(f"Total frames processed: {total_frames_processed}")

    except BrokenPipeError as e:
        # Cleanup on error
        remap_executor.shutdown(wait=False, cancel_futures=True)
        depth_saver_executor.shutdown(wait=False, cancel_futures=True)
        ffmpeg_process.kill()
        raise RuntimeError(f"ffmpeg process crashed (BrokenPipe)") from e
    except Exception as e:
        # Cleanup on error
        remap_executor.shutdown(wait=False, cancel_futures=True)
        depth_saver_executor.shutdown(wait=False, cancel_futures=True)
        ffmpeg_process.kill()
        raise
    finally:
        if ffmpeg_process.poll() is None:
            ffmpeg_process.terminate()
            ffmpeg_process.wait()
