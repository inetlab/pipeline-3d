import os, sys, argparse, subprocess, shutil
from pathlib import Path
from typing import Literal
from rich import print
from rich.console import Console

console = Console()

# ---------- Utils ----------
def run(cmd, desc=None):
    if desc:
        console.log(f"[bold cyan]{desc}")
    print(f"[dim]$ {cmd}[/dim]")
    subprocess.check_call(cmd, shell=True)

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

# ---------- Frame I/O ----------
def extract_frames(video_path: Path, frames_dir: Path, fps: int|None):
    ensure_dir(frames_dir)
    fps_arg = f"-r {fps}" if fps else ""
    run(f"ffmpeg -y -i {video_path.as_posix()} {fps_arg} {frames_dir.as_posix()}/%06d.png",
        f"Extracting frames ({fps or 'source'} FPS)")

def encode_video(frames_dir: Path, out_path: Path, fps: int):
    run(f"ffmpeg -y -framerate {fps} -pattern_type glob -i '{frames_dir.as_posix()}/*.png' "
        f"-c:v libx264 -pix_fmt yuv420p -crf 18 {out_path.as_posix()}",
        f"Encoding video at {fps} FPS")

def get_video_fps(video_path: Path) -> int:
    """Detect video FPS using ffprobe"""
    import json
    cmd = f"ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of json {video_path.as_posix()}"
    j = subprocess.check_output(cmd, shell=True)
    fr = eval(j.decode('utf-8'))['streams'][0]['r_frame_rate']
    num, den = fr.split('/')
    return max(int(round(float(num)/float(den))), 1)

# ---------- Main Pipeline ----------
def main():
    ap = argparse.ArgumentParser(description="2D to 3D Stereo Video Conversion")
    ap.add_argument('--input', '-i', type=str, required=True, help='Input video file')
    ap.add_argument('--output', '-o', type=str, required=True, help='Output SBS video file')
    ap.add_argument('--fps', type=int, default=0, help='Override FPS; 0 = source fps')
    ap.add_argument('--backend', type=str, default='depth-anything', choices=['depth-anything','zoe'],
                    help='Depth estimation backend')
    ap.add_argument('--baseline-px', type=int, default=32,
                    help='Stereo baseline in pixels (disparity at far=0). 16..48 typical')
    ap.add_argument('--batch-size', type=int, default=8,
                    help='Batch size for depth estimation (higher = faster but more VRAM)')
    ap.add_argument('--infer-res', type=int, default=1024,
                    help='Inference resolution (images downscaled for speed, depth upscaled back)')
    ap.add_argument('--tmp', type=str, default='tmp', help='Temporary directory')
    ap.add_argument('--no-inpaint', action='store_true', help='Skip LaMa inpainting (faster, more holes)')
    ap.add_argument('--device', type=str, default='cuda', help='Device: cuda or cpu')
    ap.add_argument('--streaming', action='store_true',
                    help='Streaming mode: pipe output to ffmpeg, only save depth maps (saves ~5x disk space)')
    ap.add_argument('--chunk-size', type=int, default=50,
                    help='Chunk size for streaming mode (frames per chunk, lower = less RAM)')
    args = ap.parse_args()

    video = Path(args.input)
    outmp4 = Path(args.output)
    tmp = Path(args.tmp)

    # Setup directories
    ldir = tmp / "left"
    ddir = tmp / "depth"
    rdir = tmp / "right_raw"
    rfix = tmp / "right_fixed"
    sbs = tmp / "sbs_frames"

    console.rule("[bold blue]2D → 3D Stereo Pipeline")
    console.print(f"Input: {video}")
    console.print(f"Output: {outmp4}")
    console.print(f"Backend: {args.backend}, Batch: {args.batch_size}, Infer res: {args.infer_res}, Baseline: {args.baseline_px}px")

    # Detect FPS
    fps = args.fps if args.fps > 0 else get_video_fps(video)
    console.print(f"FPS: {fps}")

    # Streaming mode: pipe directly to ffmpeg, minimal disk usage
    if args.streaming:
        console.print(f"[bold cyan]Streaming mode enabled (chunk_size={args.chunk_size})")
        console.print(f"[dim]Disk usage: ~3.4GB (only depth maps), RAM: fixed by chunk size")

        # Only need depth directory
        ensure_dir(ddir)
        if ddir.exists():
            shutil.rmtree(ddir)
        ensure_dir(ddir)

        from app.streaming import stream_process_to_ffmpeg

        stream_process_to_ffmpeg(
            video_path=video,
            output_path=outmp4,
            depth_dir=ddir,
            baseline_px=args.baseline_px,
            chunk_size=args.chunk_size,
            device=args.device,
            batch_size=args.batch_size,
            infer_res=args.infer_res,
            fps=fps
        )

        console.rule("[bold green]✓ Done!")
        console.print(f"[green]Output: {outmp4.absolute()}")
        console.print(f"[dim]Depth maps saved to: {ddir.absolute()}")
        return

    # Classic mode: save all intermediate frames
    console.print(f"[bold yellow]Classic mode (saving intermediate frames)")
    console.print(f"[dim]Disk usage: ~18GB for 843 frames")

    # Clean temp directories
    for p in [ldir, ddir, rdir, rfix, sbs]:
        if p.exists():
            shutil.rmtree(p)
        ensure_dir(p)

    # Step 1: Extract frames
    console.rule("[bold]Step 1/5: Extract Frames")
    extract_frames(video, ldir, fps if args.fps > 0 else None)

    # Step 2: Depth estimation
    console.rule("[bold]Step 2/5: Depth Estimation")
    from app.depth import infer_depth_depthanything_batch, infer_depth_zoe_batch

    if args.backend == 'depth-anything':
        infer_depth_depthanything_batch(ldir, ddir, args.device, args.batch_size, args.infer_res)
    else:
        infer_depth_zoe_batch(ldir, ddir, args.device, args.batch_size)

    # Step 3: Synthesize right eye
    console.rule("[bold]Step 3/5: Synthesize Right Eye")
    from app.stereo import synthesize_right_eye
    synthesize_right_eye(ldir, ddir, rdir, args.baseline_px)

    # Step 4: Inpainting (optional)
    if args.no_inpaint:
        console.print("[yellow]Skipping inpainting (--no-inpaint)")
        shutil.copytree(rdir, rfix, dirs_exist_ok=True)
    else:
        console.rule("[bold]Step 4/5: Inpaint Disocclusions")
        console.print("[red]Inpainting not yet implemented - copying raw frames")
        shutil.copytree(rdir, rfix, dirs_exist_ok=True)

    # Step 5: Pack SBS
    console.rule("[bold]Step 5/5: Pack Side-by-Side")
    from app.stereo import pack_sbs
    pack_sbs(ldir, rfix, sbs)

    # Step 6: Encode final video
    console.rule("[bold]Final: Encode SBS Video")
    encode_video(sbs, outmp4, fps)

    console.rule("[bold green]✓ Done!")
    console.print(f"[green]Output: {outmp4.absolute()}")

if __name__ == '__main__':
    main()
