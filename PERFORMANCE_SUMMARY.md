# 2D-to-3D Pipeline Performance Summary

## Optimized Performance (843 frames, 3840x2160 4K resolution)

### Step-by-Step Timings:

1. **Frame Extraction** (~16s)
   - ffmpeg: ~53 fps decode speed

2. **Depth Estimation** (~53s)
   - Loading+resizing images (parallel CPU): ~55 it/s average  
   - Depth inference (GPU batched FP16): ~2.0 it/s (batch_size=8)
   - GPU upscaling: ~6.4 it/s (batch_size=16)
   - Saving depth maps: ~38 it/s average

3. **Right-Eye Synthesis** (~61s)
   - Loading frames+depth (16 threads): ~33 it/s average
   - cv2.remap processing (16 threads): ~26 it/s average  
   - Saving frames+masks (8 threads): ~31 it/s (62 img/s for 2 files)

4. **SBS Packing** (~85s)
   - Loading left+right frames (16 threads): ~33 it/s average
   - **Numpy concatenation: ~80-133 it/s** ⚡ (was ~12 it/s with PIL)
   - Saving SBS frames (8 threads): ~17 it/s average

5. **Video Encoding** (~48s)
   - ffmpeg x264: ~17 fps encode speed (CRF 18, 7680x2160 SBS)

**Total Pipeline Time: ~4.5 minutes** for 33.7s of 4K SBS 3D video

## Key Optimizations:

1. ✅ Batched GPU depth inference with FP16 (2x speedup)
2. ✅ Downscaled inference resolution (1024 vs full 4K)
3. ✅ Parallel I/O for all loading/saving operations
4. ✅ Preload all data into RAM to eliminate repeated disk access
5. ✅ **Numpy array concatenation instead of PIL paste (~10x faster!)**
6. ✅ Fast PNG compression (compress_level=1)

## Bottlenecks:

- Depth inference: GPU-bound (~2 it/s)
- Video encoding: CPU-bound (~17 fps)
- I/O operations: Disk-bound (~17-38 it/s for saving)

## Hardware Used:

- GPU: NVIDIA (CUDA)
- Storage: Local SSD
- CPU: Multi-core (16-30 threads utilized)
