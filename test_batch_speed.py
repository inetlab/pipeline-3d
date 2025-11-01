import torch
import time
from depth_anything_v2.dpt import DepthAnythingV2

# Load model
model_configs = {
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
}

print("Loading model...")
model = DepthAnythingV2(**model_configs['vitl'])
model.load_state_dict(torch.hub.load_state_dict_from_url(
    'https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_vitl.pth',
    map_location='cpu'
))
model = model.to('cuda').eval()

# Test different batch sizes
for batch_size in [1, 2, 4, 8]:
    # Create dummy input: 1022x574
    x = torch.randn(batch_size, 3, 574, 1022).cuda()

    # Warmup
    with torch.inference_mode():
        with torch.cuda.amp.autocast():
            _ = model(x)

    torch.cuda.synchronize()

    # Benchmark
    times = []
    for _ in range(10):
        start = time.time()
        with torch.inference_mode():
            with torch.cuda.amp.autocast():
                depth = model(x)
        torch.cuda.synchronize()
        times.append(time.time() - start)

    avg_time = sum(times) / len(times)
    fps = batch_size / avg_time
    print(f"Batch={batch_size}: {avg_time*1000:.1f}ms per batch, {fps:.1f} fps")
