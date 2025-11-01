FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Base deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv \
    git wget curl ca-certificates \
    ffmpeg libsm6 libxext6 \
    build-essential pkg-config \
    zlib1g-dev libjpeg-dev \
    && rm -rf /var/lib/apt/lists/*

RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.12

WORKDIR /workspace

# Torch (CUDA 12.x wheels)
RUN pip install --no-cache-dir \
    torch==2.3.0 torchvision==0.18.0 \
    --extra-index-url https://download.pytorch.org/whl/cu121

# xformers (requires torch to be installed first)
RUN pip install --no-cache-dir \
    xformers==0.0.32.post2 \
    --extra-index-url https://download.pytorch.org/whl/cu121

# Common GPU goodies
RUN pip install --no-cache-dir \
    numpy==1.26.4 opencv-python==4.10.0.84 einops==0.8.0 \
    rich tqdm scipy imageio imageio-ffmpeg pillow==10.4.0 \
    addict requests pyyaml click pydantic==2.8.2 \
    numba==0.59.1

# Depth backends (choose at runtime)
# 1) Depth-Anything v2 (fast, high quality)
RUN pip install --no-cache-dir depth-anything-v2 timm==0.9.16

# 2) ZoeDepth (fallback / alternative)
RUN git clone --depth=1 https://github.com/isl-org/ZoeDepth.git /workspace/thirdparty/ZoeDepth \
    && pip install --no-cache-dir torchmetrics==1.3.2 matplotlib>=3.10.3

# Optical Flow (RAFT, for mask/occlusion reasoning)
RUN git clone --depth=1 https://github.com/princeton-vl/RAFT.git /workspace/thirdparty/RAFT

# Inpainting (LaMa)
RUN git clone --depth=1 https://github.com/advimman/lama.git /workspace/thirdparty/lama \
    && grep -v -E "scikit-image|scikit-learn" /workspace/thirdparty/lama/requirements.txt | pip install --no-cache-dir -r /dev/stdin \
    && pip install --no-cache-dir scikit-image scikit-learn \
    && pip install --no-cache-dir git+https://github.com/Sanster/lama-cleaner.git@main

# Our app
COPY app /workspace/app

# Download light-weight default weights at first run (lazy)
# (Models with auto-download via HF will populate in /workspace/.cache/hf)

ENTRYPOINT ["bash", "-lc"]
CMD ["python -m app.main --help"]
