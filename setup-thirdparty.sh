#!/bin/bash
set -e

mkdir -p thirdparty

# ZoeDepth (alternative depth estimator)
if [ ! -d "thirdparty/ZoeDepth" ]; then
    echo "Cloning ZoeDepth..."
    git clone --depth=1 https://github.com/isl-org/ZoeDepth.git thirdparty/ZoeDepth
fi

# RAFT (optical flow)
if [ ! -d "thirdparty/RAFT" ]; then
    echo "Cloning RAFT..."
    git clone --depth=1 https://github.com/princeton-vl/RAFT.git thirdparty/RAFT
fi

# LaMa (inpainting)
if [ ! -d "thirdparty/lama" ]; then
    echo "Cloning LaMa..."
    git clone --depth=1 https://github.com/advimman/lama.git thirdparty/lama
fi

echo "Third-party repositories ready!"
