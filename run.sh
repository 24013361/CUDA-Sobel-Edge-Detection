#!/bin/bash
set -e
set -o pipefail

mkdir -p results

python sobel_gpu.py --num-images 1000 \
    --output-dir output_images_final \
    | tee results/cli_execution_log.txt
