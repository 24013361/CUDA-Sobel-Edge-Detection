# GPU Accelerated Sobel Edge Detection

## Project Overview
This project performs Sobel edge detection on 1,000 MNIST
images using PyTorch and NVIDIA CUDA GPU acceleration.

## Dataset
- Dataset: MNIST
- Number of images: 1000
- Resolution: 28 x 28 pixels
- Image type: Grayscale

## Algorithm
1. Load images from the MNIST dataset.
2. Transfer image tensors to the CUDA GPU.
3. Apply horizontal and vertical Sobel filters.
4. Calculate gradient magnitude.
5. Compare CPU and GPU execution times.
6. Verify CPU and GPU output accuracy.
7. Save the processed images.

## Requirements
- Python 3
- NVIDIA CUDA-enabled GPU
- PyTorch
- Torchvision
- Matplotlib

## Installation
pip install -r requirements.txt

## Execution
python sobel_gpu.py --num-images 1000 --output-dir output_images_final

Alternatively, execute:
bash run.sh

## Results
The program processes 1,000 images in a single execution.
Execution logs, comparison images and performance graphs
are available in the results directory.

## Lessons Learned
GPU acceleration does not always guarantee faster execution.
Small image sizes, memory transfer and kernel launching
overheads can affect overall performance.

## Conclusion
This project demonstrates large-scale image processing
using GPU-enabled libraries, parallel computation and
performance comparison between CPU and GPU.
