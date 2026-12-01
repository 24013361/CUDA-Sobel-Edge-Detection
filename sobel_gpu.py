
import argparse
import os
import time

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


def apply_sobel_filter(images, device):
    images = images.to(device)

    sobel_x = torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
        dtype=torch.float32,
        device=device
    ).view(1, 1, 3, 3)

    sobel_y = torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
        dtype=torch.float32,
        device=device
    ).view(1, 1, 3, 3)

    grad_x = F.conv2d(images, sobel_x, padding=1)
    grad_y = F.conv2d(images, sobel_y, padding=1)

    return torch.sqrt(grad_x ** 2 + grad_y ** 2)


def main():
    parser = argparse.ArgumentParser(
        description="GPU Accelerated Sobel Edge Detection"
    )

    parser.add_argument("--num-images", type=int, default=1000)
    parser.add_argument("--output-dir", default="output_images")

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))

    dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transforms.ToTensor()
    )

    if not 1 <= args.num_images <= len(dataset):
        parser.error("Invalid number of images.")

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.num_images,
        shuffle=False
    )

    images, _ = next(iter(loader))

    print("Images loaded:", len(images))

    # CPU processing
    start = time.perf_counter()
    cpu_results = apply_sobel_filter(images, "cpu")
    cpu_time = time.perf_counter() - start

    # GPU warm-up
    apply_sobel_filter(images, device)
    torch.cuda.synchronize()

    # GPU processing
    start = time.perf_counter()
    gpu_results = apply_sobel_filter(images, device)
    torch.cuda.synchronize()
    gpu_time = time.perf_counter() - start

    # Verify CPU and GPU results
    processed = gpu_results.cpu()

    error = (cpu_results - processed).abs().max().item()

    os.makedirs(args.output_dir, exist_ok=True)

    for i in range(len(processed)):
        plt.imsave(
            os.path.join(
                args.output_dir,
                f"processed_{i+1:04d}.png"
            ),
            processed[i, 0].numpy(),
            cmap="gray",
            vmin=0,
            vmax=6
        )

    print(f"Images processed: {len(processed)}")
    print(f"CPU time: {cpu_time:.6f} seconds")
    print(f"GPU time: {gpu_time:.6f} seconds")
    print(f"GPU speedup: {cpu_time/gpu_time:.2f}x")
    print(f"Maximum CPU/GPU difference: {error:.8f}")
    print("Execution completed successfully.")


if __name__ == "__main__":
    main()
