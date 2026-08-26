import time
import torch
import torch.nn.functional as F
import pandas as pd
import sys

from kernels import get_kernel
from tqdm import tqdm

# Set device and data type
device = "cuda:0"
dtype = torch.bfloat16

# Set random seed for reproducibility
seed = 0
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

# Print system information
print("-" * 100)
print("System Information:")
print(f"Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}")
gpu_name = torch.cuda.get_device_name(0)
gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3  # GB
print(f"{gpu_name} ({gpu_memory:.1f}GB)")
print("-" * 100)

# Initialize test data
batch_size = 16
dim = 1024
x = torch.randn(batch_size, dim, device=device, dtype=dtype)

# Load the custom ReLU kernel
activation_kernel = get_kernel("kernels-community/activation")

# Verify kernel outputs match PyTorch
y_a = F.silu(x)
y_b = torch.empty_like(x)
y_b = activation_kernel.silu(y_b, x)
diff = (y_a - y_b).abs().mean().item()
print(f"Initial output difference: {diff:.6f}")

# Benchmark configuration
num_trials = 10
num_repeats = 1000
batch_sizes = [8**i for i in range(7)]
print("batch_sizes:", batch_sizes)

# Run benchmark across different batch sizes
results = []
for batch_size in tqdm(batch_sizes, desc="Batch size"):

    for trial in tqdm(range(1, num_trials + 1), desc="Trial", total=num_trials, leave=False):
        x = torch.randn(batch_size, dim, device=device, dtype=dtype)

        # Benchmark PyTorch SiLU
        time_start = time.perf_counter()
        torch.cuda.synchronize()  # Ensure all previous CUDA operations are complete
        cuda_time_start = torch.cuda.Event(enable_timing=True)
        cuda_time_end = torch.cuda.Event(enable_timing=True)
        cuda_time_start.record()
        for _ in range(num_repeats):
            y_a = F.silu(x)
        cuda_time_end.record()
        torch.cuda.synchronize()  # Wait for all CUDA operations to finish
        time_end = time.perf_counter()
        time_elapsed_a = time_end - time_start
        cuda_time_elapsed_a = cuda_time_start.elapsed_time(cuda_time_end)

        # Benchmark custom kernel SiLU
        time_start = time.perf_counter()
        torch.cuda.synchronize()  # Ensure all previous CUDA operations are complete
        cuda_time_start = torch.cuda.Event(enable_timing=True)
        cuda_time_end = torch.cuda.Event(enable_timing=True)
        cuda_time_start.record()
        for _ in range(num_repeats):
            y_b = torch.empty_like(x)
            y_b = activation_kernel.silu(y_b, x)
        cuda_time_end.record()
        torch.cuda.synchronize()  # Wait for all CUDA operations to finish
        time_end = time.perf_counter()
        time_elapsed_b = time_end - time_start
        cuda_time_elapsed_b = cuda_time_start.elapsed_time(cuda_time_end)

        diff = (y_a - y_b).abs().mean().item()

        result_row = {
            "batch_size": batch_size,
            "trial": trial,
            "time_a": time_elapsed_a,
            "time_b": time_elapsed_b,
            "diff": diff,
            "speedup": time_elapsed_a / time_elapsed_b,
            "cuda_time_a": cuda_time_elapsed_a,
            "cuda_time_b": cuda_time_elapsed_b,
            "cuda_speedup": cuda_time_elapsed_a / cuda_time_elapsed_b,
        }
        results.append(result_row)

# Display results
results = pd.DataFrame(results)
assert (results["diff"] < 1e-5).all(), "Results differ more than the threshold!"

print("-" * 100)
print("\nBenchmark Results:")
print(results.groupby("batch_size")[["speedup", "cuda_speedup"]].mean().round(2))
print("-" * 100)

