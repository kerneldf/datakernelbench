# Skills manifest

Reference index for GPU kernel skills. Use **skill_triton_kernel_development** for Triton implementation; **skill_numba_kernel_development** for Numba CUDA kernels; **skill_gpu_kernel_optimization** for generic optimization (memory-bound vs compute-bound, tactics); **skill_cuda_kernel_development** for raw CUDA kernels and `kernels/cuda/` layout.

| Skill | File |
|-------|------|
| triton_kernel_development | [skill_triton_kernel_development.md](skill_triton_kernel_development.md) |
| numba_kernel_development | [skill_numba_kernel_development.md](skill_numba_kernel_development.md) |
| gpu_kernel_optimization | [skill_gpu_kernel_optimization.md](skill_gpu_kernel_optimization.md) |
| cuda_kernel_development | [skill_cuda_kernel_development.md](skill_cuda_kernel_development.md) |

## Recommended usage order

1. Start with **gpu_kernel_optimization** to classify bottlenecks (memory-bound vs compute-bound) and pick tactics.
2. Choose one implementation path:
   - **triton_kernel_development** for Triton kernels in `kernels/triton/`.
   - **numba_kernel_development** for Numba CUDA kernels in `kernels/numba/`.
   - **cuda_kernel_development** for raw CUDA extension kernels in `kernels/cuda/`.
3. Re-run benchmarks and correctness checks after each optimization iteration.
