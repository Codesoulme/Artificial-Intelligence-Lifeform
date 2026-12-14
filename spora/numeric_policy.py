"""Numerical policies required by the local inference hardware."""

import torch


def configure_cuda_reduction_precision():
    """Disable low-precision FP16/BF16 reductions on older CUDA devices."""

    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

