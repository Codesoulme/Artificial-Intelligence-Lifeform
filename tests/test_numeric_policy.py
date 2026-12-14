import unittest

import torch

from spora.numeric_policy import configure_cuda_reduction_precision


class NumericPolicyTests(unittest.TestCase):
    def test_reduced_precision_reductions_are_disabled(self):
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        configure_cuda_reduction_precision()
        self.assertFalse(
            torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
        )
        self.assertFalse(
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        )


if __name__ == '__main__':
    unittest.main()
