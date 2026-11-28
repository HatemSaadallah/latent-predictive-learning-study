import pytest
import torch

from neuroscience_project.cudacheck import run_cuda_check

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@requires_cuda
def test_cuda_conv_backward_and_matmul_match_the_cpu() -> None:
    result = run_cuda_check()
    assert result.passed, result


@requires_cuda
def test_cuda_check_reports_the_conv_output_shape() -> None:
    result = run_cuda_check()
    assert result.conv_output_shape == [8, 16, 30, 30]
