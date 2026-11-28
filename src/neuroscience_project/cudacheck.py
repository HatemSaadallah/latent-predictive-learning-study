"""Proof that this torch build computes correctly on the GPU, not just that it imports.

Runs a conv forward/backward and a matmul on CUDA and compares both against the same
computation on the CPU. cuDNN may use TF32 for convolutions on Ampere and newer GPUs,
so the tolerance is relative and loose enough for TF32 but far below any real fault.
"""

import argparse
import dataclasses
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch

RELATIVE_TOLERANCE = 1e-2
CONV_INPUT_SHAPE = (8, 3, 32, 32)
MATMUL_SIZE = 1024


@dataclass(frozen=True)
class CudaCheckResult:
    """What the GPU computed, and how far it was from the CPU reference."""

    device_name: str
    conv_output_shape: list[int]
    conv_weight_grad_relative_error: float
    matmul_relative_error: float
    passed: bool

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2)


def relative_error(computed: torch.Tensor, reference: torch.Tensor) -> float:
    difference = (computed.double().cpu() - reference.double().cpu()).abs().max()
    scale = reference.double().abs().max().clamp_min(1e-12)
    return float(difference / scale)


def conv_weight_grad(conv: torch.nn.Conv2d, inputs: torch.Tensor) -> torch.Tensor:
    conv.zero_grad()
    outputs = conv(inputs)
    outputs.relu().sum().backward()
    grad = conv.weight.grad
    if grad is None:
        raise RuntimeError("conv backward produced no weight gradient")
    return grad.detach().clone()


def check_conv(device: torch.device, generator: torch.Generator) -> tuple[list[int], float]:
    """Conv forward/backward on `device` against the CPU; returns output shape and error."""
    inputs = torch.randn(CONV_INPUT_SHAPE, generator=generator)
    cpu_conv = torch.nn.Conv2d(3, 16, kernel_size=3)
    cpu_grad = conv_weight_grad(cpu_conv, inputs)
    device_conv = torch.nn.Conv2d(3, 16, kernel_size=3).to(device)
    device_conv.load_state_dict(cpu_conv.state_dict())
    device_inputs = inputs.to(device)
    device_grad = conv_weight_grad(device_conv, device_inputs)
    output_shape = list(device_conv(device_inputs).shape)
    return output_shape, relative_error(device_grad, cpu_grad)


def check_matmul(device: torch.device, generator: torch.Generator) -> float:
    left = torch.randn(MATMUL_SIZE, MATMUL_SIZE, generator=generator)
    right = torch.randn(MATMUL_SIZE, MATMUL_SIZE, generator=generator)
    reference = left.double() @ right.double()
    computed = left.to(device) @ right.to(device)
    return relative_error(computed, reference)


def run_cuda_check() -> CudaCheckResult:
    if not torch.cuda.is_available():
        raise RuntimeError(f"torch {torch.__version__} cannot reach a CUDA device")
    device = torch.device("cuda", 0)
    generator = torch.Generator().manual_seed(0)
    output_shape, conv_error = check_conv(device, generator)
    matmul_error = check_matmul(device, generator)
    torch.cuda.synchronize(device)
    errors = [conv_error, matmul_error]
    passed = all(math.isfinite(error) and error < RELATIVE_TOLERANCE for error in errors)
    return CudaCheckResult(
        device_name=torch.cuda.get_device_name(device),
        conv_output_shape=output_shape,
        conv_weight_grad_relative_error=conv_error,
        matmul_relative_error=matmul_error,
        passed=passed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Check that torch computes correctly on CUDA.")
    parser.add_argument("--out", type=Path, default=None, help="also write the result here")
    args = parser.parse_args()
    result = run_cuda_check()
    report = result.to_json()
    if args.out is not None:
        args.out.write_text(report + "\n")
    print(report)
    if not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
