"""TorchTPU support: what accelerate and torch.cuda.amp do for fp16 training on a GPU, on the `tpu` device."""

import importlib.util

import torch
from accelerate.utils import convert_outputs_to_fp32


def is_tpu_available():
    return (
        importlib.util.find_spec("torch_tpu") is not None
        and not torch.cuda.is_available()
    )


def enable_fp16(accelerator):
    """Give an accelerator created without mixed precision the fp16 state that accelerate only sets up for CUDA."""
    accelerator.state._mixed_precision = "fp16"
    accelerator.scaler = torch.amp.GradScaler("tpu")


def wrap_fp16_forward(accelerator, model):
    """The part of `accelerator.prepare` that depends on CUDA: fp16 autocast around forward, fp32 outputs."""
    accelerator.native_amp = True  # lets clip_grad_norm_ unscale the gradients
    model.forward = convert_outputs_to_fp32(
        torch.autocast("tpu", dtype=torch.float16)(model.forward)
    )
    return model
