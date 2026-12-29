"""TorchTPU support: what accelerate and torch.cuda.amp do for fp16 training on a GPU, on the `tpu` device."""

import importlib.util

import torch


def is_tpu_available():
    return (
        importlib.util.find_spec("torch_tpu") is not None
        and not torch.cuda.is_available()
    )
