"""TorchTPU support: what accelerate and torch.cuda.amp do for fp16 training on a GPU, on the `tpu` device."""

import importlib.util

import torch
from accelerate.utils import convert_outputs_to_fp32


def is_tpu_available():
    return (
        importlib.util.find_spec("torch_tpu") is not None
        and not torch.cuda.is_available()
    )


class TPUGradScaler(torch.amp.GradScaler):
    """GradScaler without the two `_amp_*` operators that TorchTPU does not implement. The gradients are checked and
    unscaled on the TPU with ordinary operators; the scale and its growth counter stay on the CPU, which has the
    operator that updates them."""

    def __init__(self, **kwargs):
        super().__init__("tpu", **kwargs)

    def _lazy_init_scale_growth_tracker(self, dev):
        super()._lazy_init_scale_growth_tracker(torch.device("cpu"))

    def _unscale_grads_(self, optimizer, inv_scale, found_inf, allow_fp16):
        grads = [
            p.grad
            for group in optimizer.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        inv_scale = inv_scale.item()
        finite = torch.stack([torch.isfinite(g).all() for g in grads]).all()
        for g in grads:
            g.mul_(inv_scale)
        return {found_inf.device: (~finite).float().to(found_inf.device)}


def enable_fp16(accelerator):
    """Give an accelerator created without mixed precision the fp16 state that accelerate only sets up for CUDA."""
    accelerator.state._mixed_precision = "fp16"
    accelerator.scaler = TPUGradScaler()


def wrap_fp16_forward(accelerator, model):
    """The part of `accelerator.prepare` that depends on CUDA: fp16 autocast around forward, fp32 outputs."""
    accelerator.native_amp = True  # lets clip_grad_norm_ unscale the gradients
    model.forward = convert_outputs_to_fp32(
        torch.autocast("tpu", dtype=torch.float16)(model.forward)
    )
    return model
