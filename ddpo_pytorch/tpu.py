"""TorchTPU support: what accelerate and torch.cuda.amp do for fp16 training on a GPU, on the `tpu` device."""

import importlib.util

import torch
from accelerate.utils import convert_outputs_to_fp32
from diffusers.utils import randn_tensor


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


def use_fp32_autocast_ops():
    """Run the normalization and softmax operators in fp32 under autocast, as CUDA autocast does. TorchTPU's autocast
    leaves them in fp16."""

    def to_fp32(x):
        if isinstance(x, torch.Tensor) and x.is_floating_point():
            return x.float()
        return x

    def make(op):
        def fn(*args, **kwargs):
            autocast_key = torch._C.DispatchKeySet(
                torch._C.DispatchKey.AutocastPrivateUse1
            )
            with torch._C._ExcludeDispatchKeyGuard(autocast_key):
                return op(
                    *[to_fp32(a) for a in args],
                    **{k: to_fp32(v) for k, v in kwargs.items()},
                )

        return fn

    global _fp32_ops  # the registration lasts as long as this object
    _fp32_ops = torch.library.Library("aten", "IMPL")
    for name in ("softmax.int", "group_norm", "layer_norm"):
        op = getattr(torch.ops.aten, name.split(".")[0])
        _fp32_ops.impl(name, make(op), "AutocastPrivateUse1")


def use_fp32_noise():
    """Draw the sampler's noise in fp32 and cast it to the requested dtype. TorchTPU's fp16 normal generator returns only
    1,024 distinct values, none beyond 3.5 standard deviations."""
    from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion
    from ddpo_pytorch.diffusers_patch import ddim_with_logprob

    # the initial latents and the noise of each DDIM step
    for module in (pipeline_stable_diffusion, ddim_with_logprob):
        module.randn_tensor = _fp32_randn_tensor


def _fp32_randn_tensor(shape, generator=None, device=None, dtype=None, layout=None):
    noise = randn_tensor(shape, generator, device, torch.float32, layout)
    return noise if dtype is None else noise.to(dtype)


def enable_fp16(accelerator):
    """Give an accelerator created without mixed precision the fp16 state that accelerate only sets up for CUDA."""
    accelerator.state._mixed_precision = "fp16"
    accelerator.scaler = TPUGradScaler()
    use_fp32_autocast_ops()


def wrap_fp16_forward(accelerator, model):
    """The part of `accelerator.prepare` that depends on CUDA: fp16 autocast around forward, fp32 outputs."""
    accelerator.native_amp = True  # lets clip_grad_norm_ unscale the gradients
    model.forward = convert_outputs_to_fp32(
        torch.autocast("tpu", dtype=torch.float16)(model.forward)
    )
    return model
