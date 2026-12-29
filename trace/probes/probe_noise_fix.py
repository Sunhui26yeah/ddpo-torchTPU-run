"""use_fp32_noise() as train.py uses it: are the initial latents and the step noise proper normals, and still fp16?"""
import os, sys, torch
sys.path.insert(0, os.path.expanduser('~/ddpo/draft'))
from diffusers import StableDiffusionPipeline
from diffusers.pipelines.stable_diffusion import pipeline_stable_diffusion as P
from ddpo_pytorch.diffusers_patch import ddim_with_logprob as D
from ddpo_pytorch import tpu
def show(tag):
    torch.manual_seed(42)
    for n, m in (('latents', P), ('step', D)):
        x = torch.cat([m.randn_tensor((1, 4, 64, 64), generator=None, device='tpu', dtype=torch.float16) for _ in range(100)]); y = x.cpu().float()
        print(tag, n, x.dtype, x.device, 'unique', torch.unique(y).numel(), 'min %.2f max %.2f mean %.4f std %.4f' % (y.min(), y.max(), y.mean(), y.std()), flush=True)
show('before'); tpu.use_fp32_noise(); show('after')
print('prepare_latents uses it:', StableDiffusionPipeline.prepare_latents.__globals__['randn_tensor'] is tpu._fp32_randn_tensor)
torch.manual_seed(42); q = torch.stack([torch.randperm(50, device='tpu').cpu() for _ in range(2000)]); print('randperm valid', all(sorted(r.tolist()) == list(range(50)) for r in q), 'mean of position 0: %.2f (24.5 +- 0.32)' % q[:, 0].double().mean())
q = torch.stack([torch.randperm(2, device='tpu').cpu() for _ in range(2000)]); print('randperm(2) P(swap) %.3f (0.5 +- 0.011)' % q[:, 0].double().mean())
