"""Is the device's normal generator a standard normal, in fp16 and in fp32? Shapes and call pattern as in the sampler."""
import json, sys, torch
dev = 'cuda' if torch.cuda.is_available() else 'tpu'; N = 400
def stats(x):  # x: calls, 4, 64, 64
    f = x.flatten(); c = lambda a, b: (a * b).mean().item()
    blocks = x.unfold(2, 8, 8).unfold(3, 8, 8).mean((-1, -2)); m = f.numel()
    d = dict(unique=torch.unique(f).numel(), mean=f.mean().item(), std=f.std().item(), max=f.max().item(), min=f.min().item(), kurtosis=(f**4).mean().item())
    d.update({f'P(|z|>{t})': (f.abs() > t).double().mean().item() for t in (2, 3, 3.3, 3.5, 4)})
    d['expected_P'] = {t: 2 * (1 - torch.special.ndtr(torch.tensor(float(t), dtype=torch.double))).item() for t in (2, 3, 3.3, 3.5, 4)}
    d['block8_var_x64(should be 1)'] = blocks.var().item() * 64; d['image_mean_var_x4096(should be 1)'] = x.mean((2, 3)).var().item() * 4096
    d['corr'] = dict(col1=c(x[..., 1:], x[..., :-1]), row1=c(x[:, :, 1:], x[:, :, :-1]), chan1=c(x[:, 1:], x[:, :-1]), call1=c(x[1:], x[:-1]), call2=c(x[2:], x[:-2]), noise_level=1 / m**.5); return d
out = {}
for n, t in (('fp16', torch.float16), ('fp32', torch.float32)):
    torch.manual_seed(42); x = torch.cat([torch.randn(1, 4, 64, 64, device=dev, dtype=t).cpu() for _ in range(N)]).double(); out[n] = stats(x)
    if n == 'fp16': torch.save(x.flatten().sort()[0].half()[::8].clone(), sys.argv[1])
    print(n, json.dumps(out[n], indent=1), flush=True)
torch.manual_seed(42); a = torch.randn(1, 4, 64, 64, device=dev, dtype=torch.float32).cpu(); torch.manual_seed(42); b = torch.randn(1, 4, 64, 64, device=dev, dtype=torch.float16).cpu().float(); print('first fp16 draw equals the cast fp32 draw:', torch.equal(a.half().float(), b), 'corr', (a * b).mean().item())
