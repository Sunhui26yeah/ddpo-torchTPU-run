"""probe_bias.py <out.json> <n images> <name=LoRA checkpoint dir | base | native> ...
Does a device render systematically different images? Same prompts and the same CPU-generated noise on both devices, for
the untrained model ("base") and for trained checkpoints. "native": untrained model with the device's own noise."""
import hashlib, json, os, random, sys, time, torch
sys.path.insert(0, os.path.expanduser('~/ddpo/repo'))
from diffusers import DDIMScheduler, StableDiffusionPipeline
from diffusers.loaders import AttnProcsLayers
from diffusers.models.attention_processor import LoRAAttnProcessor
from ddpo_pytorch.diffusers_patch.pipeline_with_logprob import pipeline_with_logprob
from ddpo_pytorch.prompts import imagenet_animals
from ddpo_pytorch.rewards import jpeg_compressibility
dev = 'cuda' if torch.cuda.is_available() else 'tpu'; B = 4
if dev == 'cuda': torch.backends.cuda.matmul.allow_tf32 = True
else: torch.set_float32_matmul_precision('high')
out, n = sys.argv[1], int(sys.argv[2]); res = {'device': dev, 'torch': torch.__version__, 'reward': {}}
res['cpu_noise_sha'] = hashlib.sha256(torch.randn(1, 4, 64, 64, generator=torch.Generator().manual_seed(1000), dtype=torch.float16).numpy().tobytes()).hexdigest()[:16]
torch.manual_seed(42); x = [torch.randn(2**20, device=dev, dtype=torch.float16).float().cpu().double() for _ in range(4)]; y = torch.cat(x)
res['device_noise'] = dict(mean=y.mean().item(), std=y.std().item(), kurtosis=(y**4).mean().item(), max=y.abs().max().item(), corr_successive=torch.corrcoef(torch.stack(x))[0, 1].item(), lag1=torch.corrcoef(torch.stack([y[1:], y[:-1]]))[0, 1].item())
print(res, flush=True)
p = StableDiffusionPipeline.from_pretrained('runwayml/stable-diffusion-v1-5'); p.safety_checker = None; p.scheduler = DDIMScheduler.from_config(p.scheduler.config); p.set_progress_bar_config(disable=True)
for m in (p.vae, p.text_encoder, p.unet): m.requires_grad_(False).to(dev, dtype=torch.float16)
c = p.unet.config; pr = {}
for k in p.unet.attn_processors:
    h = c.block_out_channels[-1] if k.startswith('mid') else (list(reversed(c.block_out_channels))[int(k[10])] if k.startswith('up') else c.block_out_channels[int(k[12])])
    pr[k] = LoRAAttnProcessor(hidden_size=h, cross_attention_dim=None if k.endswith('attn1.processor') else c.cross_attention_dim)
p.unet.set_attn_processor(pr); lora = AttnProcsLayers(p.unet.attn_processors); zero = {k: torch.zeros_like(v) for k, v in lora.state_dict().items()}; lora.to(dev)
random.seed(7); prompts = [imagenet_animals()[0] for _ in range(n)]; res['prompts'] = prompts; rew = jpeg_compressibility()
emb = lambda t: p.text_encoder(p.tokenizer(t, return_tensors='pt', padding='max_length', truncation=True, max_length=p.tokenizer.model_max_length).input_ids.to(dev))[0]
for spec in sys.argv[3:]:
    name, _, path = spec.partition('='); lora.load_state_dict(torch.load(os.path.join(os.path.expanduser(path), 'pytorch_lora_weights.bin'), map_location='cpu') if path else zero); r = []; t = time.time()
    if name == 'native': torch.manual_seed(42)
    for i in range(0, n, B):
        g = None if name == 'native' else [torch.Generator().manual_seed(1000 + j) for j in range(i, i + B)]
        im = pipeline_with_logprob(p, prompt_embeds=emb(prompts[i:i + B]), negative_prompt_embeds=emb([''] * B), num_inference_steps=50, guidance_scale=5.0, eta=1.0, output_type='pt', generator=g)[0]
        r += [float(v) for v in rew(im, prompts[i:i + B], None)[0]]
    res['reward'][name] = r; print(name, 'mean %.2f' % (sum(r) / n), '%.0fs' % (time.time() - t), [round(v, 1) for v in r], flush=True); json.dump(res, open(out, 'w'), indent=1)
