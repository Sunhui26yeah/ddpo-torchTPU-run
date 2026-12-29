# SD1.5 UNet + LoRA: one-image training pass (guidance, fp16 autocast, loss scaling) and a no-grad pass; time and memory
import torch,time,sys,traceback
from diffusers import UNet2DConditionModel
from diffusers.models.attention_processor import LoRAAttnProcessor
from diffusers.loaders import AttnProcsLayers
import glob,os
torch.set_float32_matmul_precision('high')
P=glob.glob(os.path.expanduser('~/ddpo/hf/hub/models--runwayml--stable-diffusion-v1-5/snapshots/*'))[0]
u=UNet2DConditionModel.from_pretrained(P,subfolder='unet').requires_grad_(False).to('tpu',torch.float16); c=u.config; pr={}
for n in u.attn_processors:
    x=None if n.endswith('attn1.processor') else c.cross_attention_dim
    h=c.block_out_channels[-1] if n.startswith('mid') else (list(reversed(c.block_out_channels))[int(n[10])] if n.startswith('up') else c.block_out_channels[int(n[12])])
    pr[n]=LoRAAttnProcessor(hidden_size=h,cross_attention_dim=x)
u.set_attn_processor(pr); L=AttnProcsLayers(u.attn_processors).to('tpu'); ps=list(L.parameters()); print('lora params',sum(p.numel() for p in ps),flush=True)
z=torch.randn(2,4,64,64,device='tpu').half(); e=torch.randn(2,77,768,device='tpu').half(); s=torch.amp.GradScaler('tpu'); mem=lambda:'%.2f GiB peak'%(torch.accelerator.max_memory_allocated()/2**30)
f=torch.autocast('tpu',dtype=torch.float16)(u.forward)
t0=time.time()
for i in range(int(sys.argv[1])):
    ts=torch.tensor([981-20*i]*2,device='tpu'); a=time.time()
    with torch.no_grad(): r=u(z,ts,e).sample; r0=r.float().mean().item()
    b=time.time(); o=f(z,ts,e).sample; l=o.float().pow(2).mean()/50; s.scale(l).backward(); g=ps[1].grad.abs().sum().item(); d=time.time()
    print(i,'sample %.2fs train %.2fs'%(b-a,d-b),r.dtype,o.dtype,r0,l.item(),g,mem(),flush=True)
