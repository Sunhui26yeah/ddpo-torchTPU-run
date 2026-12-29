# autocast op dtypes, GradScaler, RNG and matmul/conv precision on the tpu device
import torch, warnings, traceback, numpy as np
import torch.nn.functional as F
torch.manual_seed(42); a=torch.randn(3,device='tpu').cpu(); torch.manual_seed(42); b=torch.randn(3,device='tpu').cpu(); print('manual_seed seeds tpu:', torch.equal(a,b))
print('randperm', torch.randperm(5,device='tpu').cpu())
def t(n,f):
    try: r=f(); print(f'{n:32s} ->', r.dtype if torch.is_tensor(r) else r, flush=True)
    except Exception as e: print(f'{n:32s} FAIL {type(e).__name__}: {str(e).splitlines()[0][:200]}', flush=True)
x32=torch.randn(2,8,16,16,device='tpu'); x16=x32.half(); m32=torch.randn(2,8,8,device='tpu'); m16=m32.half(); w=torch.randn(8,8,3,3,device='tpu').half(); W=torch.randn(8,8,device='tpu')
with torch.autocast('tpu',dtype=torch.float16):
    print('autocast dtype', torch.get_autocast_dtype('tpu'))
    t('linear f32',lambda:F.linear(m32,W)); t('conv2d',lambda:F.conv2d(x32,w,padding=1)); t('matmul f32',lambda:m32@m32); t('bmm f32',lambda:torch.bmm(m32,m32)); t('baddbmm f32',lambda:torch.baddbmm(m32,m32,m32))
    t('softmax f16',lambda:m16.softmax(-1)); t('group_norm f16',lambda:F.group_norm(x16,2)); t('layer_norm f16',lambda:F.layer_norm(m16,(8,),torch.ones(8,device='tpu').half(),torch.zeros(8,device='tpu').half())); t('silu f16',lambda:F.silu(x16)); t('gelu f16',lambda:F.gelu(m16)); t('add f16+f32',lambda:m16+m32); t('interp f16',lambda:F.interpolate(x16,scale_factor=2.))
for p in ('medium','high','highest'):
    torch.set_float32_matmul_precision(p); g=torch.Generator().manual_seed(0)
    A=torch.randn(64,64,generator=g); X=torch.randn(1,8,32,32,generator=g); K=torch.randn(8,8,3,3,generator=g)
    e=lambda r,c:((r.double().cpu()-c).abs().mean()/c.abs().mean()).item()
    for d in (torch.float16,torch.float32):
        cA=A.to(d).double(); cX,cK=X.to(d).double(),K.to(d).double()
        print(p,d,'rel err matmul %.2e'%e(A.to('tpu',d)@A.to('tpu',d),cA@cA),'conv %.2e'%e(F.conv2d(X.to('tpu',d),K.to('tpu',d)),F.conv2d(cX,cK)),flush=True)
def gs():
    s=torch.amp.GradScaler('tpu'); q=torch.nn.Parameter(torch.ones(3,device='tpu')); o=torch.optim.AdamW([q],lr=.1); out=[s.get_scale()]
    s.scale((q**2).sum()).backward(); s.unscale_(o); torch.nn.utils.clip_grad_norm_([q],1.); s.step(o); s.update(); out.append(q.detach().cpu().tolist()); o.zero_grad()
    s.scale((q*float('inf')).sum()).backward(); s.unscale_(o); s.step(o); s.update(); out+= [s.get_scale(), q.detach().cpu().tolist()]; return out
t('GradScaler (skip on inf)',gs)
