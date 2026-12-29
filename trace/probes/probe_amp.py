# candidate replacements: GradScaler unscale step and CUDA's fp32 autocast list on the tpu device; RNG state and scaler checkpointing
import torch, torch.nn.functional as F, io, warnings
class S(torch.amp.GradScaler):
    def _unscale_grads_(self, optimizer, inv_scale, found_inf, allow_fp16):
        g=[p.grad for q in optimizer.param_groups for p in q['params'] if p.grad is not None]
        f=found_inf.to(g[0].device)
        for x in g:
            f=torch.maximum(f,(~torch.isfinite(x)).any().float()); x.mul_(inv_scale.to(x.device,x.dtype))
        return {g[0].device:f}
def run(dev,Sc):
    s=Sc(dev); q=torch.nn.Parameter(torch.tensor([1.,2.,3.],device=dev)); o=torch.optim.AdamW([q],lr=.1); r=[]
    for k in (1.,float('inf'),2.):
        s.scale((q**2*k).sum()).backward(); s.unscale_(o); n=torch.nn.utils.clip_grad_norm_([q],1.); s.step(o); s.update(); o.zero_grad(); r.append((n.item(),s.get_scale(),q.detach().cpu().tolist()))
    return r,s.state_dict()
def t(n,f):
    try: print(n,'->',f(),flush=True)
    except Exception as e: print(n,'FAIL',type(e).__name__,str(e).splitlines()[0][:250],flush=True)
t('scaler cpu ref',lambda:run('cpu',torch.amp.GradScaler)); t('scaler tpu',lambda:run('tpu',S))
key='AutocastPrivateUse1'
def fp32(name):
    op=getattr(torch.ops.aten,name)
    def f(*a,**k):
        c=lambda v:v.float() if torch.is_tensor(v) and v.is_floating_point() and v.device.type=='tpu' else v
        with torch._C._ExcludeDispatchKeyGuard(torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastPrivateUse1)):
            return op(*[c(v) for v in a],**{n:c(v) for n,v in k.items()})
    return f
lib=torch.library.Library('aten','IMPL')
def reg():
    for q,n in (('softmax.int','softmax'),('group_norm','group_norm'),('layer_norm','layer_norm')): lib.impl(q,fp32(n),key)
    return 'ok'
t('register',reg)
x=torch.randn(2,8,16,16,device='tpu').half().requires_grad_(); m=torch.randn(2,8,8,device='tpu').half()
with torch.autocast('tpu',dtype=torch.float16):
    t('gn',lambda:F.group_norm(x,2).dtype); t('sm',lambda:m.softmax(-1).dtype); t('ln',lambda:F.layer_norm(m,(8,),torch.ones(8,device='tpu').half(),torch.zeros(8,device='tpu').half()).dtype); t('gn backward',lambda:(F.group_norm(x,2).pow(2).sum().backward(),x.grad.dtype)[1])
t('no autocast',lambda:(F.group_norm(x,2).dtype,m.softmax(-1).dtype))
t('tpu rng state',lambda:torch.accelerator.random.get_rng_state().shape)
t('cuda rng state all',lambda:torch.cuda.get_rng_state_all())
t('gather',lambda:torch.arange(5.).gather(0,torch.tensor(3,device='tpu').cpu()))
