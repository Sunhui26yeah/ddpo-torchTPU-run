# the drafted tpu.py against accelerate: scaler equality with the CPU reference (skip on inf included), clip, autocast dtypes
import sys,os,torch; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))+'/draft'); os.environ['ACCELERATE_TORCH_DEVICE']='tpu'
import tpu; from accelerate import Accelerator
def go(o_,q,s,clip):
    r=[]
    for k in (1.,float('inf'),2.):
        s.scale((q**2*k).sum()).backward(); n=clip(o_,q); s.step(o_); s.update(); o_.zero_grad(); r.append((round(n.item(),4),s.get_scale(),[round(v,5) for v in q.detach().cpu().tolist()]))
    return r
q=torch.nn.Parameter(torch.tensor([1.,2.,3.])); o=torch.optim.AdamW([q],lr=.1); s=torch.amp.GradScaler('cpu')
print('cpu ref  ',go(o,q,s,lambda o_,q_:(s.unscale_(o_),torch.nn.utils.clip_grad_norm_([q_],1.))[1]))
q=torch.nn.Parameter(torch.tensor([1.,2.,3.],device='tpu')); o=torch.optim.AdamW([q],lr=.1); s=tpu.TPUGradScaler()
print('tpu      ',go(o,q,s,lambda o_,q_:(s.unscale_(o_),torch.nn.utils.clip_grad_norm_([q_],1.))[1]))
class M(torch.nn.Module):
    def __init__(s): super().__init__(); s.l=torch.nn.Linear(4,4,bias=False)
    def forward(s,x): h=s.l(x); print('  linear',h.dtype,'softmax',h.softmax(-1).dtype,'layer_norm',torch.nn.functional.layer_norm(h,(4,)).dtype); return h
tpu.use_fp32_autocast_ops(); a=Accelerator(gradient_accumulation_steps=2); tpu.enable_fp16(a); print('device',a.device,a.mixed_precision)
m=M(); o=torch.optim.AdamW(m.parameters(),lr=.1); m,o=a.prepare(m,o); m=tpu.wrap_fp16_forward(a,m)
for i in range(4):
    with a.accumulate(m):
        y=m(torch.ones(2,4,device=a.device)); a.backward(y.pow(2).mean())
        if a.sync_gradients: print('  grad norm',a.clip_grad_norm_(m.parameters(),1.).item())
        o.step(); o.zero_grad()
    print(i,y.dtype,m.l.weight.detach().sum().item(),a.scaler.get_scale())
a.save_state('/tmp/ckpt_probe'); print(sorted(os.listdir('/tmp/ckpt_probe')))
