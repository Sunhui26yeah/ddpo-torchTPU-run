# how accelerate 0.17 and the matmul precision setting react to the tpu device
import os, sys, torch
print('precision at start', torch.get_float32_matmul_precision()); torch.backends.cuda.matmul.allow_tf32=True; print('after allow_tf32=True', torch.get_float32_matmul_precision())
from accelerate import Accelerator
if sys.argv[1]=='env': os.environ['ACCELERATE_TORCH_DEVICE']='tpu'
a=Accelerator(mixed_precision='fp16'); print('device', a.device, 'scaler', a.scaler, 'native_amp', a.native_amp)
