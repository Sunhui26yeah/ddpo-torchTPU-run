"""other_noise.py <offset> <train.py arguments>: the original scripts/train.py with the same prompts and LoRA initialization
(Python and CPU generators seeded with 42) but another seed for the device generator, that is, another draw of the noise.
Shows how much two GPU runs of the original code differ. Not a reference run: the criteria use trace/gpu_full."""
import os, runpy, sys, torch, accelerate.utils as U
off = int(sys.argv.pop(1)); seed = U.set_seed
def set_seed(s, *a, **k): seed(s, *a, **k); torch.cuda.manual_seed_all(s + off); print('device generator seeded with', s + off, flush=True)
U.set_seed = set_seed; sys.path[0] = os.path.abspath('scripts'); sys.argv[0] = 'scripts/train.py'
runpy.run_path('scripts/train.py', run_name='__main__')
