#!/bin/bash
# working directory: ~/ddpo/repo at 45c2430a21f450c71f4abfa7d465163f0b204c8d
export HF_HOME=/home/huisun/ddpo/hf PYTHONUNBUFFERED=1 WANDB_MODE=offline WANDB_DIR=/home/huisun/ddpo/runs/gpu_smoke
/home/huisun/ddpo/venv/bin/accelerate launch scripts/train.py --config.logdir=/home/huisun/ddpo/runs/gpu_smoke/logs --config.num_epochs=26
