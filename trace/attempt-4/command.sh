#!/bin/bash
# working directory: ~/ddpo/repo at 94a9fffe591dbe3dfa96dfdd86cab1f9d0c55bdc
export HF_HOME=/home/huisun/ddpo/hf PYTHONUNBUFFERED=1 WANDB_MODE=offline WANDB_DIR=/home/huisun/ddpo/runs/attempt-4
/home/huisun/ddpo/venv/bin/accelerate launch scripts/train.py --config.logdir=/home/huisun/ddpo/runs/attempt-4/logs 
