#!/bin/bash
# working directory: ~/ddpo/repo at f0260aa6778ad617178948414d11c7203147cbba
export HF_HOME=/home/huisun/ddpo/hf PYTHONUNBUFFERED=1 WANDB_MODE=offline WANDB_DIR=/home/huisun/ddpo/runs/attempt-3
/home/huisun/ddpo/venv/bin/accelerate launch scripts/train.py --config.logdir=/home/huisun/ddpo/runs/attempt-3/logs --config.num_epochs=26
