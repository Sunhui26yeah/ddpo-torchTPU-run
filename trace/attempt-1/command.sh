#!/bin/bash
# working directory: ~/ddpo/repo at a5371b450085ffecb3c89c9b64a37f454c6f89ac
export HF_HOME=/home/huisun/ddpo/hf PYTHONUNBUFFERED=1 WANDB_MODE=offline WANDB_DIR=/home/huisun/ddpo/runs/attempt-1
/home/huisun/ddpo/venv/bin/accelerate launch scripts/train.py --config.logdir=/home/huisun/ddpo/runs/attempt-1/logs --config.num_epochs=26
