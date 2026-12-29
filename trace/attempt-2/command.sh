#!/bin/bash
# working directory: ~/ddpo/repo at 68bc1b90dec41ad82d85db4fcc2c153ca7b0b3b9
export HF_HOME=/home/huisun/ddpo/hf PYTHONUNBUFFERED=1 WANDB_MODE=offline WANDB_DIR=/home/huisun/ddpo/runs/attempt-2
/home/huisun/ddpo/venv/bin/accelerate launch scripts/train.py --config.logdir=/home/huisun/ddpo/runs/attempt-2/logs 
