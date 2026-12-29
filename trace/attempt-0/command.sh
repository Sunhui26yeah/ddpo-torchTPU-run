#!/bin/bash
# working directory: ~/ddpo/repo at a7fcd4a42215ee5f54029d5a8e6c659c830c1735
export HF_HOME=/home/huisun/ddpo/hf PYTHONUNBUFFERED=1 WANDB_MODE=offline WANDB_DIR=/home/huisun/ddpo/runs/attempt-0
/home/huisun/ddpo/venv/bin/accelerate launch scripts/train.py --config.logdir=/home/huisun/ddpo/runs/attempt-0/logs --config.num_epochs=26
