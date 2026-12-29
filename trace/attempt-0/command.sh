#!/bin/bash
# working directory: ~/ddpo/repo on the TPU VM, at the head of this branch when the attempt was launched
export HF_HOME=~/ddpo/hf PYTHONUNBUFFERED=1 WANDB_MODE=offline WANDB_DIR=~/ddpo/runs/attempt-0
~/ddpo/venv/bin/accelerate launch scripts/train.py --config.logdir=~/ddpo/runs/attempt-0/logs --config.num_epochs=26
