# SELECTION: DDPO (SLUG: `ddpo`)

- SLUG: **ddpo**
- Paper: Black et al., *Training Diffusion Models with Reinforcement Learning*, arXiv 2305.13301
- Code: https://github.com/kvablack/ddpo-pytorch @ 1958463f020112c9a7bc85768d296daacc2e1b4b
- Headline claim: DDPO, a policy-gradient method, adapts text-to-image diffusion models to a reward function and beats reward-weighted regression (Figure 4).

## Candidates

"Images" is the number of images generated and trained on by the shipped command on one device. Each image costs 50 denoising steps of sampling and 50 forward-backward passes through the UNet, both with classifier-free guidance. The times are my estimates before any run, at 10 to 20 s per image.

| Experiment | Model | Prompts, reward | Paper result | Script or config | Images | Estimated time, one chip | Fits v5e-1 (16 GB, 4 h) |
|---|---|---|---|---|---|---|---|
| Compressibility, `config/base.py` (the script's default) | SD v1.5 + LoRA | 398 ImageNet animals, JPEG size | Figure 4, middle (same task and algorithm; the paper uses SD v1.4, a full finetune and 256 images per epoch) | yes, README "Usage" | 100 x 2 = 200 | 0.5 to 1.2 h | **yes** (README: under 10 GB with LoRA) |
| Compressibility, `config/dgx.py:compressibility` | SD v1.4 + LoRA | same | Figure 4, middle | yes | 100 x 32 = 3,200 (25,600 on the author's 8 GPUs) | 9 to 18 h | no |
| Incompressibility, `config/dgx.py:incompressibility` | SD v1.4 + LoRA | same, sign flipped | Figure 4, right | yes | 3,200 | 9 to 18 h | no |
| Aesthetic quality, `config/dgx.py:aesthetic` | SD v1.4 + LoRA | 45 animals, LAION predictor | Figure 4, left; Table 1 | yes | 200 x 32 = 6,400 | 18 to 36 h | no |
| Prompt alignment, `config/dgx.py:prompt_image_alignment` | SD v1.4 + LoRA | 45 animals x 3 activities, LLaVA + BERTScore | Figure 5 | yes | 200 x 48 = 9,600 | over 27 h, plus GPUs for a LLaVA server | no |

## Chosen: compressibility with the default configuration

This is DDPO with importance sampling on the JPEG-compressibility reward, the task of Figure 4 (middle), which carries the headline claim. It is the README's "Usage" command and the only shipped configuration that finishes on one chip within 4 hours without changing hyperparameters. It runs the same code path as the DGX configurations: sampling with log-probabilities, reward, per-prompt statistics, clipped importance-sampling loss, LoRA updates, checkpoints. **Limitation:** the README says that these defaults "are not meant to achieve good performance". With 200 reward queries, against about 45,000 in Figure 4, the run is not expected to reproduce the improvement of Figure 4. It tests whether the TPU reproduces the GPU's training behavior, not the paper's final reward.

### Exact command (README, "Usage")

```bash
accelerate launch scripts/train.py
```

Additions that do not change the experiment: `WANDB_MODE=offline` (the README suggests disabling wandb; offline mode keeps every logged value on disk) and `--config.logdir=<run directory>` for the checkpoints. Smoke runs add one cap, `--config.num_epochs=26`: 52 optimizer updates, 52 images, and the checkpoint save of epoch 20.

### Hyperparameters (`config/base.py`)

| Setting | Value |
|---|---|
| Model | `runwayml/stable-diffusion-v1-5`, revision `main` (the Hub now redirects this name to `stable-diffusion-v1-5/stable-diffusion-v1-5`; ungated) |
| Trained weights | LoRA attention layers of the UNet (float32); frozen weights in fp16 |
| Mixed precision | fp16 |
| Epochs | 100; checkpoint every 20 epochs (epochs 20, 40, 60, 80) |
| Images per epoch | 2 batches of 1 image |
| Sampler | DDIM, 50 steps, eta 1.0, guidance scale 5.0 |
| Training | batch 1, gradient accumulation 1 image (50 timesteps), 2 updates per epoch, 1 inner epoch, guidance on |
| Optimizer | AdamW, learning rate 3e-4, betas 0.9 / 0.999, weight decay 1e-4, eps 1e-8, gradient norm clip 1.0 |
| PPO | clip range 1e-4, advantage clip 5 |
| Prompts, reward | `imagenet_animals`; `jpeg_compressibility` (minus the JPEG size in kB at quality 95, 512x512) |
| Per-prompt statistics | buffer 16, minimum count 16 |
| Seed | 42 |

There is no separate evaluation: the reward of the images sampled in each epoch is the paper's performance measure (Figure 4: "attained reward as a function of the number of queries to the reward function").

## Consistency criteria (A.3)

Written before any run on the GPU or the TPU. The reference is one GPU full run of the original code with the same seed (42).

**What can and cannot match.** Prompts come from Python's `random` module, so both devices should draw the same prompt sequence. Noise (initial latents, DDIM noise, the order of timesteps) comes from the device's generator, and CUDA and TPU generators produce different numbers. So the images differ, as they would between two GPU seeds, and the comparison must be statistical.

**Scale from the paper.** In Figure 4 (middle), the compressibility curves start at about -108 kB with a shaded band of about +/-28 kB (-80 to -136 kB). The final gap between DDPO (about -10 kB) and the best RWR variant (about -38 kB) is also about 28 kB: a 28 kB difference is the smallest one on which the paper's claim rests. Figure 4's values are read from the plot, as the paper prints no numbers.

### Full run

| Metric | Threshold | Justification |
|---|---|---|
| F1: mean reward over all 200 images (kB) | absolute difference <= 20 | Average height of the reward curve in Figure 4. 28 / sqrt(2) = 20, because F1 averages twice as many images as F2. |
| F2: mean reward over the last 50 epochs, 100 images (kB) | absolute difference <= 28 | Level reached after training, the quantity on which Figure 4 ranks the methods. Threshold: the band and the smallest gap described above. |
| F3: mean fraction of clipped importance ratios (`clipfrac`) over all updates | absolute difference <= 0.10 | The importance ratio is what defines DDPO-IS (Section 4.3; clip range 1e-4, Appendix D). It is sensitive to numerical errors, since the clip range is only 1e-4. 0.10 is one tenth of the metric's range. |
| F4: work done | equal | 200 images, 200 optimizer updates, checkpoints at epochs 20, 40, 60 and 80, and every logged reward, loss and `approx_kl` finite. |

The loss is not a criterion: with two images per epoch the normalized advantages are +1 and -1, so the loss is close to +1 or -1 whatever the model does. `approx_kl` and the reward's standard deviation are reported without a threshold.

### Smoke run (looser)

| Metric | Threshold | Justification |
|---|---|---|
| S1: mean reward over the 52 images (kB) | absolute difference <= 40 | F2's threshold scaled to 52 images: 28 x sqrt(100 / 52) = 39. |
| S2: mean `clipfrac` | absolute difference <= 0.15 | Looser F3, with a quarter of the updates. |
| S3: work done | equal | 52 images, 52 updates, the checkpoint of epoch 20, all logged values finite. |
