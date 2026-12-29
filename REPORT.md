# DDPO on a TPU v5e with TorchTPU

**The migration succeeded.** The DDPO compressibility experiment runs on one TPU v5e chip and agrees with a GPU run of the original code on all four criteria. It took 5 attempts (0 to 4).

- **Run time of the final successful TPU full run (attempt 4): 12,364 s (3 h 26 min)**, from process launch to exit
- **Run time of the GPU full run: 6,337 s (1 h 46 min)**

## Experiment

DDPO with importance sampling finetunes Stable Diffusion v1.5 (LoRA, fp16) so that its images compress well. The reward is minus the JPEG size in kB. This is the task of Figure 4 (middle) of the paper, run with the README command and its defaults: 100 epochs of 2 images, 200 updates, seed 42. The choice is explained in `SELECTION.md`.

The README says that these defaults "are not meant to achieve good performance". The run tests whether the TPU reproduces the GPU's training, not the paper's final reward.

## TPU against GPU (full runs)

| Metric | TPU | GPU | Difference | Threshold | Pass |
|---|---|---|---|---|---|
| F1 mean reward, all 200 images (kB) | -98.94 | -95.20 | 3.74 | 20 | yes |
| F2 mean reward, last 50 epochs (kB) | -93.92 | -92.33 | 1.59 | 28 | yes |
| F3 mean `clipfrac` | 0.0192 | 0.0208 | 0.0016 | 0.10 | yes |
| F4 images, updates, checkpoints, all values finite | 200, 200, 4, yes | 200, 200, 4, yes | - | equal | yes |

**Why these thresholds.** In Figure 4 (middle) the curves start at about -108 kB with a band of about 28 kB, and the smallest final gap between DDPO and its baseline is also about 28 kB. That gives F2. F1 averages twice as many images, so its threshold is 28 / √2 = 20. `clipfrac` measures the importance ratio that defines this variant of DDPO and is sensitive to numerical errors; 0.10 is a tenth of its range and my own choice. The criteria were committed before the first run and never changed.

**Evidence beyond the criteria.** The thresholds are wide, so I also checked the reward more closely:

- **Same noise, same images.** With identical prompts and noise, the untrained model earns -99.71 kB on the TPU and -99.82 kB on the GPU (24 images; paired difference 0.11 ± 0.30).
- **Two GPU runs differ more than TPU and GPU.** A second GPU run of the original code with another noise draw has a mean reward of -102.64 kB, 7.4 kB below the reference run. The TPU run lies between the two.

**Limits.** There is one TPU full run of the final code, and two GPU runs are a small sample of the spread. `curves.pdf` shows reward, training loss, `approx_kl` and `clipfrac`. The loss is close to +1 or -1 by construction and says little. The `approx_kl` and `clipfrac` spike near epoch 70 occurs only in the GPU reference run; I did not look for its cause.

## Attempts

| Attempt | Type | Outcome | Exit | Wall time | Attempt issue | Error issue | Fixed by | PR |
|---|---|---|---|---|---|---|---|---|
| 0 | smoke | original code: the Stable Diffusion pipeline does not load | 1 | 65 s | [#18](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/issues/18) | E12 [#13](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/issues/13) | transformers 4.34.1 with accelerate 0.20.3 (environment only) | [#12](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/pull/12) |
| 1 | smoke | passes the smoke check | 0 | 3,611 s | - | - | - | [#19](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/pull/19) |
| 2 | full | completes and passes F1 to F4, fails A.2: the sampler's fp16 noise is not a standard normal | 0 | 13,271 s | [#34](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/issues/34) | none (silent) | commit `38d24b5` | [#21](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/pull/21) |
| 3 | smoke | passes the smoke check | 0 | 3,517 s | - | - | - | [#35](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/pull/35) |
| 4 | full | **meets all of Part A** | 0 | 12,364 s | - | - | - | [#37](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/pull/37) |

## Code changes

| Commit | Change | Trigger |
|---|---|---|
| `906f219` | accelerate uses the TPU | it silently fell back to the CPU (E15 [#16](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/issues/16)) |
| `b854d9d` | fp16 autocast and loss scaling set up for the TPU | "fp16 mixed precision requires a GPU" (E14 [#15](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/issues/15)) |
| `acb1511` | gradients unscaled with ordinary operators | `_amp_foreach_non_finite_check_and_unscale_` is missing (E7 [#7](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/issues/7)) |
| `44212d5` | loss scale kept on the CPU | `_amp_update_scale_` is missing (E10 [#10](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/issues/10)) |
| `b3db0f3` | softmax and normalization layers run in fp32 under autocast, as on CUDA | silent: found by a probe before attempt 1 |
| `054a9aa` | matrix products in "high" precision instead of "medium" | silent: found by a probe before attempt 1 |
| `38d24b5` | the sampler's noise is drawn in fp32, then cast to fp16 | silent: found after attempt 2 ([#34](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/issues/34)) |

In total 118 lines were added and 1 deleted: one original file changed (`scripts/train.py`) and one new file (`ddpo_pytorch/tpu.py`). See `final_vs_original.diff`.

**The last one is worth knowing.** `torch.randn` in fp16 on TorchTPU 0.3.0 returns only 1,024 distinct values, none beyond 3.5 standard deviations, and gives no message. CUDA draws in fp32 and casts. Attempt 2 passed every criterion with this noise. It showed only because the reward was 11.2 kB below the GPU's, more than sampling chance explains. On fixed images the coarse noise lowers the reward by about 3.5 kB on either device; the rest, about 7.7 kB, is close to the 7.4 kB between two GPU runs.

## Errors

32 distinct errors or warnings (23 errors, 9 warnings) in 65 occurrences. Each has its own issue, and all are closed.

| By | Distinct (occurrences) |
|---|---|
| Category | tooling 12 (14), portability 6 (22), env 4 (4), infra 4 (8), device 2 (2), unsupported op 2 (2), numerics 1 (5), other 1 (8) |
| Host | TPU VM 15 (41), local 12 (14), GPU VM 5 (10) |
| Phase | selection and setup 13 (15), migration 18 (49), reporting 1 (1) |

- **Fixed in the code:** E7, E10 (missing operators), E14, E15 (fp16 and device selection in accelerate).
- **Fixed in the environment:** E5, E6 (GPU VM without `ensurepip`), E12, E13 (transformers and accelerate versions), E18 (local plotting).
- **Fixed in my own scripts or commands:** E1, E11, E23, E26, E28, E30, E32.
- **Resolved by retrying or waiting:** E2 (no GPU capacity in the zone), E3 (SSH right after boot), E19 (tool permission check), E27 (GitHub timeout), E31 (expired gcloud login, renewed by the user).
- **Nothing to fix:** E20, E21, E29.
- **Ignored, closed as not planned:** E4, E8, E9, E16, E17, E22, E24, E25 (deprecation, performance and default-value warnings).
- **Occurred only outside attempts:** E1 to E7, E10, E11, E13 to E15, E18 to E21, E23, E27 to E30, E32. **Still open:** none.
- **Recorded late:** E22, E24 and E25 appear in the logs from the first runs on, but I recorded them only after attempt 2.

## Cost

| Machine | Hours | Price per hour | Cost |
|---|---|---|---|
| TPU v5e | 13.51 | $1.20 | $16.21 |
| g2-standard-8 (L4) | 9.31 | $0.8536 | $7.95 |

Hours run from each start command to the end of the stop command, so they are not the run time of the experiment. They include about 3.2 h (TPU) and 4.8 h (GPU), $7.87 together, in which the VMs were idle but could not be stopped, because the gcloud login had expired.

| Phase | API calls | Input | Cache write | Cache read | Output | Cost | Agent operation (min) |
|---|---|---|---|---|---|---|---|
| selection and setup | 36 | 78 | 366,028 | 4,267,342 | 73,017 | $5.24 | 10.3 |
| migration | 72 | 166 | 404,539 | 13,510,657 | 78,403 | $7.51 | 51.5 |
| reporting | 5 | 12 | 195,334 | 829,968 | 12,714 | $1.98 | 4.1 |
| **total** | 113 | 256 | 965,901 | 18,607,967 | 164,134 | $14.73 | 66.0 |

- Token costs use the Claude Opus 5.5 list prices set in the migration prompt. The session ran on `claude-opus-5-6`, with 8 calls by `claude-haiku-5-5` subagents, so the real bill may differ.
- Agent operation time excludes every training run and the wait for the login. The agent did other work during the runs, so its true working time is longer.
- Usage stops at the moment the transcript was copied, just before this report was committed.

## Reproduce

Python 3.12 on the TPU VM. Install the exact versions in `trace/attempt-4/pip_freeze.txt` (add `--extra-index-url https://download.pytorch.org/whl/cpu`), then:

```
accelerate launch scripts/train.py
```
