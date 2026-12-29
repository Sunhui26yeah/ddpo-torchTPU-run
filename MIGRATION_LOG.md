# Migration log

## Machines

| | TPU VM | GPU VM |
|---|---|---|
| Name, zone | `issta-v5e1`, us-south1-a | `issta-g2`, us-east4-a |
| Hardware | `v5litepod-1` (V5LITE_POD, 1x1) | g2-standard-8, one NVIDIA L4 (24 GB) |
| Image | `v2-alpha-tpuv5-lite` | Deep Learning VM, Ubuntu 22.04, driver 580.196.07 |
| Python, torch | 3.12.16, torch 2.15.0+cpu, torch_tpu 0.3.0 | 3.10.12, torch 2.1.1+cu121 |
| diffusers, transformers, accelerate | 0.17.1, 4.34.1, 0.20.3 | 0.17.1, 4.30.2, 0.17.0 (the repository's pins) |

Both matched the required hardware. torch_tpu needs Python 3.11 or later; I use 3.12, which is why transformers, accelerate and tokenizers are newer on the TPU than the repository's pins. The model name `runwayml/stable-diffusion-v1-5` now redirects to an ungated copy, so no permission was needed. No dataset was deleted.

## Attempts

| Attempt | Type | Outcome | Exit | Wall time | Attempt issue | Error issue | Fixed by | PR |
|---|---|---|---|---|---|---|---|---|
| 0 | smoke | original code: the Stable Diffusion pipeline does not load | 1 | 65 s | [#18](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/issues/18) | E12 [#13](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/issues/13) | transformers 4.34.1 with accelerate 0.20.3 (environment only) | [#12](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/pull/12) |
| 1 | smoke | passes the smoke check | 0 | 3,611 s | - | - | - | [#19](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/pull/19) |
| 2 | full | completes and passes F1 to F4, fails A.2: the sampler's fp16 noise is not a standard normal | 0 | 13,271 s | [#34](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/issues/34) | none (silent) | commit `38d24b5` | [#21](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/pull/21) |
| 3 | smoke | passes the smoke check | 0 | 3,517 s | - | - | - | [#35](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/pull/35) |
| 4 | full | **meets all of Part A** | 0 | 12,364 s | - | - | - | [#37](https://github.com/Sunhui26yeah/ddpo-torchTPU-run/pull/37) |

GPU runs of the original code: smoke 1,656 s, full 6,337 s (`trace/gpu_smoke/`, `trace/gpu_full/`). One extra GPU run with another noise draw, 6,387 s, is not a reference run (`trace/probes/gpu_other_noise/`).

## Excluded intervals (UTC)

Training runs, overlapping ones merged:

- 2026-12-29T04:07:43Z to 2026-12-29T09:26:00Z
- 2026-12-29T10:15:35Z to 2026-12-29T11:14:13Z
- 2026-12-29T11:16:08Z to 2026-12-29T14:42:12Z

Waiting for the user:

- 2026-12-29T14:42:12Z to 2026-12-29T17:51:50Z: the gcloud login had expired (E31) and only the user could renew it. The email was sent at about 12:50Z. Before 14:42Z the TPU run was still going.

## Decisions

- **Attempt 2 was repeated although it passed every criterion.** Its reward was lower than the GPU's by more than chance alone explains. The check that followed showed that TorchTPU's fp16 random generator is too coarse, so the experiment was not unchanged (A.2). The criteria were not changed at any time.
- **An extra GPU run was added** to learn how much two GPU runs of the original code differ. It cost about $1.51.
- **The VMs stayed on after their runs ended**, because they could not be stopped without the login: 3.2 h for the TPU VM and 4.8 h for the GPU VM, about $7.87 together.
- **Commit messages name Claude Opus 5.5**, as the migration prompt prescribes. The session ran on `claude-opus-5-6`.

## Final state

- **Final code commit:** `38d24b5`, the last code change; attempt 4 ran at `94a9fff`, which adds trace files only.
- **Part A holds:** yes.
  - A.1 Completes: attempt 4 exits with code 0 without an exception, trains 100 epochs and writes the 4 checkpoints.
  - A.2 Unchanged experiment: the README command with the defaults of `config/base.py` (100 epochs, 2 images per epoch, seed 42, fp16). All 100 logged prompts equal those of the GPU run.
  - A.3 Consistent with the GPU: F1 to F4 all pass (table in `REPORT.md`). The criteria were committed before the first run.
- **First completed on the TPU (exit code 0):** attempt 1 (smoke); first full run: attempt 2.
- **First met the consistency criteria:** attempt 2 by its numbers, but with faulty noise; attempt 4 is the first that meets all of Part A.
- **Run time of the final successful TPU full run (attempt 4): 12,364 s (3 h 26 min)**, from process launch to exit
- **Run time of the GPU full run: 6,337 s (1 h 46 min)**
- Total wall time over all attempts: 32,828 s (9 h 7 min). This is not the run time of the experiment.
- **Known limitation:** accelerate stores only CUDA's generator state in a checkpoint, so a run resumed on the TPU would not continue the same noise sequence. Resuming is not part of this experiment.
