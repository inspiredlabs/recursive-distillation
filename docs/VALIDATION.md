# Recursive Distillation

## Validating the Method

**17 December 2026 · Apple M4 · MLX · text-only evaluation**

The test asks whether a quantized student can recover quality through repeated, bounded knowledge transfer while its base weights stay unchanged. Success means lower perplexity on held-out text and a working application load. Perplexity is lower-is-better. These results are specific to this corpus; they do not establish visual or general-chat quality.

### Models and data

| Role | Hugging Face model | Cached revision |
| --- | --- | --- |
| 8-bit teacher | [`mlx-community/Qwen3-VL-2B-Instruct-8bit`](https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-8bit) | `b0338e0e843d8e1befe873d144b81fefdc47efa6` |
| 4-bit base | [`mlx-community/Qwen3-VL-2B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-4bit) | `9c4f5209e57b31f4b9dfba735de3fb983739c9cc` |
| 3-bit base | [`mlx-community/Qwen3-VL-2B-Instruct-3bit`](https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-3bit) | `8446e78c2ba4b453491e7507ea1cafd5cd678707` |

### Storage and generation profile

The pinned base checkpoints occupy the following space in the local Hugging Face cache. The sizes are physical `du -sk` measurements of each model cache directory on 17 December 2026; `du -sh` rounds them to 1.7G and 1.5G. Snapshot entries are symlinks into each directory's `blobs/`, so counting snapshot and blob sizes separately would double-count storage.

| Base checkpoint | Cache size | Held-out text perplexity, unmodified | Generation speed | Peak inference memory |
| --- | ---: | ---: | ---: | ---: |
| 4-bit | 1,755,920 KiB (1.675 GiB) | 13.468 | 236 tokens/s | 1.07 GB |
| 3-bit | 1,545,920 KiB (1.474 GiB) | 30.386 | 273 tokens/s | 0.86 GB |

The 3-bit base uses 210,000 KiB (about 205 MiB, 12.0%) less cache space. The generation figures were supplied from an earlier benchmark, without its raw log or prompt and token-count settings; they have **not** been reproduced here and do not measure the new adapters. They suggest 15.7% faster generation and 19.6% lower peak inference memory for the unmodified 3-bit model. The perplexities come from `arm-bricks/apps/latency_lab/evals/llm_perplexity.py` on the held-out text described below. That script scores text and elapsed evaluation time; it does not measure generation speed or peak inference memory. The 3.99 GB peak reported later is **training** memory for a two-model distillation run, not the 3-bit inference figure.

The trainer consumed 11 `arm-bricks/docs/howto/*.md` files (concatenated text SHA-256 `465029fca671da37a153e6dc504fe2345be43f26504af5609643e9b422a33816`). Fourteen `arm-bricks/docs/design/*.md` files were held out. The same evaluator scored 64 windows of 512 tokens, or 32,768 tokens, for each candidate. This is a narrow in-repository holdout; some topic overlap is possible.

The checkpoint tokenizers were checked for compatibility. [The bounded MLX trainer](../scripts/train_kd.py) freezes each base and trains rank-8 LoRA on the student's last 16 transformer layers. It minimizes cross-entropy against full-vocabulary teacher probabilities, with Adam learning rate `1e-5`, epsilon `1e-6`, sequence length 128, and no dropout. Each later generation starts from a previous student adapter and mixes teacher probabilities with frozen previous-student probabilities. The original bases remain untouched.

### 8-bit to 4-bit

The 8-bit checkpoint was staged only under `~/.cache/arm-bricks-distillation/teacher-8bit`. Generation 1 trained for 64 iterations. Generation 2 started from generation 1 and used a 50:50 mix of 8-bit teacher and frozen generation-1 probabilities, also for 64 iterations.

| Candidate | Held-out perplexity | Change from original 4-bit |
| --- | ---: | ---: |
| 8-bit teacher | 11.958 | — |
| Original 4-bit | 13.468 | baseline |
| 4-bit generation 1 | 12.841 | −4.66% |
| **4-bit generation 2** | **12.703** | **−5.68%** |

Generation 2 remained 6.23% above the 8-bit teacher. It loaded in `arm-bricks` through `ARM_BRICKS_LLM4_ADAPTER` and returned `READY.` in a small chat smoke test. After deleting the isolated 8-bit cache, an offline evaluation still returned 12.703. That deletion reclaimed **2,610,548 KiB (2.4896 GiB)**. The shared Hugging Face hub and original 4-bit base were unchanged. This is a quality gain, not a reduction in the 4-bit weights: keeping both 4-bit adapters costs about 38 MiB.

### Improved 4-bit to 3-bit

Before this follow-up, the original 3-bit base scored **30.386**, a first 3-bit student scored **17.171**, and an anchored second generation scored **16.485**. The latter was the uncut control. Its earlier training used the original 4-bit teacher, not the improved 4-bit adapter.

The preregistered comparison was the 4-bit relative improvement of 5.68%, requiring the next 3-bit candidate to score **≤15.55** against the 16.485 control. Both follow-ups used the improved 4-bit generation-2 adapter as teacher and initialized from the unchanged 3-bit generation-2 adapter:

| Candidate | Teacher : previous-student probability mix | Iterations | Held-out perplexity | Change from 16.485 |
| --- | ---: | ---: | ---: | ---: |
| 3-bit generation 2, uncut control | earlier run | — | 16.485 | baseline |
| 3-bit generation 3 | 50:50 | 64 | 15.732 | −4.57% |
| **3-bit stronger-anchor retry** | **75:25** | **88** | **15.469** | **−6.16%** |

The first follow-up improved quality but missed the matching-gain gate. One stronger-anchor retry met it. The winning adapter is 19 MiB (`adapters.safetensors` SHA-256 `b819c949b8673c0ed85832c5532d0523573d0c790ce65caab43c3ba175d2846b`). It loaded via `ARM_BRICKS_LLM3_ADAPTER` in `arm-bricks` and returned `READY.`. The retry peaked at 3.99 GB of MLX memory. The 3-bit result still has 21.77% higher perplexity than the improved 4-bit teacher (15.469 versus 12.703).

**Decision:** The 3-bit hypothesis passed this held-out text gate. Keep the 4-bit model and all original bases until visual input and the complete application loop are separately checked. The adapter alone does not replace the 4-bit base for all tasks. An isolated 8-bit teacher can be downloaded again at the pinned revision if retraining is needed.

### Reproduce the gate

Use `mlx` and `mlx-lm`, cached pinned models, and disjoint training and evaluation directories. Keep generated adapters under `.cache` rather than in Git. [The trainer](../scripts/train_kd.py) has an explicit output path and refuses to overwrite it. To score a candidate with the same equation and window order, run:

```sh
HF_HUB_OFFLINE=1 python scripts/eval_perplexity.py \
  --heldout-dir /path/to/heldout --windows 64 --seq 512 \
  --adapter-path "$HOME/.cache/recursive-distillation/3bit-retry-strong-anchor"
```

The portable evaluator reproduced **15.469** on the original held-out files. The machine-local winning adapter currently resides in `Documents/Codex/arm-bricks-distillation-2026-12-17/3bit-retry-strong-anchor`; copy it to that cache path only after checking free space and its checksum. Its `run.json` records the exact training options and source paths. The [workflow](WORKFLOW.md) explains the read-only plan, confirmation, evaluation, and rollback sequence.
