---
url: https://github.com/inspiredlabs/recursive-distillation/blob/main/docs/VALIDATION.md
status: work-in-progress
---

# Recursive Distillation

## Validating the Method

**17 December 2026 · Apple M4 · MLX · text and image-input checks**

Can a smaller quantized Qwen3-VL-2B recover text quality without losing the ability to answer from an image? The 3-bit adapter passed the predeclared text perplexity gate, but a separate image-input check found no improvement over the previous 3-bit adapter. Both misread two printed codes that the adapted 4-bit teacher read correctly. Perplexity is lower-is-better; neither result establishes general-chat or real-world vision quality.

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

### Check the vision path

The earlier perplexity and application smoke tests used `mlx_lm` and text messages. They did not pass an image through the model's vision tower. To exercise that path, [`scripts/eval_vision.py`](../scripts/eval_vision.py) generated eight deterministic images in four matched pairs: red/blue square, left/right position of a red square, two-character codes `M4`/`A7`, and two/four circles. Each pair used the same prompt, so a correct change in answer requires the image. `mlx-vlm` 0.8.5 loaded each pinned checkpoint and optional LoRA in a separate process, offline, with temperature 0 and at most 20 output tokens. The [raw replies and image hashes](../evidence/vision-smoke-2026-12-17.json) are retained.

| Model and adapter | Correct image answers | Exact requested format | OCR replies for `M4` / `A7` |
| --- | ---: | ---: | --- |
| Original 3-bit base | 6/8 | 4/8 | `N4` / `AT` |
| 3-bit generation 2, uncut control | 6/8 | 4/8 | `N4` / `AT` |
| **3-bit stronger-anchor retry** | **6/8** | **5/8** | `N4` / `AT` |
| Original 4-bit base | 7/8 | 7/8 | `M4` / `at` |
| Adapted 4-bit teacher | 8/8 | 8/8 | `M4` / `a7` |

All five variants answered both color, both position, and both counting questions correctly. Content scoring accepted a reply containing the sole correct choice even when it was a sentence; exact-format scoring required only the requested word or code. The new 3-bit adapter's one-point exact-format gain is **not a vision-quality gain**: it made the same two OCR errors as its uncut control. The original 4-bit checkpoint read `M4` but misread `A7`; its text-trained adapter answered both codes correctly on these fixtures. The 3-bit and 4-bit checkpoints have **315 byte-identical vision-tower tensors** (813,914,112 bytes), while their language weights have different 3-bit and 4-bit quantization. The winning 3-bit adapter has 224 language-layer tensors and no vision-tower tensors. This narrows the likely source of the OCR gap to the language/fusion path, but eight examples do not isolate a causal mechanism. These synthetic cases establish that the adapter loads and answers image-conditioned prompts, but do not test photographs, fine-grained perception, or the full application. The current `arm-bricks` `LocalBackend` still uses `mlx_lm` text input, so this separate test does not make that application vision-capable.

### Avoid this footgun!

The initial result invited a false conclusion: **15.469 text perplexity** passed the 3-bit gate, but did not validate a vision-language replacement. [`train_kd.py`](../scripts/train_kd.py) encoded Markdown text and called teacher and student on token IDs. Its 224 saved LoRA tensors affect language layers 12–27; no image entered the training loss. The previous and new 3-bit adapters each answered only 6/8 image questions correctly and both read `M4` as `N4` and `A7` as `AT`. The unchanged, byte-identical ViT weights do not identify the failure as a ViT defect. Predeclare an image gate, use a vision-capable path for teacher, control, and candidate on the same held-out images, and train with image-conditioned supervision if visual quality is the objective. Keep 4-bit available until the visual and full-application checks pass. This image check was added after the text run; it is a diagnostic, not a retrospectively predeclared gate.

With `mlx-vlm==0.8.5` installed, the same offline smoke test can be rerun against the pinned, cached 3-bit checkpoint. The script also accepts a local snapshot path; omit `--adapter-path` to check the unmodified base.

```sh
HF_HUB_OFFLINE=1 python scripts/eval_vision.py \
  --model mlx-community/Qwen3-VL-2B-Instruct-3bit \
  --revision 8446e78c2ba4b453491e7507ea1cafd5cd678707 \
  --adapter-path /path/to/3bit-retry-strong-anchor \
  --label 3bit-adapted
```

**Decision:** The 3-bit hypothesis passed the held-out **text** gate, but did not improve this image check and did not match the 4-bit teacher's OCR. Keep the 4-bit model and all original bases for visual tasks until a larger, task-representative image evaluation and the complete application loop pass. An isolated 8-bit teacher can be downloaded again at the pinned revision if retraining is needed.

### Image-conditioned follow-up

The [bounded vision pilot](VISION_PILOT.md) subsequently trained the 3-bit language path on actual image–question–answer pairs. Its 32-step supervised adapter improved synthetic OCR from **10/32 to 29/32** on a code-disjoint holdout and repeated **14/32 to 29/32** on a new, untouched 32-image confirmation set. A blank-image control scored **0/32**. Standard image-conditioned KD reached **25/32**; the adapted 4-bit teacher itself scored **14/32** on the first set. These are exact-answer synthetic OCR results, not evidence of general vision quality. The supervised adapter raised held-out text perplexity from **15.469 to 15.943** (+3.06%), so it remains an experiment under `.cache`, not the application default. The original checkpoints and adapters are retained.

### Verified 8-bit teacher and text replay

The [next bounded run](VISION_REPLAY.md) restored the pinned 8-bit checkpoint and checked all generated training pairs. It answered **29/64** training and **12/32** held-out codes exactly. Image KD therefore used teacher probabilities only on verified teacher-correct pairs, while every image kept a known-answer loss; each update also replayed training-set text. That adapter reached **29/32** on the first OCR set, **28/32** on the repeated confirmation set, and **14.869** text perplexity. The matched **no-teacher** replay control reached **29/32**, **29/32**, and **14.664** respectively, with lower peak memory. The 8-bit teacher did not add value on these measured sets. The confirmation set was seen in the prior pilot, and neither run establishes real-world vision quality or application readiness.

### Reproduce the gate

Use `mlx` and `mlx-lm`, cached pinned models, and disjoint training and evaluation directories. Keep generated adapters under `.cache` rather than in Git. [The trainer](../scripts/train_kd.py) has an explicit output path and refuses to overwrite it. To score a candidate with the same equation and window order, run:

```sh
HF_HUB_OFFLINE=1 python scripts/eval_perplexity.py \
  --heldout-dir /path/to/heldout --windows 64 --seq 512 \
  --adapter-path "$HOME/.cache/recursive-distillation/3bit-retry-strong-anchor"
```

The portable evaluator reproduced **15.469** on the original held-out files. The machine-local winning adapter currently resides in `Documents/Codex/arm-bricks-distillation-2026-12-17/3bit-retry-strong-anchor`; copy it to that cache path only after checking free space and its checksum. Its `run.json` records the exact training options and source paths. The [workflow](WORKFLOW.md) explains the read-only plan, confirmation, evaluation, and rollback sequence.
