---
url: https://github.com/inspiredlabs/recursive-distillation/blob/main/docs/VALIDATION.md
status: work-in-progress
---

# Validating the Method

**18 December 2026 · Apple M4 · Qwen3-VL-2B-Instruct**

The adapted 3-bit model recovered much of its text quality. It still missed eight of 18 document questions. **Keep the adapted 4-bit model for this workload.** The [application comparison](VISION_REAL.md) includes the 38 questions, both models’ answers and the same prompts with white images.

## Compare the right checkpoints

| Configuration | Text perplexity ↓ | What changed |
| --- | ---: | --- |
| 8-bit base | 11.958 | Teacher for the 4-bit runs |
| 4-bit base | 13.468 | 1,755,920 KiB on disk |
| 4-bit generation 1 | 12.841 | 64 updates with the 8-bit teacher |
| **4-bit generation 2** | **12.703** | 64 updates with equal weights on teacher and previous student |
| 3-bit base | 30.386 | 1,545,920 KiB on disk |
| 3-bit generation 2 | 16.485 | Starting point for the 3-bit text comparison |
| 3-bit equal mix | 15.732 | 64 updates with the adapted 4-bit teacher |
| 3-bit teacher weight 0.75 | 15.469 | 88 updates, below the planned 15.55 threshold |
| 3-bit image supervision | 15.943 | 32 updates on known image answers |
| **3-bit image supervision with text replay** | **14.664** | 32 updates with a training text window at each step |

The 5.68% reduction compares the original 4-bit base with generation 2. The 6.16% reduction compares the **previous 3-bit adapter** at 16.485 with the text candidate at 15.469. The model used in the application comparison is the later replay adapter. Its perplexity remains 15.44% above 12.703.

The original scorer, `arm-bricks/apps/latency_lab/evals/llm_perplexity.py`, evaluated 64 windows of 512 target tokens from 14 held-out design documents. Training used 11 different how-to documents from the same project. The concatenated training text had SHA-256 `465029fca671da37a153e6dc504fe2345be43f26504af5609643e9b422a33816`. The [portable scorer](../scripts/eval_perplexity.py) reproduced 15.469. The corpus is narrow and topic overlap is possible.

For the original lab corpus, use the local arm-bricks revision `62719d5118fba783ece0f3f3dda923c1078e8214`. The 14 design files, sorted by name and joined with two newlines, had SHA-256 `b5463f849cda3e80a22685a33261ed6e63be472074434f2dbdee91aee43c59a5` before the documentation update. Use that snapshot to compare with the recorded scores. If you change the corpus, score both controls again.

## Avoid this footgun!

The text candidate crossed the threshold and returned a greeting. Neither check sent pixels through the vision transformer. Both 3-bit text adapters answered **6/8** [paired image questions](../evidence/vision-smoke-2026-12-17.json) and made the same errors, reading `M4` as `N4` and `A7` as `AT`. One shorter reply improved the formatting score without correcting an answer.

The 3-bit and 4-bit bases share 315 byte-identical vision tensors. The [text trainer](../scripts/train_kd.py) updates 224 low-rank adapter tensors in language layers 12–27. A shared vision encoder leaves room for differences in how the language model uses its output. These examples alone cannot identify the cause.

## Follow the evidence

| Question | Paired result | Decision |
| --- | --- | --- |
| [Do known image answers help?](VISION_PILOT.md) | 14 to 29 correct on 32 new codes. Text perplexity rose 3.06%. | Add training text to each update. |
| [Does the 8-bit teacher add value?](VISION_REPLAY.md) | 28/32 with teacher probabilities, 29/32 with known answers and text replay. Peak training allocation was 6.316 versus 3.340 GB. | Retain replay without the extra teacher. |
| [Does filtering teacher tokens help?](VISION_GATE.md) | 86 to 87 correct on 112 new codes. | One gain fell short of the required two. |
| [Does combining letter case help?](VISION_CASE.md) | 92 to 90 correct on 112 re-rendered codes. | Reject the change. |
| [Does reading each character separately help?](VISION_SPATIAL.md) | 94 to 98 correct on 112 re-rendered codes with no losses. | Restrict the optional reader to isolated letter–digit pairs. |
| [Does the result transfer to the app?](VISION_REAL.md) | 3-bit scored 15/20 on photos and 10/18 on documents. The 4-bit scores were 16/20 and 16/18. | Keep 4-bit for general image questions. |

Compare scores within each row. The last two code tests reused identities in different fonts. The application test used photographs and document pages with the specialist reader disabled.

## Pin the inputs

| Role | Hugging Face model | Cached revision |
| --- | --- | --- |
| 8-bit teacher | [`mlx-community/Qwen3-VL-2B-Instruct-8bit`](https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-8bit) | `b0338e0e843d8e1befe873d144b81fefdc47efa6` |
| 4-bit base | [`mlx-community/Qwen3-VL-2B-Instruct-4bit`](https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-4bit) | `9c4f5209e57b31f4b9dfba735de3fb983739c9cc` |
| 3-bit base | [`mlx-community/Qwen3-VL-2B-Instruct-3bit`](https://huggingface.co/mlx-community/Qwen3-VL-2B-Instruct-3bit) | `8446e78c2ba4b453491e7507ea1cafd5cd678707` |

The base cache sizes differ by 210,000 KiB, about 205 MiB. Count each physical blob once. The adapters add about 19 MiB each. Both bases remain available, so the difference is a potential saving. The 8-bit teacher was restored for the replay comparison.

Use the [Learning Path](../arm-learning-path/content/learning-paths/laptops-and-desktops/recursive-distillation/validating-the-method.md) to train and score your own pair of adapters. The [workflow](WORKFLOW.md) covers acceptance checks and rollback.
