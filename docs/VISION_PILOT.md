---
url: https://github.com/inspiredlabs/recursive-distillation/blob/main/docs/VISION_PILOT.md
status: work-in-progress
---

# Vision-conditioned 3-bit pilot

**17 December 2026 · Apple M4 · exploratory OCR result, not a general vision benchmark**

The [text-only distillation](VALIDATION.md) lowered perplexity but left the 3-bit model's two OCR errors unchanged. This pilot passed actual images and questions through Qwen3-VL during training. The original checkpoints and prior adapter stayed intact; all new adapters and generated PNGs are in `~/.cache/recursive-distillation/vision-pilot-2026-12-17/`.

## What the paper contributes

[Switch-KD](https://arxiv.org/html/2604.14629v1) reports an average **56.5 → 58.8 → 60.1** across ten vision benchmarks for its 0.5B baseline, standard KD, and visual-switch KD. Its ablation checks the switch separately from the basic teacher–student pathway; its loss ablation tests DBiLD separately. Some individual scores fall despite the average gain. These are results for TinyLLaVA with a 3B teacher, **not** a prediction for our quantized Qwen3-VL checkpoints.

We adopted the paper's **image-conditioned language-output comparison and ablation discipline**, not its visual switch or DBiLD. The local 3-bit and 4-bit checkpoints have identical vision-tower tensors, and this small pilot freezes both towers. Switch-KD's student-vision-to-teacher-language route targets a different trainable component and would need its own implementation and control. [Qwen3-VL](https://arxiv.org/abs/2511.21631) routes visual features into the language model, making answer-token training a direct, cheaper first test of the observed OCR gap.

## Controlled comparison

[`scripts/vision_pilot.py`](../scripts/vision_pilot.py) generated **64 training images** and a separate **32-image model-selection holdout** of printed two-character codes. Code combinations do not overlap. Sixteen holdout images use the training font Arial; sixteen use unseen Times New Roman. Every image has the same question, so the code cannot be inferred from the prompt. The test used greedy exact-answer scoring. The previous 3-bit adapter initialized every trained student. Only rank-8 LoRA in the last 16 language layers was trainable; the vision tower and base remained frozen.

The supervised control used answer-token cross-entropy. The KD arm used **70% gold answer loss plus 30% full-vocabulary teacher loss**, with the same image and question passed to the adapted 4-bit teacher. Both main arms used 32 distinct images, the same order, and learning rate `1e-5`. A shorter supervised run and a lower-rate run probed the compute–quality tradeoff. The same 14 Markdown files and 32,768 tokens from the earlier text benchmark supplied the text regression check.

| Candidate | 32-image holdout | Text perplexity ↓ | Training time / peak MLX memory |
| --- | ---: | ---: | ---: |
| Previous 3-bit adapter | 10/32 | 15.469 | — |
| Adapted 4-bit teacher | 14/32 | 12.703 from earlier text run | — |
| Supervised, 16 steps | 23/32 | 15.889 | 6 s / 3.0 GB |
| Supervised, 32 steps, `3e-6` | 25/32 | 15.605 | 12 s / 2.9 GB |
| Image-conditioned KD, 32 steps | 25/32 | 15.506 | 18 s / 5.0 GB |
| **Supervised, 32 steps, `1e-5`** | **29/32** | **15.943** | 12 s / 2.8 GB |
| Same supervised adapter, **blank images** | **0/32** | — | inference only |

The best supervised adapter gained **19 correct answers with no lost correct answers** relative to the previous 3-bit adapter on that holdout. It answered `M4` and `A7` correctly on the earlier eight-image check (8/8 content answers versus 6/8 before). Those two codes also appear in the model-selection holdout, so the earlier check is a regression diagnostic, **not a second independent holdout**. The 4-bit teacher's 14/32 on the harder set helps explain the weaker KD result; it does not establish the sole cause.

After choosing the supervised 32-step adapter, we generated an **untouched confirmation split**: 32 new code combinations disjoint from training and model selection, with 16 Courier and 16 Times New Roman images. The previous 3-bit adapter scored **14/32**; the selected adapter scored **29/32** (Courier 14/16, Times 15/16). The all-white image ablation on the first holdout scored 0/32, supporting that the trained model uses visual input. The confirmation check was not used for training or adapter selection. [Raw outputs, image hashes, and run metadata](../evidence/vision-pilot-2026-12-17/summary.json) are retained; the images can be regenerated from the fixed seeds.

## Decision and limits

Keep the **supervised 32-step adapter** as the OCR experiment winner (`adapters.safetensors` SHA-256 `590f3ada22eb5c325bed700a41c3cd511c71a5f228562a2477393aa61c7036ab`). Do **not** switch the application default yet: text perplexity increased **3.06%**, from 15.469 to 15.943; printed synthetic codes are narrow; photographs, documents, and the complete application's image path remain untested. The KD adapter nearly preserved text perplexity (+0.24%) but answered only 25/32 and still missed `A7` on the earlier diagnostic. Neither adapter changes the quantized base size.

A later [text-replay follow-up](VISION_REPLAY.md) preserved the OCR result while improving text perplexity. It also tested a pinned 8-bit teacher and found that its logits did not beat the matched no-teacher control on these images.

Next, predeclare separate text, OCR, photograph, and application gates on a larger representative set. Train with verified ground-truth image answers; include text replay or another retention constraint if text quality is essential. Try Switch-KD's visual switch or DBiLD only against these simpler controls, with a trainable visual path and a matched compute budget.

## Reproduce

Use `mlx==0.32.5`, `mlx-vlm==0.8.5`, and `pillow==13.0.0` for vision; the original text score used `mlx-lm==0.32.0`. Keep model snapshots pinned to revisions in the [evidence summary](../evidence/vision-pilot-2026-12-17/summary.json). The script defaults to those snapshots in the local Hugging Face cache, or accepts `--student-path` and `--teacher-path`.

```sh
export HF_HUB_OFFLINE=1
pilot_cache="$HOME/.cache/recursive-distillation/vision-pilot-reproduction"
python scripts/vision_pilot.py make-data --output "$pilot_cache/data"
python scripts/vision_pilot.py train --data "$pilot_cache/data" \
  --previous-adapter /path/to/3bit-retry-strong-anchor \
  --mode sft --steps 32 --output "$pilot_cache/sft-32"
python scripts/vision_pilot.py eval --data "$pilot_cache/data" \
  --adapter "$pilot_cache/sft-32" --label sft-32 --output "$pilot_cache/sft-eval.json"
python scripts/vision_pilot.py make-confirmation --data "$pilot_cache/data"
python scripts/vision_pilot.py eval --data "$pilot_cache/data" --split confirmation \
  --adapter "$pilot_cache/sft-32" --label sft-confirmation \
  --output "$pilot_cache/sft-confirmation.json"
```

For the KD ablation, use `--mode kd --teacher-adapter /path/to/4bit-generation-2` with the same 32 steps and learning rate; pass its output to `eval`. All training commands refuse to overwrite an existing output directory.
