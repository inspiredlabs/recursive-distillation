---
url: https://github.com/inspiredlabs/recursive-distillation/blob/main/docs/VISION_GATE.md
status: work-in-progress
---

# Does the teacher help when it knows both characters?

**18 December 2026 · Apple M4 · Qwen3-VL-2B · 8-bit teacher and 3-bit student**

The [prior experiment](VISION_REPLAY.md) changed two things together. It added teacher probabilities to the image answers and to the text replay. Separating those changes explains why the combined result was disappointing.

## Separate the two losses

Every arm started from the same [text adapter](VALIDATION.md) and trained rank-8 LoRA on the last 16 language layers for 32 steps. The vision tower stayed frozen. Each step used one image and one 128-token training text window. We fixed the order and MLX seed at 40217, Adam learning rate at 0.00001 and replay weight at 0.3. The control and combined runs reproduced the previous adapter checksums exactly.

| Teacher probabilities used | Selection /32 | Repeat /32 | Repeat NLL ↓ | Design PPL ↓ | Reference PPL ↓ | Train s | Peak MLX GB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 29 | 29 | 0.1203 | 14.664 | 9.784 | 17.32 | 3.340 |
| Image only (0.2) | 29 | 28 | 0.1671 | 14.626 | 9.767 | 20.82 | 6.102 |
| Text only (0.5) | 29 | 29 | 0.1202 | 14.957 | 10.017 | 20.26 | 6.197 |
| Image and text | 29 | 28 | 0.1644 | 14.869 | 9.968 | 23.63 | 6.316 |
| Gated image only | 29 | 29 | 0.1279 | 14.663 | 9.775 | 23.75 | 6.105 |

Adding text teaching worsened both text perplexities with either image setting. Adding ordinary image teaching changed one correct repeat answer from `M9` to `M0` with either text setting. This is one paired error in a single seeded run. The repeat set had already been evaluated. NLL is mean negative log probability in nats per correct character given the image, question and preceding correct characters. The design and reference sets contain 32,768 and 3,072 text tokens respectively.

## What the gate changed

The [teacher replies](../evidence/vision-replay-2026-12-18/teacher8-train.json) expose a mismatch. The scorer uppercases the decoded answer and strips surrounding punctuation. Only **10 of 64** training replies literally matched the uppercase label, although **29 of 64** passed the normalized check. Of the 14 accepted images actually visited, 11 had lowercase replies. For example, the teacher returned `t8` and gave the uppercase `T` about 0.0041 probability under the training prefix. Correctness after normalization tells us little about the probability given to the training token.

The gate compares teacher and initial student probabilities before any updates. A normalized match qualifies only when the teacher gives **each** gold character strictly greater log probability than the frozen student (δ = 0). For each qualifying token, we use `min(0.2, 0.1 / (1 − q_gold))`, with weight 0.2 at probability 1. This keeps at least 90% target mass on the gold token. Chat terminators and newlines use gold supervision. Text replay also uses gold targets throughout.

Five pairs passed (`T8`, `R7`, `Y2`, `F2`, `L6`). The cap bound four of ten character weights. The lowest measured gold mass was 0.900000 to six decimals. The gated arm read `M9` correctly again. Its repeat NLL still exceeded the control's. The gate, cap, character mask and float32 teacher softmax were tested together, so this comparison cannot assign recovery to one change.

## One new answer fell short of the threshold

We reserved all 112 remaining letter–digit combinations for one final comparison, half in Courier and half in Times New Roman. All 240 codes and all 240 image hashes across training, selection, repeat and final splits were unique. We used the same prompt and generator family throughout.

| Final test | Gold replay control | Gated teacher |
| --- | ---: | ---: |
| Correct after normalization | 86/112 | 87/112 |
| Literal matches | 86/112 | 87/112 |
| Mean character NLL ↓ | 0.3002 | 0.3087 |
| Original content check | 8/8 | 8/8 |
| White image control | 0/32 | 0/32 |

Only [case 050-Z7](../evidence/vision-gate-2026-12-18/summary.json) changed. The control read `S7` and the gated model read `Z7`. This was a gain of 0.89 percentage points, with one win and zero losses (two-sided exact McNemar p = 1.0). The higher mean NLL shows that the model assigned less probability on average in log space to the correct characters despite that extra correct answer.

**Retain the replay control.** The rule required at least two newly correct answers with zero losses. The extra correct answer cost 6.43 seconds and 2.765 GB of additional peak MLX allocation during this training run. The [case-alignment check](VISION_CASE.md) tested whether matching the letter case would change the outcome. The [application comparison](VISION_REAL.md) tested transfer to photographs and documents.
