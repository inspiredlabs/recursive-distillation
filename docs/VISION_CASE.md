---
url: https://github.com/inspiredlabs/recursive-distillation/blob/main/docs/VISION_CASE.md
status: work-in-progress
---

# Aligning uppercase labels with the teacher's answers

**18 December 2026 · Apple M4 · 8-bit Qwen3-VL-2B teacher and 3-bit student**

**Keep the gold replay control.** The aligned adapter passed both text checks but lost three previously correct answers and gained one. All four changed answers involved the second character, even though case alignment was confined to the first. Both positions use the same trainable language layers.

| Adapter | Fresh images | Georgia | Verdana | Character NLL ↓ | Design PPL ↓ | Reference PPL ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gold replay | 92/112 | 41/56 | 51/56 | 0.3441 | 14.66378 | 9.78393 |
| Previous gate | 92/112 | 41/56 | 51/56 | 0.3515 | 14.66297 | 9.77460 |
| Aligned gate | 90/112 | 39/56 | 51/56 | 0.3513 | 14.66252 | 9.78218 |

Literal and normalized totals agreed. Both teacher variants corrected `J7` to `J1` but misread `R9` as `R0`. Only the aligned variant misread `Q1` as `QI` and `X9` as `X0`. The two-sided exact paired test against gold replay gave p = 0.625. Four changed answers in one run leave substantial uncertainty about the broader effect. The result fails the declared rule for adopting the adapter.

## What changed

The [previous experiment](VISION_GATE.md) accepted `t8` as a correct answer for `T8`, then used separate probabilities for the two spellings in training. Eleven of the 14 accepted teacher answers started with lowercase letters.

The case-aligned loss combines each ASCII letter pair at the first character. For example, the teacher gave uppercase `T` about 0.0041 probability on `T8`. Adding the probability of lowercase `t` raised the target probability for that letter to 0.7016 before mixing it with the known answer.

```text
q′(T) = q(T) + q(t)
q′(t) = 0
```

The gate compares the teacher and frozen student's combined probabilities for the first letter. Both models see the uppercase gold prefix when predicting the digit. We use the combined teacher distribution to train the student's original uppercase output. Digit targets, chat formatting, text replay and literal evaluation keep their original case. The scorer also reports normalized accuracy for comparison with earlier runs.

Eight images passed the two-character advantage test, up from five. Two of the 16 transferred character weights reached the 90% gold target floor. The 32-step run took 25.32 seconds with peak MLX memory of 6.105 GB. The adapter remains in the experiment cache. All three models scored 29/32 on both previous OCR splits, 8/8 on the content check and 0/32 on white images.

## Test design

The original generator exhausted its 240 possible codes. We kept the 112 previous final labels disjoint from training and rendered new images in Georgia and Verdana, 56 apiece, using seed 20261220. Both fonts were absent from training. The test measures generalization to new renderings of known evaluation codes. It cannot establish performance on unseen labels, photographs or the application input path.

The primary comparison uses the gold replay control. The previous gate isolates the effect of case alignment. The decision rule requires at least two newly correct answers, zero lost correct answers and neither text perplexity above the gold control. We compare unrounded scores. The [evidence](../evidence/vision-case-2026-12-18/summary.json) includes replies, paired changes, per-character losses, pixel hashes and the training record.

## What the errors suggest

All four changes involved the digit. The [spatial readout experiment](VISION_SPATIAL.md) tested whether reading each character from a separate region would help. It reused the code identities with fresh renderings, so compare each pair within its own experiment.
