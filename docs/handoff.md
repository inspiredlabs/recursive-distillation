---
url: https://github.com/inspiredlabs/recursive-distillation/blob/main/docs/handoff.md
status: work-in-progress
---

# What remains to improve in the 3-bit model?

**Keep the 4-bit model for document questions.** The 3-bit reference is the adapter trained with verified image answers and text replay. The [application test](VISION_REAL.md) found a one-answer gap on photographs and a six-answer gap on documents. On the 2023 Form 1040, both models read the year. Only 4-bit located the adjusted gross income line.

## Why the 8-bit teacher fell short

The teacher answered 29 of 64 training codes correctly after case normalization. Only ten replies matched the uppercase labels literally. For `T8`, the teacher decoded `t8` and assigned the expected uppercase `T` about 0.0041 probability. A correct normalized string can still give a weak training signal.

With teacher weight `α`, teacher probability `q[y]` and correct token `y`, the mixed target gives the correct token this much probability.

```text
r[y] = 1 − α(1 − q[y])
```

At `α = 0.2`, the example gives `r[T] ≈ 0.80082`. Capping the weight at `0.1 / (1 − q[y])` when `q[y] < 1` keeps at least 90% on the correct label. That bound applies to the training target. It offers no guarantee on a new image.

## Completed comparisons

- [Text replay](VISION_REPLAY.md) gave 29/32 on the repeated code set and 14.664 text perplexity. Adding 8-bit image and text probabilities gave 28/32 and 14.869. The teacher run used an extra 2.976 GB of peak MLX memory.
- [Separating image and text supervision](VISION_GATE.md) showed that text teaching raised both text perplexities. Requiring a teacher advantage on both characters and capping the weight corrected one new answer. The rule required at least two gains and zero losses.
- [Combining upper- and lowercase probabilities](VISION_CASE.md) gained one answer and lost three. All four changes involved the second character.
- [Reading the two regions separately](VISION_SPATIAL.md) corrected four answers without a loss on new renderings of familiar codes. The optional reader assumes a single letter and digit. Leave it off for forms and photographs.

## Next experiment

Check whether the smaller model can associate a field with its value. Pair a full page with a crop containing the same label and nearby distractors. Ask the identical question on both, then repeat with a white page. Keep every version of a form family in one split. Count paired gains and losses by document and repeat the text check before changing the default. Reserve new pages for the decision because the current 16 images have already informed this proposal.

The [Arm Learning Path](../arm-learning-path/content/learning-paths/laptops-and-desktops/recursive-distillation/validating-the-method.md) explains how to repeat the comparison. The [validation record](VALIDATION.md) identifies the checkpoints and the controls.
