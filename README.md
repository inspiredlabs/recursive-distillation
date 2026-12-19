---
url: https://github.com/inspiredlabs/recursive-distillation
status: work-in-progress
arm_learning_path: https://github.com/ArmDeveloperEcosystem/arm-learning-paths/pull/4197
---

# Recursive Distillation Lowers Perplexity in Quantized Qwen3-VL-2B

**Does on-device AI need a post-processing step before release?**

Scott Phillips • Low Energy, High Performance Compute Specialist

[Standalone HTML](recursive-distillation.html) · [PDF](recursive-distillation.pdf) · [Read on GitHub](recursive-distillation.md) · [Arm Learning Path](https://github.com/ArmDeveloperEcosystem/arm-learning-paths/pull/4197)

On 32,768 held-out predictions, two rounds of distillation lowered 4-bit perplexity from **13.468 to 12.841 to 12.703**. The improved 4-bit model then taught a 3-bit student, lowering its perplexity from 16.485 to 15.469. Pairing labelled images with text replay brought it to **14.664**. We also tested the approach on Apple’s Depth Pro 2 S and compared it with direct distillation in CartPole.

Open `recursive-distillation.html` in a browser for the complete article, including the figure and linked references. It works offline. Run `python3 scripts/check_release.py` to check the saved evidence without downloading models.

To rebuild the article and PDF from the Markdown manuscript, install [WeasyPrint’s system dependencies](https://doc.courtbouillon.org/weasyprint/stable/first_steps.html#installation), then run these commands in a Python virtual environment.

```sh
python3 -m pip install mistune==3.1.3 weasyprint==66.0
python3 scripts/build_white_paper.py
```

Which model would you trust to find a line on a tax form? Both Qwen3-VL-2B models read the year on the 2023 Form 1040. Asked for the line labelled *Adjusted gross income*, the adapted 3-bit model answered **10**. The adapted 4-bit model found **11**.

**Keep 4-bit for documents.** On this M4 Mac, the smaller base saves about 205 MiB if it replaces the larger one. Six of the seven answers separating the two models came from document pages.

| Measured on the same inputs | 3-bit with text replay | 4-bit generation 2 |
| --- | ---: | ---: |
| Base checkpoint on disk | 1.474 GiB | 1.675 GiB |
| Held-out text perplexity, lower is better | 14.664 | 12.703 |
| Photographs | 15/20 | 16/20 |
| Documents | 10/18 | 16/18 |
| All image questions | **25/38** | **32/38** |
| Peak MLX allocation during the image run | 3.07 GB | 3.26 GB |

The two adapters have different training histories. These figures compare the configurations tested on 16 images. Both checkpoints remain available for comparison.

## Try it

- [Check the answers](docs/VISION_REAL.md#rescore-the-saved-answers) with Python 3. No model download is needed.
- [Follow the Arm Learning Path](arm-learning-path/content/learning-paths/laptops-and-desktops/recursive-distillation/validating-the-method.md) to train a successor, test it against its predecessor and decide whether to switch.
- [Run the local application check](docs/VISION_REAL.md#test-the-local-application) if you have the arm-bricks latency lab and trained adapters. The app and weights are separate from this repository.

## What improved the smaller model?

Training on known image answers fixed many printed codes. Mixing training text back into each update recovered text quality. Adding the 8-bit teacher's probabilities cost more memory and gave one fewer correct answer on the repeated 32-code check. The [validation record](docs/VALIDATION.md) separates those experiments from the [specialized letter–digit reader](docs/VISION_SPATIAL.md).

For a new project, start with the [Disk SI workflow](docs/WORKFLOW.md) and its [Distil Into… template](templates/distil-into.json). The [research handoff](docs/handoff.md) records which ideas have already been tested.
