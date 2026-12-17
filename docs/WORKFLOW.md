---
url: https://github.com/inspiredlabs/recursive-distillation/blob/main/docs/WORKFLOW.md
status: work-in-progress
---

# Distil Into… workflow

This repository follows the [Disk SI public template](../templates/distil-into.json). Right-click a repo or model directory, choose **Distil Into…**, and review the proposed plan in the existing chat modal. The initial step discovers candidate teacher and student checkpoints, their revisions, prior adapters, training code, held-out data, target hardware, and available disk space. It does not train or transfer files.

The plan must name an **uncut control**, a disjoint held-out set, an acceptance threshold, a bounded compute and storage estimate, and a rollback path. Avoid repeating an already validated student unless the new teacher or evaluation is materially different. Keep model artifacts under `.cache` and record their revision IDs and hashes. A remote run requires a destination and free-space check before transfer.

Only the separate **Process selected models…** action submits the editable confirmation for execution. Train into a new directory; do not replace the original weights or prior adapters. Evaluate the new adapter and control with the same data and evaluator, then load it through the application path. For a vision-language model, also run paired image-input tests through a vision-capable loader and compare the same images with the uncut control and teacher. If a task-relevant gate fails, leave the existing runtime selection in place. If accepted, retain the run manifest, checksum, and rollback adapter. Delete a temporary teacher cache only after an offline student recheck.

For the Qwen3-VL-2B example, see [Validating the Method](VALIDATION.md). Its 3-bit follow-up used 16.485 as the control and required ≤15.55 perplexity before training began; the winning 15.469 run met that gate. In the separate image check it scored 6/8, unchanged from its 3-bit control, while the 4-bit teacher scored 8/8. A later [image-conditioned pilot](VISION_PILOT.md) improved synthetic OCR but raised text perplexity. [Text replay](VISION_REPLAY.md) recovered and improved the text score while retaining the OCR gain; a checked 8-bit teacher did not beat the no-teacher ablation. Keep the 4-bit choice for general visual tasks until a representative application gate passes.

For a new run, install `mlx` and `mlx-lm`, cache compatible model revisions, and supply your own disjoint Markdown directories. This example keeps the output in `.cache`:

```sh
python scripts/train_kd.py \
  --train-dir /path/to/train --heldout-dir /path/to/heldout \
  --teacher-repo mlx-community/Qwen3-VL-2B-Instruct-4bit \
  --student-repo mlx-community/Qwen3-VL-2B-Instruct-3bit \
  --teacher-adapter "$HOME/.cache/recursive-distillation/4bit-generation-2" \
  --previous-adapter "$HOME/.cache/recursive-distillation/3bit-generation-2" \
  --alpha 0.75 --iters 88 --seq 128 --layers 16 --lr 0.00001 \
  --output "$HOME/.cache/recursive-distillation/3bit-candidate"
```

Then score both the uncut control and candidate with [`scripts/eval_perplexity.py`](../scripts/eval_perplexity.py), using the same `--heldout-dir`, `--windows 64`, and `--seq 512`. The evaluator accepts `--models` and applies `--adapter-path` to the last model. The published measurements used the user project's `arm-bricks/apps/latency_lab/evals/llm_perplexity.py`; the repo evaluator keeps its scoring equation and window order, with an explicit corpus argument.
