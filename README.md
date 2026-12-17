---
url: https://github.com/inspiredlabs/recursive-distillation
status: work-in-progress
arm_learning_path: https://github.com/ArmDeveloperEcosystem/arm-learning-paths/pull/4197
---

# Recursive Distillation

On an M4 Mac, a 19 MiB adapter lowered Qwen3-VL-2B 3-bit's held-out text perplexity from 16.485 to 15.469, but did **not** fix two image-reading errors. An [image-conditioned OCR pilot](docs/VISION_PILOT.md) improved a 32-image confirmation score from 14/32 to 29/32, with a text regression. A [text-replay follow-up](docs/VISION_REPLAY.md) kept 29/32 while lowering perplexity to **14.664**. A pinned 8-bit teacher was checked in a matched ablation; its logits did not improve this result. [Validating the Method](docs/VALIDATION.md) records the sequence.

- [`templates/distil-into.json`](templates/distil-into.json) adapts Disk SI's public **Distil Into…** template API: inspect first, show an editable plan, and execute only after a separate confirmation.
- [`docs/WORKFLOW.md`](docs/WORKFLOW.md) defines the gate and rollback for a new project.
- [`scripts/train_kd.py`](scripts/train_kd.py) is the bounded MLX pilot. Pass explicit training and held-out directories; it writes only to the requested output directory.
- [`scripts/eval_perplexity.py`](scripts/eval_perplexity.py) scores the same held-out token windows with an explicit corpus path.
- [`scripts/eval_vision.py`](scripts/eval_vision.py) exercises image input with paired color, position, OCR, and counting fixtures; [raw replies](evidence/vision-smoke-2026-12-17.json) remain reviewable.
- [`scripts/vision_pilot.py`](scripts/vision_pilot.py) generates disjoint OCR images, trains a bounded image-supervised or teacher-guided 3-bit LoRA, and evaluates it; [the pilot record](docs/VISION_PILOT.md) includes ablations and raw held-out outputs.
- [`scripts/train_vision_replay.py`](scripts/train_vision_replay.py) mixes verified image answers with training-only text replay; [the follow-up record](docs/VISION_REPLAY.md) compares pinned 8-bit teacher logits with a no-teacher control.
- [`arm-learning-path/`](arm-learning-path/) contains a draft in Arm Learning Paths' Hugo format for contribution to `learn.arm.com`.

Model weights and trained adapters belong in a cache or artifact store, not Git. The 8-bit teacher used for validation was removed after an offline recheck; the 4-bit and 3-bit bases remain available.
