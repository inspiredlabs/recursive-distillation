# Recursive Distillation

An evidence-first, bounded workflow for improving a smaller quantized model with a stronger teacher while keeping original checkpoints intact. [Validating the Method](docs/VALIDATION.md) records the 8-bit → 4-bit and 4-bit → 3-bit Qwen3-VL-2B experiments, including held-out controls and limits.

- [`templates/distil-into.json`](templates/distil-into.json) adapts Disk SI's public **Distil Into…** template API: inspect first, show an editable plan, and execute only after a separate confirmation.
- [`docs/WORKFLOW.md`](docs/WORKFLOW.md) defines the gate and rollback for a new project.
- [`scripts/train_kd.py`](scripts/train_kd.py) is the bounded MLX pilot. Pass explicit training and held-out directories; it writes only to the requested output directory.
- [`scripts/eval_perplexity.py`](scripts/eval_perplexity.py) scores the same held-out token windows with an explicit corpus path.
- [`arm-learning-path/`](arm-learning-path/) contains a draft in Arm Learning Paths' Hugo format for contribution to `learn.arm.com`.

Model weights and trained adapters belong in a cache or artifact store, not Git. The 8-bit teacher used for validation was removed after an offline recheck; the 4-bit and 3-bit bases remain available.
