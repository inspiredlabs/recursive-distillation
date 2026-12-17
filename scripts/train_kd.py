"""Bounded text-logit KD pilot for tokenizer-compatible MLX checkpoints.

Base model caches are read-only. Supply disjoint training and held-out
directories; acceptance depends on held-out evaluation and a runtime smoke test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import save_config

HUB = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))
IDS = {
    "teacher": "mlx-community/Qwen3-VL-2B-Instruct-4bit",
    "student": "mlx-community/Qwen3-VL-2B-Instruct-3bit",
}
LORA = {"rank": 8, "scale": 8.0, "dropout": 0.0}


def snapshot(repo: str) -> Path:
    owner, name = repo.split("/", 1)
    path = HUB / f"models--{owner}--{name}" / "snapshots"
    dirs = [p for p in path.iterdir() if p.is_dir()]
    if len(dirs) != 1:
        raise RuntimeError(f"Expected one cached revision for {repo}: {dirs}")
    return dirs[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=32)
    parser.add_argument("--seq", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--previous-adapter", type=Path)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--teacher-repo", default=IDS["teacher"])
    parser.add_argument("--student-repo", default=IDS["student"])
    parser.add_argument("--teacher-path", type=Path)
    parser.add_argument("--teacher-adapter", type=Path)
    parser.add_argument("--student-path", type=Path)
    parser.add_argument("--teacher-revision")
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--heldout-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.iters <= 256 or not 32 <= args.seq <= 256:
        raise ValueError("Bounded pilot accepts 1–256 iterations and 32–256 tokens")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.previous_adapter and not 0 < args.alpha <= 1:
        raise ValueError("An anchored generation requires 0 < alpha <= 1")

    teacher_path = args.teacher_path or snapshot(args.teacher_repo)
    student_path = args.student_path or snapshot(args.student_repo)
    if not teacher_path.is_dir() or not student_path.is_dir():
        raise FileNotFoundError("Teacher or student model directory is missing")
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        a = hashlib.sha256((teacher_path / name).read_bytes()).hexdigest()
        b = hashlib.sha256((student_path / name).read_bytes()).hexdigest()
        if a != b:
            raise RuntimeError(f"Teacher/student tokenizer mismatch: {name}")

    files = sorted(args.train_dir.glob("*.md"))
    if not files or not list(args.heldout_dir.glob("*.md")):
        raise ValueError("Training and held-out directories must contain Markdown files")
    if args.train_dir.resolve() == args.heldout_dir.resolve():
        raise ValueError("Training and held-out directories must differ")
    text = "\n\n".join(p.read_text(errors="ignore") for p in files)
    source_sha = hashlib.sha256(text.encode()).hexdigest()
    print(f"Training: {len(files)} files, SHA-256 {source_sha}; {args.heldout_dir} held out", flush=True)
    print(f"Teacher {teacher_path.name}; student {student_path.name}", flush=True)

    if args.teacher_adapter and not (args.teacher_adapter / "adapters.safetensors").is_file():
        raise FileNotFoundError(args.teacher_adapter / "adapters.safetensors")
    teacher, tokenizer = load(str(teacher_path), adapter_path=str(args.teacher_adapter) if args.teacher_adapter else None)
    previous = None
    if args.previous_adapter:
        previous_config = json.loads((args.previous_adapter / "adapter_config.json").read_text())
        if previous_config["num_layers"] != args.layers or previous_config["lora_parameters"] != LORA:
            raise RuntimeError("The previous adapter architecture does not match this run")
        previous, _ = load(str(student_path), adapter_path=str(args.previous_adapter))
        previous.freeze()
        previous.eval()
    student, _ = load(str(student_path))
    teacher.freeze()
    teacher.eval()
    student.freeze()
    linear_to_lora_layers(student, args.layers, LORA)
    if args.previous_adapter:
        student.load_weights(str(args.previous_adapter / "adapters.safetensors"), strict=False)
    student.train()
    print(f"Trainable tensors: {len(tree_flatten(student.trainable_parameters()))}", flush=True)

    ids = tokenizer.encode(text)
    windows = [
        mx.array(ids[i : i + args.seq], dtype=mx.int32)[None]
        for i in range(0, len(ids) - args.seq, args.seq)
    ]
    if len(windows) < args.iters:
        raise RuntimeError(f"Only {len(windows)} independent text windows for {args.iters} iterations")

    optimizer = optim.Adam(learning_rate=args.lr, eps=1e-6)

    def student_loss(model, tokens, teacher_probs):
        logits = model(tokens).astype(mx.float32)
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        return -mx.mean(mx.sum(teacher_probs * log_probs, axis=-1))

    loss_grad = nn.value_and_grad(student, student_loss)
    history = []
    for step in range(args.iters):
        tokens = windows[step]
        teacher_logits = teacher(tokens).astype(mx.float32)
        teacher_probs = mx.softmax(teacher_logits, axis=-1)
        if previous is not None:
            previous_logits = previous(tokens).astype(mx.float32)
            previous_probs = mx.softmax(previous_logits, axis=-1)
            teacher_probs = args.alpha * teacher_probs + (1 - args.alpha) * previous_probs
        teacher_probs = mx.stop_gradient(teacher_probs)
        mx.eval(teacher_probs)
        loss, grads = loss_grad(student, tokens, teacher_probs)
        optimizer.update(student, grads)
        mx.eval(loss, student.trainable_parameters(), optimizer.state)
        value = float(loss.item())
        history.append(value)
        if step == 0 or (step + 1) % 4 == 0 or step + 1 == args.iters:
            print(
                f"step {step + 1}/{args.iters} teacher-CE {value:.5f} "
                f"peak-GB {mx.get_peak_memory() / 1e9:.2f}",
                flush=True,
            )
        mx.clear_cache()

    args.output.mkdir(parents=True)
    mx.save_safetensors(
        str(args.output / "adapters.safetensors"),
        dict(tree_flatten(student.trainable_parameters())),
    )
    save_config(
        {
            "model": str(student_path),
            "fine_tune_type": "lora",
            "num_layers": args.layers,
            "lora_parameters": LORA,
            "teacher": str(teacher_path),
            "teacher_adapter": str(args.teacher_adapter) if args.teacher_adapter else None,
            "training_source_sha256": source_sha,
        },
        args.output / "adapter_config.json",
    )
    (args.output / "run.json").write_text(
        json.dumps(
            {
                "status": "completed_unvalidated",
                "method": "anchored full-vocabulary token probabilities to quantized student LoRA",
                "teacher": args.teacher_repo,
                "student": args.student_repo,
                "teacher_revision": args.teacher_revision or teacher_path.name,
                "teacher_adapter": str(args.teacher_adapter) if args.teacher_adapter else None,
                "student_revision": student_path.name,
                "training_files": [str(p) for p in files],
                "training_source_sha256": source_sha,
                "heldout": str(args.heldout_dir),
                "iters": args.iters,
                "seq": args.seq,
                "layers": args.layers,
                "learning_rate": args.lr,
                "previous_adapter": str(args.previous_adapter) if args.previous_adapter else None,
                "teacher_anchor_alpha": args.alpha if args.previous_adapter else 1.0,
                "losses": history,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved adapter to {args.output}", flush=True)


if __name__ == "__main__":
    main()
