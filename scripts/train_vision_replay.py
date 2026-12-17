"""Train a 3-bit Qwen3-VL LoRA with a verified 8-bit teacher and text replay.

The 8-bit teacher contributes image-answer and text logits. An image receives
teacher KD only when its decoded answer agrees with the generator's known label;
all images retain gold-answer supervision. Text comes solely from the supplied
training directory. All bases and prior adapters remain read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from vision_pilot import LORA, STUDENT, digest, read_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--student-path", type=Path, default=STUDENT)
    parser.add_argument("--teacher-path", type=Path)
    parser.add_argument("--previous-adapter", type=Path, required=True)
    parser.add_argument("--text-replay-dir", type=Path, required=True)
    parser.add_argument("--text-heldout-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--image-kd-weight", type=float, default=0.2)
    parser.add_argument("--text-replay-weight", type=float, default=0.3)
    parser.add_argument("--text-teacher-weight", type=float, default=0.5)
    parser.add_argument("--text-seq", type=int, default=128)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not 1 <= args.steps <= 64 or not 32 <= args.text_seq <= 256 or args.lr <= 0:
        raise ValueError("Bounded pilot requires 1–64 steps, 32–256 text tokens, and positive learning rate")
    if not 0 <= args.image_kd_weight <= 1 or not 0 <= args.text_teacher_weight <= 1 or args.text_replay_weight < 0:
        raise ValueError("Loss weights are outside their valid ranges")
    use_teacher = bool(args.image_kd_weight or args.text_teacher_weight)
    if use_teacher and args.teacher_path is None:
        raise ValueError("Teacher losses require --teacher-path")
    if args.text_replay_dir.resolve() == args.text_heldout_dir.resolve():
        raise ValueError("Text replay and held-out directories must differ")
    if not (args.previous_adapter / "adapters.safetensors").is_file():
        raise FileNotFoundError(args.previous_adapter / "adapters.safetensors")
    if use_teacher:
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "preprocessor_config.json"):
            if digest(args.teacher_path / name) != digest(args.student_path / name):
                raise RuntimeError(f"Teacher/student processor mismatch: {name}")

    rows = read_rows(args.data, "train")
    verification = json.loads(args.verification.read_text())
    if (use_teacher and verification.get("model_revision") != args.teacher_path.name) or verification.get("evaluation_split") != "train" or verification.get("adapter_sha256") is not None:
        raise RuntimeError("Verification must be an unadapted, pinned teacher on the training split")
    if verification.get("evaluation_manifest_sha256") != digest(args.data / "train.json"):
        raise RuntimeError("Verification used a different training manifest")
    checked = {r["id"]: r for r in verification["results"]}
    if len(checked) != len(rows):
        raise RuntimeError("Verification does not cover every training image")
    for row in rows:
        result = checked.get(row["id"])
        if result is None or result["expected"] != row["completion"] or result["source_image_sha256"] != row["sha256"]:
            raise RuntimeError(f"Unverified training pair: {row['id']}")

    train_files = sorted(args.text_replay_dir.glob("*.md"))
    heldout_files = sorted(args.text_heldout_dir.glob("*.md"))
    if not train_files or not heldout_files or set(p.resolve() for p in train_files) & set(p.resolve() for p in heldout_files):
        raise ValueError("Text replay and held-out Markdown files must be disjoint and nonempty")
    if {digest(p) for p in train_files} & {digest(p) for p in heldout_files}:
        raise ValueError("Identical Markdown content appears in replay and held-out directories")
    text = "\n\n".join(p.read_text(errors="ignore") for p in train_files)
    text_sha = hashlib.sha256(text.encode()).hexdigest()
    heldout_text = "\n\n".join(p.read_text(errors="ignore") for p in heldout_files)
    heldout_sha = hashlib.sha256(heldout_text.encode()).hexdigest()

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_vlm import load
    from mlx_vlm.trainer.peft.adapter_utils import linear_to_lora_layers
    from mlx_vlm.trainer.vlm.config import SFTTrainConfig
    from mlx_vlm.trainer.vlm.cross_entropy.dataset import VisionDataset
    from mlx_vlm.trainer.vlm.cross_entropy.runtime import forward_vlm_logits
    from mlx_vlm.utils import load_config

    teacher = None
    if use_teacher:
        teacher, _ = load(str(args.teacher_path))
        teacher.freeze()
        teacher.eval()
    student, processor = load(str(args.student_path))
    student.freeze()
    linear_to_lora_layers(student, 16, LORA)
    student.load_weights(str(args.previous_adapter / "adapters.safetensors"), strict=False)
    student.train()
    if len(tree_flatten(student.trainable_parameters())) != 224:
        raise RuntimeError("Unexpected LoRA tensor count")
    dataset = VisionDataset(rows, load_config(str(args.student_path)), processor, SFTTrainConfig(train_on_completions=True))
    token_ids = processor.tokenizer.encode(text)
    text_windows = [mx.array(token_ids[i:i + args.text_seq + 1], dtype=mx.int32)[None] for i in range(0, len(token_ids) - args.text_seq, args.text_seq + 1)]
    if len(text_windows) < args.steps:
        raise RuntimeError(f"Only {len(text_windows)} independent text windows for {args.steps} steps")
    rng = random.Random(40217)
    order = list(range(len(rows)))
    rng.shuffle(order)
    optimizer = optim.Adam(learning_rate=args.lr, eps=1e-6)

    def log_probs(logits):
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    def gold_ce(log_p, targets):
        return -mx.mean(mx.take_along_axis(log_p, targets[:, None], axis=-1))

    def teacher_ce(log_p, probabilities):
        return -mx.mean(mx.sum(probabilities * log_p, axis=-1))

    def loss_fn(model, image_batch, indices, image_targets, image_teacher_probs, text_tokens, text_teacher_probs):
        logits = forward_vlm_logits(model, image_batch["input_ids"][:, :-1], image_batch["attention_mask"][:, :-1], image_batch)
        image_logp = log_probs(logits[:, indices, :][0])
        image_gold = gold_ce(image_logp, image_targets)
        image_loss = image_gold if image_teacher_probs is None else (1 - args.image_kd_weight) * image_gold + args.image_kd_weight * teacher_ce(image_logp, image_teacher_probs)
        text_batch = {"input_ids": text_tokens, "attention_mask": mx.ones_like(text_tokens)}
        text_logits = forward_vlm_logits(model, text_tokens[:, :-1], text_batch["attention_mask"][:, :-1], text_batch)
        text_logp = log_probs(text_logits[0])
        text_gold = gold_ce(text_logp, text_tokens[0, 1:])
        text_loss = text_gold if text_teacher_probs is None else (1 - args.text_teacher_weight) * text_gold + args.text_teacher_weight * teacher_ce(text_logp, text_teacher_probs)
        return image_loss + args.text_replay_weight * text_loss

    value_grad = nn.value_and_grad(student, loss_fn)
    history = []
    verified_steps = 0
    start = time.monotonic()
    for step, index in enumerate(order[:args.steps], 1):
        row = rows[index]
        item = dataset[index]
        image_batch = {k: v[None] if k in ("input_ids", "attention_mask", "completion_mask") else v for k, v in item.items()}
        indices = [i for i, bit in enumerate(item["completion_mask"][1:].tolist()) if bit]
        if not indices:
            raise RuntimeError("No supervised answer tokens")
        image_targets = image_batch["input_ids"][0, mx.array([i + 1 for i in indices])]
        image_teacher_probs = None
        if args.image_kd_weight and checked[row["id"]]["correct"]:
            teacher_logits = forward_vlm_logits(teacher, image_batch["input_ids"][:, :-1], image_batch["attention_mask"][:, :-1], image_batch)
            image_teacher_probs = mx.stop_gradient(mx.softmax(teacher_logits[:, indices, :][0], axis=-1))
            mx.eval(image_teacher_probs)
            verified_steps += 1
        text_tokens = text_windows[step - 1]
        text_batch = {"input_ids": text_tokens, "attention_mask": mx.ones_like(text_tokens)}
        text_teacher_probs = None
        if args.text_teacher_weight:
            teacher_text_logits = forward_vlm_logits(teacher, text_tokens[:, :-1], text_batch["attention_mask"][:, :-1], text_batch)
            text_teacher_probs = mx.stop_gradient(mx.softmax(teacher_text_logits[0], axis=-1))
            mx.eval(text_teacher_probs)
        loss, grads = value_grad(student, image_batch, indices, image_targets, image_teacher_probs, text_tokens, text_teacher_probs)
        optimizer.update(student, grads)
        mx.eval(loss, student.trainable_parameters(), optimizer.state)
        history.append(float(loss.item()))
        if step == 1 or step % 4 == 0 or step == args.steps:
            print(f"step {step}/{args.steps} loss={history[-1]:.4f} teacher_image_agreements={verified_steps} peak_GB={mx.get_peak_memory()/1e9:.2f}", flush=True)
        mx.clear_cache()

    args.output.mkdir(parents=True)
    mx.save_safetensors(str(args.output / "adapters.safetensors"), dict(tree_flatten(student.trainable_parameters())))
    (args.output / "adapter_config.json").write_text(json.dumps({"model": str(args.student_path), "fine_tune_type": "lora", "num_layers": 16, "lora_parameters": LORA}, indent=2) + "\n")
    record = {"status": "completed_unvalidated", "method": "gold image answers + text replay" + (" + verified 8-bit teacher image/text logits" if teacher is not None else " (no teacher logits)"), "student_revision": args.student_path.name, "teacher_revision": args.teacher_path.name if teacher is not None else None, "teacher_verification_sha256": digest(args.verification), "previous_adapter_sha256": digest(args.previous_adapter / "adapters.safetensors"), "train_manifest_sha256": digest(args.data / "train.json"), "text_replay_sha256": text_sha, "text_heldout_sha256": heldout_sha, "steps": args.steps, "teacher_image_agreements": verified_steps, "text_seq": args.text_seq, "lr": args.lr, "image_kd_weight": args.image_kd_weight, "text_replay_weight": args.text_replay_weight, "text_teacher_weight": args.text_teacher_weight, "losses": history, "seconds": round(time.monotonic() - start, 2), "peak_GB": round(mx.get_peak_memory() / 1e9, 3)}
    (args.output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "adapter_sha256": digest(args.output / "adapters.safetensors"), "seconds": record["seconds"], "peak_GB": record["peak_GB"]}), flush=True)


if __name__ == "__main__":
    main()
