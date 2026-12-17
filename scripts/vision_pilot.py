"""Bounded, offline OCR pilot for the pinned Qwen3-VL 3-bit checkpoint.

This tests image-conditioned answer supervision and standard teacher-logit KD.
It does not implement Switch-KD's visual switch or DBiLD. Keep model caches
read-only and outputs outside the repository, for example under ~/.cache.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

STUDENT = Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen3-VL-2B-Instruct-3bit/snapshots/8446e78c2ba4b453491e7507ea1cafd5cd678707"
TEACHER = Path.home() / ".cache/huggingface/hub/models--mlx-community--Qwen3-VL-2B-Instruct-4bit/snapshots/9c4f5209e57b31f4b9dfba735de3fb983739c9cc"
LORA = {"rank": 8, "scale": 8.0, "dropout": 0.0}
PROMPT = "Read the two-character code in the image. Answer with the code only."


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data(root: Path) -> None:
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)
    rng = random.Random(20261217)
    codes = [f"{letter}{digit}" for letter in "ABCDEFGHJKLMNPQRSTUVWXYZ" for digit in "0123456789"]
    rng.shuffle(codes)
    held_codes = ["M4", "A7"] + [c for c in codes if c not in ("M4", "A7")][:30]
    train_codes = [c for c in codes if c not in held_codes][:64]
    fonts = {
        "arial": "/System/Library/Fonts/Supplemental/Arial.ttf",
        "courier": "/System/Library/Fonts/Supplemental/Courier New.ttf",
        "times": "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    }
    for name, path in fonts.items():
        if not Path(path).is_file():
            raise FileNotFoundError(f"{name}: {path}")
    splits = (("train", train_codes), ("heldout", held_codes))
    manifest = {"seed": 20261217, "prompt": PROMPT, "splits": {}, "fonts": fonts}
    for split, selected in splits:
        directory = root / split
        directory.mkdir()
        rows = []
        for index, code in enumerate(selected):
            # Half of the held-out examples use a font absent from training.
            font_name = ("arial", "courier")[index % 2] if split == "train" else ("arial" if index % 2 == 0 else "times")
            size = rng.randrange(112, 161)
            image = Image.new("RGB", (512, 320), (255, 255, 255))
            draw = ImageDraw.Draw(image)
            font = ImageFont.truetype(fonts[font_name], size)
            offset_x, offset_y = rng.randrange(-26, 27), rng.randrange(-15, 16)
            draw.text((256 + offset_x, 160 + offset_y), code, font=font, fill=(20, 20, 20), anchor="mm")
            path = directory / f"{index:03d}-{code}.png"
            image.save(path)
            rows.append({"id": path.stem, "image": str(path), "prompt": PROMPT, "completion": code, "font": font_name, "sha256": digest(path)})
        (root / f"{split}.json").write_text(json.dumps(rows, indent=2) + "\n")
        manifest["splits"][split] = {"count": len(rows), "manifest_sha256": digest(root / f"{split}.json")}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


def confirmation(root: Path) -> None:
    """Create a new code split after candidate selection, without altering training data."""
    target = root / "confirmation"
    if target.exists() or (root / "confirmation.json").exists():
        raise FileExistsError(target)
    used = {r["completion"] for split in ("train", "heldout") for r in json.loads((root / f"{split}.json").read_text())}
    rng = random.Random(20261217)
    codes = [f"{letter}{digit}" for letter in "ABCDEFGHJKLMNPQRSTUVWXYZ" for digit in "0123456789"]
    rng.shuffle(codes)
    selected = [code for code in codes if code not in used][:32]
    draw_rng = random.Random(20261218)
    fonts = {"courier": "/System/Library/Fonts/Supplemental/Courier New.ttf", "times": "/System/Library/Fonts/Supplemental/Times New Roman.ttf"}
    target.mkdir()
    rows = []
    for index, code in enumerate(selected):
        font_name = "courier" if index % 2 == 0 else "times"
        image = Image.new("RGB", (512, 320), (250, 250, 248))
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(fonts[font_name], draw_rng.randrange(112, 161))
        draw.text((256 + draw_rng.randrange(-26, 27), 160 + draw_rng.randrange(-15, 16)), code, font=font, fill=(20, 20, 20), anchor="mm")
        path = target / f"{index:03d}-{code}.png"
        image.save(path)
        rows.append({"id": path.stem, "image": str(path), "prompt": PROMPT, "completion": code, "font": font_name, "sha256": digest(path)})
    (root / "confirmation.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps({"count": len(rows), "manifest_sha256": digest(root / "confirmation.json"), "seed": 20261218}), flush=True)


def read_rows(root: Path, split: str) -> list[dict]:
    rows = json.loads((root / f"{split}.json").read_text())
    for row in rows:
        if digest(Path(row["image"])) != row["sha256"]:
            raise RuntimeError(f"Image changed: {row['image']}")
    overlap = {r["completion"] for r in json.loads((root / "train.json").read_text())} & {r["completion"] for r in json.loads((root / "heldout.json").read_text())}
    if overlap:
        raise RuntimeError(f"Train/held-out code overlap: {overlap}")
    if (root / "confirmation.json").is_file():
        confirm_codes = {r["completion"] for r in json.loads((root / "confirmation.json").read_text())}
        if confirm_codes & {r["completion"] for name in ("train", "heldout") for r in json.loads((root / f"{name}.json").read_text())}:
            raise RuntimeError("Confirmation code overlaps an earlier split")
    return rows


def train(args) -> None:
    if args.lr <= 0 or not 0 <= args.kd_weight <= 1:
        raise ValueError("Learning rate must be positive and KD weight must be in [0, 1]")
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_vlm.trainer.peft.adapter_utils import linear_to_lora_layers
    from mlx_vlm import load
    from mlx_vlm.trainer.vlm.config import SFTTrainConfig
    from mlx_vlm.trainer.vlm.cross_entropy.dataset import VisionDataset
    from mlx_vlm.trainer.vlm.cross_entropy.runtime import forward_vlm_logits
    from mlx_vlm.utils import load_config

    if args.output.exists():
        raise FileExistsError(args.output)
    if not (args.previous_adapter / "adapters.safetensors").is_file():
        raise FileNotFoundError(args.previous_adapter / "adapters.safetensors")
    if args.mode == "kd" and (args.teacher_adapter is None or not (args.teacher_adapter / "adapters.safetensors").is_file()):
        raise FileNotFoundError("KD requires --teacher-adapter with adapters.safetensors")
    if args.mode == "kd":
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "preprocessor_config.json"):
            if digest(args.student_path / name) != digest(args.teacher_path / name):
                raise RuntimeError(f"Teacher and student disagree on {name}")
    if not 1 <= args.steps <= 64:
        raise ValueError("Pilot accepts 1–64 steps")
    rows = read_rows(args.data, "train")
    read_rows(args.data, "heldout")  # Validate the reserved split without scoring it.
    if args.steps > len(rows):
        raise ValueError("More steps than distinct training images")
    if args.mode == "kd":
        teacher, _ = load(str(args.teacher_path), adapter_path=str(args.teacher_adapter))
        teacher.freeze()
        teacher.eval()
    student, processor = load(str(args.student_path))
    student.freeze()
    linear_to_lora_layers(student, 16, LORA)
    student.load_weights(str(args.previous_adapter / "adapters.safetensors"), strict=False)
    student.train()
    cfg = load_config(str(args.student_path))
    dataset = VisionDataset(rows, cfg, processor, SFTTrainConfig(train_on_completions=True))
    trainable = tree_flatten(student.trainable_parameters())
    if len(trainable) != 224:
        raise RuntimeError(f"Expected 224 LoRA tensors, got {len(trainable)}")
    optimizer = optim.Adam(learning_rate=args.lr, eps=1e-6)
    rng = random.Random(40217)
    order = list(range(len(rows)))
    rng.shuffle(order)

    def loss_fn(model, batch, teacher_probs, answer_indices, targets):
        logits = forward_vlm_logits(model, batch["input_ids"][:, :-1], batch["attention_mask"][:, :-1], batch)
        selected = logits[:, answer_indices, :][0]
        log_probs = selected - mx.logsumexp(selected, axis=-1, keepdims=True)
        gold = -mx.mean(mx.take_along_axis(log_probs, targets[:, None], axis=-1))
        if teacher_probs is None:
            return gold
        kd = -mx.mean(mx.sum(teacher_probs * log_probs, axis=-1))
        return (1 - args.kd_weight) * gold + args.kd_weight * kd

    value_grad = nn.value_and_grad(student, loss_fn)
    start = time.monotonic()
    losses = []
    for step, index in enumerate(order[:args.steps], 1):
        item = dataset[index]
        batch = {k: v[None] if k in ("input_ids", "attention_mask", "completion_mask") else v for k, v in item.items()}
        answer_indices = [i for i, bit in enumerate(item["completion_mask"][1:].tolist()) if bit]
        if not answer_indices:
            raise RuntimeError("No answer tokens")
        targets = batch["input_ids"][0, mx.array([i + 1 for i in answer_indices])]
        teacher_probs = None
        if args.mode == "kd":
            teacher_logits = forward_vlm_logits(teacher, batch["input_ids"][:, :-1], batch["attention_mask"][:, :-1], batch)
            teacher_probs = mx.stop_gradient(mx.softmax(teacher_logits[:, answer_indices, :][0], axis=-1))
            mx.eval(teacher_probs)
        loss, grads = value_grad(student, batch, teacher_probs, answer_indices, targets)
        optimizer.update(student, grads)
        mx.eval(loss, student.trainable_parameters(), optimizer.state)
        losses.append(float(loss.item()))
        if step == 1 or step % 4 == 0 or step == args.steps:
            print(f"{args.mode} {step}/{args.steps} loss={losses[-1]:.4f} peak_GB={mx.get_peak_memory()/1e9:.2f}", flush=True)
        mx.clear_cache()
    args.output.mkdir(parents=True)
    mx.save_safetensors(str(args.output / "adapters.safetensors"), dict(tree_flatten(student.trainable_parameters())))
    (args.output / "adapter_config.json").write_text(json.dumps({"model": str(args.student_path), "fine_tune_type": "lora", "num_layers": 16, "lora_parameters": LORA}, indent=2) + "\n")
    record = {"status": "completed_unvalidated", "mode": args.mode, "method": "image-conditioned completion CE" + (" plus teacher full-vocabulary KD" if args.mode == "kd" else ""), "steps": args.steps, "lr": args.lr, "kd_weight": args.kd_weight if args.mode == "kd" else 0, "train_manifest_sha256": digest(args.data / "train.json"), "heldout_manifest_sha256": digest(args.data / "heldout.json"), "student_revision": args.student_path.name, "teacher_revision": args.teacher_path.name if args.mode == "kd" else None, "previous_adapter_sha256": digest(args.previous_adapter / "adapters.safetensors"), "teacher_adapter_sha256": digest(args.teacher_adapter / "adapters.safetensors") if args.mode == "kd" else None, "losses": losses, "seconds": round(time.monotonic() - start, 2), "peak_GB": round(mx.get_peak_memory() / 1e9, 3)}
    (args.output / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "adapter_sha256": digest(args.output / "adapters.safetensors"), "seconds": record["seconds"], "peak_GB": record["peak_GB"]}), flush=True)


def evaluate(args) -> None:
    import mlx.core as mx
    from mlx_vlm import generate, load
    from mlx_vlm.prompt_utils import apply_chat_template
    from mlx_vlm.utils import load_config

    rows = read_rows(args.data, args.split)
    model_path = args.model_path or (args.teacher_path if args.model == "teacher" else args.student_path)
    adapter = args.adapter
    if adapter and not (adapter / "adapters.safetensors").is_file():
        raise FileNotFoundError(adapter)
    model, processor = load(str(model_path), adapter_path=str(adapter) if adapter else None)
    config = load_config(str(model_path))
    results = []
    start = time.monotonic()
    for index, row in enumerate(rows, 1):
        prompt = apply_chat_template(processor, config, row["prompt"], num_images=1)
        image = Image.new("RGB", (512, 320), "white") if args.blank_image else row["image"]
        reply = generate(model, processor, prompt, image=[image], max_tokens=16, temperature=0, verbose=False).text.strip()
        exact = reply.upper().strip(" .,!?:;\n\t") == row["completion"]
        pixels = image if isinstance(image, Image.Image) else Image.open(image).convert("RGB")
        results.append({"id": row["id"], "expected": row["completion"], "reply": reply, "correct": exact, "font": row["font"], "source_image_sha256": row["sha256"], "input_pixels_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()})
        if index % 8 == 0 or index == len(rows):
            print(f"eval {index}/{len(rows)} correct={sum(r['correct'] for r in results)}", flush=True)
        mx.clear_cache()
    by_font = {font: {"correct": sum(r["correct"] for r in results if r["font"] == font), "total": sum(r["font"] == font for r in results)} for font in sorted({r["font"] for r in results})}
    record = {"label": args.label, "model_revision": model_path.name, "adapter_sha256": digest(adapter / "adapters.safetensors") if adapter else None, "evaluation_split": args.split, "evaluation_manifest_sha256": digest(args.data / f"{args.split}.json"), "blank_image": args.blank_image, "correct": sum(r["correct"] for r in results), "total": len(results), "by_font": by_font, "seconds": round(time.monotonic() - start, 2), "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"label": args.label, "correct": record["correct"], "total": record["total"], "by_font": by_font, "seconds": record["seconds"]}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("make-data")
    create.add_argument("--output", type=Path, required=True)
    confirm = sub.add_parser("make-confirmation")
    confirm.add_argument("--data", type=Path, required=True)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--data", type=Path, required=True)
    train_parser.add_argument("--output", type=Path, required=True)
    train_parser.add_argument("--student-path", type=Path, default=STUDENT)
    train_parser.add_argument("--teacher-path", type=Path, default=TEACHER)
    train_parser.add_argument("--previous-adapter", type=Path, required=True)
    train_parser.add_argument("--teacher-adapter", type=Path)
    train_parser.add_argument("--mode", choices=("sft", "kd"), required=True)
    train_parser.add_argument("--steps", type=int, default=24)
    train_parser.add_argument("--lr", type=float, default=1e-5)
    train_parser.add_argument("--kd-weight", type=float, default=0.3)
    eval_parser = sub.add_parser("eval")
    eval_parser.add_argument("--data", type=Path, required=True)
    eval_parser.add_argument("--split", choices=("train", "heldout", "confirmation"), default="heldout")
    eval_parser.add_argument("--student-path", type=Path, default=STUDENT)
    eval_parser.add_argument("--teacher-path", type=Path, default=TEACHER)
    eval_parser.add_argument("--model-path", type=Path, help="Override the selected cached model; omit --adapter for a base checkpoint")
    eval_parser.add_argument("--model", choices=("student", "teacher"), default="student")
    eval_parser.add_argument("--blank-image", action="store_true", help="Counterfactual: replace every held-out image with white pixels")
    eval_parser.add_argument("--adapter", type=Path)
    eval_parser.add_argument("--label", required=True)
    eval_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "make-data":
        data(args.output)
    elif args.command == "make-confirmation":
        confirmation(args.data)
    elif args.command == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
