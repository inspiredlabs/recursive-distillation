"""Offline, image-conditioned smoke test for a pinned MLX-VLM model and optional adapter.

Run each model/adapter in a separate process so its memory is released before the
next comparison. The paired images have identical prompts and opposite answers.
This checks that image input reaches inference; it is not a vision-quality benchmark.
"""

import argparse
import hashlib
import importlib.metadata
import json
import re
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config


def fixtures(directory: Path) -> list[dict[str, str]]:
    cases = []
    color_prompt = "What color is the large square? Answer with one lowercase word."
    side_prompt = "On which side is the red square? Answer left or right only."
    for color in ("red", "blue"):
        image = Image.new("RGB", (384, 384), "white")
        ImageDraw.Draw(image).rectangle((52, 52, 332, 332), fill=color)
        path = directory / f"square-{color}.png"
        image.save(path)
        cases.append({"id": f"color-{color}", "prompt": color_prompt, "expected": color, "choices": ["red", "blue"], "path": str(path)})
    for side in ("left", "right"):
        image = Image.new("RGB", (512, 320), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((28, 80, 228, 280), fill="red" if side == "left" else "blue")
        draw.rectangle((284, 80, 484, 280), fill="blue" if side == "left" else "red")
        path = directory / f"red-{side}.png"
        image.save(path)
        cases.append({"id": f"side-{side}", "prompt": side_prompt, "expected": side, "choices": ["left", "right"], "path": str(path)})
    font_path = Path("/System/Library/Fonts/Supplemental/Arial.ttf")
    font = ImageFont.truetype(str(font_path), 170) if font_path.is_file() else ImageFont.load_default(size=170)
    code_prompt = "Read the two-character code in the image. Answer with the code only."
    for code in ("M4", "A7"):
        image = Image.new("RGB", (512, 320), "white")
        draw = ImageDraw.Draw(image)
        draw.text((256, 160), code, font=font, fill="black", anchor="mm")
        path = directory / f"code-{code}.png"
        image.save(path)
        cases.append({"id": f"code-{code}", "prompt": code_prompt, "expected": code, "choices": ["M4", "A7"], "path": str(path)})
    count_prompt = "How many black circles are shown? Answer with one digit."
    for count in (2, 4):
        image = Image.new("RGB", (512, 320), "white")
        draw = ImageDraw.Draw(image)
        for i in range(count):
            x = 70 + i * 120 if count == 4 else 190 + i * 120
            draw.ellipse((x - 38, 120, x + 38, 196), fill="black")
        path = directory / f"circles-{count}.png"
        image.save(path)
        cases.append({"id": f"count-{count}", "prompt": count_prompt, "expected": str(count), "choices": ["2", "4"], "path": str(path)})
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Cached Hugging Face repo ID or local snapshot path")
    parser.add_argument("--revision", help="Pinned revision, required with a repo ID")
    parser.add_argument("--label", required=True, help="Short result label")
    parser.add_argument("--adapter-path", help="Optional, already trained adapter directory")
    parser.add_argument("--out", type=Path, help="Optional JSON output path")
    args = parser.parse_args()

    supplied_path = Path(args.model).expanduser()
    if supplied_path.is_dir():
        model_path = supplied_path.resolve()
    elif "/" in args.model and args.revision:
        from huggingface_hub import snapshot_download

        model_path = Path(snapshot_download(
            repo_id=args.model, revision=args.revision, local_files_only=True,
        ))
    else:
        parser.error("--model must be a local snapshot or a cached repo ID with --revision")
    adapter = Path(args.adapter_path).expanduser().resolve() if args.adapter_path else None
    if adapter and not (adapter / "adapters.safetensors").is_file():
        parser.error("--adapter-path must contain adapters.safetensors")

    model, processor = load(str(model_path), adapter_path=str(adapter) if adapter else None)
    config = load_config(str(model_path))
    results = []
    with tempfile.TemporaryDirectory(prefix="recursive-distillation-vision-") as temp:
        for case in fixtures(Path(temp)):
            prompt = apply_chat_template(processor, config, case["prompt"], num_images=1)
            reply = generate(
                model, processor, prompt, image=[case["path"]],
                max_tokens=20, temperature=0, verbose=False,
            ).text.strip()
            normalized = reply.lower().strip(" .,!?:;\n\t")
            mentioned = {
                choice.lower() for choice in case["choices"]
                if re.search(rf"(?<![a-z0-9]){re.escape(choice.lower())}(?![a-z0-9])", reply.lower())
            }
            results.append({
                "id": case["id"], "prompt": case["prompt"], "expected": case["expected"],
                "reply": reply, "exact_pass": normalized == case["expected"].lower(),
                "content_pass": mentioned == {case["expected"].lower()},
                "image_sha256": hashlib.sha256(Path(case["path"]).read_bytes()).hexdigest(),
            })

    record = {
        "label": args.label,
        "model_revision": model_path.name,
        "adapter_sha256": hashlib.sha256((adapter / "adapters.safetensors").read_bytes()).hexdigest() if adapter else None,
        "mlx_vlm_version": importlib.metadata.version("mlx-vlm"),
        "temperature": 0,
        "max_tokens": 20,
        "exact_passed": sum(item["exact_pass"] for item in results),
        "content_passed": sum(item["content_pass"] for item in results),
        "total": len(results),
        "cases": results,
    }
    output = json.dumps(record, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output)
    print(output, end="")


if __name__ == "__main__":
    main()
