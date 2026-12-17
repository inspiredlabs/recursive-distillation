"""Score cached MLX checkpoints on the same held-out token windows (lower is better)."""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load


def score(repo: str, text: str, windows: int, seq: int, adapter_path: str | None) -> tuple[float, int, float]:
    model, tokenizer = load(repo, adapter_path=adapter_path)
    ids = tokenizer.encode(text)
    n = min(windows, (len(ids) - 1) // seq)
    if n < windows:
        raise ValueError(f"Held-out corpus has only {n} windows; requested {windows}")
    nll, count, start = 0.0, 0, time.perf_counter()
    for i in range(n):
        chunk = mx.array(ids[i * seq : (i + 1) * seq + 1])[None]
        logits = model(chunk[:, :-1])
        loss = nn.losses.cross_entropy(logits.astype(mx.float32), chunk[:, 1:], reduction="sum")
        mx.eval(loss)
        nll += loss.item()
        count += seq
    return math.exp(nll / count), count, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["mlx-community/Qwen3-VL-2B-Instruct-4bit", "mlx-community/Qwen3-VL-2B-Instruct-3bit"])
    parser.add_argument("--adapter-path", help="LoRA adapter for the last model in --models")
    parser.add_argument("--windows", type=int, default=64)
    parser.add_argument("--seq", type=int, default=512)
    args = parser.parse_args()
    files = sorted(args.heldout_dir.glob("*.md"))
    if not files or args.windows <= 0 or args.seq <= 0:
        raise ValueError("Provide Markdown files and positive windows/sequence size")
    text = "\n\n".join(path.read_text(errors="ignore") for path in files)
    print(f"{len(files)} file(s), {len(text):,} characters, windows of {args.seq} tokens")
    for index, repo in enumerate(args.models):
        adapter = args.adapter_path if index == len(args.models) - 1 else None
        ppl, tokens, seconds = score(repo, text, args.windows, args.seq, adapter)
        label = repo.split("/")[-1] + (" + adapter" if adapter else "")
        print(f"{label:34s} perplexity {ppl:7.3f}  {tokens:,} tokens in {seconds:.1f} s")
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()


if __name__ == "__main__":
    main()
