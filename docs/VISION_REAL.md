---
url: https://github.com/inspiredlabs/recursive-distillation/blob/main/docs/VISION_REAL.md
status: work-in-progress
arm_learning_path: https://github.com/ArmDeveloperEcosystem/arm-learning-paths/pull/4197
---

# Can the 3-bit model read a real document?

**18 December 2026 · Apple M4 · arm-bricks latency lab**

The 3-bit model identified Form 1040 and its year correctly. Asked which line shows adjusted gross income, it answered **10**. The 4-bit model answered **11**, the correct line. Finding a value among nearby labels exposed a gap that the printed-code exercise could not measure.

**Keep 4-bit as the default for general images and documents.** Both models ran locally through the new image path in `arm-bricks`. The 3-bit model came within one answer on photographs. The difference grew to six answers on document pages.

| Fixed-answer check | Adapted 3-bit | Adapted 4-bit |
| --- | ---: | ---: |
| 10 photographs, two questions each | 15/20 | 16/20 |
| Six document images, three questions each | 10/18 | 16/18 |
| Combined | 25/38 (65.8%) | 32/38 (84.2%) |
| Same questions with white images | 8/38 | 9/38 |
| Peak MLX allocation during the real-image batch | 3.07 GB | 3.26 GB |

The models agreed on 24 correct answers and five misses. The 4-bit model alone answered eight questions correctly. The 3-bit model alone correctly identified the photographer's camera, which 4-bit called a telescope. Both miscounted the coins. The white-image scores show that several prompts invite guesses. There are only 16 images, with correlated questions and a strong emphasis on printed forms. This sample cannot establish general superiority across vision tasks.

## What counted as correct

We wrote the [38 questions and accepted answers](../scripts/real_vision.json) before inference. Each question started with a clean context, the same pixel bytes, temperature zero and a maximum of 128 generated tokens. The [scoring rule](#rescore-the-saved-answers) ignores punctuation and case and requires one of the listed answers. [Every reply and white-image control](../evidence/vision-real-2026-12-18/summary.json) is available for inspection.

A strict answer format accounts for some misses. Both models gave the correct census day and month with the year appended. The 3-bit model also mentioned the coins in a longer phrase and returned `np.zeros_like(coins)` when asked for the alias `np`. Giving credit for those three questions after inspection yields **28/38 versus 33/38**. This sensitivity check leaves the original scoring rule intact.

## Which model actually ran?

The 3-bit model used the [gold replay adapter](VISION_REPLAY.md) and the 4-bit model used its second distillation generation. The two adapters have different training histories, so the comparison measures these specific configurations. The results include the base revisions, adapter SHA-256 checksums, pixel hashes, replies, timing and MLX allocation. The peak figures exclude browser and Streamlit memory.

The [spatial readout](VISION_SPATIAL.md) was trained on isolated letter–digit pairs. It only activates on 3-bit when the question exactly matches `Read the two-character code in the image. Answer with the code only.` It stayed off for all 38 general questions. Its earlier gain from 94 to 98 correct codes out of 112 therefore applies only to that task.

The batch used `LocalBackend.answer_images` in the local arm-bricks latency lab with MLX 0.32.5 and mlx-vlm 0.8.5. It made 152 predictions across the two models and the two image conditions. The browser checks exercised selected examples through the same backend.

## Rescore the saved answers

From the repository root, run this with Python 3. It compares the recorded replies with the accepted answers without consulting the saved correctness flags.

```sh
python3 - <<'PY'
import json, re
from pathlib import Path

record = json.loads(Path("evidence/vision-real-2026-12-18/summary.json").read_text())
rows = record["rows"]
def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())

for model in ("3bit", "4bit"):
    counts = {"photo": 0, "document": 0, "white": 0}
    for row in rows:
        allowed = [words(answer) for answer in row["expected"].split("|")]
        counts[row["category"]] += words(row[model]["reply"]) in allowed
        counts["white"] += words(row[model]["blank_reply"]) in allowed
    print(model, counts)
PY
```

```text
3bit {'photo': 15, 'document': 10, 'white': 8}
4bit {'photo': 16, 'document': 16, 'white': 9}
```

The [source manifest](../scripts/vision_sources.json) lists the public photographs, scanned page, four IRS forms and Census questionnaire. For PDFs, the test rendered page one with Poppler at 1,400 pixels on its longest side. The saved pixel hashes let you check that two runs used identical inputs.

## Test the local application

This check needs the local arm-bricks latency lab, the image worker and the two trained adapters. These are separate from the public results. The configured Mac uses a local launcher, `bash scripts/run_arm_vision.sh`, which is outside the public example. On another machine, you can still rescore every reply with the Python example.

1. Open [Chat](http://127.0.0.1:8501/) with **Local models**. Wait for the greeting. When push to talk is on, hold **Control + Option** on the left side of the keyboard or use **Hold to talk**. Spoken commands go through rules and Needle. Ordinary conversation uses the selected local language model.
2. In **Mic test**, select **Also ask the Needle router** and type “What's the weather like?” The preview should contain `get_weather` and `needle`. No weather request runs here. Return to **Chat** to check that the thread survived.
3. Open [Chat with image input](http://127.0.0.1:8501/?vision=1). Attach page one of the [2023 Form 1040](https://www.irs.gov/pub/irs-prior/f1040--2023.pdf) as a PNG. Choose **4-bit** under **On-device LLM**, send the prompt, switch to **3-bit** and repeat it with the same attachment.

> What number labels the Adjusted gross income line? Reply with the answer only, no explanation.

The browser returned **11** and **10** respectively. Image replies and voice turns appear in the same thread. Image requests take only the attached pixels and current question. They cannot trigger Needle actions. **New conversation** clears the attachment and thread.

The browser test used synthetic speech and denied location access. The spoken weather question reached the location request and the assistant explained that location access was unavailable. The test also verified **Mic test**, **Details**, thread retention and model switching. The Mac detected its built-in microphone. Physical recording and a live weather lookup remain unverified.
