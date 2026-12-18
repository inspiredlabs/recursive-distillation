---
url: https://github.com/inspiredlabs/recursive-distillation/blob/main/docs/VISION_SPATIAL.md
status: work-in-progress
---

# Reading the letter and digit separately

**18 December 2026 · Apple M4 · Qwen3-VL-2B 3-bit with gold replay**

The optional visual readout corrected **four codes without losing a correct answer**. That clears the local rule of two gains, zero losses and no text regression. Keep it experimental. The test covers one uppercase letter followed by one digit in dark print on a light background.

| Measure | Gold replay | With spatial readout |
| --- | ---: | ---: |
| Development images | 58/64 | 61/64 |
| Baskerville | 42/56 | 45/56 |
| Trebuchet MS | 52/56 | 53/56 |
| New renderings, total | 94/112 | 98/112 |
| Design text perplexity | 14.66378 | 14.66378 |
| Reference text perplexity | 9.78393 | 9.78393 |

The [paired results](../evidence/vision-spatial-2026-12-18/summary.json) show two letter corrections (`V5 → Y5`, `C9 → G9`) and two digit corrections (`V6 → V1`, `X1 → X4`). For `G0`, both attempts were wrong (`C0 → G00`). On a white input the readout abstained and the underlying model still produced `S11`. It needs a separate rejection mechanism for empty or out-of-scope images.

The improvement was 3.57 percentage points. With only four discordant pairs, the two-sided exact McNemar p-value is 0.125. Both fonts and all pixels were new. The 112 code identities were used in earlier evaluations and excluded from training. The [application test](VISION_REAL.md) kept this readout off for all general questions.

## What the papers changed

The [case experiment](VISION_CASE.md) focused on four answers that changed at the second character. Across the control's 20 errors, 17 were letter errors. Supplying the correct first letter and stopping the input before the digit left three digit failures in the control (`K9`, `J1`, `N9`) and five in the case-aligned model (`Q1`, `K9`, `R9`, `X9`, `N9`). The digit errors persisted even with a correct prefix.

[VLE-Quant, sections 5.2–5.4](https://arxiv.org/html/2612.21345v1) motivates selecting calibration images by embedding diversity and preserving useful representations. The pinned 3-bit and 8-bit snapshots already have identical values for all 315 vision tensors. The SHA-256 of each tower's raw tensor payloads concatenated in sorted key order is `0e5172ed65be01a1d1176a3444fb5181d8ab5de4f1a1bbc7681cc345b2ab076f`. We preserved those weights and borrowed the diversity objective. We did not requantize the encoder or train a CLIP alignment loss.

[Squint Text, sections 3.2 and 5.3](https://arxiv.org/html/2610.13465v2) tests whether spatial pooling helps recover glyph identity and compares visual and language adaptation. This pilot uses that localization diagnostic on ordinary printed codes. It trains two small visual classifiers directly from known labels. It does not implement privileged-view on-policy distillation or establish a gain for hidden text.

## How the correction works

1. Render the 64 training codes in six typefaces. Extract three DeepStack feature maps and the final merged visual tokens in a single frozen vision pass. Locate the central gap from the pixels and weight cells by the ink on either side. No label or filename enters inference.
2. Select 256 of the 384 training images greedily by maximizing `log det(I + K)` with a cosine Gram matrix. Select a second subset of 256 by seeded random sampling. Fit separate ridge classifiers for the letter and digit in each subset, with regularization 0.1.
3. Apply a bonus to the predicted token only when both spatial classifiers agree, the original prediction belongs to the trained alphabet, and the mean gap between their two highest scores reaches 0.20 for letters or 0.35 for digits. The bonuses are 6 and 4 logits respectively. The training labels omit `N`, so an original `N` is preserved. We chose these rules on development images and fixed them before the final comparison.
4. Keep text generation outside this OCR function. The language adapter checksum stayed fixed. Repeating the original 32,768-token and 3,072-token evaluations reproduced both scores at full precision.

On the final set the whole-image classifier alone got 89 letters and 103 digits right. The diverse spatial classifier got 89 and 110, and the random spatial classifier got 95 and 111. The random subset performed better here. The paired gain belongs to the combined system. It does not establish that diversity selection alone helped.

The two inference heads together take 2.20 MiB. The paired runs took 25.28 and 25.50 seconds for 112 images. Both paths collected diagnostic features, so this comparison cannot measure overhead against the uninstrumented app. The peak MLX allocation during evaluation was 2.19 GB.

## Check which path answered

In the configured local lab, the 3-bit worker uses this reader only for the exact question “Read the two-character code in the image. Answer with the code only.” Expand the reply to check the **spatial OCR** label. The saved example returned `V1`. For all other questions the selected vision-language model generates the answer directly.
