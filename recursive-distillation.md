# Recursive Distillation Lowers Perplexity in Quantized Qwen3-VL-2B

**Does on-device AI need a post-processing step before release?**

Scott Phillips • Low Energy, High Performance Compute Specialist

19 December 2026

[Arm Learning Path](https://github.com/ArmDeveloperEcosystem/arm-learning-paths/pull/4197) · [Depth demo](https://svelte.dev/playground/13819d77c55f4b97b2ab021bc275cfb2) · [Code and data](https://github.com/inspiredlabs/recursive-distillation)

## Abstract

Recursive distillation lowered perplexity in two successive rounds of training on a 4-bit language model. We first trained 4-bit Qwen3-VL-2B with an 8-bit teacher, then blended the teacher’s predictions with the first student’s. Across 32,768 held-out next-token predictions, perplexity fell from 13.468 to 12.841 and then to 12.703, a 5.68% reduction. With the improved 4-bit model as teacher, the 3-bit student’s perplexity fell from 16.485 to 15.469, a 6.16% reduction that beat our target of 15.55. Pairing labelled images with text replay brought perplexity to 14.664 and improved recognition from 14 to 29 of 32 printed codes. Across all adaptation stages, the final 3-bit model achieved 51.7% lower perplexity than its unadapted base. We also applied the approach to Apple’s Depth Pro 2 S, reducing median browser inference time from 32 to 25 ms within the chosen accuracy limits. Together these experiments show how a pre-release training and evaluation step can recover quality while preserving the storage advantages of a smaller model.

## 1. Introduction

The first time we trained the 4-bit model, it learned from an 8-bit teacher. The second time, we gave its own earlier predictions equal weight. It improved again. That left us with a useful question for a developer trying to fit a model on a smaller device. Could the 4-bit student now teach the 3-bit model?

Perplexity measures how well a model predicts the next token. A lower score means the model assigned greater probability, on average, to the text that followed. We held the evaluation tokens fixed across rounds so that a change in the training target could not, by itself, improve the score.

We use **post-processing** to mean the work between obtaining a trained checkpoint and releasing the application. This includes profiling the exported artifact, modifying it if necessary and checking the resulting behaviour on the intended workload. The check happens before distribution. It adds no stage to the user’s inference request.

Our hypothesis is that, for a specified device and task, choosing a release by size or model agreement alone will either breach an application limit or leave a measurable resource saving unused. The alternative is testable. If the ordinary export meets all limits and no candidate yields a predeclared useful saving at equivalent quality, this deployment provides no reason to change the weights. If both selection procedures also make the same decision with equivalent outcomes, we have no evidence that the additional procedure improved the release.

We first follow the transfer from 8 to 4 to 3 bits, then ask whether improved text prediction carries over to photographs and documents. We use metric depth to test the same principle with a continuous output and CartPole to examine when a single round of distillation suffices.

## 2. Related work and method

### 2.1. What survives a generation?

Knowledge distillation transfers information from a teacher to a student through the teacher’s predictions [1]. A sequence of intermediate students can bridge a large capacity gap [2]. Recursive meta-distillation formalises a different question. How much of the original teacher should remain in the target after the first student has learned? We use the anchored formulation of Flouro and Chadwick [3].

Let T be the fixed teacher for a training stage, S<sub>k−1</sub> the preceding student and α the fraction of the target assigned to T. For probability outputs our target at input x is

> q<sub>k</sub>(x) = α T(x) + (1 − α) S<sub>k−1</sub>(x), 0 < α ≤ 1. (1)

The student minimises the average divergence KL(q<sub>k</sub> || S<sub>k</sub>) on the training inputs. Taking α = 1 removes the preceding student from the target and supplies a direct comparison. Even a perfect fit to q<sub>k</sub> says little about an error the teacher already makes. A smaller network may also lack the capacity to fit that target. We therefore evaluate each candidate against an observation independent of teacher agreement whenever one is available.

### 2.2. What determines the release?

For each candidate m, measure its resource use C(m) and task errors E<sub>j</sub>(m). With tolerances τ<sub>j</sub> fixed in advance, the selection rule is

> m* = arg min C(m) over candidates satisfying E<sub>j</sub>(m) ≤ τ<sub>j</sub> for every j. (2)

The original export remains eligible. If no candidate passes, the application has no qualifying release under that specification. For a camera, C may be frame time and the constraints may cover both scale and shape. For a document reader the resource might be installed bytes, subject to an error bound on the fields a user needs.

Equation (2) describes the decision we want to test prospectively. The historical experiments implemented different parts of it. CartPole had independent reset seeds for selection and testing. Depth used the evaluation recordings repeatedly during search. The broader vision-language comparison followed several pilot studies. We report those differences because repeatedly checking a result can turn a test set into development data.

## 3. Lowering perplexity in Qwen3-VL-2B

### 3.1. From student to teacher

A language model can improve at predicting every token in a text evaluation without processing a single pixel. For Qwen3-VL-2B-Instruct [4], this distinction was particularly useful. The 3-bit and 4-bit checkpoints shared 315 byte-identical vision tensors. Our first intervention changed how the language layers used their inputs. A text-only evaluation could not tell us whether the model used visual information more effectively.

Low-bit methods such as LittleBit-2 investigate how well a compressed representation retains weight structure [5]. Here we started from existing MLX quantizations and kept the base weights fixed. We trained low-rank adapters [6] in the language layers. After 64 updates with the 8-bit teacher, 4-bit perplexity fell from 13.468 to 12.841. For the next 64 updates, we averaged the 8-bit teacher’s probabilities with those of the frozen first student. Perplexity fell again to 12.703, a 5.68% reduction from the 4-bit base.

We then tested two mixtures starting from the same 3-bit adapter at 16.485. With equal weight on the improved 4-bit teacher and the previous 3-bit student, 64 updates yielded 15.732. Giving the teacher 75% of the weight and training for 88 updates yielded 15.469, below our target of 15.55. Both trials improved the starting score. The second trial changed both the mixture and the training budget, so it cannot tell us which change accounted for the difference.

### 3.2. Retaining text quality during image training

The unadapted 3-bit base scored 30.386 on the same 32,768 next-token predictions. At 15.469, the text-adapted student read 14 of 32 printed codes. Adding known image answers raised that count to 29 while worsening perplexity. We then mixed a 128-token training text window into each image update to test whether the student could retain both abilities.

| 3-bit configuration | Text perplexity | Codes correct |
|---|---:|---:|
| Text-adapted student | 15.469 | 14 / 32 |
| Add labelled images alone | 15.943 | 29 / 32 |
| Verified teacher and text replay | 14.869 | 28 / 32 |
| Labelled images and text replay | 14.664 | 29 / 32 |

*Table 1. Only the final two rows form a matched comparison. The confirmation images had already appeared in an earlier pilot. Lower perplexity indicates greater probability assigned to the observed text.*

Switch-KD [7] motivated comparing image-conditioned answers under separate training conditions. We left the vision encoder frozen and did not implement its visual switch. The 8-bit teacher read only 29 of 64 training images correctly. We retained the known answer for every image and used teacher image probabilities only on verified matches, 14 of the 32 images visited. That arm also used teacher probabilities for text. The control used labels and training text alone.

The two arms began with the same text adapter and used the same image order, learning rate, 32 updates and rank-eight adapters. The control required 3.34 GB of peak MLX allocation versus 6.32 GB with the extra teacher. It read one more code correctly. Both had inherited earlier distillation. The 51.7% perplexity reduction from 30.386 to 14.664 therefore combines several interventions.

### 3.3. What the application could use

A developer asks which alias a Python example uses for NumPy. The 4-bit model answers `np`. The 3-bit model answers `np.zeros_like(coins)`. Both responses show some understanding of the example. Only one can be inserted directly into `import numpy as ___`. We wrote the accepted answers before running either model.

We tested the arm-bricks image backend on an Apple M4. Each model received identical pixels, a clean context, temperature zero and a 128-token limit. We repeated the questions with white images to measure how often the prompt alone led to an accepted answer. Two configurations and two image conditions produced 152 replies.

| Application measure | 3-bit with replay | Adapted 4-bit |
|---|---:|---:|
| Ten photographs | 15 / 20 | 16 / 20 |
| Six document pages | 10 / 18 | 16 / 18 |
| All real images | 25 / 38 | 32 / 38 |
| White images | 8 / 38 | 9 / 38 |
| Base checkpoint before adapters | 1.474 GiB | 1.675 GiB |
| Peak MLX allocation | 3.07 GB | 3.26 GB |
| Total generation time | 37.63 s | 39.79 s |
| Median per answer | 443 ms | 426 ms |
| Correct answers per generation second | 0.66 | 0.80 |

*Table 2. The smaller model saved approximately 205 MiB of base storage. Six of the seven answers separating the models came from documents. The timing excludes loading and prompt preparation.*

The 4-bit model alone answered eight questions correctly. The 3-bit model alone got one right. Resampling whole images within each category gave an exploratory 95% interval of 7.9 to 28.9 percentage points around the observed 18.4-point advantage for 4-bit. The sample contains only 16 selected images. The interval excludes training and device variability.

The 3-bit run saved 2.16 seconds overall. Seven extra mistakes consume that saving if each takes just 0.308 seconds to correct. This calculation assumes perfect detection and equal repair costs. We did not time human reviewers. Two slow replies influenced the total, while the median favoured 4-bit. We would keep 4-bit for these documents. Different adaptation histories prevent attributing the gap to precision alone.

A separate diagnostic drew on work on calibration diversity [8] and spatial localisation of small text [9]. A specialist reader improved isolated letter-digit recognition from 94 to 98 correct out of 112 new renderings. Only four pairs changed, all favourably, giving a two-sided exact McNemar probability of 0.125. The code identities had been used previously. We disabled this reader for every general image question in Table 2.

## 4. Metric depth on Apple silicon

### 4.1. Narrowing the depth network

At 30 frames per second, a camera overlay has 33.3 ms to process each frame. On our Mac, depth estimation alone consumed 32 ms. We used Apple’s Depth Pro 2 S [10] with 6,588 training images and 320 images held out by recording. Adjacent frames often show almost the same room. Splitting by recording reduces the chance that a validation image has a near duplicate in training. Both weight measurements cover the depth network alone, excluding the separate focal-length estimator.

A generation starts with a copy of the previous accepted network. We reduce one component and train the student to recover inverse depth, local differences between neighbouring pixels and intermediate features. For an encoder cut, we first train individual blocks to reproduce the teacher’s intermediate outputs. Weighting each channel by the inverse of its mean squared activation limits the influence of unusually large channels.

We adapted the reciprocal procedure of Jiang et al. [11] to continuous depth. After the first fit, we freeze the new student and update a temporary copy of its predecessor. The copy learns the student’s relative spatial structure while preserving the original teacher’s outputs. The final fit uses the original teacher and this adapted copy. The original teacher stays fixed throughout. We did not run a matched chain with this reciprocal stage disabled, so the experiment cannot isolate its contribution.

![Compute and shape error across successive Depth Pro reductions](evidence/depth-trajectory.svg)

*Figure 1. Shape error against the original teacher. The five accepted reductions cut work from 15.11 to 11.69 billion multiply-adds per frame. The first attempt at a sixth reduction saved another 0.09 billion but exceeded the 3% limit. Its retry reached 6.58%.*

The accepted sequence halved the prediction head, narrowed the decoder to 48 channels, reduced the last encoder block’s hidden width from 1,536 to 768, narrowed the decoder to 32 and reduced the same block to 384. At steps four and five we raised α from 0.5 to 0.8 on retry and increased the training budget by 50%. Changing both together prevents attributing the recovery to either one alone.

At 384 × 288 pixels, the model went from 24.31 to 21.07 million parameters. The two exports used 16-bit matrices and kernels with selected vectors at 32 bits. Their weights occupied 48.74 and 42.25 MB, a reduction of 13.3%. Starting the comparison at the 97.3 MB source checkpoint would credit distillation for savings from changing storage precision. Median browser time fell by 21.9% on the same Mac, from 32 to 25 ms. These timings cover inference alone.

### 4.2. When a better imitation gives a worse distance

We supplied a second student with the final architecture at the outset. It received all five reductions together and trained for 30,200 updates. The one-shot student reproduced the teacher’s shapes more closely. The ranking reversed when we compared the predictions with measured distances.

| Measure | Original | Recursive | One-shot |
|---|---:|---:|---:|
| Shape error relative to teacher | 0% | 2.86% | 2.43% |
| Room pixels within a factor of 1.25 | 100% | 99.2% | 99.5% |
| Metric LiDAR error (AbsRel) | 0.3636 | 0.3696 | 0.3881 |
| Relative increase in metric error | — | 1.7% | 6.7% |
| Scale-adjusted LiDAR error | 0.0912 | 0.0835 | 0.0902 |

*Table 3. The two students share the same final architecture. The original model sets the reference for both relative error limits.*

We allowed a 5% relative rise in each LiDAR error. The upper limit for unscaled error was therefore 0.3636 × 1.05 ≈ 0.3818. The recursive student passed at 0.3696. The one-shot student failed at 0.3881. Rescaling each prediction to the measured median would have hidden the failure. The 1.7% figure is a relative increase over the original error of 0.3636.

The comparison has two limitations. First, the one-shot run inherited the architecture found during the search. Second, we trained each strategy once. The retained search spent 12,800 updates on passing attempts and 17,400 on discarded attempts. A superseded encoder trial brings the historical expenditure through the fifth reduction to 32,800 updates. The two subsequent failed trials cost a further 6,500. A comparison of the training costs needs to include this search.

## 5. A control case from Action By Inference

CartPole provides a useful check on the need for recursion. The Action By Inference (ABI) deep Q-network [12] used four normalised observations, a constant, three hidden layers of width 32 and two action scores. Its 2,272 stored weights reflect the architecture chosen for the experiment. We tested how many weights the greedy policy needed [13].

We collected 8,000 states from 64 teacher episodes with 1% random actions. We compared direct and anchored distillation across three initialisations, selected on 100 starts and evaluated the selected direct policy on 1,000 fresh Gymnasium starts. The teacher averaged 497.069 out of 500. The eight-weight student averaged 499.995 and completed 998 episodes. At the same width the recursive comparison averaged 499.986 to 499.997. All fits used the same test starts.

The **284-fold reduction** counts weights. Two single-neuron hidden layers preserve the sign of a weighted input, so even the eight-weight network reduces to a five-coefficient sign test for greedy actions. Direct training was sufficient near this ceiling. On-chip learning requires a separate hardware experiment [14].

## 6. Discussion

The depth comparison favoured different students depending on whether we measured similarity or distance. The language comparison favoured different models depending on whether we counted bytes or usable replies. CartPole shows when the extra complexity of recursive training buys little. In all three cases the practical question was which behaviour the application could afford to lose.

### 6.1. A prospective test of the release decision

The next experiment should compare an ordinary export with a release selected using equation (2). Following the selection discipline in the ABI performance protocol [15], freeze both choices before opening a fresh test set. A final failure ends the comparison. Trying the runner-up on those same examples would make them part of model selection.

For a camera overlay, one could require a saving of at least 5 ms while retaining all four depth limits. For a document reader, one could require 150 MiB less installed storage including adapters and allow at most two percentage points of accuracy loss. These are proposed thresholds, chosen after the experiments. They cannot confirm the historical results.

Use new recordings, documents from different sources and fresh reset seeds. Repeat training across independent initialisations. Alternate execution order on the same hardware and report cold starts separately. Measure memory, energy, median and tail latency for the entire request, including preprocessing and rendering. Count time spent correcting answers and report the cost of searching for the candidate. Hardware-aware training studies [16] illustrate why the device and its operating conditions belong in the specification.

If the ordinary export satisfies the task limits and the paired uncertainty bounds exclude a useful saving, leave the weights unchanged. If the bounds straddle the decision margin, the result remains open. An inconclusive difference cannot demonstrate equivalence.

## 7. Conclusion

Two rounds of distillation improved 4-bit next-token prediction. That student then helped a 3-bit model beat its perplexity target. Replaying training text during image supervision improved the score again while preserving the gain in printed-code recognition. Those gains make the smaller model worth testing in an application. For the documents we tested, we would still release 4-bit. For depth, we would take the seven milliseconds saved by the smaller network. A pre-release check lets the same method lead to different choices for different tasks.

## References

1. G. Hinton, O. Vinyals and J. Dean (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531).
2. S. I. Mirzadeh et al. (2019). [Improved Knowledge Distillation via Teacher Assistant](https://arxiv.org/abs/1902.03393).
3. A. R. Flouro and S. P. Chadwick (2026). [Recursive Meta-Distillation: An Axiomatic Framework for Iterative Knowledge Refinement](https://arxiv.org/abs/2601.13100).
4. Qwen Team (2025). [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631). See also the [Qwen3-VL-2B-Instruct model card](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct).
5. B. Lee and Y. Kim (2026). [LittleBit-2: Maximizing the Spectral Energy Gain in Sub-1-Bit LLMs via Latent Geometry Alignment](https://arxiv.org/abs/2603.00042).
6. E. J. Hu et al. (2021). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
7. H. Sun et al. (2026). [Switch-KD: Visual-Switch Knowledge Distillation for Vision-Language Models](https://arxiv.org/abs/2604.14629).
8. M. Kim et al. (2026). [VLE-Quant: Accurate Quantization of Vision-Language Encoders via Diversity-Aware Calibration and Representation Preservation](https://arxiv.org/abs/2612.21345).
9. C. Peng et al. (2026). [When MLLMs Miss What Humans Read: Diagnosing and Learning to Read Squint Text](https://arxiv.org/abs/2610.13465).
10. Apple. [Depth Pro 2 S](https://huggingface.co/apple/DepthPro2-S). Model card, weights and licence.
11. D. Jiang, Z. Shen, Z. Liu and T. Zhang (2026). [Discovering and Preserving Category Correlation Knowledge via Adaptive Reciprocal Knowledge Distillation](https://arxiv.org/abs/2609.13199).
12. V. Mnih et al. (2013). [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602).
13. A. A. Rusu et al. (2015). [Policy Distillation](https://arxiv.org/abs/1511.06295).
14. S. C. Nesbit et al. (2026). [All On-Board: Fully On-Chip Neuromorphic Q-Learning with Embedded CartPole Simulation](https://arxiv.org/abs/2609.32317).
15. Action By Inference (2026). *Learning acceleration: ordered performance contract*. Internal experiment protocol, version 1. The rule for separating selection and confirmation is restated in Section 6.1.
16. U. Cakal et al. (2023). [Gradient-descent hardware-aware training and deployment for mixed-signal Neuromorphic processors](https://arxiv.org/abs/2303.12167).

## Appendix A. Measurements and reproduction

The [release checker](scripts/check_release.py) runs with the Python standard library. From the repository root, run `python3 scripts/check_release.py`. It recomputes decisions from saved measurements without training a model. The [article source](recursive-distillation.md) and [PDF](recursive-distillation.pdf) accompany the data.

### A.1. Depth

For each image we divided the mean absolute difference in inverse depth by the teacher’s 98th minus 2nd percentile range. We averaged across images and required at most 3% error. On room images at least 95% of pixels had to agree within a factor of 1.25 on average. We allowed a relative rise of at most 5% in each LiDAR measure.

We used masked pixels with measured depth between 0.1 and 5 metres and excluded frames with fewer than 500 valid pixels. For each frame we averaged the absolute difference between predicted and measured distance divided by measured distance. Metric AbsRel is the median of those means over 287 frames. For the scale-adjusted check we aligned the medians within each frame, capped the frame error at one and averaged across frames.

The [depth log](evidence/depthpro-release.json) includes the reference, rejected attempts, the superseded trial and the one-shot comparison. The [exported student](https://huggingface.co/inspiredlabs/DepthPro2-S) permits inspection in WebGPU. The release contains browser medians and aggregate LiDAR scores. It does not include the original frame-level measurements.

### A.2. Text and vision

Perplexity is the exponential of mean negative log probability. We concatenated 14 design documents in filename order. The 64 windows of 512 target tokens reached partway through document eight. The last six documents contributed no scored targets. Eleven different how-to files from the same project supplied training text. The narrow subject matter limits generalisation.

The [text evaluation](docs/VALIDATION.md), [replay comparison](evidence/vision-replay-2026-12-18/summary.json), [specialist reader](docs/VISION_SPATIAL.md) and [application replies](evidence/vision-real-2026-12-18/summary.json) separate logged scores from answers that can be rescored. The application used MLX 0.32.5 and mlx-vlm 0.8.5. We ignored case and punctuation and matched complete answers against the accepted alternatives. We resampled ten photographs and six document pages with replacement within their categories, keeping all questions and both replies for a given image together. We used 20,000 draws and seed 20261219.

### A.3. Control

The [ABI data](evidence/abi-cartpole.json) include all six students, the folded rule and paired returns. Gymnasium 1.2.2 reset seeds were 730000–730063 for training, 740000–740099 for selection and 750000–750999 for testing. We fitted the policies with L-BFGS. Selection required a mean return of at least 475 and no more than ten points below the teacher. Returns of 500 are implicit in the file. Episode success comes from the termination record because the pole can fall on the last step.
