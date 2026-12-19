# Recursive Distillation

**Does on-device AI need a post-processing step before release?**

Scott Phillips · 19 December 2026 · Scientific white paper · v1.0

## Abstract

A camera running at 30 frames per second has 33.3 milliseconds to finish a frame. On our Mac, estimating depth took 32 of them. Narrowing the model and training it again recovered seven milliseconds. A second model with exactly the same architecture reproduced the original depth maps more closely, yet placed surfaces farther from their measured positions. Which one should a developer ship?

We investigate whether a separate post-training step changes the release decision for an on-device model. We compare a control policy, a monocular depth network and a quantized vision-language model. In each experiment we ask what the application must still do after compression. That question determines what we measure and when we stop.

An eight-weight CartPole student achieved a mean return of 499.995 over 1,000 starts. Direct distillation sufficed. For Depth Pro 2 S, five accepted reductions cut median WebGPU time from 32 to 25 ms. Metric depth error against LiDAR rose 1.7%, within a relative allowance of 5%. On Qwen3-VL-2B, a series of adaptations reduced 3-bit text perplexity from 30.386 to 14.664. The adapted 4-bit model still answered seven more image questions correctly in 38 trials.

> The tests led to three different release decisions. We could remove almost every weight from the controller, had to stop shrinking the depth network and kept the larger model for documents.

### What we mean by post-processing

We use the term for work between obtaining a trained checkpoint and releasing an application. It includes profiling the exported model, optionally compressing or adapting it, and validating the result against the intended task. It runs before distribution. A user pays no extra inference step for the evaluation itself.

This is a retrospective study of three workloads. It supports requiring a release check for these deployments. Whether the check calls for new weights depends on the workload. The experiments cannot establish a universal requirement to retrain every model.

[Reproduction files](https://github.com/inspiredlabs/recursive-distillation) · [Live depth demonstration](https://svelte.dev/playground/13819d77c55f4b97b2ab021bc275cfb2) · [Arm Learning Path draft](https://github.com/ArmDeveloperEcosystem/arm-learning-paths/pull/4197)

---

## 1. What would disprove the claim?

Imagine a team with two ways to choose a release. The first chooses a candidate on size and a model benchmark, then exports it with the standard settings. The second also tests what the application does with that output on the target device. The extra work earns its place only if it changes something that matters to the user.

**Primary hypothesis.** For a specified workload and device, a candidate chosen by export size or a model-only score will breach a declared application limit, or consume more of a constrained resource than a tested alternative that meets the same limits.

**Falsifier.** On an untouched evaluation set, the ordinary export meets every limit and no tested intervention improves the primary resource by the minimum useful amount while retaining quality. That outcome rejects the need for weight changes for this deployment. If both policies also select the same release and yield equivalent outcomes, the experiment provides no evidence that the extra selection procedure helped.

### How a candidate earns a release

| Workload | Cost under consideration | Behaviour to preserve |
|---|---|---|
| ABI CartPole | Stored policy weights | Return over unseen starts |
| Depth Pro 2 S | Time per frame | Scene shape and metric distance |
| Qwen3-VL-2B | Storage, memory and time | Correct answers on real inputs |

We retain the original model and the last acceptable student. For a probability target at generation k, let T be the original teacher for that training stage and S the previous student. A simple anchored target combines both distributions [1, 3, 4].

```text
q(k) = a T(x) + (1 - a) S(k-1, x)         0 < a <= 1
loss = mean over inputs of KL(q(k) || S(k, x))
```

At a = 1 the previous student contributes no target probability. Using the same initialisation and update budget then gives a direct control. For continuous depth we instead blend predictions and intermediate features, then measure spatial error. Different tasks require different losses.

### Limits of the comparison

The original runs used different protocols. CartPole had a validation rule and a separate test. Depth used its checks repeatedly to choose cuts. The broad Qwen release comparison came later. We reconstruct decisions from these records and specify a prospective test in Section 7. We do not pool their scores or claim a preregistered trial.

---

## 2. CartPole in eight weights

A cart can move left or right. To balance a pole it must choose the next action from the cart’s position and velocity and the pole’s angle and angular velocity. A model that reproduces the teacher’s scores on recorded states can still fail when its own actions carry it into unfamiliar states. So we let the student drive.

### From 2,272 stored weights to eight

The Action By Inference (ABI) teacher used four normalised observations plus a constant, three layers of width 32 and two outputs. The count is 5 × 32 + 2 × 32 × 32 + 32 × 2 = 2,272. A student with two single-neuron hidden layers needs 5 + 1 + 2 = 8 weights. The ratio is **284 to one**. The original width was an engineering choice. This ratio describes stored weights, with no inference-time multiplier implied.

We collected 8,000 states from 64 teacher episodes with 1% random actions. The target combined 75% softened, centred teacher scores with 25% one-hot action labels. In the recursive arm we mixed 75% of this target with 25% of the preceding student’s probabilities. Both arms used offline L-BFGS, at most 250 iterations per fit, three initialisations and widths 8, 4, 2 and 1, followed by a linear comparison [2].

We selected the smallest architecture passing all three initialisations on 100 validation starts, breaking ties by return. The required mean was at least 475 and no more than ten points below the teacher. We then evaluated the selected direct student on 1,000 new Gymnasium CartPole-v1 starts. A later comparison tested recursive students at the same width.

| Policy | Weights | Mean return | Full episodes / 1,000 |
|---|---:|---:|---:|
| Saved teacher | 2,272 | 497.069 | 968 |
| Direct, three fits | 8 | 499.995 | 998 |
| Recursive, three fits | 8 | 499.986 to 499.997 | 998 to 999 |

Each fit saw the same 1,000 starts. A full episode survives 500 steps without physical termination. Direct and recursive returns were close to the maximum. This ceiling leaves little room to demonstrate an advantage for recursion.

### What the controller actually learned

For the selected seed-zero network the hidden output is tanh(b tanh(w · x)). Both nonlinearities preserve sign and b is positive. Comparing its two output scores therefore reduces to a sign test on five coefficients, including the constant. The recorded check found zero disagreements in 100,000 probes. This simplification preserves greedy actions alone. It cannot reproduce calibrated action values or establish how the policy would learn on a chip.

---

## 3. Depth Pro 2 S and the next camera frame

At 30 frames per second, a 32 ms depth estimate leaves about 1.3 ms for everything else. A 25 ms estimate leaves 8.3 ms. A phone drawing a measurement over the camera feed could use that time for tracking and rendering. We measured depth inference on a Mac. The example illustrates the time budget and makes no claim about a specific phone.

### Which part of the network can we afford to shrink?

We started with Apple’s Depth Pro 2 S depth network [6]. We kept the separate focal-length estimator outside both weight counts. The training set contained 6,588 images. We reserved 320 images by recording to reduce leakage from neighbouring frames. Each candidate inherited the last accepted architecture. The loss compared inverse depth, changes between nearby pixels and intermediate features. A network can predict the average depth of a room accurately while smearing the edge of a chair into the wall.

![Depth Pro compute and shape error by generation](evidence/depth-trajectory.svg)

*Figure 1. Each point through step five is an accepted model. The final point is the first rejected attempt at step six. A smaller bar means less arithmetic. The line shows how much the student’s shape differs from the original.*

We halved the prediction head, narrowed the decoder to 48 channels, reduced the last encoder block’s hidden width to 768, narrowed the decoder to 32 and finally reduced that block to 384 units. The final model used 21.07 million parameters, down from 24.31 million. At 384 × 288 pixels, multiply-adds fell from 15.11 to 11.69 billion per frame.

At steps four and five a failed cut passed on retry when we raised the original teacher’s share from 0.5 to 0.8 and trained for 50% more steps. We changed both factors together, so we cannot isolate the effect of either.

A further cut to the first encoder block saved only 0.09 billion multiply-adds. Shape error reached 6.17% and then 6.58% on retry. Our limit was 3%. We kept the previous model.

The browser weights fell from 48,741,200 to 42,249,168 bytes at comparable precision, a 13.3% reduction. Comparing an original 97.3 MB checkpoint with this final export would also count the change in storage precision as a benefit of distillation.

---

## 4. A better imitation can give a worse distance

We gave a second student the final architecture at the outset. It received the five successful reductions together and trained for 30,200 updates. If teacher agreement were sufficient, the choice would be easy. The one-shot student reproduced the teacher’s shapes more closely. Then we checked both models against a physical measurement.

| Evaluation | Original | Recursive | One-shot |
|---|---:|---:|---:|
| Shape error relative to teacher | 0% | 2.86% | 2.43% |
| Room pixels within factor 1.25 | 100% | 99.2% | 99.5% |
| Metric LiDAR AbsRel | 0.3636 | 0.3696 | 0.3881 |
| Relative increase in metric error | Reference | 1.7% | 6.7% |
| Scale-adjusted LiDAR AbsRel | 0.0912 | 0.0835 | 0.0902 |
| Meets all quality limits | Reference | Yes | No |

### Two ways to be wrong

Suppose every surface in a room is predicted 10% too far away. Rescaling the entire map can make the room look right. A person using the camera as a tape measure still gets the wrong distance. That distinction explains why we retained both scaled and unscaled tests.

For each image we divided mean absolute inverse-depth disagreement by the teacher’s 98th minus 2nd percentile range, then averaged across images. We required error at most 3% and mean room agreement of at least 95% within a factor of 1.25. Both LiDAR errors could increase by at most 5% relative to their original values. The unscaled limit was 0.3818. The recursive student passed at 0.3696 and the one-shot student failed at 0.3881.

For metric depth we computed the mean of |prediction - measurement| / measurement over valid pixels between 0.1 and 5 metres, requiring at least 500 pixels. We report the median of these frame means over 287 frames. The scaled check aligned each prediction to the measured median, capped each frame’s error at one and averaged. The 1.7% increase is relative to an already substantial error of 0.3636. It does not describe absolute accuracy in metres.

### What the search cost

The retained search used 12,800 updates in successful attempts and 17,400 in discarded attempts through step five. An earlier, superseded encoder run adds 2,600 updates to the historical total of 32,800. The two step-six trials add another 6,500. The one-shot comparison matched the retained budget and inherited the discovered architecture. With one run per strategy and repeated use of the validation recordings, this result needs replication on fresh scenes.

---

## 5. What a smaller language model forgets

A lower perplexity means the model assigned more probability to the tokens that actually followed. No photograph has to pass through the vision encoder for that score to improve. To test a vision-language model, we needed a second experiment in which the answer depended on pixels.

### Recovering text quality

We used MLX builds of Qwen3-VL-2B-Instruct [7]. The 3-bit and 4-bit base checkpoints occupied 1.474 and 1.675 GiB respectively, before adapters. The difference was about 205 MiB. We kept the quantized bases frozen and trained low-rank adapters in language layers [5]. The 8-bit model taught the 4-bit model. Two rounds reduced 4-bit perplexity from 13.468 to 12.703. A later 3-bit stage used the adapted 4-bit teacher with a weight of 0.75 on its predictions.

The scorer used 64 windows of 512 next-token targets, with perplexity equal to the exponential of the mean negative log probability. We joined 14 design documents in filename order. The first 32,768 targets reached partway through document eight. The remaining six contributed no scored tokens. Eleven other how-to files supplied training text. The collections share a project and vocabulary, which limits extrapolation.

| Configuration | Text perplexity | Correct codes / 32 |
|---|---:|---:|
| 3-bit base | 30.386 | Unmeasured here |
| 3-bit after text adaptation | 15.469 | 14 |
| Add labelled images alone | 15.943 | 29 |
| Verified 8-bit teacher plus replay | 14.869 | 28 |
| Labelled images plus replay | 14.664 | 29 |
| Adapted 4-bit comparison | 12.703 | Unmeasured here |

The 51.7% reduction from the 3-bit base to the final adapter combines several interventions. Only the two replay rows form the matched comparison below.

### When to leave the teacher out

The 8-bit teacher read only 29 of 64 training codes correctly. We kept the known label for every example. In the teacher arm we added image supervision from its probabilities only on verified matches, 14 of the 32 images visited. We also mixed its text probabilities into replay. In the control arm we used the known answers and the next tokens alone.

Both arms started with the same text adapter, used the same image order and 128-token text windows, and trained rank-eight adapters for 32 steps. The control used 3.34 GB peak MLX allocation against 6.32 GB with the teacher. It recovered text quality and read one more code correctly on a reused confirmation set. This comparison changes both sources of teacher logits. It cannot identify which one mattered. Earlier distillation remains part of both models’ history.

---

## 6. Two seconds saved, seven extra mistakes

A developer asks which alias a Python example uses for NumPy. The 4-bit model answers `np`. The 3-bit model answers `np.zeros_like(coins)`. Both reveal some understanding of the example. Only one response can be inserted directly into `import numpy as ___`. This is why we wrote the acceptable answers before running either model.

### Test through the application

We used the arm-bricks image backend on an Apple M4 with MLX 0.32.5 and mlx-vlm 0.8.5. Each question started with a clean context, identical pixels, temperature zero and a 128-token limit. We disabled the specialist two-character reader. A second pass replaced the pixels with white. Across two models and two conditions this yielded 152 replies.

| Application measure | 3-bit with replay | Adapted 4-bit |
|---|---:|---:|
| Ten photographs | 15 / 20 | 16 / 20 |
| Six document pages | 10 / 18 | 16 / 18 |
| All real images | 25 / 38 | 32 / 38 |
| White images | 8 / 38 | 9 / 38 |
| Peak MLX allocation | 3.07 GB | 3.26 GB |
| Total generation time | 37.63 s | 39.79 s |
| Median per answer | 443 ms | 426 ms |
| Correct answers per generation second | 0.66 | 0.80 |

The 4-bit model alone answered eight questions correctly. The 3-bit model alone got one right. To preserve correlations between questions on the same page, we resampled whole images with replacement within the two categories, keeping models paired. Across 20,000 bootstrap draws the central 95% interval for the 4-bit advantage was 7.9 to 28.9 percentage points, around an observed 18.4 points. This exploratory interval reflects just 16 selected images and excludes training and device variation.

### How quickly could you fix a wrong answer?

The 3-bit run saved 2.16 seconds in total. Divide by seven additional mistakes and the saving disappears at **0.308 seconds per correction**. This assumes equal repair costs and perfect detection. We did not time human reviewers. Two slow responses influenced the total, and the median favoured 4-bit. Generation timing excludes loading and prompt preparation.

For these documents we would keep 4-bit. The smaller configuration remains a candidate when memory dominates. Different adapter histories prevent us from attributing the gap to bit width alone. The photograph results are too sparse to establish equivalence.

---

## 7. A release test that can return “no change”

The strongest argument for a post-processing step is that each conventional score missed something. Weight count hid the simplicity of the controller. Agreement with the original depth map hid a scale error. Text perplexity hid a gap in document reading. A team can look for these failures cheaply before committing to another training run.

### A prospective experiment

**Freeze the release rule.** Before viewing final results, specify an application, a device, a resource limit and an acceptable change in quality. Name the default export and the alternative procedure. Give both the same validation inputs. Record the extra cost of data collection, training, failed attempts and testing.

**Separate selection from confirmation.** Use fresh reset seeds, new recordings from different rooms, and unseen photographs and documents from different sources. Reserve them until both procedures have chosen a release. Keep all questions about one image together. Repeat training across at least three initialisations and alternate execution order after warm-up.

**Measure the whole request.** Record load time, peak working memory, median and tail latency, energy and successful tasks. Include preprocessing and rendering. Report a cold start separately. For a document assistant count corrections and time them. For a camera overlay compare predicted distances with physical measurements.

### An example specification for replication

The following margins are proposals for a future experiment. We chose them after the case studies. They cannot serve as independent confirmation of the existing results.

| Use case | Minimum useful benefit | Quality requirement |
|---|---|---|
| Balance a pole | Halve stored weights | Return at least 475 and within 10 |
| Draw a depth overlay | Save 5 ms per frame | Meet all four depth limits |
| Read documents | Save 150 MiB installed | Lose at most 2 percentage points |

For control, “within 10” means no more than ten points below the paired teacher. For documents, installed size includes adapters. Report paired uncertainty around each difference. If the interval crosses a required margin, collect more independent cases or leave the decision open. A failure to detect a difference cannot establish equivalence.

**Conclusion.** Put a task-specific check between the trained checkpoint and the shipped application. Let that check authorise a smaller model, reject a tempting compression, or release the original unchanged. The evidence supports this practice in the cases studied. A universal claim about all on-device AI remains open to the test above.

---

## 8. Evidence and reproducibility

The accompanying repository separates measurements from interpretation. The following command uses Python 3.10 or later and the standard library. It reads saved results locally. It neither downloads weights nor reruns training.

```sh
python3 scripts/check_release.py
```

### What a reader can check

**Control.** [ABI CartPole data](evidence/abi-cartpole.json) contains all six small networks, input scaling, the folded rule and paired returns. All omitted reset seeds scored 500. Training seeds ran from 730000 to 730063, validation from 740000 to 740099 and test from 750000 to 750999. Gymnasium version was 1.2.2. Success counts come from termination records. A return of 500 alone cannot establish that the pole survived the last transition.

**Depth.** [Depth Pro records](evidence/depthpro-release.json) contain the reference, every attempted reduction, the one-shot model and recorded browser medians. The checker recomputes the acceptance decision and update totals. Browser timings are summary measurements. Frame-level LiDAR data and browser timing traces are unavailable in this release. [Distilled weights](https://huggingface.co/inspiredlabs/DepthPro2-S) and the [WebGPU demonstration](https://svelte.dev/playground/13819d77c55f4b97b2ab021bc275cfb2) support inspection of the exported model.

**Language and vision.** The [text record](docs/VALIDATION.md), [replay comparison](evidence/vision-replay-2026-12-18/summary.json) and [application replies](evidence/vision-real-2026-12-18/summary.json) distinguish reported perplexities from rescored answers. The checker normalises case and punctuation, verifies paired pixel hashes and reruns the image bootstrap with seed 20261219. Full training replication also requires the original corpora, checkpoints and adapters.

### References

1. Hinton, Vinyals and Dean (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531). Soft targets for a smaller student.

2. Rusu et al. (2015). [Policy Distillation](https://arxiv.org/abs/1511.06295). Transferring decisions from a trained controller.

3. Mirzadeh et al. (2019). [Improved Knowledge Distillation via Teacher Assistant](https://arxiv.org/abs/1902.03393). Intermediate students and capacity gaps.

4. Flouro et al. (2026). [Recursive Meta-Distillation](https://arxiv.org/abs/2601.13100). Anchoring successive targets to a base teacher. Its assumptions do not guarantee recovery after pruning.

5. Hu et al. (2021). [Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). Frozen base weights with trainable low-rank updates.

6. Apple. [Depth Pro 2 S model card](https://huggingface.co/apple/DepthPro2-S). Model architecture and licence.

7. Qwen Team. [Qwen3-VL-2B-Instruct model card](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct). Base model family. The study uses MLX quantized derivatives.
