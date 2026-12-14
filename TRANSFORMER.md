# Does an extra rotation reveal word order in a frozen transformer?

The listening loop has a deliberately hidden bit. This experiment asks whether an analogous pair of rotations helps a decoder on a real model. The answer for the tested rotations is **no**. The most useful finding was how strongly the decision threshold depends on the prompt.

![SmolLM2 order scores before and after reversing the list](transformer.jpg)

Download index.html, open it locally, choose **Transformer**, **Linear**, **Seed 89**, and the first word pair. On both prompts the score is negative. The score for sport rises from −0.693 to −0.328 when moved to first place. Click Calibrate. A threshold of −0.420 now separates the two. The viewer contains measured scores, runs offline and does no inference.

## Three different measurements

1. **Readability.** Can a fitted external decoder tell whether the queried word came first? Train on 64 word pairs with four prompts per pair, then test on 40 disjoint pairs, both in the original format and after rewording. All words occupy one token with a leading space. Each pair occurs in both orders with both cues. Each word and each order occurs equally often under either label. The answer can be inferred from repetition distance, so success does not establish abstract sequence reasoning.
2. **Ranking.** Hold the cue and vocabulary fixed. Is the score higher when that cue appears first? This uses both orders to make one comparison. It cancels common offsets. A tie gets half credit for the probe. A high score alone does not provide single-prompt accuracy.
3. **Use.** Does editing the measured direction in one MLP change the model's own preference between the two next tokens " first" and " second"? This is a separate forward pass with a different seed. It restricts the choice to two tokens. Free-form generation and alternatives such as digits are outside the test.

## Results

SmolLM2-135M base, zero-based block 22 of 30. Here are percentages averaged over split seeds 41, 89 and 137. Words can recur across splits. Within a split the training and test vocabularies are disjoint.

| Features | Original | Reworded | Reworded ranking |
|---|---:|---:|---:|
| Linear probe on MLP input | 99.38 | 66.88 | 97.92 |
| Quadratic kernel | 99.79 | 58.75 | 94.58 |
| Unmodified MLP output | 99.38 | 58.75 | 86.25 |
| Linear AB minus BA | 98.96 | 58.33 | 97.08 |
| One rotated MLP call | 98.75 | 54.17 | 82.92 |
| MLP after AB minus MLP after BA | 99.17 | 55.21 | 76.67 |
| Single-plane control | 99.17 | 58.13 | 84.17 |

[Full numerical report](report.txt) includes blocks 7 and 15. The linear probe on the original format rises from 59.79% to 89.38% to 99.38%. The rotation contrast did not beat the linear baseline for single-prompt accuracy at any of the three blocks on either format.

**Exploratory calibration.** After seeing the transfer gap, reserve the first eight of the 40 changed-format test pairs to estimate the mean score of a balanced batch without using individual labels. Evaluate on the remaining 32 pairs. The linear decoder improves from 66.15% to 76.56% on that subset. Its direction is unchanged. This assumes a known balanced mix and reuses previously examined splits. It is an exploratory control, not a fresh replication. Scores from the two-input ranking test are not attainable by simply applying this calibration.

## How the rotations work

The input x is the post-attention normalized final-token vector entering a frozen MLP. A seeded permutation partitions coordinates into triples. A rotates the first two axes of each triple by π/4. B rotates the last two by π/4. Both preserve length. Apply the two operations in opposite orders on copies of x and subtract the resulting MLP outputs. The ordinary comparison uses the unedited x. The single-plane control applies opposite rotations with the same Frobenius distance between the two transforms. Linear AB minus BA is itself linear and cannot expand the set of linear decision boundaries. A nonlinearity can change linear accessibility. No transformation of x can recover information absent from x.

All decoders use ridge regression with labels ±1, train-centered features and a Gram matrix rescaled to mean training diagonal one. The ridge term is 0.1. The quadratic baseline uses (1 + normalized dot product)². See [probe.py](probe.py) and [per-pair scores](scores.json). The rotations operate on copies at the MLP input. They do not modify the model during this decoding test. This is separate from the J-space lens and a full causal sequence of rotations.

## Counterfactual intervention

[causal.py](causal.py) fits a linear direction d on a new split (seed 211) and normalizes it. For each held-out prompt x, take the same cue with the list reversed to get x′. At the final token of the block 22 MLP only, replace x with x + d dᵀ(x′ − x). Keep the residual bypass and all other tokens intact. Compare a step in the opposite direction, a full MLP input swap, and an equal-length random direction orthogonal to d, drawn once per eight-prompt batch.

On the original wording, the signed correct-minus-incorrect logit margin moved by +0.0210 for the axis swap, −0.0208 for the opposite step and +0.0005 for the random control. The original signed margin was negative. Moving toward the reversed example slightly **improved** the margin. On the changed wording the axis effect was +0.0007. Raw accuracy was 50% for every intervention on both formats. There is no evidence here of reliable answer control. The random baseline uses a single seed and the bootstrap intervals in report.txt resample word pairs conditional on the fitted probe and interventions. They do not include training or random-direction uncertainty.

## Reproduce

Use Python 3.12. Install the torch build suitable for your hardware and transformers 4.57.3, or use the pinned file. The default run downloads the public base model once. No external API or training service is used. Each script accepts a local directory via --model. For a different model the tokenizer, layer layout and answer tokens must be checked first.

```sh
python -m pip install -r requirements.txt
python probe.py
python calibrate.py
python causal.py
python report.py
```

The recorded run used PyTorch 2.8.0+cpu, float32 and HuggingFaceTB/SmolLM2-135M. The SHA-256 of model.safetensors was 80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1. No weights are bundled. The page embeds a snapshot of calibration.json. Run python refresh.py to update the embedded data after a compatible rerun. The prose and tables describe the original run.
