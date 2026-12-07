# MNIST micro-MLP v2: digits, NoD, and confidence

TL;DR : if you're looking to simply replicate results from the discussion, here is the suggested flow :

# Install Python dependencies
python -m pip install -r requirements.txt

# Evaluate the published checkpoint and run the unit tests
python mnist_micro_v2.py eval --device cpu
python -m unittest test_mnist_micro_v2

# [re]-Train and evaluate a fresh checkpoint
python mnist_micro_v2.py train --epochs 40 --seed 42 --device cpu \
  --checkpoint runs/retrained/micro_mnist_v2.pt
python mnist_micro_v2.py eval --device cpu \
  --checkpoint runs/retrained/micro_mnist_v2.pt

# For the kNN exploration angle : 
python -m pip install -r requirements.txt
python export_knn.py --model v2 [--device auto|cpu|cuda|mps]
python combine_knn.py
python export_candidate_layout.py

# Paper tables, including the v1 baseline
python export_knn.py --model v1 --device auto|cpu|cuda|mps
python analysis/verify_results.py .

# Shortest-path comparison, using Node.js
PYTHONPATH=. python analysis/prepare_graphs.py gephi/v2/knn/path_graphs.json
node analysis/shortest_paths.js gephi/v2/knn/path_graphs.json gephi/v2/knn/shortest_paths.json


The v2 architecture is shown below.

```text
28x28 image -> AvgPool2d(4) -> 49 -> Linear(49,11) -> GELU
             -> Linear(11,12)
```

It has **694 trainable parameters**: 671 connection weights and 23 biases.
The first ten outputs are digit logits. Output 10 is the **NoD / not-a-digit**
logit. Output 11 is a learned **decision confidence** logit.

## Output contract

The public interpretation is deliberately explicit:

1. Apply softmax only to outputs 0–9 for conditional digit alternatives.
2. Apply sigmoid to output 10 to obtain `P(NoD)`.
3. Return NoD when `P(NoD) >= 0.5` (the threshold is configurable); otherwise
   return the largest digit logit.
4. Apply sigmoid to output 11 to estimate the probability that this final
   decision is correct. The implementation clamps the displayed value to the
   representable open interval, so it is strictly above 0% and below 100%.

The confidence head is supervised by the model's detached correctness on each training example. It is not a renamed maximum-softmax score. Evaluation reports Brier score and 10-bin expected calibration error (ECE), along with average confidence on right and wrong decisions.

## Synthetic non-digits

`MixedMNISTDataset` intersperses clean MNIST samples with deterministic
synthetic negatives. The current generator, `mnist-combine-mutilate-v2`, makes
each negative from two MNIST images using one of four mutations.

- Vertical or horizontal splicing along a shared seam
- Quadrant recombination
- Overlapping ink-bearing fragments
- The absolute difference between translated digits

After applying cutouts, the generator requires one connected foreground
component both above zero intensity and at a 25% brightness threshold. A
component includes pixels that touch horizontally, vertically, or diagonally.
The bright component must contain at least 24 pixels. Each source must account
for at least eight of those pixels and at most 80% of its original foreground
pixel count. The generator discards failed candidates and draws another pair.
The default mixed dataset is 30% synthetic NoD.

Generate a reviewable contact sheet before training:

```bash
.venv/bin/python mnist_micro_v2.py generate --count 36
```

This writes `generated/nondigits_v2.png` plus a CSV recording source indices,
source digits, mutation, seed, and generator version. Generation is reproducible
from `--seed`, `--start-index`, and `--split` for a given generator version.

### NoD pools for training

Training reads connected negatives from reusable `.npy` pools under
`data/nod_pools/`. With the default seed, validation size, and NoD fraction,
the training pool holds 94,284 images and the validation pool holds 2,143.
The two files take about 288 MiB. Training draws 23,571 pool images per epoch
from a seeded shuffle and uses a different slice for each of four consecutive
epochs. It reshuffles the pool after each cycle. Validation uses the same
cached negatives each epoch. The pools draw from their respective MNIST splits.

Build the pools ahead of time with the same options you plan to use for training.

```bash
.venv/bin/python mnist_micro_v2.py prepare-pool
.venv/bin/python mnist_micro_v2.py train --epochs 20
```

`train` builds any missing pool before the first epoch. Later runs with the same
data, split, seed, and pool size reuse the files. Both commands accept
`--nod-pool-dir` to put the cache elsewhere and `--nod-pool-multiplier` to change
how many epochs' worth of training negatives it holds.

## Train and inspect

```bash
.venv/bin/python mnist_micro_v2.py smoke --device cpu
.venv/bin/python mnist_micro_v2.py train --epochs 20
.venv/bin/python mnist_micro_v2.py eval
.venv/bin/python mnist_micro_v2.py predict --index 42
.venv/bin/python mnist_micro_v2.py predict --non-digit --index 42
```

Training writes:

- `checkpoints/micro_mnist_v2.pt` (best balanced digit/NoD validation score);
- `checkpoints/training_history_v2.csv` (loss, digit/NoD metrics, and confidence
  calibration by epoch).

`train` and `generate` use the connected generator by default. `eval` and
`predict --non-digit` use the generator recorded in the checkpoint. Use
`--generator-version mnist-combine-mutilate-v2` with either command to test the
included checkpoint on connected negatives.

The original release ZIP's seed-42, 20-epoch checkpoint was trained with
`mnist-combine-mutilate-v1`. Its held-out results below use that same generator.

| Evaluation set | Digit accuracy | NoD recall | False NoD on digits | Overall | Confidence ECE |
|---|---:|---:|---:|---:|---:|
| Official MNIST test (clean only) | 89.44% | N/A | 1.56% | 89.44% | 0.0251 |
| Official test + 30% fixed synthetic NoD | 89.44% | 91.90% | 1.56% | 90.18% | 0.0159 |

On the mixed set, mean confidence was 89.26% for correct decisions and 86.06%
for wrong decisions. That modest separation is useful but not strong enough to
treat the score as a safety guarantee; the calibration caveats below still
apply.

Useful overrides include:

```bash
.venv/bin/python mnist_micro_v2.py train \
  --non-digit-fraction 0.35 --nod-threshold 0.55 --device cpu
```

The total loss is digit cross-entropy on clean examples, plus weighted binary
cross-entropy for NoD on every example, plus weighted binary cross-entropy for
decision confidence. Defaults are `1.0`, `0.75`, and `0.25` respectively.

## Gephi architecture export

After training:

```bash
.venv/bin/python export_gephi_v2.py
```

This writes:

- `gephi/v2/mnist_v2_trainable.gexf`: 72 nodes and 671 learned edges;
- `gephi/v2/mnist_v2_full.gexf`: 856 nodes and 1,455 edges, including the 784
  input pixels and fixed average-pooling connections.

The two new nodes are colored separately and carry `role` and `activation`
attributes, so NoD and confidence can be identified directly in Gephi.

## Gephi kNN export

```bash
.venv/bin/python export_knn.py --model v2
```

The kNN exporter writes sample graphs for the pooled, hidden, and 12-output
representations in `gephi/v2/knn/`. The graphs include held-out digits and
synthetic NoD images, with the NoD probability, learned confidence, and decision
on each node. See [the kNN exporter guide](export_knn_README.md#v2-files-in-gephiv2knn).

## Verification

```bash
.venv/bin/python -m unittest -v test_mnist_micro_v2.py
```

The tests cover parameter/shape invariants, open probability bounds, gradients
for all three tasks, reproducible data generation, epoch refresh, class mixing,
checkpoint loading, and both Gephi graph dimensions.

## Scope of the result

Generated negatives are useful for prototyping rejection, but they are not a
substitute for a real out-of-distribution benchmark. The reported NoD recall
measures the documented generator. Before treating confidence or NoD as a
safety boundary, evaluate photos, letters, symbols, noise, Fashion-MNIST, and
other genuinely external inputs, then calibrate the threshold on a held-out
set representative of deployment.
