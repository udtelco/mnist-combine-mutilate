# MNIST activations + kNN exporter (Gephi)

The exporter supports the original digit model and v2 with NoD and confidence.

## Install in your existing macOS project

From `/Users/apg/Devel/MNIST`, with your virtual environment activated:

```bash
python -m pip install 'networkx>=3.2' scikit-learn
```

Run the exporter from the project root.

```bash
python export_knn.py
python export_knn.py --model v2
```

The v1 defaults are CPU/MPS autodetection, the saved checkpoint, all 10,000 MNIST
test images for activation extraction, 200 selected images **per true digit**
(2,000 graph vertices), **10-nearest neighbors**, Euclidean distance, and an
undirected union graph at each of the 49D pooled, 11D hidden, and 10D logits
representations. The selection is fixed using `--seed 42`.

Optional:

```bash
# Fewer nodes while experimenting
python export_knn.py --per-digit 50 --k 5 --device cpu

# Mutual kNN graph (edges require reciprocal nearest-neighbor selection)
python export_knn.py --graph mutual --k 10

# Directed kNN: each vertex has exactly k outgoing edges
python export_knn.py --graph directed --k 10

# Alternative metric
python export_knn.py --metric cosine

# Disable approximate betweenness for faster exports
python export_knn.py --betweenness-samples 0
```

## Files written to `gephi/knn/`

- `mnist_test_all_activations.npz`: arrays for **all 10,000** test images:
  `pooled`, `hidden`, `logits`, `test_index`, `true_digit`, `predicted_digit`,
  `correct`, `confidence`, `true_class_probability`, `margin`.
- `sample_test_indices.txt`: permanent MNIST test IDs of the 2,000 graph nodes.
- `pooled_k10_union_euclidean.gexf` (and equivalent `hidden_...`, `logits_...`):
  graphs to open in Gephi.
- Matching `*_nodes.csv` with computed node metrics and `*_neighbors.csv` with
  ranked nearest-neighbor relationships.
- `summary.json`: modularity, adjusted mutual information/ARI vs digit labels,
  purity, connected components, clustering, and error-vs-purity summary.

## V2 files in `gephi/v2/knn/`

`--model v2` loads `checkpoints/micro_mnist_v2.pt`. It extracts all 10,000
official test digits plus 4,286 synthetic NoD images from that held-out split
by default. The checkpoint supplies the generator version and NoD threshold.
`--non-digit-fraction`, `--generator-version`, and `--nod-threshold` can override
the test mix or decision settings.

The default graph draws 200 samples for each digit and 200 for NoD, for
2,200 vertices per layer. `--per-nod` changes the NoD count (`0` omits NoD
vertices from the graphs). The archive still contains the full test mix.

- `mnist_v2_test_all_activations.npz` holds `pooled` (49D), `hidden` (11D),
  and `outputs` (12D), plus the conditional digit scores, decisions, NoD
  probabilities, and learned confidence values.
- `sample_ids.txt` lists the selected node IDs. `test_XXXXX` identifies an
  official MNIST test index and `nod_XXXXX` identifies a synthetic index. The
  generator and seed in `summary.json` identify the synthetic sample set.
- `pooled_*.gexf`, `hidden_*.gexf`, and `outputs_*.gexf` have corresponding
  node and ranked-neighbor CSVs. All three use the same selected sample IDs.
- `summary.json` reports clean digit accuracy and separate mixed-test NoD
  recall, false NoD rate, confidence ECE, and Brier score. Per-layer summaries
  include mean local label purity for true NoD nodes.

In Gephi, partition by `true_label` or `predicted_label` to see digits and NoD.
Rank by `confidence` to inspect how sure the model was about a decision and
filter by `is_error` to focus on mistakes. `nod_probability` is the separate
rejection score. `true_class_probability` uses `P(NoD)` for a NoD example and
`(1 - P(NoD)) × P(true digit | digit)` for a digit example. `classification_margin`
is the gap between the top two digit logits. The output graph uses all 12 raw
values, so both the NoD and confidence logits contribute to its distances.

## Gephi visualization for v1

1. Open `hidden_k10_union_euclidean.gexf` first. Its 2,000 nodes correspond
   to handwritten images, **not to neurons**.
2. The exporter positions vertices using 2D PCA of the *11-dimensional
   activations*, colors by **true digit**, and makes misclassified samples larger.
3. To change the colors: Overview > Appearance > Nodes > Partition, choose
   `predicted_digit`, `true_digit`, `community_id`, or `is_error`, then Apply.
4. Use Preview > Nodes > color **original** (or equivalent) to retain those
   colors. Disable most labels for 2,000 nodes.
5. In Overview, use `is_error=1` to filter mistakes, and inspect
   `local_label_purity`, `betweenness_hops_approx`, or `clustering_coefficient`.
6. Open `pooled_...` and `logits_...` for representation comparisons.

### Important analytical conventions

- Class labels are **not used in the construction of the kNN edges**.
- `weight` is a nonnegative **similarity** (`exp(-distance/median_positive_knn_distance)`),
  for Gephi thickness and weighted Louvain community detection.
- `distance` is the actual distance in that layer's representation space.
  For Gephi weighted shortest-path analyses, do **not** treat similarity as
  a distance. The exported betweenness metric uses **unweighted hops** and
  samples up to 64 source vertices by default; it is an approximation.
- `local_label_purity` is evaluated on the **original directed k nearest neighbors**
  even when the displayed graph is symmetrized.
- The PCA coordinates are independently fitted per layer. Do not interpret
  movement between GEXF views as a common coordinate-system displacement.
- The training script currently saves the **best checkpoint only**. This tool
  compares layers at that checkpoint, not different training epochs.
- The 2,000-image graph sample is balanced by true digit for analysis; the
  full 10,000-image test accuracy is calculated separately and not balanced.
- The model is unchanged and **no retraining occurs**.
