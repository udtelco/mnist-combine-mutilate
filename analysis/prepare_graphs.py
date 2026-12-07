import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np

from export_knn import knn_indices


root = Path("gephi/v2/knn")
source = nx.read_gexf(root / "combined_k10_union_euclidean.gexf")
ids = list(source)
local_id = {name: i for i, name in enumerate(ids)}
label = np.array([source.nodes[name]["true_class"] for name in ids])
correct = [source.nodes[name]["correct"] for name in ids]

with np.load(root / "mnist_v2_test_all_activations.npz", allow_pickle=False) as data:
    by_id = {name: i for i, name in enumerate(data["sample_id"])}
    indices = [by_id[name] for name in ids]
    assert np.array_equal(data["true_class"][indices], label)
    assert np.array_equal(data["correct"][indices], correct)
    logits = data["outputs"][indices]
    assert np.array_equal(logits[:, :10], data["digit_logits"][indices])

graphs = {"merged": [], "recurring": [], "output12": []}
for a, b, attrs in source.edges(data=True):
    pair = tuple(sorted((local_id[a], local_id[b])))
    graphs["merged"].append(pair)
    if attrs["layer_count"] >= 2:
        graphs["recurring"].append(pair)
    if "outputs_distance" in attrs:
        graphs["output12"].append(pair)

def rebuild(vectors):
    neighbors, _ = knn_indices(vectors, k=10, metric="euclidean")
    return sorted({tuple(sorted((i, int(j)))) for i, row in enumerate(neighbors) for j in row})

assert set(rebuild(logits)) == set(graphs["output12"])
graphs["digit10"] = rebuild(logits[:, :10])
graphs["digit_nod11"] = rebuild(logits[:, :11])
graphs["digit_confidence11"] = rebuild(logits[:, [*range(10), 11]])
for name, edges in graphs.items():
    cross = sum((label[u] == 10) != (label[v] == 10) for u, v in edges)
    print(name, "edges", len(edges), "NoD–digit", cross)

Path(sys.argv[1]).write_text(json.dumps({
    "labels": label.tolist(), "correct": correct, "graphs": graphs,
}), encoding="utf-8")
