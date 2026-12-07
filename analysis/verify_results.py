"""Recalculate the project paper's results from the saved experimental records."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist


workspace = Path(sys.argv[1])
output = Path(__file__).parent
root = workspace / "gephi/v2/knn"
suffix = "k10_union_euclidean"
layers = ("pooled", "hidden", "outputs")
ids = (root / "sample_ids.txt").read_text().splitlines()
n = len(ids)
index = {node: i for i, node in enumerate(ids)}
summary = json.loads((root / "summary.json").read_text())
legacy_summary = json.loads((workspace / "gephi/knn/summary.json").read_text())
base = nx.read_gexf(root / f"combined_{suffix}.gexf")
candidate = nx.read_gexf(root / f"combined_{suffix}_candidates.gexf")
assert list(base) == list(candidate) == ids
assert list(base.edges(data=True)) == list(candidate.edges(data=True))
assert len(base) == 2200 and base.number_of_edges() == 32589

with np.load(root / "mnist_v2_test_all_activations.npz", allow_pickle=False) as archive:
    truth = archive["true_class"]
    prediction = archive["predicted_class"]
    confidence = archive["confidence"].astype(float)
    correct = prediction == truth
    is_nod = truth == 10
    row = {str(node): i for i, node in enumerate(archive["sample_id"])}
    sample = np.array([row[node] for node in ids])
    labels = truth[sample]
    nod = labels == 10
    assert np.array_equal(np.bincount(labels), np.full(11, 200))

    def counts(annotation):
        clean = annotation & ~is_nod
        synthetic = annotation & is_nod
        return {
            "digits": int(clean.sum()),
            "nod": int(synthetic.sum()),
            "digit_correct": int((correct & clean).sum()),
            "nod_correct": int((correct & synthetic).sum()),
            "false_nod": int(((prediction == 10) & clean).sum()),
            "total_correct": int((annotation & correct).sum()),
        }

    results = {
        "full": counts(np.ones_like(is_nod)),
        "graph_sample": counts(np.isin(np.arange(len(truth)), sample)),
        "mean_conf_correct": float(confidence[correct].mean()),
        "mean_conf_wrong": float(confidence[~correct].mean()),
        "legacy_accuracy": legacy_summary["full_test_accuracy"],
        "mixed_test": summary["mixed_test"],
        "missed_nod_confidence": confidence[sample][nod & (prediction[sample] != 10)].tolist(),
    }
    print(json.dumps(results), flush=True)
    pair_counts = Counter()
    layer_edges = {}
    neighborhoods = {}
    for layer in layers:
        with (root / f"{layer}_{suffix}_neighbors.csv").open() as handle:
            rank_rows = list(csv.DictReader(handle))
        u = np.array([index[r["sample_id"]] for r in rank_rows])
        v = np.array([index[r["neighbor_id"]] for r in rank_rows])
        same = labels[u] == labels[v]
        membership = {tuple(sorted(pair)) for pair in zip(u.tolist(), v.tolist())}
        layer_edges[layer] = membership
        pair_counts.update(membership)
        vec = archive[layer][sample]
        mean_distance = []
        for digit in range(10):
            ref = labels == digit
            mean_distance.append(cdist(vec, vec[ref]).sum(axis=1) / (int(ref.sum()) - ref))
        means = np.array(mean_distance)
        average = means.mean(axis=0)
        variation = means.std(axis=0) / average
        exported = next(s for s in summary["layers"] if s["layer"] == layer)
        neighborhoods[layer] = {
            "edges": len(membership),
            "no_d_slot_share": float(same[nod[u]].mean()),
            "digits_slot_share": float(same[~nod[u]].mean()),
            "cross_pairs": int(sum(nod[a] != nod[b] for a, b in membership)),
            "no_d_cross_slots": int((nod[u] & ~nod[v]).sum()),
            "ami": exported["community_AMI_vs_true_classes"],
            "modularity": exported["modularity"],
            "mean_clustering": exported["mean_clustering_coefficient"],
            "purity_correct": exported["purity_correct_samples"],
            "purity_wrong": exported["purity_misclassified_samples"],
            "mean_digit_class_distance": [float(average[nod].mean()), float(average[~nod].mean())],
            "relative_digit_class_spread": [float(variation[nod].mean()), float(variation[~nod].mean())],
        }
        print(layer, neighborhoods[layer], flush=True)

positions = np.array([[candidate.nodes[v]["viz"]["position"][axis] / 1000 for axis in ("x", "y")]
                      for v in ids])
candidate_r = np.linalg.norm(positions, axis=1)
spring = np.array([[base.nodes[v]["viz"]["position"][axis] for axis in ("x", "y")] for v in ids])
anchors = np.array([(np.sin(i * 2 * np.pi / 10), np.cos(i * 2 * np.pi / 10))
                    for i in range(10)]) * 0.5
for rank in ("top", "second"):
    ps = np.array([candidate.nodes[v][f"{rank}_digit_joint_probability"] for v in ids])
    indices = np.array([candidate.nodes[v][f"{rank}_digit"] for v in ids])
    distance = np.linalg.norm(positions - anchors[indices], axis=1)
    assert np.all(distance <= 1 - ps + 1e-12)
examples = {node: {key: val for key, val in candidate.nodes[node].items() if key != "viz"}
            for node in ("nod_01265", "test_04504")}
results.update({
    "no_d_in_one_thousandth_ring_radius": int((candidate_r[nod] <= 0.0005).sum()),
    "mean_layout_radius": [float(candidate_r[nod].mean()), float(candidate_r[~nod].mean())],
    "examples": examples,
    "support_counts": dict(sorted(Counter(pair_counts.values()).items())),
    "hidden_output_overlap": len(layer_edges["hidden"] & layer_edges["outputs"]),
    "pooled_output_overlap": len(layer_edges["pooled"] & layer_edges["outputs"]),
    "cross_layer": neighborhoods,
})
np.savez_compressed(output / "figure-data.npz", labels=labels, spring=spring,
                    candidate=positions, anchors=anchors)

def means_for(values):
    return [float(values[nod].mean()), float(values[~nod].mean())]

results["centrality"] = {}
graph_sets = {**layer_edges, "merged": pair_counts.keys(),
              "recurring": [pair for pair, count in pair_counts.items() if count >= 2]}
for name, edges in graph_sets.items():
    graph = nx.Graph()
    graph.add_nodes_from(range(n))
    graph.add_edges_from(edges)
    adjacency = nx.to_scipy_sparse_array(graph, format="csr", dtype=float)
    distances = shortest_path(adjacency, directed=False, unweighted=True, method="D")
    assert np.isfinite(distances).all()
    closeness = (n - 1) / distances.sum(axis=1)
    degree = np.array([graph.degree(i) for i in graph])
    betweenness = nx.betweenness_centrality(graph, normalized=True, weight=None)
    entry = {
        "degree": means_for(degree),
        "closeness": means_for(closeness),
        "betweenness": means_for(np.array([betweenness[i] for i in graph])),
    }
    print(name, entry, flush=True)
    results["centrality"][name] = entry
(output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
