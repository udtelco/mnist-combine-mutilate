#!/usr/bin/env python3
"""Give the merged MNIST v2 graph a top-two digit layout for Gephi."""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parent
DEFAULT_GRAPH = ROOT / "gephi/v2/knn/combined_k10_union_euclidean.gexf"
ANGLES = np.arange(10) * (2 * np.pi / 10)
DIGIT_ANCHORS = 0.5 * np.column_stack((np.sin(ANGLES), np.cos(ANGLES)))
GEPHI_SCALE = 1000


def candidate_geometry(digits, probabilities, confidence):
    """Return the positions before and after the confidence-based inward pull."""
    anchors = DIGIT_ANCHORS[digits]
    scores_only = (probabilities[..., None] * anchors).sum(axis=1)
    # The nearest point to the origin in the top candidate's disk is also in
    # the runner-up disk: p1 + p2 <= 1 and every anchor is 0.5 from the origin.
    inward_limit = np.maximum(2 * probabilities[:, 0] - 1, 0)[:, None] * anchors[:, 0]
    adjusted = scores_only * confidence[:, None] + inward_limit * (1 - confidence[:, None])
    return scores_only, adjusted


def apply_candidate_layout(graph, activation_path):
    nodes = list(graph)
    with np.load(activation_path, allow_pickle=False) as data:
        row_by_id = {sample_id: i for i, sample_id in enumerate(data["sample_id"])}
        rows = [row_by_id[node] for node in nodes]
        nod = data["nod_probability"][rows].astype(float)
        confidence = data["confidence"][rows].astype(float)
        for key in ("true_class", "predicted_class", "top_digit", "nod_probability", "confidence"):
            if not np.array_equal(data[key][rows], [graph.nodes[node][key] for node in nodes]):
                raise ValueError(f"Activation archive and graph disagree on {key}")
        conditional = data["digit_probabilities"][rows].astype(float)

    conditional /= conditional.sum(axis=1, keepdims=True)
    digits = np.argsort(-conditional, axis=1, kind="stable")[:, :2]
    conditional = np.take_along_axis(conditional, digits, axis=1)
    probabilities = conditional * (1 - nod[:, None])
    scores_only, adjusted = candidate_geometry(digits, probabilities, confidence)
    distances = np.linalg.norm(adjusted[:, None, :] - DIGIT_ANCHORS[digits], axis=2)
    if not np.all(distances <= 1 - probabilities + 1e-12):
        raise ValueError("A placement lies outside its candidate disks")

    for i, node in enumerate(nodes):
        x, y = adjusted[i] * GEPHI_SCALE
        fields = graph.nodes[node]
        fields.update(
            second_digit=int(digits[i, 1]),
            top_digit_conditional_probability=float(conditional[i, 0]),
            second_digit_conditional_probability=float(conditional[i, 1]),
            top_digit_joint_probability=float(probabilities[i, 0]),
            second_digit_joint_probability=float(probabilities[i, 1]),
            top_digit_distance=float(distances[i, 0]),
            second_digit_distance=float(distances[i, 1]),
            candidate_center_distance=float(np.linalg.norm(adjusted[i])),
            candidate_scores_x=float(scores_only[i, 0]),
            candidate_scores_y=float(scores_only[i, 1]),
        )
        fields["viz"]["position"] = {"x": float(x), "y": float(y), "z": 0.0}
    graph.graph["name"] = "MNIST v2 kNN, top-two digit layout"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--activations", type=Path, help="defaults to the archive beside the graph")
    args = parser.parse_args()
    archive = args.activations or args.graph.with_name("mnist_v2_test_all_activations.npz")
    output = args.graph.with_name(f"{args.graph.stem}_candidates.gexf")
    try:
        graph = nx.read_gexf(args.graph)
        apply_candidate_layout(graph, archive)
    except (OSError, KeyError, ValueError, nx.NetworkXError) as error:
        parser.error(str(error))

    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".candidates-") as directory:
        temporary = Path(directory) / output.name
        nx.write_gexf(graph, temporary)
        temporary.replace(output)
    print(f"{output}: positioned {graph.number_of_nodes():,} images with {graph.number_of_edges():,} edges")


if __name__ == "__main__":
    main()
