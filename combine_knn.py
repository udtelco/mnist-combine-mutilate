#!/usr/bin/env python3
"""Merge the three MNIST v2 union kNN exports by image ID for Gephi."""
from __future__ import annotations

import argparse
import tempfile
from collections import Counter
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parent
LAYERS = ("pooled", "hidden", "outputs")
LAYER_NODE_FIELDS = {
    "nod_neighbor_share", "local_label_purity", "neighbor_label_entropy",
    "predicted_class_neighbor_share", "neighbor_error_fraction", "component_id",
    "community_id", "clustering_coefficient", "degree", "betweenness_hops_approx",
}
SHARED_EDGE_FIELDS = ("same_true_class", "same_prediction", "error_endpoint_count")


def image_metadata(fields):
    return {key: value for key, value in fields.items()
            if key not in LAYER_NODE_FIELDS and key != "viz"}


def combine_layers(graphs):
    pooled = graphs["pooled"]
    order = {node: index for index, node in enumerate(pooled)}
    metadata = {node: image_metadata(fields) for node, fields in pooled.nodes(data=True)}
    combined = nx.Graph(name="MNIST v2 kNN across pooled, hidden, and outputs")
    combined.add_nodes_from(metadata.items())

    for layer, graph in graphs.items():
        if graph.is_directed() or graph.is_multigraph():
            raise ValueError(f"{layer} must be a simple undirected union export")
        if set(graph) != set(order):
            raise ValueError(f"{layer} has a different set of image IDs")

        for node, fields in graph.nodes(data=True):
            if image_metadata(fields) != metadata[node]:
                raise ValueError(f"{layer} metadata differs for image {node}")
            combined.nodes[node].update({f"{layer}_{key}": value for key, value in fields.items()
                                         if key in LAYER_NODE_FIELDS})

        # export_knn.py writes ranks in the same node order used by its GEXF writer.
        # Keep the ranks aligned with the source/target order of the merged file.
        for source, target, fields in graph.edges(data=True):
            forward = fields["rank_source_to_target"]
            reverse = fields["rank_target_to_source"]
            if order[source] > order[target]:
                source, target = target, source
                forward, reverse = reverse, forward
            combined.add_edge(source, target, **{
                **{key: fields[key] for key in SHARED_EDGE_FIELDS},
                f"{layer}_distance": fields["distance"],
                f"{layer}_similarity": fields["similarity"],
                f"{layer}_rank_source_to_target": forward,
                f"{layer}_rank_target_to_source": reverse,
                f"{layer}_mutual": fields["mutual"],
            })

    backbone = nx.Graph()
    backbone.add_nodes_from(combined)
    for source, target, fields in combined.edges(data=True):
        present = [layer for layer in LAYERS if f"{layer}_distance" in fields]
        count = len(present)
        fields.update(
            layer_pattern=" + ".join(present),
            layer_count=count,
            mutual_layer_count=sum(fields[f"{layer}_mutual"] for layer in present),
            weight=count,
        )
        if count >= 2:
            backbone.add_edge(source, target, weight=count)

    positions = nx.spring_layout(backbone, weight="weight", seed=42, scale=550.0)
    for node, (x, y) in positions.items():
        combined.nodes[node]["viz"] = {
            **pooled.nodes[node]["viz"],
            "position": {"x": float(x), "y": float(y), "z": 0.0},
        }
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "gephi/v2/knn")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--metric", choices=("euclidean", "cosine"), default="euclidean")
    args = parser.parse_args()
    suffix = f"k{args.k}_union_{args.metric}.gexf"
    output = args.input_dir / f"combined_{suffix}"
    try:
        graphs = {layer: nx.read_gexf(args.input_dir / f"{layer}_{suffix}") for layer in LAYERS}
        graph = combine_layers(graphs)
    except (OSError, KeyError, ValueError, nx.NetworkXError) as error:
        parser.error(str(error))

    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".combine-") as directory:
        temporary = Path(directory) / output.name
        nx.write_gexf(graph, temporary)
        temporary.replace(output)

    counts = Counter(fields["layer_count"] for _, _, fields in graph.edges(data=True))
    print(f"{output}: {graph.number_of_nodes():,} images, {graph.number_of_edges():,} edges")
    for count in range(1, len(LAYERS) + 1):
        print(f"Exactly {count} layer(s): {counts[count]:,} edges")


if __name__ == "__main__":
    main()
