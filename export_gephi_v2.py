#!/usr/bin/env python3
"""Export the MNIST micro-MLP v2 architecture and learned weights to Gephi."""

from __future__ import annotations

import argparse
from pathlib import Path

import networkx as nx
import torch

from mnist_micro_v2 import ARCHITECTURE, OUTPUT_NAMES


ROOT = Path(__file__).resolve().parent


def add_node(graph, name, *, label, layer, index, x, y, bias=0.0,
             role="representation", activation="linear", color=None, size=8.0):
    if color is None:
        color = {
            0: (145, 158, 171),
            1: (65, 145, 200),
            2: (60, 175, 115),
            3: (220, 135, 55),
        }[layer]
    graph.add_node(
        name,
        label=label,
        layer=int(layer),
        neuron_index=int(index),
        role=role,
        activation=activation,
        bias=float(bias),
        viz={
            "position": {"x": float(x), "y": float(y), "z": 0.0},
            "color": {"r": color[0], "g": color[1], "b": color[2]},
            "size": float(size),
        },
    )


def add_edge(graph, source, target, weight, connection_type):
    signed = float(weight)
    graph.add_edge(
        source,
        target,
        weight=abs(signed),
        signed_weight=signed,
        sign=1 if signed >= 0 else -1,
        connection_type=connection_type,
    )


def build_graph(state, *, include_pixels=False):
    weights = state["model_state"]
    w1, b1 = weights["fc1.weight"], weights["fc1.bias"]
    w2, b2 = weights["fc2.weight"], weights["fc2.bias"]
    if tuple(w1.shape) != (11, 49) or tuple(b1.shape) != (11,):
        raise ValueError("Checkpoint fc1 dimensions do not match the v2 architecture")
    if tuple(w2.shape) != (12, 11) or tuple(b2.shape) != (12,):
        raise ValueError("Checkpoint fc2 dimensions do not match the v2 architecture")

    graph = nx.DiGraph()
    graph.graph.update(
        name="MNIST micro-MLP v2 learned architecture",
        architecture=ARCHITECTURE,
        trainable_parameters=694,
        trained_connection_weights=671,
        biases=23,
        output_semantics="digit logits 0-9; sigmoid NoD; sigmoid decision confidence",
        checkpoint_epoch=int(state.get("epoch", -1)),
    )

    for index in range(49):
        row, column = divmod(index, 7)
        add_node(
            graph, f"p_{index:02d}", label=f"pooled[{row},{column}]",
            layer=1, index=index, x=column * 22, y=(row - 3) * 35,
            role="pooled_input", activation="average_pool",
        )

    for index in range(11):
        add_node(
            graph, f"h_{index:02d}", label=f"hidden {index}",
            layer=2, index=index, x=310, y=(index - 5) * 26,
            bias=b1[index], role="hidden", activation="GELU", size=11,
        )

    output_ids = [f"d_{digit}" for digit in range(10)] + ["nod", "confidence"]
    for index, (node_id, output_name) in enumerate(zip(output_ids, OUTPUT_NAMES)):
        if index < 10:
            role = "digit_logit"
            activation = "softmax_across_digits"
            color = (220, 135, 55)
            label = f"digit {output_name}"
        elif index == 10:
            role = "not_a_digit_probability"
            activation = "sigmoid"
            color = (210, 65, 65)
            label = "NoD / not a digit"
        else:
            role = "decision_confidence"
            activation = "sigmoid"
            color = (145, 90, 190)
            label = "confidence"
        add_node(
            graph, node_id, label=label, layer=3, index=index,
            x=520, y=(index - 5.5) * 30, bias=b2[index], role=role,
            activation=activation, color=color, size=15,
        )

    for hidden_index in range(11):
        for pooled_index in range(49):
            add_edge(
                graph, f"p_{pooled_index:02d}", f"h_{hidden_index:02d}",
                w1[hidden_index, pooled_index], "trained",
            )
    for output_index, output_id in enumerate(output_ids):
        for hidden_index in range(11):
            add_edge(
                graph, f"h_{hidden_index:02d}", output_id,
                w2[output_index, hidden_index], "trained",
            )

    if include_pixels:
        for index in range(784):
            row, column = divmod(index, 28)
            add_node(
                graph, f"x_{index:03d}", label=f"pixel[{row},{column}]",
                layer=0, index=index, x=-440 + column * 12,
                y=(row - 13.5) * 12, role="input_pixel",
                activation="identity", size=4,
            )
            pooled = (row // 4) * 7 + column // 4
            add_edge(
                graph, f"x_{index:03d}", f"p_{pooled:02d}",
                1.0 / 16.0, "fixed_pooling",
            )
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path,
        default=ROOT / "checkpoints/micro_mnist_v2.pt",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "gephi/v2")
    parser.add_argument(
        "--only", choices=["both", "trainable", "full"], default="both",
        help="trainable omits the 784 original pixels; full includes fixed pooling",
    )
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}. Train v2 first.")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state.get("architecture") != ARCHITECTURE:
        raise SystemExit(
            f"Expected architecture {ARCHITECTURE!r}, got {state.get('architecture')!r}."
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    variants = []
    if args.only in ("both", "trainable"):
        variants.append(("mnist_v2_trainable.gexf", False))
    if args.only in ("both", "full"):
        variants.append(("mnist_v2_full.gexf", True))
    for filename, include_pixels in variants:
        graph = build_graph(state, include_pixels=include_pixels)
        path = args.output_dir / filename
        nx.write_gexf(graph, path)
        print(
            f"{path}: {graph.number_of_nodes()} nodes, "
            f"{graph.number_of_edges()} edges"
        )


if __name__ == "__main__":
    main()
