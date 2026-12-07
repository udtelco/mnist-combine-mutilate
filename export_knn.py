#!/usr/bin/env python3
"""Export fixed MNIST test-set representations and layerwise kNN graphs for Gephi.

Run from your project root:
    python export_knn.py
    python export_knn.py --model v2
    python export_knn.py --model v2 --per-digit 50 --per-nod 50 --k 5 --device cpu

The v2 mode uses the checkpoint's synthetic generator by default and exports
the model's NoD probabilities and learned confidence.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from mnist_micro import choose_device, load_checkpoint, loader, mnist_dataset  # noqa: E402

# Color sample vertices by true class. Incorrect predictions get a larger size.
DIGIT_COLORS = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
    (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
    (188, 189, 34), (23, 190, 207),
]
NOD_CLASS = len(DIGIT_COLORS)
CLASS_COLORS = [*DIGIT_COLORS, (40, 40, 48)]
CLASS_LABELS = np.array([str(i) for i in range(NOD_CLASS)] + ["NoD"])
LAYERS = ("pooled", "hidden", "logits")
V2_LAYERS = ("pooled", "hidden", "outputs")


@torch.inference_mode()
def extract_all(model, dataset, device, batch_size):
    """Run all 10,000 held-out test images in original MNIST index order."""
    model.eval()
    buckets = {k: [] for k in LAYERS}
    labels = []
    for images, y in loader(dataset, batch_size, shuffle=False, device=device):
        result = model.features(images.to(device))
        for name in LAYERS:
            buckets[name].append(result[name].detach().cpu().numpy())
        labels.append(y.numpy())
    activations = {k: np.concatenate(v).astype(np.float32) for k, v in buckets.items()}
    true = np.concatenate(labels).astype(np.int64)
    logits = activations["logits"]
    # Numerically stable softmax; logits are not probabilities.
    z = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    prob = e / e.sum(axis=1, keepdims=True)
    pred = logits.argmax(axis=1).astype(np.int64)
    top_two = np.partition(logits, -2, axis=1)[:, -2:]
    margin = top_two.max(axis=1) - top_two.min(axis=1)
    return {
        **activations,
        "test_index": np.arange(len(true), dtype=np.int64),
        "true_digit": true,
        "predicted_digit": pred,
        "correct": (pred == true).astype(np.int8),
        "confidence": prob[np.arange(len(pred)), pred].astype(np.float32),
        "true_class_probability": prob[np.arange(len(true)), true].astype(np.float32),
        "margin": margin.astype(np.float32),
    }


@torch.inference_mode()
def extract_all_v2(model, dataset, device, batch_size, nod_threshold):
    from mnist_micro_v2 import decode_outputs

    model.eval()
    buckets = {name: [] for name in (
        *V2_LAYERS, "true_class", "predicted_class", "top_digit",
        "digit_probabilities", "nod_probability", "confidence",
    )}
    for images, y, is_nod in loader(dataset, batch_size, device=device):
        features = model.features(images.to(device))
        decoded = decode_outputs(features["outputs"], nod_threshold=nod_threshold)
        for name in V2_LAYERS:
            buckets[name].append(features[name].cpu().numpy())
        buckets["true_class"].append(torch.where(is_nod, NOD_CLASS, y).numpy())
        buckets["predicted_class"].append(decoded["decision"].cpu().numpy())
        buckets["top_digit"].append(decoded["digit_prediction"].cpu().numpy())
        for name in ("digit_probabilities", "nod_probability", "confidence"):
            buckets[name].append(decoded[name].cpu().numpy())

    data = {name: np.concatenate(chunks) for name, chunks in buckets.items()}
    true = data["true_class"]
    pred = data["predicted_class"]
    is_nod = true == NOD_CLASS
    rows = np.arange(len(true), dtype=np.int64)
    test_index = np.where(is_nod, -1, rows)
    synthetic_index = np.where(is_nod, rows - dataset.clean_count, -1)
    test_ids = [f"test_{i:05d}" for i in range(dataset.clean_count)]
    nod_ids = [f"nod_{i:05d}" for i in range(dataset.synthetic_count)]
    digit_logits = data["outputs"][:, :NOD_CLASS]
    top_two = np.partition(digit_logits, -2, axis=1)[:, -2:]
    nod_probability = data["nod_probability"]
    conditional_probability = data["digit_probabilities"][rows, np.minimum(true, NOD_CLASS - 1)]
    return {
        **data,
        "sample_id": np.array(test_ids + nod_ids),
        "test_index": test_index,
        "synthetic_index": synthetic_index,
        "source": np.where(is_nod, "synthetic_nod", "mnist_test"),
        "true_label": CLASS_LABELS[true],
        "predicted_label": CLASS_LABELS[pred],
        "true_nod": is_nod.astype(np.int8),
        "predicted_nod": (pred == NOD_CLASS).astype(np.int8),
        "correct": (pred == true).astype(np.int8),
        "digit_logits": digit_logits,
        "true_class_probability": np.where(
            is_nod, nod_probability, (1 - nod_probability) * conditional_probability,
        ),
        "margin": top_two[:, 1] - top_two[:, 0],
    }


def stratified_test_indices(labels, per_digit, seed, *, per_nod=0):
    rng = np.random.default_rng(seed)
    choices = []
    for label, count in enumerate([per_digit] * NOD_CLASS + [per_nod]):
        if count == 0:
            continue
        candidates = np.flatnonzero(labels == label)
        if len(candidates) < count:
            raise ValueError(f"Class {CLASS_LABELS[label]} has {len(candidates)} samples, < {count}")
        choices.extend(rng.choice(candidates, size=count, replace=False).tolist())
    return np.sort(np.array(choices, dtype=np.int64))


def knn_indices(X, k, metric):
    n = len(X)
    if not 1 <= k < n:
        raise ValueError("k must satisfy 1 <= k < number of graph vertices")
    fit = NearestNeighbors(n_neighbors=k + 1, metric=metric, algorithm="brute", n_jobs=-1)
    fit.fit(X)
    distances, indices = fit.kneighbors(X)
    neighbors = np.empty((n, k), dtype=np.int64)
    dists = np.empty((n, k), dtype=np.float64)
    for i in range(n):
        # Explicit removal is robust to duplicates and near-duplicate handwriting.
        mask = indices[i] != i
        neighbors[i] = indices[i, mask][:k]
        dists[i] = distances[i, mask][:k]
    return neighbors, dists


def pca_layout(X, seed):
    # Each layer has its own PCA axes. Relative positions *across* layers
    # are therefore not directly comparable.
    xy = PCA(n_components=2, svd_solver="full", random_state=seed).fit_transform(X)
    xy = xy - np.median(xy, axis=0)
    span = max(float(np.max(np.abs(xy))), 1e-9)
    return xy * (550.0 / span)


def gini(values):
    x = np.sort(np.asarray(values, dtype=np.float64))
    if len(x) == 0 or x.sum() <= 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def graph_for_layer(X, sampled, neighbors, distances, *, k, kind, metric, seed,
                    betweenness_samples, model_version="v1"):
    n = len(X)
    is_v2 = model_version == "v2"
    true_key = "true_class" if is_v2 else "true_digit"
    pred_key = "predicted_class" if is_v2 else "predicted_digit"
    same_label_key = f"same_{true_key}"
    label_group = "classes" if is_v2 else "digits"
    class_count = len(CLASS_LABELS) if is_v2 else NOD_CLASS
    labels = sampled[true_key]
    pred = sampled[pred_key]
    correct = sampled["correct"]
    sample_ids = (
        sampled["sample_id"].tolist() if is_v2
        else [f"test_{int(i):05d}" for i in sampled["test_index"]]
    )
    ranks = [{int(j): rank + 1 for rank, j in enumerate(row)} for row in neighbors]
    dsts = [{int(j): float(d) for j, d in zip(ns, ds)}
            for ns, ds in zip(neighbors, distances)]
    nonzero_distances = distances[distances > 0]
    scale = float(np.median(nonzero_distances)) if len(nonzero_distances) else 1.0
    xy = pca_layout(X, seed)

    G = nx.DiGraph() if kind == "directed" else nx.Graph()
    model_name = "MNIST v2" if is_v2 else "MNIST"
    G.graph.update(name=f"{model_name} {kind} {k}-NN ({X.shape[1]}D, {metric})",
                   model="694-parameter micro-MLP" if is_v2 else "670-parameter micro-MLP",
                   metric=metric,
                   layer_dimension=int(X.shape[1]), k=int(k))

    for i in range(n):
        true_class = int(labels[i])
        rgb = CLASS_COLORS[true_class]
        nbr_labels = labels[neighbors[i]]
        hist = np.bincount(nbr_labels, minlength=class_count)
        probs = hist[hist > 0] / float(k)
        entropy = -float(np.sum(probs * np.log2(probs)))
        sample_id = sample_ids[i]
        identity = {
            "test_index": int(sampled["test_index"][i]),
            true_key: true_class,
            pred_key: int(pred[i]),
        }
        if is_v2:
            for key in (
                "synthetic_index", "source", "true_label", "predicted_label",
                "true_nod", "predicted_nod", "nod_probability", "top_digit",
            ):
                identity[key] = sampled[key][i].item()
            identity["nod_neighbor_share"] = float(hist[NOD_CLASS] / k)
        G.add_node(
            sample_id,
            label=sample_id,
            **identity,
            correct=int(correct[i]),
            is_error=1 - int(correct[i]),
            confidence=float(sampled["confidence"][i]),
            true_class_probability=float(sampled["true_class_probability"][i]),
            classification_margin=float(sampled["margin"][i]),
            local_label_purity=float(hist[true_class] / k),
            neighbor_label_entropy=entropy,
            predicted_class_neighbor_share=float(hist[int(pred[i])] / k),
            neighbor_error_fraction=float(np.mean(correct[neighbors[i]] == 0)),
            viz={
                "position": {"x": float(xy[i, 0]), "y": float(xy[i, 1]), "z": 0.0},
                "color": {"r": rgb[0], "g": rgb[1], "b": rgb[2]},
                "size": 8.0 if not correct[i] else 3.0,
            },
        )

    def add_edge(i, j, d, direction_rank, reverse_rank):
        src, dst = sample_ids[i], sample_ids[j]
        similarity = math.exp(-float(d) / scale)
        G.add_edge(src, dst,
                   weight=float(similarity),
                   distance=float(d),
                   similarity=float(similarity),
                   rank_source_to_target=int(direction_rank),
                   rank_target_to_source=int(reverse_rank),
                   mutual=int(bool(direction_rank and reverse_rank)),
                   **{same_label_key: int(labels[i] == labels[j])},
                   same_prediction=int(pred[i] == pred[j]),
                   error_endpoint_count=int(not correct[i]) + int(not correct[j]))

    if kind == "directed":
        for i in range(n):
            for j in neighbors[i]:
                j = int(j)
                add_edge(i, j, dsts[i][j], ranks[i][j], ranks[j].get(i, 0))
    else:
        pairs = {tuple(sorted((i, int(j)))) for i in range(n) for j in neighbors[i]}
        for i, j in sorted(pairs):
            rij, rji = ranks[i].get(j, 0), ranks[j].get(i, 0)
            if kind == "mutual" and not (rij and rji):
                continue
            d = dsts[i].get(j, dsts[j].get(i))
            add_edge(i, j, d, rij, rji)

    # Standard undirected diagnostics (well defined for all three graph types).
    H = G.to_undirected() if G.is_directed() else G
    components = list(nx.connected_components(H))
    for component_id, component in enumerate(components):
        nx.set_node_attributes(G, {v: component_id for v in component}, "component_id")

    communities = (
        nx.community.louvain_communities(H, weight="weight", seed=seed)
        if H.number_of_edges() else components
    )
    for community_id, members in enumerate(communities):
        nx.set_node_attributes(G, {v: community_id for v in members}, "community_id")
    cc = {v: float(value) for v, value in nx.clustering(H).items()}
    nx.set_node_attributes(G, cc, "clustering_coefficient")
    nx.set_node_attributes(G, dict(H.degree()), "degree")
    if G.is_directed():
        nx.set_node_attributes(G, dict(G.in_degree()), "in_degree")
        nx.set_node_attributes(G, dict(G.out_degree()), "out_degree")
    if betweenness_samples:
        betweenness = nx.betweenness_centrality(
            H, k=min(betweenness_samples, n), normalized=True,
            weight=None, seed=seed,
        )
        nx.set_node_attributes(G, betweenness, "betweenness_hops_approx")

    ids = list(G.nodes)
    community_assignments = [G.nodes[v]["community_id"] for v in ids]
    true_assignments = [G.nodes[v][true_key] for v in ids]
    edgelabel_agreement = (
        sum(int(d[same_label_key]) for _, _, d in G.edges(data=True)) / G.number_of_edges()
        if G.number_of_edges() else 0.0
    )
    purity_good = [G.nodes[v]["local_label_purity"] for v in ids
                   if G.nodes[v]["correct"]]
    purity_bad = [G.nodes[v]["local_label_purity"] for v in ids
                  if not G.nodes[v]["correct"]]
    summary = {
        "vertices": n,
        "edges": G.number_of_edges(),
        "graph_type": kind,
        "k": k,
        "metric": metric,
        "accuracy_on_graph_samples": float(np.mean(correct)),
        "community_count": len(communities),
        "modularity": float(nx.community.modularity(H, communities, weight="weight"))
        if H.number_of_edges() else 0.0,
        f"community_AMI_vs_true_{label_group}": float(adjusted_mutual_info_score(
            true_assignments, community_assignments)),
        f"community_ARI_vs_true_{label_group}": float(adjusted_rand_score(
            true_assignments, community_assignments)),
        "mean_local_label_purity": float(np.mean([G.nodes[v]["local_label_purity"] for v in ids])),
        "purity_correct_samples": float(np.mean(purity_good)) if purity_good else None,
        "purity_misclassified_samples": float(np.mean(purity_bad)) if purity_bad else None,
        f"{same_label_key}_edge_fraction": float(edgelabel_agreement),
        "mean_clustering_coefficient": float(np.mean(list(cc.values()))),
        "degree_gini": gini([H.degree(v) for v in ids]),
        "component_count": len(components),
        "largest_component_size": max(map(len, components)) if components else 0,
        "betweenness_approx_sample_count": int(min(betweenness_samples, n)),
    }
    if is_v2:
        nod_purity = [G.nodes[v]["local_label_purity"] for v in ids
                      if G.nodes[v]["true_nod"]]
        summary["mean_nod_local_label_purity"] = float(np.mean(nod_purity)) if nod_purity else None
        summary["layer_dimension"] = int(X.shape[1])
    return G, summary


def write_node_csv(graph, path):
    with path.open("w", newline="", encoding="utf-8") as f:
        nodes = list(graph.nodes(data=True))
        fieldnames = ["id"] + [key for key in nodes[0][1] if key != "viz"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for node_id, attrs in nodes:
            writer.writerow({"id": node_id, **{key: val for key, val in attrs.items()
                                                 if key != "viz"}})


def write_neighbor_csv(indices, neighbors, distances, path, *, use_sample_ids=False):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        id_columns = (
            ["sample_id", "neighbor_id"] if use_sample_ids
            else ["test_index", "neighbor_test_index"]
        )
        writer.writerow([*id_columns, "rank", "distance"])
        for i, (ns, ds) in enumerate(zip(neighbors, distances)):
            for rank, (j, d) in enumerate(zip(ns, ds), start=1):
                writer.writerow([indices[i], indices[j], rank, float(d)])


def v2_test_summary(data):
    from mnist_micro_v2 import expected_calibration_error

    true_nod = data["true_nod"].astype(bool)
    predicted_nod = data["predicted_nod"].astype(bool)
    correct = torch.from_numpy(data["correct"])
    confidence = torch.from_numpy(data["confidence"])
    return {
        "samples": len(true_nod),
        "synthetic_nod_samples": int(true_nod.sum()),
        "accuracy": float(np.mean(data["correct"])),
        "nod_recall": float(np.mean(predicted_nod[true_nod])) if true_nod.any() else None,
        "false_nod_rate_on_digits": float(np.mean(predicted_nod[~true_nod])),
        "confidence_ece_10bin": expected_calibration_error(confidence, correct),
        "confidence_brier": float((confidence - correct.float()).square().mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["v1", "v2"], default="v1")
    ap.add_argument("--checkpoint", type=Path, help="defaults to the selected model's checkpoint")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--output-dir", type=Path, help="defaults to gephi/knn (v1) or gephi/v2/knn (v2)")
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--per-digit", type=int, default=200)
    ap.add_argument("--per-nod", type=int,
                    help="v2 only, defaults to --per-digit, 0 omits NoD vertices")
    ap.add_argument("--non-digit-fraction", type=float,
                    help="v2 only, synthetic share of the full test mix (default: 0.30)")
    ap.add_argument("--generator-version", help="v2 only, defaults to the checkpoint's generator")
    ap.add_argument("--nod-threshold", type=float, help="v2 only, defaults to the checkpoint's threshold")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--graph", choices=["union", "mutual", "directed"], default="union")
    ap.add_argument("--metric", choices=["euclidean", "cosine"], default="euclidean")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--betweenness-samples", type=int, default=64,
                    help="0 disables approximate hop-based betweenness")
    args = ap.parse_args()
    is_v2 = args.model == "v2"
    if not is_v2 and any(option is not None for option in (
        args.per_nod, args.non_digit_fraction, args.generator_version, args.nod_threshold,
    )):
        ap.error("NoD options require --model v2")
    fraction = 0.30 if args.non_digit_fraction is None else args.non_digit_fraction
    if not 0 <= fraction < 1:
        ap.error("--non-digit-fraction must be between 0 inclusive and 1 exclusive")
    per_nod = args.per_nod
    if per_nod is None:
        per_nod = args.per_digit if is_v2 and fraction > 0 else 0
    if args.per_digit < 1 or args.k < 1 or args.batch_size < 1:
        ap.error("per-digit, k, and batch-size must be positive")
    if min(per_nod, args.betweenness_samples, args.seed) < 0:
        ap.error("per-nod, betweenness-samples, and seed must be >= 0")
    if args.k >= args.per_digit * NOD_CLASS + per_nod:
        ap.error("k must be smaller than the total number of graph vertices")

    if args.checkpoint is None:
        args.checkpoint = ROOT / "checkpoints" / ("micro_mnist_v2.pt" if is_v2 else "micro_mnist.pt")
    if args.output_dir is None:
        args.output_dir = ROOT / ("gephi/v2/knn" if is_v2 else "gephi/knn")
    device = choose_device(args.device)
    if is_v2:
        import mnist_micro_v2 as v2

        model, checkpoint = v2.load_checkpoint(args.checkpoint, device)
    else:
        model, checkpoint = load_checkpoint(args.checkpoint, device)
    print(f"Model loaded: {args.checkpoint}; best epoch={checkpoint['epoch']}; device={device}", flush=True)

    dataset_factory = v2.mnist_dataset if is_v2 else mnist_dataset
    test = dataset_factory(args.data_dir, train=False)
    run_summary = {"checkpoint": str(args.checkpoint), "checkpoint_epoch": int(checkpoint["epoch"])}
    if is_v2:
        generator_version = args.generator_version or checkpoint.get(
            "generator_version", v2.LEGACY_GENERATOR_VERSION,
        )
        if generator_version not in v2.GENERATOR_VERSIONS:
            ap.error(f"unknown generator version {generator_version!r}, choose from {v2.GENERATOR_VERSIONS}")
        threshold = args.nod_threshold
        if threshold is None:
            threshold = float(checkpoint.get("config", {}).get("nod_threshold", 0.5))
        if not 0 < threshold < 1:
            ap.error("--nod-threshold must be between 0 and 1 (exclusive)")
        mixed = v2.MixedMNISTDataset(
            test, non_digit_fraction=fraction, seed=args.seed + 303,
            generator_version=generator_version,
        )
        if per_nod > mixed.synthetic_count:
            ap.error(f"the test mix contains {mixed.synthetic_count} NoD samples, but --per-nod is {per_nod}")
        print(f"Extracting {len(test):,} held-out digits and {mixed.synthetic_count:,} synthetic NoD images", flush=True)
        all_data = extract_all_v2(model, mixed, device, args.batch_size, threshold)
        truth_key = "true_class"
        layers = V2_LAYERS
        full_accuracy = float(np.mean(all_data["correct"][:len(test)]))
        activations_file = args.output_dir / "mnist_v2_test_all_activations.npz"
        manifest_name = "sample_ids.txt"
        run_summary.update({
            "architecture": checkpoint["architecture"],
            "generator_version": generator_version,
            "synthetic_seed": args.seed + 303,
            "graph_sample_seed": args.seed,
            "nod_threshold": threshold,
            "output_names": list(v2.OUTPUT_NAMES),
            "sample_ids_file": manifest_name,
            "mixed_test": v2_test_summary(all_data),
        })
        print(f"MNIST digit accuracy={full_accuracy:.2%}; "
              f"mixed test accuracy={run_summary['mixed_test']['accuracy']:.2%}")
    else:
        all_data = extract_all(model, test, device, args.batch_size)
        truth_key = "true_digit"
        layers = LAYERS
        full_accuracy = float(np.mean(all_data["correct"]))
        activations_file = args.output_dir / "mnist_test_all_activations.npz"
        manifest_name = "sample_test_indices.txt"
        run_summary["sample_test_indices_file"] = manifest_name
        print(f"Test set: {len(test)} samples; accuracy={full_accuracy:.2%}")
    try:
        sample_rows = stratified_test_indices(all_data[truth_key], args.per_digit, args.seed, per_nod=per_nod)
    except ValueError as error:
        ap.error(str(error))
    sampled = {key: value[sample_rows] for key, value in all_data.items()}
    sample_ids = sampled["sample_id"] if is_v2 else sampled["test_index"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ami_key = "community_AMI_vs_true_classes" if is_v2 else "community_AMI_vs_true_digits"
    with tempfile.TemporaryDirectory(dir=args.output_dir, prefix=".export-") as directory:
        staging = Path(directory)
        np.savez_compressed(staging / activations_file.name, **all_data)
        (staging / manifest_name).write_text(
            "".join(f"{i}\n" for i in sample_ids), encoding="utf-8",
        )
        summaries = []
        for layer in layers:
            X = sampled[layer]
            neighbors, dists = knn_indices(X, args.k, args.metric)
            graph, summary = graph_for_layer(
                X, sampled, neighbors, dists,
                k=args.k, kind=args.graph, metric=args.metric, seed=args.seed,
                betweenness_samples=args.betweenness_samples, model_version=args.model,
            )
            summary["layer"] = layer
            summary["test_accuracy_full_10000"] = full_accuracy
            base = f"{layer}_k{args.k}_{args.graph}_{args.metric}"
            nx.write_gexf(graph, staging / f"{base}.gexf")
            write_node_csv(graph, staging / f"{base}_nodes.csv")
            write_neighbor_csv(sample_ids, neighbors, dists,
                               staging / f"{base}_neighbors.csv", use_sample_ids=is_v2)
            summaries.append(summary)
            print(f"{layer:6s}: {graph.number_of_nodes():4d} vertices, "
                  f"{graph.number_of_edges():5d} edges, "
                  f"purity={summary['mean_local_label_purity']:.3f}, "
                  f"AMI={summary[ami_key]:.3f}, "
                  f"components={summary['component_count']}", flush=True)
        summary_file = staging / "summary.json"
        summary_file.write_text(
            json.dumps({
                **run_summary,
                "full_test_accuracy": full_accuracy,
                "layers": summaries,
            }, indent=2, allow_nan=False), encoding="utf-8",
        )
        for path in staging.iterdir():
            if path != summary_file:
                path.replace(args.output_dir / path.name)
        summary_file.replace(args.output_dir / summary_file.name)
    print(f"Saved all test activations: {activations_file}", flush=True)
    print(f"Done. Open GEXF files in {args.output_dir}")


if __name__ == "__main__":
    main()
