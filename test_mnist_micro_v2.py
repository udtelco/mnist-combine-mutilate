import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset, Subset

from export_gephi_v2 import build_graph
from mnist_micro_v2 import (
    ARCHITECTURE,
    GENERATOR_VERSION,
    MixedMNISTDataset,
    MicroBottleneckMLPV2,
    _has_single_foreground,
    _load_or_build_nod_pool,
    decode_outputs,
    load_checkpoint,
    loss_for_batch,
    parameters,
    save_checkpoint,
    synthetic_example,
)


class TinyDigits(Dataset):
    def __init__(self, count=20):
        self.items = []
        for index in range(count):
            label = index % 10
            image = torch.zeros(1, 28, 28)
            column = 3 + (label * 2) % 20
            image[:, 4:24, column:column + 3] = 0.5 + label / 20
            image[:, 5 + label:8 + label, 3:24] = 1.0
            self.items.append((image, label))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class ModelV2Tests(unittest.TestCase):
    def test_shapes_parameters_and_open_probabilities(self):
        model = MicroBottleneckMLPV2()
        features = model.features(torch.rand(7, 1, 28, 28))
        self.assertEqual(parameters(model), 694)
        self.assertEqual(features["pooled"].shape, (7, 49))
        self.assertEqual(features["hidden"].shape, (7, 11))
        self.assertEqual(features["outputs"].shape, (7, 12))
        decoded = decode_outputs(features["outputs"])
        self.assertTrue(torch.all(decoded["nod_probability"] > 0))
        self.assertTrue(torch.all(decoded["nod_probability"] < 1))
        self.assertTrue(torch.all(decoded["confidence"] > 0))
        self.assertTrue(torch.all(decoded["confidence"] < 1))

    def test_multitask_loss_reaches_every_parameter(self):
        model = MicroBottleneckMLPV2()
        output = model(torch.rand(8, 1, 28, 28))
        labels = torch.tensor([0, 1, 2, 3, -1, -1, 8, 9])
        loss, parts, _, _, _ = loss_for_batch(output, labels, labels < 0)
        loss.backward()
        self.assertEqual(set(parts), {"digit_loss", "nod_loss", "confidence_loss"})
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_checkpoint_round_trip(self):
        model = MicroBottleneckMLPV2()
        args = SimpleNamespace(
            seed=9, non_digit_fraction=0.3, nod_threshold=0.5,
            nod_loss_weight=0.75, confidence_loss_weight=0.25,
        )
        metrics = {"accuracy": 0.5, "digit_accuracy": 0.6, "nod_recall": 0.4}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, model, epoch=2, validation_metrics=metrics, args=args)
            loaded, state = load_checkpoint(path, torch.device("cpu"))
        self.assertEqual(state["architecture"], ARCHITECTURE)
        self.assertEqual(state["generator_version"], GENERATOR_VERSION)
        self.assertEqual(state["epoch"], 2)
        for expected, actual in zip(model.parameters(), loaded.parameters()):
            self.assertTrue(torch.equal(expected, actual))


class SyntheticDataTests(unittest.TestCase):
    def setUp(self):
        self.base = TinyDigits()

    def test_synthesis_is_deterministic_and_bounded(self):
        first, first_meta = synthetic_example(self.base, 7, seed=123, epoch=2)
        repeat, repeat_meta = synthetic_example(self.base, 7, seed=123, epoch=2)
        other_epoch, _ = synthetic_example(self.base, 7, seed=123, epoch=3)
        self.assertTrue(torch.equal(first, repeat))
        self.assertEqual(first_meta, repeat_meta)
        self.assertFalse(torch.equal(first, other_epoch))
        self.assertGreaterEqual(float(first.min()), 0)
        self.assertLessEqual(float(first.max()), 1)
        self.assertNotEqual(first_meta["source_digit_a"], first_meta["source_digit_b"])

    def test_foreground_check_rejects_separate_strokes_and_faint_joins(self):
        pixels = np.zeros((28, 28), dtype=np.float32)
        pixels[4:24, 4:7] = 1.0
        pixels[4:24, 20:23] = 1.0
        self.assertFalse(_has_single_foreground(pixels, pixels >= 0.25))

        pixels[13, 7:20] = 0.1
        self.assertFalse(_has_single_foreground(pixels, pixels >= 0.25))

        pixels[13, 7:20] = 0.8
        self.assertTrue(_has_single_foreground(pixels, pixels >= 0.25))

    def test_generated_negatives_have_one_connected_foreground(self):
        neighborhood = np.ones((3, 3), dtype=bool)
        for index in range(32):
            image, metadata = synthetic_example(self.base, index, seed=42)
            pixels = image[0].numpy()
            with self.subTest(index=index, mutation=metadata["mutation"]):
                self.assertEqual(metadata["generator_version"], GENERATOR_VERSION)
                self.assertNotEqual(metadata["mutation"], "paired")
                self.assertEqual(ndimage.label(pixels > 0, structure=neighborhood)[1], 1)
                self.assertEqual(ndimage.label(pixels >= 0.25, structure=neighborhood)[1], 1)

    def test_exhausted_generator_rejects_blank_source_images(self):
        blank = torch.zeros(1, 28, 28)
        base = [(blank, 0), (blank, 1)]
        with self.assertRaisesRegex(RuntimeError, "No connected non-digit"):
            synthetic_example(base, 0, seed=42)

    def test_mixed_dataset_ratio_labels_and_epoch_refresh(self):
        mixed = MixedMNISTDataset(
            self.base, non_digit_fraction=0.2, seed=4, vary_by_epoch=True
        )
        self.assertEqual(len(mixed), 25)
        self.assertEqual(mixed.synthetic_count, 5)
        clean_image, clean_label, clean_is_nod = mixed[0]
        nod_image, nod_label, nod_is_nod = mixed[len(self.base)]
        self.assertEqual(clean_image.shape, (1, 28, 28))
        self.assertGreaterEqual(clean_label, 0)
        self.assertFalse(clean_is_nod)
        self.assertEqual(nod_label, -1)
        self.assertTrue(nod_is_nod)
        mixed.set_epoch(1)
        refreshed, _, _ = mixed[len(self.base)]
        self.assertFalse(torch.equal(nod_image, refreshed))


class NoDPoolTests(unittest.TestCase):
    def test_epochs_draw_disjoint_slices_with_no_generator_calls(self):
        tags = np.arange(20, dtype=np.float32) / 20
        pool = np.broadcast_to(tags[:, None, None, None], (20, 1, 28, 28))
        mixed = MixedMNISTDataset(
            TinyDigits(), non_digit_fraction=0.2, seed=4, vary_by_epoch=True, nod_pool=pool
        )

        def selected(epoch):
            mixed.set_epoch(epoch)
            return tuple(mixed[i][0][0, 0, 0].item() for i in range(mixed.clean_count, len(mixed)))

        with patch("mnist_micro_v2.synthetic_example", side_effect=AssertionError("generator called")):
            first_cycle = [selected(epoch) for epoch in range(1, 5)]
            self.assertEqual(set().union(*map(set, first_cycle)), set(tags.tolist()))
            self.assertTrue(all(len(set(picks)) == 5 for picks in first_cycle))
            self.assertEqual(selected(1), first_cycle[0])
            self.assertNotEqual(set(selected(5)), set(first_cycle[0]))

    def test_cache_keys_include_source_indices_and_validation_stays_fixed(self):
        base = TinyDigits()
        train_base = Subset(base, range(10))
        validation_base = Subset(base, range(10, 20))
        with tempfile.TemporaryDirectory() as directory:
            options = dict(pool_dir=Path(directory), count=5, seed=15, source_digest="fixture")
            pool = _load_or_build_nod_pool(train_base, split="train", **options)
            other = _load_or_build_nod_pool(validation_base, split="train", **options)
            self.assertNotEqual(pool.filename, other.filename)
            validation_pool = _load_or_build_nod_pool(validation_base, split="validation", **options)
            expected, _ = synthetic_example(validation_base, 0, seed=15)
            with patch("mnist_micro_v2.synthetic_example", side_effect=AssertionError("generator called")):
                cached = _load_or_build_nod_pool(train_base, split="train", **options)
                self.assertTrue(np.array_equal(pool, cached))
                mixed = MixedMNISTDataset(validation_base, non_digit_fraction=1 / 3, nod_pool=validation_pool)
                mixed.set_epoch(10)
                actual, label, is_nod = mixed[len(validation_base)]
                self.assertTrue(torch.equal(expected, actual))
                self.assertEqual(label, -1)
                self.assertTrue(is_nod)

    def test_failed_build_does_not_publish_a_partial_pool(self):
        base = Subset(TinyDigits(), range(10))
        with tempfile.TemporaryDirectory() as directory:
            pool_dir = Path(directory)
            with patch("mnist_micro_v2.synthetic_example", side_effect=RuntimeError("interrupted")):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    _load_or_build_nod_pool(
                        base, pool_dir=pool_dir, split="train", count=5,
                        seed=15, source_digest="fixture",
                    )
            self.assertEqual(list(pool_dir.iterdir()), [])


class GephiExportTests(unittest.TestCase):
    def test_trainable_and_full_graph_dimensions_and_roles(self):
        model = MicroBottleneckMLPV2()
        state = {
            "architecture": ARCHITECTURE,
            "epoch": 0,
            "model_state": model.state_dict(),
        }
        trainable = build_graph(state, include_pixels=False)
        full = build_graph(state, include_pixels=True)
        self.assertEqual(trainable.number_of_nodes(), 72)
        self.assertEqual(trainable.number_of_edges(), 671)
        self.assertEqual(full.number_of_nodes(), 856)
        self.assertEqual(full.number_of_edges(), 1455)
        self.assertEqual(trainable.nodes["nod"]["activation"], "sigmoid")
        self.assertEqual(trainable.nodes["confidence"]["role"], "decision_confidence")


if __name__ == "__main__":
    unittest.main()
