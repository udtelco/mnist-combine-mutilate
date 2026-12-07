#!/usr/bin/env python3
"""MNIST micro-MLP v2 with explicit NoD and calibrated-confidence outputs.

The 12 raw outputs are:
  0..9  conditional digit logits
  10    NoD (not a digit) logit, interpreted with sigmoid
  11    decision-confidence logit, interpreted with sigmoid

Commands:
  python mnist_micro_v2.py smoke
  python mnist_micro_v2.py generate --count 36
  python mnist_micro_v2.py prepare-pool
  python mnist_micro_v2.py train --epochs 20
  python mnist_micro_v2.py eval
  python mnist_micro_v2.py predict --index 42
  python mnist_micro_v2.py predict --non-digit --index 42
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch import nn
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms
from torchvision.utils import save_image


ARCHITECTURE = "pool4-49-11gelu-12-v2"
LEGACY_GENERATOR_VERSION = "mnist-combine-mutilate-v1"
GENERATOR_VERSION = "mnist-combine-mutilate-v2"
GENERATOR_VERSIONS = (LEGACY_GENERATOR_VERSION, GENERATOR_VERSION)
NO_DIGIT_CLASS = 10
OUTPUT_NAMES = tuple(str(i) for i in range(10)) + ("NoD", "confidence")
MUTATION_NAMES = ("splice", "quadrants", "fragments", "difference")
_LEGACY_MUTATION_NAMES = ("paired", *MUTATION_NAMES)
_INK_THRESHOLD = 0.25
_MIN_FOREGROUND_PIXELS = 24
_MIN_SOURCE_PIXELS = 8
_MAX_SOURCE_FRACTION = 0.80
_MAX_GENERATION_ATTEMPTS = 128
_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)
_NOD_POOL_FORMAT_VERSION = 1
_DEFAULT_NOD_POOL_MULTIPLIER = 4


class MicroBottleneckMLPV2(nn.Module):
    """A 694-parameter fork of the original 670-parameter micro-MLP."""

    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size=4, stride=4)
        self.fc1 = nn.Linear(49, 11)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(11, 12)

    def features(self, images):
        pooled = self.pool(images).flatten(1)
        hidden = self.activation(self.fc1(pooled))
        outputs = self.fc2(hidden)
        return {
            "pooled": pooled,
            "hidden": hidden,
            "outputs": outputs,
            "digit_logits": outputs[:, :10],
            "nod_logit": outputs[:, 10],
            "confidence_logit": outputs[:, 11],
        }

    def forward(self, images):
        return self.features(images)["outputs"]


def parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def choose_device(choice):
    if choice == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if choice == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS is unavailable; use --device cpu (or --device auto).")
    if choice == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; use --device cpu (or --device auto).")
    return torch.device(choice)


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mnist_dataset(root, *, train):
    return datasets.MNIST(
        root=str(root), train=train, download=True,
        transform=transforms.ToTensor(),
    )


def loader(data, batch_size, *, shuffle=False, device=None):
    return DataLoader(
        data, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        pin_memory=(device is not None and device.type == "cuda"),
    )


def _randint(generator, low, high):
    """Return an integer in [low, high); keep generator use in one place."""
    return int(torch.randint(low, high, (), generator=generator).item())


def _uniform(generator, low, high):
    return low + (high - low) * float(torch.rand((), generator=generator).item())


def _shift_zerofill(image, dx, dy):
    """Translate a [C,H,W] tensor without torch.roll wraparound."""
    channels, height, width = image.shape
    result = torch.zeros_like(image)
    src_x0, src_x1 = max(0, -dx), min(width, width - dx)
    src_y0, src_y1 = max(0, -dy), min(height, height - dy)
    dst_x0, dst_x1 = max(0, dx), min(width, width + dx)
    dst_y0, dst_y1 = max(0, dy), min(height, height + dy)
    if src_x1 > src_x0 and src_y1 > src_y0:
        result[:, dst_y0:dst_y1, dst_x0:dst_x1] = image[
            :, src_y0:src_y1, src_x0:src_x1
        ]
    assert result.shape == (channels, height, width)
    return result


def _shift_randomly(image, generator, maximum=6):
    return _shift_zerofill(
        image,
        _randint(generator, -maximum, maximum + 1),
        _randint(generator, -maximum, maximum + 1),
    )


def _scaled_digit(image, height, width):
    return nn.functional.interpolate(
        image.unsqueeze(0), size=(height, width), mode="bilinear",
        align_corners=False,
    ).squeeze(0)


def _ink_fragment(source, generator):
    """Extract a rectangle centered on ink, avoiding accidentally empty crops."""
    ink = torch.nonzero(source[0] > 0.08, as_tuple=False)
    if not len(ink):
        return torch.zeros_like(source)
    center = ink[_randint(generator, 0, len(ink))]
    height = _randint(generator, 6, 14)
    width = _randint(generator, 6, 14)
    y = max(0, min(28 - height, int(center[0]) - height // 2))
    x = max(0, min(28 - width, int(center[1]) - width // 2))
    fragment = torch.zeros_like(source)
    fragment[:, y:y + height, x:x + width] = source[:, y:y + height, x:x + width]
    return fragment


def _legacy_combine_and_mutilate(image_a, image_b, generator):
    """Reproduce the synthetic inputs used by legacy checkpoints."""
    if image_a.shape != (1, 28, 28) or image_b.shape != (1, 28, 28):
        raise ValueError("Synthetic source images must have shape [1, 28, 28]")

    a = _shift_randomly(image_a.float(), generator)
    b = _shift_randomly(image_b.float(), generator)
    mode_index = _randint(generator, 0, len(_LEGACY_MUTATION_NAMES))
    mode = _LEGACY_MUTATION_NAMES[mode_index]

    if mode == "paired":
        # Place each compressed glyph in its own half of the canvas.
        height = _randint(generator, 19, 24)
        left = _scaled_digit(image_a.float(), height, 14)
        right = _scaled_digit(image_b.float(), height, 14)
        out = torch.zeros_like(a)
        y_left = _randint(generator, 1, 29 - height)
        y_right = _randint(generator, 1, 29 - height)
        out[:, y_left:y_left + height, :14] = left
        out[:, y_right:y_right + height, 14:] = torch.maximum(
            out[:, y_right:y_right + height, 14:], right
        )
    elif mode == "splice":
        out = torch.zeros_like(a)
        split = _randint(generator, 8, 21)
        gap = _randint(generator, 1, 4)
        if _randint(generator, 0, 2):
            out[:, :, :max(0, split - gap)] = a[:, :, :max(0, split - gap)]
            out[:, :, min(28, split + gap):] = b[:, :, min(28, split + gap):]
        else:
            out[:, :max(0, split - gap), :] = a[:, :max(0, split - gap), :]
            out[:, min(28, split + gap):, :] = b[:, min(28, split + gap):, :]
    elif mode == "quadrants":
        out = torch.zeros_like(a)
        sy = _randint(generator, 10, 19)
        sx = _randint(generator, 10, 19)
        if _randint(generator, 0, 2):
            out[:, :sy, :sx], out[:, sy:, sx:] = a[:, :sy, :sx], a[:, sy:, sx:]
            out[:, :sy, sx:], out[:, sy:, :sx] = b[:, :sy, sx:], b[:, sy:, :sx]
        else:
            out[:, :sy, :sx], out[:, sy:, sx:] = b[:, :sy, :sx], b[:, sy:, sx:]
            out[:, :sy, sx:], out[:, sy:, :sx] = a[:, :sy, sx:], a[:, sy:, :sx]
        # Blank cross makes the recombination unmistakably discontinuous.
        out[:, max(0, sy - 1):min(28, sy + 2), :] = 0
        out[:, :, max(0, sx - 1):min(28, sx + 2)] = 0
    elif mode == "fragments":
        out = torch.zeros_like(a)
        for source in (a, b, a, b):
            fragment = _ink_fragment(source, generator)
            fragment = _shift_randomly(fragment, generator, maximum=4)
            out = torch.maximum(out, fragment)
    else:  # difference
        out = torch.abs(a - b)

    return _cutout_and_normalize(out, generator), mode


def _cutout_and_normalize(out, generator):
    # Every mode receives at least one destructive cutout. The operation uses
    # only removal; no unrelated random-noise distribution is introduced.
    for _ in range(_randint(generator, 1, 3)):
        height = _randint(generator, 3, 9)
        width = _randint(generator, 3, 9)
        y = _randint(generator, 0, 29 - height)
        x = _randint(generator, 0, 29 - width)
        out[:, y:y + height, x:x + width] = 0

    peak = float(out.max().item())
    if peak > 0:
        out = out / peak * _uniform(generator, 0.75, 1.0)
    return out.clamp(0, 1)


def _has_single_foreground(pixels, foreground):
    # All ink must join, and the join must survive thresholding faint pixels.
    return (
        np.count_nonzero(foreground) >= _MIN_FOREGROUND_PIXELS
        and ndimage.label(foreground, structure=_EIGHT_CONNECTED)[1] == 1
        and ndimage.label(pixels > 0, structure=_EIGHT_CONNECTED)[1] == 1
    )


def _joined_candidate(image_a, image_b, generator):
    if image_a.shape != (1, 28, 28) or image_b.shape != (1, 28, 28):
        raise ValueError("Synthetic source images must have shape [1, 28, 28]")

    a = _shift_randomly(image_a.float(), generator)
    b = _shift_randomly(image_b.float(), generator)
    mode = MUTATION_NAMES[_randint(generator, 0, len(MUTATION_NAMES))]
    if mode == "splice":
        split = _randint(generator, 8, 21)
        if _randint(generator, 0, 2):
            a[:, :, split:] = 0
            b[:, :, :split] = 0
        else:
            a[:, split:, :] = 0
            b[:, :split, :] = 0
    elif mode == "quadrants":
        y = _randint(generator, 10, 19)
        x = _randint(generator, 10, 19)
        a[:, :y, x:] = 0
        a[:, y:, :x] = 0
        b[:, :y, :x] = 0
        b[:, y:, x:] = 0
    elif mode == "fragments":
        a = _ink_fragment(a, generator)
        b = _ink_fragment(b, generator)

    out = (a - b).abs() if mode == "difference" else torch.maximum(a, b)
    out = _cutout_and_normalize(out, generator)
    pixels = out[0].detach().cpu().numpy()
    foreground = pixels >= _INK_THRESHOLD
    if not _has_single_foreground(pixels, foreground):
        return None

    # Count visible pixels where each source dominates the other. Both sources
    # must contribute, and each must lose a substantial part of its ink.
    for source, contribution in ((image_a, a > b), (image_b, b > a)):
        ink_before = (source >= _INK_THRESHOLD).sum().item()
        ink_used = np.count_nonzero(foreground & contribution[0].cpu().numpy())
        if not _MIN_SOURCE_PIXELS <= ink_used <= _MAX_SOURCE_FRACTION * ink_before:
            return None
    return out, mode


def combine_and_mutilate(image_a, image_b, generator):
    """Build one connected synthetic non-digit from a fixed pair of images."""
    for _ in range(_MAX_GENERATION_ATTEMPTS):
        candidate = _joined_candidate(image_a, image_b, generator)
        if candidate is not None:
            return candidate
    raise ValueError("The source pair produced no connected non-digit")


def _example_seed(seed, epoch, synthetic_index):
    # Large coprime multipliers prevent adjacent examples/epochs from sharing
    # obvious PRNG prefixes while remaining deterministic across processes.
    return (seed + epoch * 1_000_003 + synthetic_index * 97_409) % (2**63 - 1)


def _sample_source_pair(base, generator):
    index_a = _randint(generator, 0, len(base))
    image_a, label_a = base[index_a]
    index_b = None
    image_b = None
    label_b = None
    for _ in range(24):
        candidate = _randint(generator, 0, len(base))
        candidate_image, candidate_label = base[candidate]
        if int(candidate_label) != int(label_a):
            index_b, image_b, label_b = candidate, candidate_image, candidate_label
            break
    if index_b is None:
        # Tiny test doubles may contain one class only; distinct source images
        # still let the generator exercise its combination path.
        index_b = (index_a + 1) % len(base)
        image_b, label_b = base[index_b]
    return (index_a, image_a, label_a), (index_b, image_b, label_b)


def synthetic_example(base, synthetic_index, *, seed, epoch=0,
                      generator_version=GENERATOR_VERSION):
    """Return (image, metadata) for one stable synthetic example."""
    if len(base) < 2:
        raise ValueError("At least two source images are required")
    if generator_version not in GENERATOR_VERSIONS:
        raise ValueError(f"Unknown synthetic generator version {generator_version!r}")
    compose = (
        _legacy_combine_and_mutilate
        if generator_version == LEGACY_GENERATOR_VERSION else _joined_candidate
    )
    example_seed = _example_seed(seed, epoch, synthetic_index)
    generator = torch.Generator().manual_seed(example_seed)
    for _ in range(_MAX_GENERATION_ATTEMPTS):
        (index_a, image_a, label_a), (index_b, image_b, label_b) = _sample_source_pair(
            base, generator
        )
        candidate = compose(image_a, image_b, generator)
        if candidate is not None:
            image, mode = candidate
            return image, {
                "synthetic_index": int(synthetic_index),
                "source_index_a": int(index_a),
                "source_digit_a": int(label_a),
                "source_index_b": int(index_b),
                "source_digit_b": int(label_b),
                "mutation": mode,
                "seed": int(example_seed),
                "generator_version": generator_version,
            }
    raise RuntimeError(f"No connected non-digit found for synthetic index {synthetic_index}")


def _non_digit_count(clean_count, fraction):
    if not 0 <= fraction < 1:
        raise ValueError("non_digit_fraction must satisfy 0 <= f < 1")
    return round(clean_count * fraction / (1 - fraction))


class MixedMNISTDataset(Dataset):
    """Clean digits plus an exact requested fraction of synthetic NoD items."""

    def __init__(self, base, *, non_digit_fraction=0.30, seed=42,
                 vary_by_epoch=False, generator_version=GENERATOR_VERSION, nod_pool=None):
        self.base = base
        self.clean_count = len(base)
        self.synthetic_count = _non_digit_count(self.clean_count, non_digit_fraction)
        self.seed = int(seed)
        self.vary_by_epoch = bool(vary_by_epoch)
        self.generator_version = generator_version
        if nod_pool is not None and (
            nod_pool.shape[1:] != (1, 28, 28)
            or nod_pool.dtype != np.float32
            or len(nod_pool) < self.synthetic_count
        ):
            raise ValueError("NoD pool must contain enough float32 [1, 28, 28] images for an epoch")
        self.nod_pool = nod_pool
        self._pool_indices = None
        self.set_epoch(0)

    @property
    def non_digit_fraction(self):
        return self.synthetic_count / len(self) if len(self) else 0.0

    def set_epoch(self, epoch):
        self.epoch = int(epoch) if self.vary_by_epoch else 0
        if self.nod_pool is not None and self.vary_by_epoch and self.synthetic_count:
            # Draw disjoint slices from a shuffled pool until the next cycle.
            epochs_per_cycle = len(self.nod_pool) // self.synthetic_count
            cycle, slot = divmod(max(self.epoch - 1, 0), epochs_per_cycle)
            rng = np.random.default_rng(_example_seed(self.seed, cycle, 0))
            start = slot * self.synthetic_count
            self._pool_indices = rng.permutation(len(self.nod_pool))[
                start:start + self.synthetic_count
            ].tolist()

    def __len__(self):
        return self.clean_count + self.synthetic_count

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if index < self.clean_count:
            image, label = self.base[index]
            return image, int(label), False
        synthetic_index = index - self.clean_count
        if self.nod_pool is not None:
            pool_index = (
                self._pool_indices[synthetic_index]
                if self._pool_indices is not None else synthetic_index
            )
            image = torch.from_numpy(self.nod_pool[pool_index].copy())
            return image, -1, True
        image, _ = synthetic_example(
            self.base, synthetic_index,
            seed=self.seed, epoch=self.epoch, generator_version=self.generator_version,
        )
        return image, -1, True


def _load_or_build_nod_pool(base, *, pool_dir, split, count, seed, source_digest):
    """Return a read-only memory map for this generator and ordered MNIST split."""
    if not count:
        return None
    if len(base) < 2:
        raise ValueError(f"At least two MNIST source images are required for the {split} NoD pool")

    spec = (
        f"{_NOD_POOL_FORMAT_VERSION}:{GENERATOR_VERSION}:"
        f"{split}:{count}:{seed}:{source_digest}"
    )
    key = hashlib.sha256(spec.encode("ascii"))
    key.update(np.asarray(base.indices, dtype="<i8"))
    path = pool_dir / f"{split}-{count}-{key.hexdigest()[:20]}.npy"
    shape = (count, 1, 28, 28)
    try:
        cached = np.lib.format.open_memmap(path, mode="r")
    except FileNotFoundError:
        cached = None
    except (ValueError, EOFError):
        cached = None
        print(f"Rebuilding unreadable NoD pool {path}", flush=True)
    if cached is not None:
        if cached.shape == shape and cached.dtype == np.float32:
            print(f"Reusing {split} NoD pool ({count:,} images) from {path}", flush=True)
            return cached
        del cached
        print(f"Rebuilding NoD pool with unexpected dimensions or dtype at {path}", flush=True)

    pool_dir.mkdir(parents=True, exist_ok=True)
    space_needed = math.prod(shape) * np.dtype(np.float32).itemsize + 4096
    if shutil.disk_usage(pool_dir).free < space_needed:
        raise SystemExit(f"Need {space_needed / 2**20:.1f} MiB free in {pool_dir} for the {split} NoD pool")
    print(f"Building {split} NoD pool ({count:,} images) at {path}", flush=True)
    # Readers can only see the completed file. Failed builds leave the cache intact.
    with tempfile.TemporaryDirectory(dir=pool_dir, prefix=".building-") as directory:
        temporary = Path(directory) / "pool.npy"
        images = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=shape)
        for index in range(count):
            image, _ = synthetic_example(base, index, seed=seed)
            images[index] = image.numpy()
            if (index + 1) % 25_000 == 0 and index + 1 < count:
                print(f"  Prepared {index + 1:,}/{count:,} {split} images", flush=True)
        images.flush()
        del images
        temporary.replace(path)
    print(f"Saved {split} NoD pool to {path}", flush=True)
    return np.lib.format.open_memmap(path, mode="r")


def open_sigmoid(logits):
    """Sigmoid clamped to the numerically representable open unit interval."""
    probabilities = torch.sigmoid(logits)
    eps = torch.finfo(probabilities.dtype).eps
    return probabilities.clamp(min=eps, max=1 - eps)


def decode_outputs(outputs, *, nod_threshold=0.5):
    if outputs.ndim != 2 or outputs.shape[1] != 12:
        raise ValueError("Expected raw model outputs with shape [batch, 12]")
    digit_probabilities = outputs[:, :10].softmax(1)
    digit_prediction = digit_probabilities.argmax(1)
    nod_probability = open_sigmoid(outputs[:, 10])
    confidence = open_sigmoid(outputs[:, 11])
    decision = torch.where(
        nod_probability >= nod_threshold,
        torch.full_like(digit_prediction, NO_DIGIT_CLASS),
        digit_prediction,
    )
    return {
        "digit_probabilities": digit_probabilities,
        "digit_prediction": digit_prediction,
        "nod_probability": nod_probability,
        "confidence": confidence,
        "decision": decision,
    }


def loss_for_batch(outputs, digit_labels, is_non_digit, *, nod_threshold=0.5,
                   nod_weight=0.75, confidence_weight=0.25):
    """Compute multi-task loss and the detached confidence supervision target."""
    is_non_digit = is_non_digit.bool()
    digit_mask = ~is_non_digit
    if digit_mask.any():
        digit_loss = nn.functional.cross_entropy(
            outputs[digit_mask, :10], digit_labels[digit_mask]
        )
    else:
        digit_loss = outputs[:, :10].sum() * 0
    nod_loss = nn.functional.binary_cross_entropy_with_logits(
        outputs[:, 10], is_non_digit.float()
    )

    decoded = decode_outputs(outputs, nod_threshold=nod_threshold)
    true_decision = torch.where(
        is_non_digit,
        torch.full_like(digit_labels, NO_DIGIT_CLASS),
        digit_labels,
    )
    correct = (decoded["decision"] == true_decision).detach()
    confidence_loss = nn.functional.binary_cross_entropy_with_logits(
        outputs[:, 11], correct.float()
    )
    total = digit_loss + nod_weight * nod_loss + confidence_weight * confidence_loss
    parts = {
        "digit_loss": digit_loss.detach(),
        "nod_loss": nod_loss.detach(),
        "confidence_loss": confidence_loss.detach(),
    }
    return total, parts, decoded, correct, true_decision


def train_epoch(model, batches, optimizer, device, *, nod_threshold,
                nod_weight, confidence_weight):
    model.train()
    total = correct_count = digit_total = digit_correct = 0
    nod_total = nod_correct = 0
    loss_sum = 0.0
    for images, labels, is_non_digit in batches:
        images = images.to(device)
        labels = labels.to(device)
        is_non_digit = is_non_digit.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss, _, decoded, correct, _ = loss_for_batch(
            outputs, labels, is_non_digit,
            nod_threshold=nod_threshold, nod_weight=nod_weight,
            confidence_weight=confidence_weight,
        )
        loss.backward()
        optimizer.step()
        n = labels.numel()
        digit_mask = ~is_non_digit.bool()
        nod_mask = is_non_digit.bool()
        total += n
        loss_sum += loss.item() * n
        correct_count += int(correct.sum().item())
        digit_total += int(digit_mask.sum().item())
        digit_correct += int(correct[digit_mask].sum().item())
        nod_total += int(nod_mask.sum().item())
        nod_correct += int((decoded["decision"][nod_mask] == NO_DIGIT_CLASS).sum().item())
    return {
        "loss": loss_sum / total,
        "accuracy": correct_count / total,
        "digit_accuracy": digit_correct / digit_total if digit_total else float("nan"),
        "nod_recall": nod_correct / nod_total if nod_total else float("nan"),
    }


def expected_calibration_error(confidence, correct, bins=10):
    boundaries = torch.linspace(0, 1, bins + 1)
    result = 0.0
    for index in range(bins):
        lower, upper = boundaries[index], boundaries[index + 1]
        mask = (confidence >= lower) & (
            confidence <= upper if index == bins - 1 else confidence < upper
        )
        if mask.any():
            result += float(mask.float().mean()) * abs(
                float(confidence[mask].mean()) - float(correct[mask].float().mean())
            )
    return result


@torch.inference_mode()
def evaluate(model, batches, device, *, nod_threshold=0.5,
             nod_weight=0.75, confidence_weight=0.25):
    model.eval()
    loss_sum = 0.0
    total = 0
    confusion = torch.zeros((11, 11), dtype=torch.int64)
    all_confidence = []
    all_correct = []
    all_is_non_digit = []
    for images, labels, is_non_digit in batches:
        images = images.to(device)
        labels = labels.to(device)
        is_non_digit = is_non_digit.to(device)
        outputs = model(images)
        loss, _, decoded, correct, true_decision = loss_for_batch(
            outputs, labels, is_non_digit,
            nod_threshold=nod_threshold, nod_weight=nod_weight,
            confidence_weight=confidence_weight,
        )
        n = labels.numel()
        total += n
        loss_sum += loss.item() * n
        code = (true_decision * 11 + decoded["decision"]).cpu()
        confusion += torch.bincount(code, minlength=121).reshape(11, 11)
        all_confidence.append(decoded["confidence"].cpu())
        all_correct.append(correct.cpu())
        all_is_non_digit.append(is_non_digit.bool().cpu())

    confidence = torch.cat(all_confidence)
    correct = torch.cat(all_correct)
    is_non_digit = torch.cat(all_is_non_digit)
    digit_mask = ~is_non_digit
    predicted_nod = confusion[:, NO_DIGIT_CLASS].sum().item()
    true_nod = confusion[NO_DIGIT_CLASS, :].sum().item()
    true_positive_nod = confusion[NO_DIGIT_CLASS, NO_DIGIT_CLASS].item()
    false_positive_nod = confusion[:10, NO_DIGIT_CLASS].sum().item()
    metrics = {
        "loss": loss_sum / total,
        "accuracy": float(correct.float().mean()),
        "digit_accuracy": float(correct[digit_mask].float().mean()) if digit_mask.any() else float("nan"),
        "nod_recall": true_positive_nod / true_nod if true_nod else float("nan"),
        "nod_precision": true_positive_nod / predicted_nod if predicted_nod else float("nan"),
        "nod_false_positive_rate": false_positive_nod / int(digit_mask.sum()) if digit_mask.any() else float("nan"),
        "mean_confidence": float(confidence.mean()),
        "mean_confidence_correct": float(confidence[correct].mean()) if correct.any() else float("nan"),
        "mean_confidence_wrong": float(confidence[~correct].mean()) if (~correct).any() else float("nan"),
        "confidence_brier": float(((confidence - correct.float()) ** 2).mean()),
        "confidence_ece_10bin": expected_calibration_error(confidence, correct),
        "examples": total,
        "synthetic_nod_examples": true_nod,
    }
    return metrics, confusion


def balanced_selection_score(metrics):
    values = [metrics["digit_accuracy"]]
    if not math.isnan(metrics["nod_recall"]):
        values.append(metrics["nod_recall"])
    return sum(values) / len(values)


def save_checkpoint(path, model, *, epoch, validation_metrics, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "epoch": int(epoch),
        "validation_metrics": dict(validation_metrics),
        "validation_accuracy": float(validation_metrics["accuracy"]),
        "seed": int(args.seed),
        "architecture": ARCHITECTURE,
        "generator_version": GENERATOR_VERSION,
        "output_names": OUTPUT_NAMES,
        "config": {
            "non_digit_fraction": float(args.non_digit_fraction),
            "nod_threshold": float(args.nod_threshold),
            "nod_loss_weight": float(args.nod_loss_weight),
            "confidence_loss_weight": float(args.confidence_loss_weight),
            "nod_pool_multiplier": getattr(args, "nod_pool_multiplier", None),
            "validation_size": getattr(args, "validation_size", None),
        },
    }, path)


def load_checkpoint(path, device):
    if not path.is_file():
        raise SystemExit(f"Checkpoint not found: {path}. Run 'train' first.")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("architecture") != ARCHITECTURE:
        raise SystemExit(
            f"Checkpoint architecture is {state.get('architecture')!r}, expected {ARCHITECTURE!r}."
        )
    model = MicroBottleneckMLPV2()
    model.load_state_dict(state["model_state"])
    return model.to(device), state


def _prepare_training_data(args):
    full_training = mnist_dataset(args.data_dir, train=True)
    if not 0 < args.validation_size < len(full_training):
        raise SystemExit(f"--validation-size must be between 1 and {len(full_training) - 1}")
    train_base, validation_base = random_split(
        full_training,
        [len(full_training) - args.validation_size, args.validation_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    digest = hashlib.sha256(full_training.data.numpy())
    digest.update(full_training.targets.numpy())
    source_digest = digest.hexdigest()
    pool_dir = args.nod_pool_dir or args.data_dir / "nod_pools"
    prepared = []
    for split, base, seed, multiplier in (
        ("train", train_base, args.seed + 101, args.nod_pool_multiplier),
        ("validation", validation_base, args.seed + 202, 1),
    ):
        count = _non_digit_count(len(base), args.non_digit_fraction) * multiplier
        pool = _load_or_build_nod_pool(
            base, pool_dir=pool_dir, split=split, count=count, seed=seed,
            source_digest=source_digest,
        )
        prepared.append(MixedMNISTDataset(
            base, non_digit_fraction=args.non_digit_fraction,
            seed=seed, vary_by_epoch=(split == "train"), nod_pool=pool,
        ))
    return prepared


def run_train(args):
    seed_everything(args.seed)
    device = choose_device(args.device)
    model = MicroBottleneckMLPV2().to(device)
    assert parameters(model) == 694
    print(
        f"Device: {device} | Trainable parameters: {parameters(model)} | "
        f"synthetic NoD fraction: {args.non_digit_fraction:.1%} ({GENERATOR_VERSION})",
        flush=True,
    )
    train_data, validation_data = _prepare_training_data(args)
    train_batches = loader(train_data, args.batch_size, shuffle=True, device=device)
    validation_batches = loader(validation_data, args.batch_size, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_score = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_data.set_epoch(epoch)
        train_metrics = train_epoch(
            model, train_batches, optimizer, device,
            nod_threshold=args.nod_threshold,
            nod_weight=args.nod_loss_weight,
            confidence_weight=args.confidence_loss_weight,
        )
        validation_metrics, _ = evaluate(
            model, validation_batches, device,
            nod_threshold=args.nod_threshold,
            nod_weight=args.nod_loss_weight,
            confidence_weight=args.confidence_loss_weight,
        )
        selection_score = balanced_selection_score(validation_metrics)
        row = {
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_metrics.items()
               if key != "examples"},
            "validation_selection_score": selection_score,
        }
        history.append(row)
        improved = selection_score > best_score
        if improved:
            best_score = selection_score
            save_checkpoint(
                args.checkpoint, model, epoch=epoch,
                validation_metrics=validation_metrics, args=args,
            )
        marker = " *best" if improved else ""
        print(
            f"epoch {epoch:02d}/{args.epochs:02d} | "
            f"train loss {train_metrics['loss']:.4f} acc {train_metrics['accuracy']:.2%} | "
            f"val digit {validation_metrics['digit_accuracy']:.2%} "
            f"NoD recall {validation_metrics['nod_recall']:.2%} "
            f"overall {validation_metrics['accuracy']:.2%} "
            f"conf-ECE {validation_metrics['confidence_ece_10bin']:.3f}{marker}",
            flush=True,
        )

    history_path = args.checkpoint.with_name("training_history_v2.csv")
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(f"Best balanced validation score: {best_score:.2%}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Epoch history: {history_path}")


def _print_metrics(title, metrics):
    def percentage(value):
        return "N/A" if math.isnan(value) else f"{value:.2%}"

    print(
        f"{title}: accuracy {percentage(metrics['accuracy'])} | "
        f"digit {percentage(metrics['digit_accuracy'])} | "
        f"NoD recall {percentage(metrics['nod_recall'])} | "
        f"NoD false-positive rate {percentage(metrics['nod_false_positive_rate'])}"
    )
    print(
        f"  confidence mean {percentage(metrics['mean_confidence'])} "
        f"(correct {percentage(metrics['mean_confidence_correct'])}, "
        f"wrong {percentage(metrics['mean_confidence_wrong'])}) | "
        f"Brier {metrics['confidence_brier']:.4f} | "
        f"ECE(10) {metrics['confidence_ece_10bin']:.4f}"
    )


def run_eval(args):
    device = choose_device(args.device)
    model, state = load_checkpoint(args.checkpoint, device)
    threshold = args.nod_threshold
    if threshold is None:
        threshold = float(state.get("config", {}).get("nod_threshold", 0.5))
    generator_version = args.generator_version or state.get(
        "generator_version", LEGACY_GENERATOR_VERSION
    )
    test_base = mnist_dataset(args.data_dir, train=False)
    clean_data = MixedMNISTDataset(test_base, non_digit_fraction=0, seed=args.seed)
    mixed_data = MixedMNISTDataset(
        test_base, non_digit_fraction=args.non_digit_fraction,
        seed=args.seed + 303, vary_by_epoch=False,
        generator_version=generator_version,
    )
    clean_metrics, _ = evaluate(
        model, loader(clean_data, args.batch_size, device=device), device,
        nod_threshold=threshold,
    )
    mixed_metrics, confusion = evaluate(
        model, loader(mixed_data, args.batch_size, device=device), device,
        nod_threshold=threshold,
    )
    print(
        f"Device: {device} | checkpoint epoch: {state['epoch']} | "
        f"NoD threshold: {threshold:.3f}"
    )
    _print_metrics("CLEAN OFFICIAL MNIST TEST", clean_metrics)
    _print_metrics(
        f"MIXED SYNTHETIC TEST ({args.non_digit_fraction:.0%} NoD, {generator_version})",
        mixed_metrics,
    )
    print("Confusion matrix (rows=true, columns=predicted; N=NoD):")
    names = [str(i) for i in range(10)] + ["N"]
    print("    " + " ".join(f"{name:>4s}" for name in names))
    for name, row in zip(names, confusion.tolist()):
        print(f"{name:>2s}: " + " ".join(f"{value:4d}" for value in row))
    print("Synthetic NoD results measure this generator, not arbitrary real-world OOD data.")


def print_digit(image):
    glyphs = " .:-=+*#%@"
    for row in image.squeeze(0).tolist():
        print("".join(
            glyphs[min(int(value * (len(glyphs) - 1)), len(glyphs) - 1)] * 2
            for value in row
        ))


@torch.inference_mode()
def run_predict(args):
    device = choose_device(args.device)
    model, state = load_checkpoint(args.checkpoint, device)
    threshold = args.nod_threshold
    if threshold is None:
        threshold = float(state.get("config", {}).get("nod_threshold", 0.5))
    test_base = mnist_dataset(args.data_dir, train=False)
    if args.non_digit:
        if args.index < 0:
            raise SystemExit("--index must be nonnegative")
        generator_version = args.generator_version or state.get(
            "generator_version", LEGACY_GENERATOR_VERSION
        )
        image, metadata = synthetic_example(
            test_base, args.index, seed=args.seed + 303,
            generator_version=generator_version,
        )
        actual = "NoD (synthetic " + metadata["mutation"] + ")"
    else:
        if not 0 <= args.index < len(test_base):
            raise SystemExit(f"--index must be between 0 and {len(test_base) - 1}")
        image, digit = test_base[args.index]
        actual = str(digit)
    outputs = model(image.unsqueeze(0).to(device))
    decoded = decode_outputs(outputs, nod_threshold=threshold)
    probabilities = decoded["digit_probabilities"].squeeze(0).cpu()
    nod_probability = float(decoded["nod_probability"].item())
    confidence = float(decoded["confidence"].item())
    decision = int(decoded["decision"].item())
    candidates = torch.argsort(probabilities, descending=True)[:3]
    print(f"Image #{args.index} | actual: {actual}")
    print_digit(image)
    print(f"Decision: {'NoD' if decision == NO_DIGIT_CLASS else decision}")
    print(f"NoD probability: {nod_probability:.2%} (threshold {threshold:.2%})")
    print(f"Decision confidence: {confidence:.2%}")
    print("Conditional digit alternatives:")
    for candidate in candidates:
        print(f"  {int(candidate)}: {probabilities[candidate].item():.2%}")


def run_generate(args):
    if args.count < 1 or args.start_index < 0:
        raise SystemExit("--count must be positive and --start-index must be nonnegative")
    base = mnist_dataset(args.data_dir, train=(args.split == "train"))
    images = []
    metadata = []
    for offset in range(args.count):
        image, details = synthetic_example(
            base, args.start_index + offset, seed=args.seed,
            generator_version=args.generator_version,
        )
        images.append(image)
        metadata.append(details)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nrow = max(1, math.ceil(math.sqrt(args.count)))
    save_image(torch.stack(images), args.output, nrow=nrow, padding=2, pad_value=0.25)
    metadata_path = args.output.with_suffix(".csv")
    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metadata[0]))
        writer.writeheader()
        writer.writerows(metadata)
    print(f"Generated {args.count} deterministic non-digits: {args.output}")
    print(f"Generation metadata: {metadata_path}")
    for image, details in zip(images[:args.ascii_count], metadata[:args.ascii_count]):
        print(
            f"\nNoD #{details['synthetic_index']} | {details['source_digit_a']} + "
            f"{details['source_digit_b']} | {details['mutation']}"
        )
        print_digit(image)


def run_smoke(args):
    device = choose_device(args.device)
    model = MicroBottleneckMLPV2().to(device)
    images = torch.rand(8, 1, 28, 28, device=device)
    labels = torch.tensor([0, 1, 2, 3, -1, -1, 8, 9], device=device)
    is_non_digit = labels < 0
    features = model.features(images)
    assert parameters(model) == 694
    assert features["pooled"].shape == (8, 49)
    assert features["hidden"].shape == (8, 11)
    assert features["outputs"].shape == (8, 12)
    total, _, decoded, _, _ = loss_for_batch(
        features["outputs"], labels, is_non_digit
    )
    total.backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )
    assert torch.all(decoded["confidence"] > 0)
    assert torch.all(decoded["confidence"] < 1)
    print(
        f"SMOKE TEST OK: device={device}, params={parameters(model)}, "
        "pooled=[8,49], hidden=[8,11], outputs=[8,12], backward=OK, "
        "NoD/confidence sigmoid bounds=OK"
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(run_parser):
        run_parser.add_argument(
            "--device", choices=["auto", "cpu", "mps", "cuda"], default="auto"
        )
        run_parser.add_argument("--data-dir", type=Path, default=Path("data"))
        run_parser.add_argument(
            "--checkpoint", type=Path, default=Path("checkpoints/micro_mnist_v2.pt")
        )

    smoke_parser = sub.add_parser("smoke", help="check dimensions, bounds, and backward pass")
    common(smoke_parser)
    smoke_parser.set_defaults(func=run_smoke)

    train_parser = sub.add_parser("train", help="train digits, NoD, and confidence jointly")
    common(train_parser)
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--batch-size", type=int, default=256)
    train_parser.add_argument("--lr", type=float, default=0.003)
    train_parser.add_argument("--nod-threshold", type=float, default=0.5)
    train_parser.add_argument("--nod-loss-weight", type=float, default=0.75)
    train_parser.add_argument("--confidence-loss-weight", type=float, default=0.25)
    train_parser.set_defaults(func=run_train)

    prepare_parser = sub.add_parser("prepare-pool", help="build or reuse the training and validation NoD pools")
    prepare_parser.add_argument("--data-dir", type=Path, default=Path("data"))
    prepare_parser.set_defaults(func=_prepare_training_data)
    for run_parser in (train_parser, prepare_parser):
        run_parser.add_argument("--seed", type=int, default=42)
        run_parser.add_argument("--validation-size", type=int, default=5000)
        run_parser.add_argument("--non-digit-fraction", type=float, default=0.30)
        run_parser.add_argument(
            "--nod-pool-dir", type=Path,
            help="directory for reusable NoD pools (defaults to DATA_DIR/nod_pools)",
        )
        run_parser.add_argument(
            "--nod-pool-multiplier", type=int, default=_DEFAULT_NOD_POOL_MULTIPLIER,
            help="number of epochs worth of negatives in the training pool (default: 4)",
        )

    eval_parser = sub.add_parser("eval", help="evaluate clean MNIST and fixed synthetic NoD")
    common(eval_parser)
    eval_parser.add_argument("--batch-size", type=int, default=512)
    eval_parser.add_argument("--seed", type=int, default=42)
    eval_parser.add_argument("--non-digit-fraction", type=float, default=0.30)
    eval_parser.add_argument("--nod-threshold", type=float, default=None)
    eval_parser.set_defaults(func=run_eval)

    predict_parser = sub.add_parser("predict", help="inspect one clean or synthetic example")
    common(predict_parser)
    predict_parser.add_argument("--index", type=int, default=42)
    predict_parser.add_argument("--non-digit", action="store_true")
    predict_parser.add_argument("--seed", type=int, default=42)
    predict_parser.add_argument("--nod-threshold", type=float, default=None)
    predict_parser.set_defaults(func=run_predict)

    for run_parser in (eval_parser, predict_parser):
        run_parser.add_argument(
            "--generator-version", choices=GENERATOR_VERSIONS,
            help="synthetic generator version (defaults to the one saved with the checkpoint)",
        )

    generate_parser = sub.add_parser(
        "generate", help="write a PNG contact sheet of deterministic synthetic non-digits"
    )
    generate_parser.add_argument("--data-dir", type=Path, default=Path("data"))
    generate_parser.add_argument("--split", choices=["train", "test"], default="train")
    generate_parser.add_argument("--count", type=int, default=36)
    generate_parser.add_argument("--start-index", type=int, default=0)
    generate_parser.add_argument("--seed", type=int, default=42)
    generate_parser.add_argument("--ascii-count", type=int, default=0)
    generate_parser.add_argument(
        "--generator-version", choices=GENERATOR_VERSIONS, default=GENERATOR_VERSION,
        help="synthetic generator version (defaults to the connected generator)",
    )
    generate_parser.add_argument(
        "--output", type=Path, default=Path("generated/nondigits_v2.png")
    )
    generate_parser.set_defaults(func=run_generate)

    args = parser.parse_args()
    if args.command in {"train", "prepare-pool"}:
        if not 0 < args.non_digit_fraction < 1:
            parser.error("--non-digit-fraction must satisfy 0 < f < 1")
        if args.nod_pool_multiplier < 1:
            parser.error("--nod-pool-multiplier must be at least 1")
    if args.command == "train":
        if args.epochs < 1:
            parser.error("--epochs must be at least 1")
        if not 0 < args.nod_threshold < 1:
            parser.error("--nod-threshold must satisfy 0 < t < 1")
        if args.nod_loss_weight < 0 or args.confidence_loss_weight < 0:
            parser.error("loss weights must be nonnegative")
    if args.command == "eval" and not 0 < args.non_digit_fraction < 1:
        parser.error("--non-digit-fraction must satisfy 0 < f < 1")
    if getattr(args, "nod_threshold", None) is not None and not 0 < args.nod_threshold < 1:
        parser.error("--nod-threshold must satisfy 0 < t < 1")
    if getattr(args, "ascii_count", 0) < 0:
        parser.error("--ascii-count must be nonnegative")
    args.func(args)


if __name__ == "__main__":
    main()
