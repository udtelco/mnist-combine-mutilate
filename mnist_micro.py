#!/usr/bin/env python3.15
"""Tiny MNIST classifier: 28x28 -> 7x7 -> 11 -> 10 (670 parameters).

Commands:
  python mnist_micro.py smoke
  python mnist_micro.py train --epochs 20
  python mnist_micro.py eval
  python mnist_micro.py predict --index 42

Requires: torch, torchvision. Runs on macOS CPU or Apple Metal (MPS).
"""

import argparse
import csv
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


class MicroBottleneckMLP(nn.Module):
    """Exactly 670 trainable parameters; fixed 4x4 average pooling is free."""

    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool2d(kernel_size=4, stride=4)
        self.fc1 = nn.Linear(49, 11)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(11, 10)

    def features(self, images):
        """Keep named representations for subsequent kNN/Gephi experiments."""
        pooled = self.pool(images).flatten(1)       # [batch, 49]
        hidden = self.activation(self.fc1(pooled))   # [batch, 11]
        logits = self.fc2(hidden)                    # [batch, 10]
        return {"pooled": pooled, "hidden": hidden, "logits": logits}

    def forward(self, images):
        return self.features(images)["logits"]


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
    # Pixel values are in [0, 1]. Keep preprocessing simple and inspectable.
    return datasets.MNIST(
        root=str(root), train=train, download=True,
        transform=transforms.ToTensor(),
    )


def loader(data, batch_size, *, shuffle=False, device=None):
    # num_workers=0 avoids multiprocessing issues on macOS.
    return DataLoader(
        data, batch_size=batch_size, shuffle=shuffle, num_workers=0,
        pin_memory=(device is not None and device.type == "cuda"),
    )


def train_epoch(model, batches, optimizer, device):
    model.train()
    loss_sum = 0.0
    correct = 0
    total = 0
    for images, labels in batches:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        n = labels.numel()
        total += n
        loss_sum += loss.item() * n
        correct += (logits.argmax(1) == labels).sum().item()
    return loss_sum / total, correct / total


@torch.inference_mode()
def evaluate(model, batches, device):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    confusion = torch.zeros((10, 10), dtype=torch.int64)
    for images, labels in batches:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        predicted = logits.argmax(1)
        n = labels.numel()
        total += n
        loss_sum += nn.functional.cross_entropy(logits, labels).item() * n
        correct += (predicted == labels).sum().item()
        # Rows=true class, columns=predicted class.
        code = (labels * 10 + predicted).to("cpu")
        confusion += torch.bincount(code, minlength=100).reshape(10, 10)
    return loss_sum / total, correct / total, confusion


def save_checkpoint(path, model, *, epoch, validation_accuracy, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "epoch": epoch,
        "validation_accuracy": float(validation_accuracy),
        "seed": seed,
        "architecture": "pool4-49-11gelu-10",
    }, path)


def load_checkpoint(path, device):
    if not path.is_file():
        raise SystemExit(f"Checkpoint not found: {path}. Run 'train' first.")
    # weights_only=True avoids unsafe pickle deserialization.
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("architecture") != "pool4-49-11gelu-10":
        raise SystemExit("Checkpoint architecture does not match MicroBottleneckMLP.")
    model = MicroBottleneckMLP()
    model.load_state_dict(state["model_state"])
    return model.to(device), state


def run_train(args):
    seed_everything(args.seed)
    device = choose_device(args.device)
    model = MicroBottleneckMLP().to(device)
    print(f"Device: {device} | Trainable parameters: {parameters(model)}", flush=True)
    assert parameters(model) == 670

    training_data = mnist_dataset(args.data_dir, train=True)
    assert len(training_data) > args.validation_size
    train_set, validation_set = random_split(
        training_data,
        [len(training_data) - args.validation_size, args.validation_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    train_batches = loader(train_set, args.batch_size, shuffle=True, device=device)
    val_batches = loader(validation_set, args.batch_size, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_accuracy = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = train_epoch(model, train_batches, optimizer, device)
        val_loss, val_accuracy, _ = evaluate(model, val_batches, device)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": val_loss,
            "validation_accuracy": val_accuracy,
        })
        improved = val_accuracy > best_accuracy
        if improved:
            best_accuracy = val_accuracy
            save_checkpoint(
                args.checkpoint, model, epoch=epoch,
                validation_accuracy=val_accuracy, seed=args.seed,
            )
        marker = " *best" if improved else ""
        print(
            f"epoch {epoch:02d}/{args.epochs:02d} | "
            f"train loss {train_loss:.4f} acc {train_accuracy:.2%} | "
            f"val loss {val_loss:.4f} acc {val_accuracy:.2%}{marker}",
            flush=True,
        )

    history_path = args.checkpoint.with_name("training_history.csv")
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(f"Best validation accuracy: {best_accuracy:.2%}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Epoch history: {history_path}")
    print("Evaluate separately with: python mnist_micro.py eval")


def run_eval(args):
    device = choose_device(args.device)
    model, state = load_checkpoint(args.checkpoint, device)
    test_data = mnist_dataset(args.data_dir, train=False)
    batches = loader(test_data, args.batch_size, device=device)
    test_loss, test_accuracy, confusion = evaluate(model, batches, device)
    print(
        f"Device: {device} | checkpoint epoch: {state['epoch']} "
        f"| best validation accuracy: {state['validation_accuracy']:.2%}"
    )
    print(f"MNIST TEST: loss {test_loss:.4f}, accuracy {test_accuracy:.2%} "
          f"({confusion.diag().sum().item()}/{confusion.sum().item()})")
    print("Confusion matrix (rows=true, columns=predicted):")
    print("    " + " ".join(f"{i:4d}" for i in range(10)))
    for i, row in enumerate(confusion.tolist()):
        print(f"{i:2d}: " + " ".join(f"{v:4d}" for v in row))


def print_digit(image):
    # 28 x 28 grayscale in [0, 1]; two characters per pixel for visibility.
    glyphs = " .:-=+*#%@"
    pixels = image.squeeze(0).tolist()
    for row in pixels:
        print("".join(glyphs[min(int(v * (len(glyphs) - 1)), len(glyphs) - 1)] * 2
                      for v in row))


@torch.inference_mode()
def run_predict(args):
    device = choose_device(args.device)
    model, state = load_checkpoint(args.checkpoint, device)
    test_data = mnist_dataset(args.data_dir, train=False)
    if not 0 <= args.index < len(test_data):
        raise SystemExit(f"--index must be between 0 and {len(test_data) - 1}")
    image, true_digit = test_data[args.index]
    feat = model.features(image.unsqueeze(0).to(device))
    probabilities = feat["logits"].softmax(1).squeeze(0).cpu()
    candidates = torch.argsort(probabilities, descending=True)[:3]
    print(f"MNIST test image #{args.index} | actual digit: {true_digit}")
    print_digit(image)
    print(f"Predicted digit: {int(candidates[0])} "
          f"({probabilities[candidates[0]].item():.2%} probability)")
    print("Top 3 predictions:")
    for c in candidates:
        print(f"  {int(c)}: {probabilities[c].item():.2%}")
    print("Representations available: "
          + ", ".join(f"{name}={tuple(value.shape)}" for name, value in feat.items()))
    print(f"Loaded checkpoint trained through epoch {state['epoch']}.")


def run_smoke(args):
    device = choose_device(args.device)
    model = MicroBottleneckMLP().to(device)
    images = torch.rand(8, 1, 28, 28, device=device)
    labels = torch.randint(0, 10, (8,), device=device)
    feats = model.features(images)
    assert parameters(model) == 670
    assert feats["pooled"].shape == (8, 49)
    assert feats["hidden"].shape == (8, 11)
    assert feats["logits"].shape == (8, 10)
    nn.functional.cross_entropy(feats["logits"], labels).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print(f"SMOKE TEST OK: device={device}, params={parameters(model)}, "
          "input=[8,1,28,28], pooled=[8,49], hidden=[8,11], logits=[8,10], backward=OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"],
                       default="auto", help="auto prefers MPS on Apple Silicon")
        p.add_argument("--data-dir", type=Path, default=Path("data"))
        p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/micro_mnist.pt"))

    p = sub.add_parser("smoke", help="check model dimensions and backward pass")
    common(p)
    p.set_defaults(func=run_smoke)

    p = sub.add_parser("train", help="download MNIST, train, validate, save best checkpoint")
    common(p)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validation-size", type=int, default=5000)
    p.set_defaults(func=run_train)

    p = sub.add_parser("eval", help="run inference over all 10,000 MNIST test examples")
    common(p)
    p.add_argument("--batch-size", type=int, default=512)
    p.set_defaults(func=run_eval)

    p = sub.add_parser("predict", help="classify and print one MNIST test image")
    common(p)
    p.add_argument("--index", type=int, default=42)
    p.set_defaults(func=run_predict)

    args = parser.parse_args()
    if args.command == "train" and args.epochs < 1:
        parser.error("--epochs must be at least 1")
    args.func(args)


if __name__ == "__main__":
    main()
