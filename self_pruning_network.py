"""
Self-Pruning Neural Network on CIFAR-10
=======================================

A feed-forward network that learns to prune its own connections during training
via learnable per-weight gates and an L1 sparsity penalty.

Core idea
---------
Each weight W[i, j] in a PrunableLinear layer is paired with a learnable scalar
gate_score s[i, j]. During the forward pass we compute:

    g[i, j] = sigmoid(s[i, j])         # gate in (0, 1)
    W_eff   = W * g                    # effective (gated) weight
    y       = x @ W_eff.T + b

We train with:

    Total Loss = CrossEntropy(y, label) + lambda * sum(sigmoid(s))

The L1 penalty on the positive sigmoid outputs pushes unnecessary gates toward 0,
which in turn zeroes out their associated weights — pruning the network in-place.

Usage
-----
    python self_pruning_network.py --lambdas 0.0 1e-4 1e-3 --epochs 15

Outputs (in ./results/):
    - results_summary.csv          (lambda, accuracy, sparsity)
    - gate_distribution_best.png   (histogram of sigmoid(gate_scores))
    - training_curves.png          (loss + accuracy per epoch per lambda)

Author: Ritwik
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Pin every source of randomness we touch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Part 1 — The Prunable Linear Layer
# ---------------------------------------------------------------------------

class PrunableLinear(nn.Module):
    """
    A linear layer whose weights are element-wise gated by a learnable sigmoid.

    Parameters
    ----------
    in_features : int
        Size of each input sample.
    out_features : int
        Size of each output sample.
    bias : bool, default True
        If True, adds a learnable bias vector.
    gate_init : float, default 0.0
        Initial value for every entry of ``gate_scores`` *before* the sigmoid.
        sigmoid(0) = 0.5 — every gate starts half-open. This is the sweet spot:
        the sigmoid derivative is maximal at 0 (= 0.25), so the L1 penalty has
        real leverage to push gates down from the start. Initialising at a
        large positive value (e.g. 2.0) makes gates "mostly open" but the
        sigmoid saturates there, so the sparsity gradient is tiny and
        pruning barely happens within a reasonable epoch budget.

    Parameters registered
    ---------------------
    weight : (out_features, in_features)
        Standard weight matrix, Kaiming-uniform initialised.
    bias : (out_features,) or None
    gate_scores : (out_features, in_features)
        Pre-sigmoid scalars. Same shape as `weight`. Always a parameter — the
        optimizer updates these exactly like any other trainable tensor.

    Notes
    -----
    Gradients flow through both `weight` and `gate_scores` automatically because
    the forward pass is written in pure PyTorch ops; no custom autograd.Function
    is needed. We rely on the chain rule:

        dL/dW       = dL/dW_eff * gate
        dL/d s      = dL/dW_eff * weight * sigmoid'(s)
    """

    __constants__ = ["in_features", "out_features"]

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        # gate_scores shape MUST match weight shape (spec requirement).
        self.gate_scores = nn.Parameter(torch.full_like(self.weight, gate_init))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Mirror torch.nn.Linear's init so the gated layer is a drop-in replacement."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    # ------------------------------------------------------------------
    # Core gated forward pass
    # ------------------------------------------------------------------
    def gates(self) -> torch.Tensor:
        """Return current gate values in (0, 1). Exposed so the training loop
        can compute the sparsity penalty and the eval code can measure sparsity."""
        return torch.sigmoid(self.gate_scores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pruned_weights = self.weight * self.gates()
        return F.linear(x, pruned_weights, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"


# ---------------------------------------------------------------------------
# The network
# ---------------------------------------------------------------------------

class SelfPruningMLP(nn.Module):
    """
    Feed-forward classifier for CIFAR-10 built entirely from PrunableLinear layers.

    CIFAR-10 images are 3x32x32 = 3072-dim when flattened. We use a 3-layer MLP:
        3072 -> 512 -> 256 -> 10

    An MLP is deliberately chosen (not a CNN) because:
      1. The spec says "feed-forward neural network".
      2. MLPs are massively overparameterised for CIFAR-10, which makes the
         pruning story dramatic: a large fraction of weights genuinely are
         redundant and can be zeroed without accuracy collapse.
    """

    def __init__(self, input_dim: int = 3 * 32 * 32, num_classes: int = 10) -> None:
        super().__init__()
        self.fc1 = PrunableLinear(input_dim, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(start_dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)  # logits

    # Convenience accessors used by training/eval code. Keeping model-specific
    # logic inside the model class avoids scattering isinstance checks.
    def prunable_layers(self) -> Iterable[PrunableLinear]:
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                yield m

    def sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of all sigmoid(gate_scores) across every PrunableLinear layer.

        Because sigmoid outputs are already >= 0, the L1 norm reduces to a plain
        sum. We return the *sum*, not the mean, so that doubling the model size
        doubles the regularisation pressure — which is the behaviour we want.
        """
        return torch.stack([layer.gates().sum() for layer in self.prunable_layers()]).sum()

    @torch.no_grad()
    def gate_stats(self, threshold: float = 1e-2) -> tuple[float, torch.Tensor]:
        """Return (sparsity_pct, concatenated gate values) for reporting."""
        all_gates = torch.cat([layer.gates().flatten() for layer in self.prunable_layers()])
        sparsity_pct = 100.0 * (all_gates < threshold).float().mean().item()
        return sparsity_pct, all_gates.detach().cpu()


# ---------------------------------------------------------------------------
# Part 3 — Training & Evaluation
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    lam: float
    test_accuracy: float
    sparsity_pct: float
    train_losses: list[float]
    val_accuracies: list[float]
    gate_values: torch.Tensor  # flattened, for plotting


def get_dataloaders(batch_size: int, data_dir: str) -> tuple[DataLoader, DataLoader]:
    """Standard CIFAR-10 normalisation; light augmentation on train."""
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    test_ds = datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False,
                             num_workers=2, pin_memory=True)
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        preds = model(x).argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


def train_one_lambda(
    lam: float,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    seed: int,
) -> RunResult:
    """Train a fresh SelfPruningMLP end-to-end for a single lambda value."""
    set_seed(seed)

    model = SelfPruningMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Gentle LR decay helps the sparsity-accuracy trade-off stabilise.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_losses: list[float] = []
    val_accuracies: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, n_batches = 0.0, 0

        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            logits = model(x)
            cls_loss = F.cross_entropy(logits, y)
            sparsity_loss = model.sparsity_loss()
            loss = cls_loss + lam * sparsity_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1

        scheduler.step()

        epoch_loss = running_loss / max(n_batches, 1)
        val_acc = evaluate(model, test_loader, device)
        sparsity_pct, _ = model.gate_stats()

        train_losses.append(epoch_loss)
        val_accuracies.append(val_acc)

        print(
            f"  [lam={lam:.0e}] epoch {epoch:02d}/{epochs}  "
            f"loss={epoch_loss:.4f}  test_acc={val_acc:5.2f}%  "
            f"sparsity={sparsity_pct:5.2f}%"
        )

    final_acc = evaluate(model, test_loader, device)
    final_sparsity, gate_vals = model.gate_stats()

    return RunResult(
        lam=lam,
        test_accuracy=final_acc,
        sparsity_pct=final_sparsity,
        train_losses=train_losses,
        val_accuracies=val_accuracies,
        gate_values=gate_vals,
    )


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def save_summary_csv(results: list[RunResult], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["lambda", "test_accuracy_pct", "sparsity_pct"])
        for r in results:
            writer.writerow([f"{r.lam:.2e}", f"{r.test_accuracy:.2f}", f"{r.sparsity_pct:.2f}"])


def plot_gate_distribution(result: RunResult, path: Path) -> None:
    """Histogram of the final sigmoid(gate_scores). A healthy result shows a
    tall spike near 0 (pruned) and a cluster near 1 (preserved)."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(result.gate_values.numpy(), bins=60, color="#2b6cb0", edgecolor="white")
    ax.set_xlabel("gate value = sigmoid(gate_score)")
    ax.set_ylabel("count")
    ax.set_title(
        f"Final gate distribution  (λ={result.lam:.0e}, "
        f"sparsity={result.sparsity_pct:.1f}%, acc={result.test_accuracy:.1f}%)"
    )
    ax.set_yscale("log")  # log scale so the "pruned spike" and preserved tail are both visible
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curves(results: list[RunResult], path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))

    for r in results:
        label = f"λ={r.lam:.0e}"
        ax1.plot(range(1, len(r.train_losses) + 1), r.train_losses, label=label)
        ax2.plot(range(1, len(r.val_accuracies) + 1), r.val_accuracies, label=label)

    ax1.set_xlabel("epoch"); ax1.set_ylabel("train loss"); ax1.set_title("Training loss")
    ax2.set_xlabel("epoch"); ax2.set_ylabel("test accuracy (%)"); ax2.set_title("Test accuracy")
    for ax in (ax1, ax2):
        ax.legend(); ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.0, 1e-4, 1e-3],
                        help="Sparsity coefficients to sweep (low, medium, high). "
                             "Defaults chosen so the middle/high values produce visible "
                             "pruning within the default 15-epoch budget on CIFAR-10.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--results-dir", type=str, default="./results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader = get_dataloaders(args.batch_size, args.data_dir)

    results: list[RunResult] = []
    for lam in args.lambdas:
        print(f"\n=== Training with lambda = {lam:.0e} ===")
        res = train_one_lambda(
            lam=lam,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            seed=args.seed,
        )
        results.append(res)

    # Reporting -------------------------------------------------------------
    print("\n=== Final Summary ===")
    print(f"{'lambda':>10} | {'test acc (%)':>12} | {'sparsity (%)':>12}")
    print("-" * 42)
    for r in results:
        print(f"{r.lam:>10.1e} | {r.test_accuracy:>12.2f} | {r.sparsity_pct:>12.2f}")

    save_summary_csv(results, results_dir / "results_summary.csv")

    # "Best" model for the gate distribution plot = highest accuracy among the
    # runs that actually pruned something. If nothing pruned (e.g. lam=0 only),
    # fall back to the highest-accuracy run.
    pruned_runs = [r for r in results if r.sparsity_pct > 5.0]
    best = max(pruned_runs or results, key=lambda r: r.test_accuracy)
    plot_gate_distribution(best, results_dir / "gate_distribution_best.png")
    plot_training_curves(results, results_dir / "training_curves.png")

    print(f"\nArtifacts written to {results_dir.resolve()}/")


if __name__ == "__main__":
    main()
