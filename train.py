"""
Training & Evaluation Pipeline
Leave-one-sample-out cross-validation for the 2x2 ablation:
    Cartesian vs Log-polar × with/without DSP features.

Usage:
    # Run a single configuration
    python train.py --data_root ./KTH-TIPS2-b --fft_mode logpolar --use_dsp

    # Run the full 2x2 ablation (all 4 model variants)
    python train.py --data_root ./KTH-TIPS2-b --ablation

    # Quick sanity check (fewer epochs)
    python train.py --data_root ./KTH-TIPS2-b --ablation --epochs 5
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import SAMPLES, KTHTIPS2Dataset, get_fold_splits
from model import TextureClassifier

mp.set_sharing_strategy("file_system")

# ─── Training ────────────────────────────────────────────────────────────────


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in loader:
        spectrum = batch.get("spectrum")
        if spectrum is not None:
            spectrum = spectrum.to(device)
        label = batch["label"].to(device)
        dsp = batch.get("dsp")
        if dsp is not None:
            dsp = dsp.to(device)

        optimizer.zero_grad()
        logits = model(spectrum, dsp)
        loss = criterion(logits, label)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * label.size(0)
        correct += (logits.argmax(1) == label).sum().item()
        total += label.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for batch in loader:
        spectrum = batch.get("spectrum")
        if spectrum is not None:
            spectrum = spectrum.to(device)
        label = batch["label"].to(device)
        dsp = batch.get("dsp")
        if dsp is not None:
            dsp = dsp.to(device)

        logits = model(spectrum, dsp)
        loss = criterion(logits, label)

        total_loss += loss.item() * label.size(0)
        preds = logits.argmax(1)
        correct += (preds == label).sum().item()
        total += label.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(label.cpu().numpy())

    return (
        total_loss / total,
        correct / total,
        np.array(all_preds),
        np.array(all_labels),
    )


# ─── Plotting ─────────────────────────────────────────────────────────────────


def plot_training_curves(history: dict, config_name: str, fold: str, plot_dir: Path):
    """Plot train/test loss and accuracy curves for a single fold."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    epochs = history["epochs"]

    # loss
    ax1.plot(epochs, history["train_loss"], "b-", label="Train", linewidth=1.5)
    ax1.plot(epochs, history["test_loss"], "r-", label="Test", linewidth=1.5)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"Loss — {config_name} (fold {fold})")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # accuracy
    ax2.plot(epochs, history["train_acc"], "b-", label="Train", linewidth=1.5)
    ax2.plot(epochs, history["test_acc"], "r-", label="Test", linewidth=1.5)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title(f"Accuracy — {config_name} (fold {fold})")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)

    plt.tight_layout()
    path = plot_dir / f"curves_{config_name}_fold{fold}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_confusion_matrix(
    preds, labels, class_names, config_name: str, fold: str, plot_dir: Path
):
    """Plot confusion matrix for a single fold."""
    n = len(class_names)
    cm = np.zeros((n, n), dtype=int)
    for p, l in zip(preds, labels):
        cm[l, p] += 1

    # normalize by row (percentage correct per true class)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    short_names = [name[:10] for name in class_names]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(short_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion — {config_name} (fold {fold})")

    for i in range(n):
        for j in range(n):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(
                j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7, color=color
            )

    plt.tight_layout()
    path = plot_dir / f"confusion_{config_name}_fold{fold}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_ablation_summary(all_results: list, plot_dir: Path):
    """Bar chart comparing all configurations."""
    fig, ax = plt.subplots(figsize=(8, 5))

    names = [r["config"] for r in all_results]
    means = [r["mean_accuracy"] * 100 for r in all_results]
    stds = [r["std_accuracy"] * 100 for r in all_results]

    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]
    bars = ax.bar(
        range(len(names)),
        means,
        yerr=stds,
        capsize=5,
        color=colors[: len(names)],
        edgecolor="black",
        linewidth=0.5,
    )

    for bar, m, s in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + s + 1,
            f"{m:.1f}%",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=10)
    ax.set_ylabel("Mean Accuracy (%)")
    ax.set_title("Ablation Study — Leave-One-Sample-Out CV")
    ax.set_ylim(0, 100)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = plot_dir / "ablation_summary.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved ablation chart: {path}")


def plot_fold_comparison(all_results: list, plot_dir: Path):
    """Grouped bar chart showing per-fold accuracy for each config."""
    fig, ax = plt.subplots(figsize=(9, 5))

    n_configs = len(all_results)
    x = np.arange(len(SAMPLES))
    width = 0.8 / n_configs
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]

    for i, r in enumerate(all_results):
        fold_accs = [r["folds"][s] * 100 for s in SAMPLES]
        offset = (i - n_configs / 2 + 0.5) * width
        ax.bar(
            x + offset,
            fold_accs,
            width,
            label=r["config"],
            color=colors[i % len(colors)],
            edgecolor="black",
            linewidth=0.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"Sample {s}" for s in SAMPLES], fontsize=10)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Per-Fold Accuracy Comparison")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = plot_dir / "fold_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fold comparison: {path}")


# ─── Cross-validation ────────────────────────────────────────────────────────


def run_cross_validation(
    data_root: str,
    fft_mode: str,
    use_dsp: bool,
    use_cnn: bool = True,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-4,  # changed from 1e-4
    fft_size: int = 200,
    device: str = "cpu",
    num_workers: int = 0,
    plot_dir: Path = None,
    dsp_cache_path: str = None,
    color_mode: str = "grayscale",
) -> dict:
    """Run leave-one-sample-out 4-fold cross-validation."""
    if not use_cnn:
        config_name = "dsponly"
    elif use_dsp:
        config_name = f"{fft_mode}_dsp"
    else:
        config_name = f"{fft_mode}_nodsp"

    if plot_dir is None:
        plot_dir = Path("plots") / f"{config_name}_{color_mode}_{epochs}ep"
    plot_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 60}")
    print(f"Config: {config_name}")
    print(f"{'=' * 60}")

    fold_results = {}
    class_names = None

    for test_sample in SAMPLES:
        train_samples, test_samples = get_fold_splits(test_sample)
        print(f"\n--- Fold: test on sample {test_sample} ---")

        # build datasets
        train_ds = KTHTIPS2Dataset(
            root=data_root,
            samples=train_samples,
            fft_mode=fft_mode,
            use_dsp=use_dsp,
            fft_size=fft_size,
            dsp_cache_path=dsp_cache_path,
            color_mode=color_mode,
            augment=True,
            compute_spectrum=use_cnn,
        )
        test_ds = KTHTIPS2Dataset(
            root=data_root,
            samples=test_samples,
            fft_mode=fft_mode,
            use_dsp=use_dsp,
            fft_size=fft_size,
            dsp_cache_path=dsp_cache_path,
            color_mode=color_mode,
            augment=False,
            compute_spectrum=use_cnn,
        )

        if class_names is None:
            class_names = train_ds.materials

        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=(device != "cpu"),
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(device != "cpu"),
        )

        # build model
        in_channels = 3 if color_mode == "rgb" else 1
        model = TextureClassifier(
            num_classes=train_ds.num_classes,
            in_channels=in_channels,
            use_cnn=use_cnn,
            use_dsp=use_dsp,
            dsp_dim=train_ds.dsp_dim,
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        # training loop — eval test every 5 epochs to save time
        best_acc = 0.0
        best_state = None
        eval_interval = 5
        history = {
            "epochs": [],
            "train_loss": [],
            "train_acc": [],
            "test_loss": [],
            "test_acc": [],
        }

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, device
            )
            scheduler.step()

            if epoch % eval_interval == 0 or epoch == epochs:
                test_loss, test_acc, _, _ = evaluate(
                    model, test_loader, criterion, device
                )

                history["epochs"].append(epoch)
                history["train_loss"].append(train_loss)
                history["train_acc"].append(train_acc)
                history["test_loss"].append(test_loss)
                history["test_acc"].append(test_acc)

                print(
                    f"  Epoch {epoch:3d}  train_loss={train_loss:.4f}  "
                    f"train_acc={train_acc:.3f}  test_acc={test_acc:.3f}"
                )

                if test_acc > best_acc:
                    best_acc = test_acc
                    best_state = {
                        k: v.cpu().clone() for k, v in model.state_dict().items()
                    }

        # final eval with best model
        if best_state is not None:
            model.load_state_dict(best_state)
        test_loss, test_acc, preds, labels = evaluate(
            model, test_loader, criterion, device
        )
        print(f"  Best test accuracy: {test_acc:.4f}")

        # save plots for this fold
        plot_training_curves(history, config_name, test_sample, plot_dir)
        plot_confusion_matrix(
            preds, labels, class_names, config_name, test_sample, plot_dir
        )

        fold_results[test_sample] = {
            "accuracy": test_acc,
            "preds": preds.tolist(),
            "labels": labels.tolist(),
        }

    # summarize
    accs = [fold_results[s]["accuracy"] for s in SAMPLES]
    mean_acc = np.mean(accs)
    std_acc = np.std(accs)
    print(f"\n{config_name} => Mean accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    print(
        f"  Per-fold: "
        + "  ".join(f"{s}={fold_results[s]['accuracy']:.3f}" for s in SAMPLES)
    )

    return {
        "config": config_name,
        "fft_mode": fft_mode,
        "use_cnn": use_cnn,
        "use_dsp": use_dsp,
        "mean_accuracy": float(mean_acc),
        "std_accuracy": float(std_acc),
        "folds": {s: fold_results[s]["accuracy"] for s in SAMPLES},
    }


# ─── Ablation Study ─────────────────────────────────────────────────────────


def run_ablation(
    data_root,
    epochs,
    batch_size,
    lr,
    fft_size,
    device,
    num_workers,
    dsp_cache_path=None,
    color_mode="grayscale",
):
    """Run the full ablation: {cartesian, logpolar} × {dsp, nodsp}, plus DSP-only."""
    plot_dir = Path("plots") / f"ablation_{color_mode}_{epochs}ep"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # (fft_mode, use_cnn, use_dsp)
    configs = [
        ("cartesian", True, False),
        ("cartesian", True, True),
        ("logpolar", True, False),
        ("logpolar", True, True),
        ("none", False, True),  # DSP-only baseline (no CNN, no FFT)
    ]

    all_results = []
    for fft_mode, use_cnn, use_dsp in configs:
        result = run_cross_validation(
            data_root=data_root,
            fft_mode=fft_mode,
            use_cnn=use_cnn,
            use_dsp=use_dsp,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            fft_size=fft_size,
            device=device,
            num_workers=num_workers,
            plot_dir=plot_dir,
            dsp_cache_path=dsp_cache_path,
            color_mode=color_mode,
        )
        all_results.append(result)

    # print summary table
    print("\n" + "=" * 60)
    print("ABLATION RESULTS SUMMARY")
    print("=" * 60)
    print(f"{'Config':<25} {'Mean Acc':>10} {'Std':>10}")
    print("-" * 45)
    for r in all_results:
        print(
            f"{r['config']:<25} {r['mean_accuracy']:>10.4f} {r['std_accuracy']:>10.4f}"
        )

    print("\n2×2 Table:")
    print(f"{'':>15} {'No DSP':>12} {'+ DSP':>12}")
    cart = {
        r["use_dsp"]: r["mean_accuracy"]
        for r in all_results
        if r["fft_mode"] == "cartesian"
    }
    lp = {
        r["use_dsp"]: r["mean_accuracy"]
        for r in all_results
        if r["fft_mode"] == "logpolar"
    }
    print(f"{'Cartesian':>15} {cart.get(False, 0):>12.4f} {cart.get(True, 0):>12.4f}")
    print(f"{'Log-Polar':>15} {lp.get(False, 0):>12.4f} {lp.get(True, 0):>12.4f}")

    dsponly = next((r["mean_accuracy"] for r in all_results if not r["use_cnn"]), None)
    if dsponly is not None:
        print(f"{'DSP-only':>15} {dsponly:>25.4f}")

    # save results + plots into the run directory
    out_path = plot_dir / "results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")

    plot_ablation_summary(all_results, plot_dir)
    plot_fold_comparison(all_results, plot_dir)

    return all_results


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Log-Polar FFT Texture Classification")
    parser.add_argument(
        "--data_root", type=str, required=True, help="Path to KTH-TIPS2 root dir"
    )
    parser.add_argument(
        "--fft_mode", type=str, default="cartesian", choices=["cartesian", "logpolar"]
    )
    parser.add_argument(
        "--use_dsp", action="store_true", help="Include 80-dim DSP features"
    )
    parser.add_argument(
        "--dsp_only",
        action="store_true",
        help="Train DSP branch only (no CNN, no FFT)",
    )
    parser.add_argument(
        "--ablation", action="store_true", help="Run full ablation study (+ DSP-only)"
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--fft_size", type=int, default=200)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--dsp_cache",
        type=str,
        default=None,
        help="Path to precomputed dsp_features.json",
    )
    parser.add_argument(
        "--color_mode", type=str, default="grayscale", choices=["grayscale", "rgb"]
    )
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    if args.ablation:
        run_ablation(
            data_root=args.data_root,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            fft_size=args.fft_size,
            device=device,
            num_workers=args.num_workers,
            dsp_cache_path=args.dsp_cache,
            color_mode=args.color_mode,
        )
    else:
        run_cross_validation(
            data_root=args.data_root,
            fft_mode=args.fft_mode,
            use_cnn=not args.dsp_only,
            use_dsp=True if args.dsp_only else args.use_dsp,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            fft_size=args.fft_size,
            device=device,
            num_workers=args.num_workers,
            dsp_cache_path=args.dsp_cache,
            color_mode=args.color_mode,
        )


if __name__ == "__main__":
    main()
