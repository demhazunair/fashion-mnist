"""Train the PyTorch network (standard and adversarial) and write metrics and figures."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score

from fmnist.data import CLASSES, load
from fmnist.torch_mlp import accuracy, build_model, fgsm, fit, pgd, robust_accuracy

ROOT = Path(__file__).resolve().parents[1]
RESULTS, MODELS = ROOT / "results", ROOT / "models"
EPSILONS = [0.0, 0.02, 0.05, 0.1, 0.15]
SEEDS = [42, 1, 2]  # the first seed is used for the saved models and figures


def save(fig, name):
    fig.tight_layout()
    fig.savefig(RESULTS / name, dpi=130)
    plt.close(fig)


def main(epochs=15, train_eps=0.1):
    MODELS.mkdir(exist_ok=True)
    train, val, test = [(torch.from_numpy(x), torch.from_numpy(y)) for x, y in load()]
    x_test, y_test = test

    models, histories, runs = {}, {}, {}
    for name, eps in [("standard", 0.0), ("adversarial", train_eps)]:
        runs[name] = []
        for seed in SEEDS:
            print(f"--- {name} training, seed {seed} ---")
            torch.manual_seed(seed)
            model = build_model()
            history = fit(model, train, val, epochs, adv_eps=eps)
            model.eval()
            with torch.no_grad():
                pred = model(x_test).argmax(1)
            run = {
                "seed": seed,
                "parameters": sum(p.numel() for p in model.parameters()),
                "accuracy": accuracy(model, x_test, y_test),
                "f1_macro": f1_score(y_test, pred, average="macro"),
                "recall_macro": recall_score(y_test, pred, average="macro"),
            }
            torch.manual_seed(0)
            for attack in (fgsm, pgd):
                run[attack.__name__] = {
                    str(e): accuracy(model, attack(model, x_test, y_test, e) if e else x_test, y_test)
                    for e in EPSILONS}
            run["pgd_strong"] = robust_accuracy(model, x_test, y_test, 0.1, steps=50, restarts=5)
            runs[name].append(run)
            if seed == SEEDS[0]:
                models[name], histories[name] = model, history
                torch.save(model.state_dict(), MODELS / f"{name}.pt")
                (RESULTS / f"report_{name}.txt").write_text(
                    classification_report(y_test, pred, target_names=CLASSES, digits=3))

    (RESULTS / "torch.json").write_text(json.dumps(runs, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, history in histories.items():
        for ax, key in zip(axes, ["train_loss", "val_acc"]):
            ax.plot(range(1, len(history) + 1), [h[key] for h in history], label=name)
    for ax, title in zip(axes, ["Training loss", "Clean validation accuracy"]):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
    save(fig, "training_curves.png")

    for name in runs:
        for key in ("accuracy", "f1_macro", "recall_macro", "pgd_strong"):
            values = [r[key] for r in runs[name]]
            print(f"{name:12s} {key:13s} {np.mean(values):.4f} +/- {np.std(values, ddof=1):.4f}")
        for attack in ("fgsm", "pgd"):
            values = [r[attack]["0.1"] for r in runs[name]]
            print(f"{name:12s} {attack}@0.1      {np.mean(values):.4f} +/- {np.std(values, ddof=1):.4f}")

    model = models["standard"]
    with torch.no_grad():
        pred = model(x_test).argmax(1)
    cm = confusion_matrix(y_test, pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(10), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    save(fig, "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, colour in [("standard", "tab:blue"), ("adversarial", "tab:orange")]:
        for attack, style in [("fgsm", "--"), ("pgd", "-")]:
            ax.plot(EPSILONS, [np.mean([r[attack][str(e)] for r in runs[name]]) for e in EPSILONS], style, marker="o",
                    color=colour, label=f"{name} model, {attack.upper()}")
    ax.set_xlabel("Perturbation size ε (pixels in [0, 1])")
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0, 1)
    ax.legend()
    save(fig, "robustness.png")

    eps = 0.1
    adv = fgsm(model, x_test, y_test, eps)
    with torch.no_grad():
        adv_pred = model(adv).argmax(1)
    fooled = np.flatnonzero((pred == y_test) & (adv_pred != y_test))[:5]
    fig, axes = plt.subplots(2, len(fooled), figsize=(2 * len(fooled), 5.2))
    for col, i in enumerate(fooled):
        for row, (img, label) in enumerate([(x_test[i], pred[i]), (adv[i], adv_pred[i])]):
            axes[row, col].imshow(img.reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            axes[row, col].set_title(CLASSES[label], fontsize=10)
            axes[row, col].axis("off")
    fig.suptitle(f"Top: original. Bottom: after FGSM, ε = {eps}")
    fig.tight_layout(h_pad=2.5)
    fig.savefig(RESULTS / "adversarial_examples.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
