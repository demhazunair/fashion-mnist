"""PyTorch model, training loop and gradient-based attacks."""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_model():
    return nn.Sequential(
        nn.Linear(784, 512), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(256, 10),
    )


def fgsm(model, x, y, eps):
    """Fast Gradient Sign Method: one step of size eps (L-infinity)."""
    x = x.clone().requires_grad_(True)
    grad, = torch.autograd.grad(F.cross_entropy(model(x), y), x)
    return (x + eps * grad.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps, steps=20):
    """Projected gradient descent with a random start, a stronger attack than FGSM."""
    adv = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        adv = fgsm(model, adv, y, 2.5 * eps / steps)
        adv = (x + (adv - x).clamp(-eps, eps)).clamp(0, 1)
    return adv


@torch.no_grad()
def robust_accuracy(model, x, y, eps, steps=20, restarts=1):
    """Accuracy when an image counts as correct only if it survives every PGD restart."""
    model.eval()
    correct = torch.ones(len(y), dtype=torch.bool)
    for _ in range(restarts):
        with torch.enable_grad():
            adv = pgd(model, x, y, eps, steps)
        correct &= model(adv).argmax(1) == y
    return correct.float().mean().item()


@torch.no_grad()
def accuracy(model, x, y):
    model.eval()
    return (model(x).argmax(1) == y).float().mean().item()


def fit(model, train, val, epochs, adv_eps=0.0, lr=1e-3, batch_size=128):
    """Train and keep the best epoch by validation accuracy.

    With adv_eps > 0, each batch is half clean and half FGSM examples, and the
    best epoch is chosen on the mean of clean and FGSM validation accuracy.
    """
    (x, y), (x_val, y_val) = train, val
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_score, best_state, history = -1.0, None, []
    for epoch in range(1, epochs + 1):
        total = 0.0
        for idx in torch.randperm(len(x)).split(batch_size):
            xb, yb = x[idx], y[idx]
            if adv_eps:
                model.eval()  # craft the attack without dropout noise
                xb = torch.cat([xb, fgsm(model, xb, yb, adv_eps)])
                yb = torch.cat([yb, yb])
            model.train()
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        score = acc = accuracy(model, x_val, y_val)
        if adv_eps:
            score = (acc + accuracy(model, fgsm(model, x_val, y_val, adv_eps), y_val)) / 2
        history.append({"train_loss": total / len(x), "val_acc": acc})
        print(f"epoch {epoch:2d}  loss {total / len(x):.4f}  val acc {acc:.4f}")
        if score > best_score:
            best_score, best_state = score, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return history
