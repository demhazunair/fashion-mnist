"""Train the NumPy network and report test accuracy."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, recall_score

from fmnist.data import load
from fmnist.numpy_mlp import MLP, cross_entropy

ROOT = Path(__file__).resolve().parents[1]


def main(epochs=15, batch_size=128):
    (x, y), (x_val, y_val), (x_test, y_test) = load()
    model, rng = MLP(), np.random.default_rng(42)
    best_acc, best = 0.0, None
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            idx = order[start:start + batch_size]
            model.step(model.gradients(x[idx], y[idx]))
        logits, _ = model.forward(x_val)
        acc = (logits.argmax(1) == y_val).mean()
        print(f"epoch {epoch:2d}  val loss {cross_entropy(logits, y_val):.4f}  val acc {acc:.4f}")
        if acc > best_acc:
            best_acc, best = acc, [p.copy() for p in model.params]
    for p, saved in zip(model.params, best):
        p[...] = saved
    pred = model.predict(x_test)
    result = {"parameters": sum(p.size for p in model.params),
              "val_accuracy": float(best_acc),
              "test_accuracy": float((pred == y_test).mean()),
              "f1_macro": float(f1_score(y_test, pred, average="macro")),
              "recall_macro": float(recall_score(y_test, pred, average="macro"))}
    (ROOT / "results" / "numpy.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
