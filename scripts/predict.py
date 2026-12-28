"""Classify your own photo of a clothing item on a plain background."""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from fmnist.data import CLASSES
from fmnist.torch_mlp import build_model

ROOT = Path(__file__).resolve().parents[1]


def preprocess(path):
    """Make a photo resemble Fashion-MNIST: bright item, black background, centred."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("L")
    a = np.asarray(img, dtype=np.float32) / 255.0
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    a = np.abs(a - np.median(border))  # distance from the background shade
    a[a < 0.15] = 0
    ys, xs = np.nonzero(a)
    if len(ys) == 0:
        raise ValueError("No item found. Use a background that contrasts with it.")
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    item = Image.fromarray((a / a.max() * 255).astype(np.uint8))
    scale = 26 / max(item.size)
    item = item.resize([max(1, round(s * scale)) for s in item.size], Image.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    canvas.paste(item, ((28 - item.width) // 2, (28 - item.height) // 2))
    return torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).reshape(1, 784)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--model", default=ROOT / "models" / "standard.pt")
    args = parser.parse_args()
    for path in (args.image, args.model):
        if not Path(path).is_file():
            hint = " Run scripts/train_torch.py first." if path == args.model else ""
            parser.error(f"file not found: {path}.{hint}")
    model = build_model()
    model.load_state_dict(torch.load(args.model, weights_only=True))
    model.eval()
    with torch.no_grad():
        probs = model(preprocess(args.image)).softmax(1)[0]
    for p, name in sorted(zip(probs.tolist(), CLASSES), reverse=True):
        print(f"{name:12s} {p:.3f}")


if __name__ == "__main__":
    main()
