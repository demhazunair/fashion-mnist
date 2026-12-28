"""Download and load Fashion-MNIST as NumPy arrays."""
import gzip
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

SHA256 = {
    "t10k-images-idx3-ubyte.gz":
        "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz":
        "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
    "train-images-idx3-ubyte.gz":
        "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
    "train-labels-idx1-ubyte.gz":
        "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
}


def verify(path):
    """Raise if a downloaded file is not byte-for-byte the expected one."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[path.name]:
        raise ValueError(f"Checksum mismatch for {path}. Delete it and run again.")


def _read(name, offset):
    path = DATA_DIR / name
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(BASE_URL + name, tmp)
        tmp.replace(path)
    verify(path)
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), np.uint8, offset=offset)


def _split(prefix):
    x = _read(f"{prefix}-images-idx3-ubyte.gz", 16).reshape(-1, 784)
    y = _read(f"{prefix}-labels-idx1-ubyte.gz", 8)
    return x.astype(np.float32) / 255.0, y.astype(np.int64)


def load(seed=42, val_size=10_000):
    """Return (train, val, test), each an (images, labels) pair. Pixels are in [0, 1]."""
    x, y = _split("train")
    order = np.random.default_rng(seed).permutation(len(x))
    val, train = order[:val_size], order[val_size:]
    return (x[train], y[train]), (x[val], y[val]), _split("t10k")
