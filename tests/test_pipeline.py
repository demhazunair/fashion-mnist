import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from fmnist import data
from fmnist.torch_mlp import build_model, fgsm, pgd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from predict import preprocess  # noqa: E402


@pytest.mark.parametrize("attack", [fgsm, pgd])
def test_attacks_stay_within_budget_and_pixel_range(attack):
    torch.manual_seed(0)
    model = build_model().eval()
    x, y = torch.rand(8, 784), torch.randint(0, 10, (8,))
    adv = attack(model, x, y, 0.1)
    assert (adv - x).abs().max() <= 0.1 + 1e-6
    assert adv.min() >= 0 and adv.max() <= 1
    assert not torch.equal(adv, x)


@pytest.mark.parametrize("background, item", [(255, 30), (10, 220)])
def test_preprocess_gives_bright_item_on_black(tmp_path, background, item):
    img = Image.new("L", (200, 300), background)
    ImageDraw.Draw(img).rectangle([60, 90, 120, 250], fill=item)
    img.save(tmp_path / "photo.png")
    out = preprocess(tmp_path / "photo.png").reshape(28, 28).numpy()
    assert out[0, 0] == 0 and out[14, 14] > 0.9
    assert np.flatnonzero(out.any(axis=1)).size == 26


def test_preprocess_rejects_blank_photo(tmp_path):
    Image.new("L", (50, 50), 128).save(tmp_path / "blank.png")
    with pytest.raises(ValueError):
        preprocess(tmp_path / "blank.png")


def test_corrupted_download_is_rejected(tmp_path):
    bad = tmp_path / "t10k-labels-idx1-ubyte.gz"
    bad.write_bytes(b"not the dataset")
    with pytest.raises(ValueError):
        data.verify(bad)
