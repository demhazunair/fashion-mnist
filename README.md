# Fashion-MNIST from NumPy backprop to adversarial attacks:

A fully connected classifier for clothing images, built twice (by hand in NumPy, then in PyTorch) and then attacked. The question behind the last part: a model can score well on clean test data, but how much does that survive someone deliberately perturbing the input?

## Results:

Test set of 10,000 images. In each run the best epoch is picked on a 10,000-image validation split. PyTorch rows are the mean ± standard deviation over 3 random seeds; the NumPy row is a single run.

| Model | Parameters | Accuracy | Macro F1 | Macro recall |
|---|---|---|---|---|
| NumPy, 784-256-128-10 | 235,146 | 88.5% | 88.5% | 88.5% |
| PyTorch, 784-512-256-10 with dropout | 535,818 | 88.9 ± 0.2% | 88.9 ± 0.2% | 88.9 ± 0.2% |
| Same, adversarially trained | 535,818 | 86.7 ± 0.4% | 86.3 ± 0.6% | 86.7 ± 0.4% |

![Training curves](results/training_curves.png)

![Confusion matrix](results/confusion_matrix.png)

Most errors are between upper-body garments (matrix and figures from seed 42). Shirt and T-shirt/top are confused 202 times, and Pullover and Coat 195 times. These share a silhouette at 28×28. A likely reason the model struggles is that a fully connected network has no built-in notion of neighbouring pixels, which makes small details such as collars harder to learn. Per-class precision and recall are in [`results/`](results/).

## Adversarial robustness:

Each attack may change every pixel by at most ε = 0.1 (pixel range 0 to 1). The attacker has full access to the model's weights.

| Test accuracy | Clean | FGSM | PGD, 20 steps | PGD, 50 steps × 5 restarts |
|---|---|---|---|---|
| Standard training | 88.9% | 12.3% | 4.0% | 3.5% |
| Adversarial training (FGSM) | 86.7% | 76.3% | 36.3% | 34.5% |

![Adversarial examples](results/adversarial_examples.png)

![Accuracy against perturbation size](results/robustness.png)

What this shows:

- Clean accuracy says little about robustness. The standard model drops from 88.9% to 12.3% with a single gradient step.
- Adversarial training helps, at a cost of about 2 points of clean accuracy.
- Testing only against the attack used in training is misleading. The hardened model looks strong against FGSM (76.3%) but much weaker against iterative PGD (34.5%).

## Run it:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                             # gradient check, attack bounds, preprocessing, data integrity
python scripts/train_numpy.py
python scripts/train_torch.py      # 6 training runs; regenerates results/ and saves models/
python scripts/predict.py photo.jpg
```

Tested on Python 3.13. The dataset downloads on first use and is checked against SHA-256 hashes. No GPU is needed; the PyTorch script takes roughly 10 minutes on two CPU cores. Exact figures can vary slightly between machines and library versions.

## Layout:

```
fmnist/     data loading, NumPy network, PyTorch model and attacks
scripts/    training and prediction entry points
tests/      unit tests, also run by GitHub Actions
results/    metrics and figures
```

## Limitations:

- Three seeds give only a rough idea of run-to-run variation, and they all share one train/validation split.
- PGD is an empirical attack, not a proof. A stronger attack could lower the numbers further.
- Only white-box attacks are tested.
- `predict.py` expects one item on a plain, contrasting background. Real photos differ from the dataset in lighting, angle and texture, so expect mistakes.

## Credits:

Data: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research.

## License:

[MIT](LICENSE)
