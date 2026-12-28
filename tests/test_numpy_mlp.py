import numpy as np

from fmnist.numpy_mlp import MLP, cross_entropy, softmax


def test_softmax_is_stable_for_large_inputs():
    p = softmax(np.array([[1000.0, 1001.0, 999.0]]))
    assert np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(), 1.0)


def test_backprop_matches_finite_differences():
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((5, 6)), rng.integers(0, 3, 5)
    model = MLP(sizes=(6, 5, 4, 3), dtype=np.float64)
    h = 1e-6
    for param, grad in zip(model.params, model.gradients(x, y)):
        numeric = np.zeros_like(param)
        for i in np.ndindex(param.shape):
            old = param[i]
            param[i] = old + h
            up = cross_entropy(model.forward(x)[0], y)
            param[i] = old - h
            down = cross_entropy(model.forward(x)[0], y)
            param[i] = old
            numeric[i] = (up - down) / (2 * h)
        np.testing.assert_allclose(grad, numeric, atol=1e-6)
