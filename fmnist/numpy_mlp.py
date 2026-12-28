"""A fully connected network with ReLU hidden layers, written in plain NumPy.

Shapes are (batch, features) throughout.
"""
import numpy as np


def relu(z):
    return np.maximum(z, 0)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)  # avoids overflow in exp
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return -log_p[np.arange(len(y)), y].mean()


class MLP:
    def __init__(self, sizes=(784, 256, 128, 10), seed=42, dtype=np.float32):
        rng = np.random.default_rng(seed)
        # He initialisation: variance 2 / fan_in suits ReLU layers.
        self.W = [(rng.standard_normal((i, o)) * np.sqrt(2 / i)).astype(dtype)
                  for i, o in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(o, dtype=dtype) for o in sizes[1:]]
        self.params = self.W + self.b
        self._m = [np.zeros_like(p) for p in self.params]
        self._v = [np.zeros_like(p) for p in self.params]
        self._t = 0

    def forward(self, x):
        """Return logits and the input to every layer (needed for backprop)."""
        inputs = [x]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            inputs.append(relu(inputs[-1] @ W + b))
        return inputs[-1] @ self.W[-1] + self.b[-1], inputs

    def gradients(self, x, y):
        """Mean cross-entropy gradients, ordered like self.params."""
        logits, inputs = self.forward(x)
        delta = softmax(logits)
        delta[np.arange(len(y)), y] -= 1  # d(loss)/d(logits) = p - onehot
        delta /= len(y)

        dW, db = [None] * len(self.W), [None] * len(self.b)
        for layer in reversed(range(len(self.W))):
            dW[layer] = inputs[layer].T @ delta
            db[layer] = delta.sum(axis=0)
            if layer:
                delta = (delta @ self.W[layer].T) * (inputs[layer] > 0)
        return dW + db

    def step(self, grads, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        """One Adam update, in place."""
        self._t += 1
        for p, g, m, v in zip(self.params, grads, self._m, self._v):
            m *= beta1
            m += (1 - beta1) * g
            v *= beta2
            v += (1 - beta2) * g * g
            m_hat = m / (1 - beta1 ** self._t)
            v_hat = v / (1 - beta2 ** self._t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict(self, x):
        return self.forward(x)[0].argmax(axis=1)
