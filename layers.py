"""Layers with hand-written forward and backward passes (NumPy only)."""
import numpy as np


class Layer:
    """Base class. Layers with weights keep them in `params` and the matching gradients in `grads`."""

    def __init__(self):
        self.params, self.grads = {}, {}

    def forward(self, x, training=True):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError


class Dense(Layer):
    """Fully connected layer: y = x @ W + b. x has shape (batch, n_in)."""

    def __init__(self, n_in, n_out, init="he", rng=None):
        super().__init__()
        rng = rng or np.random.default_rng()
        scale = np.sqrt(2.0 / n_in) if init == "he" else np.sqrt(2.0 / (n_in + n_out))   # "he" or "xavier"
        self.params = {"W": rng.normal(0.0, scale, (n_in, n_out)), "b": np.zeros(n_out)}

    def forward(self, x, training=True):
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad):
        self.grads = {"W": self.x.T @ grad, "b": grad.sum(axis=0)}
        return grad @ self.params["W"].T


class ReLU(Layer):
    def forward(self, x, training=True):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad):
        return grad * self.mask


class Tanh(Layer):
    def forward(self, x, training=True):
        self.out = np.tanh(x)
        return self.out

    def backward(self, grad):
        return grad * (1.0 - self.out ** 2)


class Sigmoid(Layer):
    def forward(self, x, training=True):
        self.out = 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
        return self.out

    def backward(self, grad):
        return grad * self.out * (1.0 - self.out)


class Dropout(Layer):
    """Inverted dropout: active only while training, so inference needs no rescaling."""

    def __init__(self, p=0.5, rng=None):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError("p must be in [0, 1)")
        self.p, self.rng = p, rng or np.random.default_rng()

    def forward(self, x, training=True):
        if not training or self.p == 0.0:
            self.mask = None
            return x
        self.mask = (self.rng.random(x.shape) >= self.p) / (1.0 - self.p)
        return x * self.mask

    def backward(self, grad):
        return grad if self.mask is None else grad * self.mask


ACTIVATIONS = {"relu": ReLU, "tanh": Tanh, "sigmoid": Sigmoid}


class Sequential:
    def __init__(self, layers):
        self.layers = list(layers)

    def forward(self, x, training=True):
        for layer in self.layers:
            x = layer.forward(x, training)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def predict(self, x):
        return self.forward(x, training=False)

    @property
    def n_params(self):
        return sum(p.size for layer in self.layers for p in layer.params.values())

    def summary(self):
        lines = [f"{type(l).__name__:<9} " + (" ".join(f"{k}{tuple(v.shape)}" for k, v in l.params.items()) or "-") for l in self.layers]
        return "\n".join(lines + [f"total parameters: {self.n_params}"])

    def save(self, path):
        np.savez(path, **{f"{i}.{k}": v for i, l in enumerate(self.layers) for k, v in l.params.items()})

    def load(self, path):
        data = np.load(path)
        for i, layer in enumerate(self.layers):
            for k in layer.params:
                layer.params[k][...] = data[f"{i}.{k}"]
        return self


def mlp(sizes, activation="relu", dropout=0.0, seed=0, out_activation=None):
    """Build a multilayer perceptron, e.g. mlp([64, 32, 10]) = 64 -> 32 -> 10 with ReLU in between."""
    rng = np.random.default_rng(seed)
    act = ACTIVATIONS[activation]
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(Dense(a, b, init="he" if activation == "relu" else "xavier", rng=rng))
        if i < len(sizes) - 2:
            layers.append(act())
            if dropout:
                layers.append(Dropout(dropout, rng=rng))
    if out_activation:
        layers.append(ACTIVATIONS[out_activation]())
    return Sequential(layers)
