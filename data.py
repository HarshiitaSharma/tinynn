"""Small datasets and helpers so the notebooks need no downloads."""
import numpy as np


def make_xor(n=200, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, (n, 2)).astype(float)
    y = (X[:, 0] != X[:, 1]).astype(int)
    return X + rng.normal(0, noise, X.shape), y


def make_spirals(n_per_class=100, classes=3, noise=0.2, seed=0):
    rng = np.random.default_rng(seed)
    X, y = np.zeros((n_per_class * classes, 2)), np.zeros(n_per_class * classes, dtype=int)
    for c in range(classes):
        ix = slice(c * n_per_class, (c + 1) * n_per_class)
        r = np.linspace(0.0, 1.0, n_per_class)
        t = np.linspace(c * 4, (c + 1) * 4, n_per_class) + rng.normal(0, noise, n_per_class)
        X[ix] = np.c_[r * np.sin(t), r * np.cos(t)]
        y[ix] = c
    return X, y


def train_test_split(X, y, test_size=0.2, seed=0):
    idx = np.random.default_rng(seed).permutation(len(X))
    cut = int(len(X) * (1 - test_size))
    return X[idx[:cut]], X[idx[cut:]], y[idx[:cut]], y[idx[cut:]]


class Standardizer:
    """Fit on the training set only, then apply to train and test."""

    def fit(self, X):
        self.mean, self.std = X.mean(axis=0), X.std(axis=0) + 1e-8
        return self

    def transform(self, X):
        return (X - self.mean) / self.std


def confusion_matrix(y_true, y_pred, k):
    m = np.zeros((k, k), dtype=int)
    np.add.at(m, (y_true, y_pred), 1)
    return m
