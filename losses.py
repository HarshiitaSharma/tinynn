import numpy as np


class MSE:
    """Mean squared error over every element. Call it, then call backward()."""

    def __call__(self, pred, target):
        self.diff = pred - target
        return float(np.mean(self.diff ** 2))

    def backward(self):
        return 2.0 * self.diff / self.diff.size


class SoftmaxCrossEntropy:
    """Softmax + cross entropy on raw scores (logits). target = integer class labels."""

    def __call__(self, logits, target):
        z = logits - logits.max(axis=1, keepdims=True)           # shift for numerical stability
        e = np.exp(z)
        self.probs = e / e.sum(axis=1, keepdims=True)
        self.target = np.asarray(target, dtype=int)
        n = len(self.target)
        return float(-np.mean(np.log(self.probs[np.arange(n), self.target] + 1e-12)))

    def backward(self):
        grad = self.probs.copy()
        grad[np.arange(len(self.target)), self.target] -= 1.0
        return grad / len(self.target)
