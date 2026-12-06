import numpy as np


def gradient_check(model, loss, X, y, eps=1e-6):
    """Compare backprop gradients with numerical (finite difference) gradients.
    Returns the largest relative error over all parameters. Below about 1e-5 means backprop is correct."""
    loss(model.forward(X, training=False), y)
    model.backward(loss.backward())
    worst = 0.0
    for layer in model.layers:
        for name, p in layer.params.items():
            analytic = layer.grads[name].copy()
            numeric = np.zeros_like(p)
            it = np.nditer(p, flags=["multi_index"])
            for _ in it:
                i = it.multi_index
                old = p[i]
                p[i] = old + eps; up = loss(model.forward(X, training=False), y)
                p[i] = old - eps; down = loss(model.forward(X, training=False), y)
                p[i] = old
                numeric[i] = (up - down) / (2 * eps)
            denom = np.maximum(np.abs(analytic) + np.abs(numeric), 1e-8)
            worst = max(worst, float(np.max(np.abs(analytic - numeric) / denom)))
    return worst
