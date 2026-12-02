import numpy as np


def accuracy(model, X, y):
    return float(np.mean(model.predict(X).argmax(axis=1) == y))


def fit(model, loss, optimizer, X, y, epochs=100, batch_size=32, X_val=None, y_val=None, metric=None, seed=0, verbose=0):
    """Mini-batch training loop. Returns {'loss': [...], 'val_loss': [...], 'val_metric': [...]}."""
    rng = np.random.default_rng(seed)
    hist = {"loss": [], "val_loss": [], "val_metric": []}
    n = len(X)
    for epoch in range(epochs):
        order = rng.permutation(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            out = model.forward(X[idx], training=True)
            total += loss(out, y[idx]) * len(idx)
            model.backward(loss.backward())
            optimizer.step(model)
        hist["loss"].append(total / n)
        if X_val is not None:
            hist["val_loss"].append(loss(model.predict(X_val), y_val))
            if metric:
                hist["val_metric"].append(metric(model, X_val, y_val))
        if verbose and (epoch + 1) % verbose == 0:
            print(f"epoch {epoch + 1:>4}  loss {hist['loss'][-1]:.4f}" + (f"  val_loss {hist['val_loss'][-1]:.4f}" if hist["val_loss"] else ""))
    return hist
