import numpy as np

from tinynn import Adam, Dropout, MSE, SoftmaxCrossEntropy, accuracy, fit, mlp
from tinynn.data import Standardizer, confusion_matrix, make_spirals, make_xor, train_test_split


def test_xor_is_learned():
    X, y = make_xor(400, noise=0.05, seed=0)
    model = mlp([2, 8, 2], activation="tanh", seed=1)
    fit(model, SoftmaxCrossEntropy(), Adam(lr=0.05), X, y, epochs=60, batch_size=32)
    assert accuracy(model, X, y) > 0.97


def test_spirals_generalise():
    X, y = make_spirals(120, 3, noise=0.15, seed=0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, 0.25, seed=0)
    model = mlp([2, 64, 64, 3], activation="relu", seed=0)
    h = fit(model, SoftmaxCrossEntropy(), Adam(lr=0.01), Xtr, ytr, epochs=150, batch_size=32, X_val=Xte, y_val=yte, metric=accuracy)
    assert h["loss"][-1] < h["loss"][0] / 3
    assert accuracy(model, Xte, yte) > 0.85


def test_same_seed_gives_identical_training():
    X, y = make_xor(100, seed=0)
    runs = []
    for _ in range(2):
        m = mlp([2, 6, 2], activation="tanh", seed=5)
        runs.append(fit(m, SoftmaxCrossEntropy(), Adam(lr=0.05), X, y, epochs=5, seed=9)["loss"])
    assert runs[0] == runs[1]


def test_save_and_load_roundtrip(tmp_path):
    X, y = make_xor(60, seed=0)
    a = mlp([2, 5, 2], activation="tanh", seed=1)
    fit(a, SoftmaxCrossEntropy(), Adam(lr=0.05), X, y, epochs=3)
    a.save(tmp_path / "w.npz")
    b = mlp([2, 5, 2], activation="tanh", seed=99).load(tmp_path / "w.npz")
    np.testing.assert_allclose(a.predict(X), b.predict(X))


def test_dropout_modes():
    d = Dropout(0.5, rng=np.random.default_rng(0))
    x = np.ones((1000, 10))
    np.testing.assert_array_equal(d.forward(x, training=False), x)             # identity at inference
    out = d.forward(x, training=True)
    assert 0.4 < (out == 0).mean() < 0.6 and abs(out.mean() - 1.0) < 0.05      # drops half, keeps the expected value
    np.testing.assert_array_equal(d.backward(np.ones_like(x)) == 0, out == 0)  # same units blocked on the way back


def test_summary_and_parameter_count():
    m = mlp([4, 3, 2])
    assert m.n_params == 4 * 3 + 3 + 3 * 2 + 2
    assert "total parameters: 23" in m.summary()


def test_history_tracks_validation():
    X, y = make_xor(80, seed=0)
    h = fit(mlp([2, 4, 2], "tanh"), SoftmaxCrossEntropy(), Adam(), X, y, epochs=4, X_val=X, y_val=y, metric=accuracy)
    assert len(h["loss"]) == len(h["val_loss"]) == len(h["val_metric"]) == 4


def test_standardizer_uses_training_statistics():
    tr, te = np.array([[0.0], [2.0]]), np.array([[4.0]])
    s = Standardizer().fit(tr)
    assert abs(s.transform(tr).mean()) < 1e-9 and s.transform(te)[0, 0] > 1


def test_confusion_matrix():
    m = confusion_matrix(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 2)
    np.testing.assert_array_equal(m, [[1, 1], [0, 2]])
