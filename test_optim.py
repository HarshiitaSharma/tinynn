import numpy as np

from tinynn import MSE, SGD, Adam, Dense, Sequential, fit


def linear_problem():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    w = np.array([[2.0], [-1.0], [0.5]])
    return X, X @ w + 0.3, w


def fresh():
    return Sequential([Dense(3, 1, init="xavier", rng=np.random.default_rng(0))])


def test_sgd_learns_linear_regression():
    X, y, w = linear_problem()
    m = fresh(); fit(m, MSE(), SGD(lr=0.1), X, y, epochs=60, batch_size=20)
    np.testing.assert_allclose(m.layers[0].params["W"], w, atol=0.02)
    assert abs(m.layers[0].params["b"][0] - 0.3) < 0.02


def test_adam_learns_linear_regression():
    X, y, w = linear_problem()
    m = fresh(); fit(m, MSE(), Adam(lr=0.05), X, y, epochs=80, batch_size=20)
    np.testing.assert_allclose(m.layers[0].params["W"], w, atol=0.05)


def test_momentum_is_at_least_as_fast_as_plain_sgd():
    X, y, _ = linear_problem()
    a, b = fresh(), fresh()
    ha = fit(a, MSE(), SGD(lr=0.02), X, y, epochs=10, batch_size=20)
    hb = fit(b, MSE(), SGD(lr=0.02, momentum=0.9), X, y, epochs=10, batch_size=20)
    assert hb["loss"][-1] < ha["loss"][-1]


def test_weight_decay_shrinks_weights():
    X, y, _ = linear_problem()
    plain, decayed = fresh(), fresh()
    fit(plain, MSE(), Adam(lr=0.05), X, y, epochs=60)
    fit(decayed, MSE(), Adam(lr=0.05, weight_decay=0.5), X, y, epochs=60)
    assert np.abs(decayed.layers[0].params["W"]).sum() < np.abs(plain.layers[0].params["W"]).sum()
