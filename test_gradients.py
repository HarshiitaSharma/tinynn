import numpy as np
import pytest

from tinynn import MSE, SoftmaxCrossEntropy, gradient_check, mlp


def regression_data(n=6, d=4, out=3, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d)), rng.normal(size=(n, out))


@pytest.mark.parametrize("act", ["tanh", "sigmoid", "relu"])
def test_mlp_regression_gradients_match_numerical(act):
    X, y = regression_data()
    model = mlp([4, 5, 3], activation=act, seed=1)
    assert gradient_check(model, MSE(), X, y) < 1e-5


def test_deeper_network_with_softmax_cross_entropy():
    rng = np.random.default_rng(2)
    X, y = rng.normal(size=(8, 5)), rng.integers(0, 4, 8)
    model = mlp([5, 7, 6, 4], activation="tanh", seed=3)
    assert gradient_check(model, SoftmaxCrossEntropy(), X, y) < 1e-6


def test_output_activation_gradients():
    X, y = regression_data(out=2)
    model = mlp([4, 5, 2], activation="tanh", out_activation="sigmoid", seed=4)
    assert gradient_check(model, MSE(), X, np.abs(np.tanh(y))) < 1e-6


def test_gradient_check_detects_a_broken_backward_pass():
    X, y = regression_data()
    model = mlp([4, 5, 3], activation="tanh", seed=1)
    model.layers[1].backward = lambda grad: grad * 0.5       # deliberately wrong
    assert gradient_check(model, MSE(), X, y) > 1e-3
