import numpy as np

from tinynn import MSE, SoftmaxCrossEntropy


def test_mse_value_and_gradient():
    loss = MSE()
    pred, target = np.array([[1.0, 2.0]]), np.array([[0.0, 4.0]])
    assert loss(pred, target) == (1 + 4) / 2
    np.testing.assert_allclose(loss.backward(), 2 * (pred - target) / 2)


def test_softmax_is_stable_for_huge_logits():
    loss = SoftmaxCrossEntropy()
    val = loss(np.array([[1000.0, 0.0, -1000.0]]), np.array([0]))
    assert np.isfinite(val) and val < 1e-6
    assert np.isfinite(loss.backward()).all()


def test_probabilities_sum_to_one_and_gradient_rows_sum_to_zero():
    loss = SoftmaxCrossEntropy()
    logits = np.random.default_rng(0).normal(size=(5, 4))
    loss(logits, np.array([0, 1, 2, 3, 0]))
    np.testing.assert_allclose(loss.probs.sum(axis=1), 1.0)
    np.testing.assert_allclose(loss.backward().sum(axis=1), 0.0, atol=1e-12)


def test_uniform_prediction_costs_log_k():
    val = SoftmaxCrossEntropy()(np.zeros((3, 4)), np.array([0, 1, 2]))
    assert abs(val - np.log(4)) < 1e-9
