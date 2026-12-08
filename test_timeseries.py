import numpy as np

from tinynn import Adam, MSE, fit, mlp
from tinynn.timeseries import evaluate_events, make_signal, point_scores, sliding_windows, to_events


def test_signal_is_deterministic_and_anomalies_are_placed():
    a, ta = make_signal(1000, n_anomalies=5, seed=3)
    b, tb = make_signal(1000, n_anomalies=5, seed=3)
    np.testing.assert_array_equal(a, b); np.testing.assert_array_equal(ta, tb)
    assert len(ta) == 5 and ta.min() > 0 and ta.max() < 1000
    clean, none = make_signal(1000, n_anomalies=0, seed=3)
    assert len(none) == 0 and np.abs(a - clean).max() > 1.5


def test_sliding_windows_shape_and_content():
    x = np.arange(10.0)
    W, idx = sliding_windows(x, 4, stride=2)
    assert W.shape == (4, 4) and list(idx) == [0, 2, 4, 6]
    np.testing.assert_array_equal(W[1], [2, 3, 4, 5])


def test_point_scores_take_the_max_over_covering_windows():
    s = point_scores(np.array([1.0, 5.0]), np.array([0, 2]), width=3, n=6)
    np.testing.assert_array_equal(s, [1, 1, 5, 5, 5, 0])


def test_to_events_groups_nearby_points():
    assert to_events([10, 11, 12, 30, 31, 50]) == [[10, 12], [30, 31], [50, 50]]
    assert to_events([]) == []


def test_evaluate_events():
    assert evaluate_events([10, 11, 50], np.array([10, 50]))["f1"] == 1.0
    r = evaluate_events([200], np.array([10, 50]))
    assert r["precision"] == 0.0 and r["recall"] == 0.0 and r["f1"] == 0.0
    assert evaluate_events([], np.array([]))["recall"] == 1.0


def test_autoencoder_finds_injected_anomalies():
    W = 48
    train, _ = make_signal(2400, seed=1)
    test, truth = make_signal(2400, seed=2, n_anomalies=8)
    mu, sd = train.mean(), train.std()
    Xtr, _ = sliding_windows((train - mu) / sd, W)
    Xte, starts = sliding_windows((test - mu) / sd, W)
    ae = mlp([W, 24, 8, 24, W], activation="tanh", seed=0)
    fit(ae, MSE(), Adam(lr=3e-3), Xtr, Xtr, epochs=40, batch_size=64, seed=0)
    err = lambda X: ((ae.predict(X) - X) ** 2).mean(axis=1)
    thr = err(Xtr).mean() + 4 * err(Xtr).std()
    flagged = np.where(point_scores(err(Xte), starts, W, len(test)) > thr)[0]
    r = evaluate_events(flagged, truth)
    assert r["recall"] >= 0.85 and r["precision"] >= 0.8
