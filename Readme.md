# tinynn 🧠

A tiny neural network library written **from scratch with NumPy**, plus Jupyter notebooks that train it.
No PyTorch, no TensorFlow: every forward pass, every gradient and every optimizer step is code you can read
(about 300 lines in total). Built for learning how deep learning actually works, and designed to be extended.

## What you can do with it
| Notebook | What it shows | Result |
|---|---|---|
| [01 Backprop from scratch](notebooks/01_backprop_from_scratch.ipynb) | The maths of backprop, gradient checking, XOR, spirals | gradient error 8e-8, 97.8% on spirals |
| [02 Digits classifier](notebooks/02_digits_classifier.ipynb) | Dropout, weight decay, confusion matrix, SGD vs momentum vs Adam | 98.7% test accuracy |
| [03 Time-series autoencoder](notebooks/03_timeseries_autoencoder.ipynb) | Anomaly detection on a sensor signal, compared with a z-score baseline | F1 1.00 vs 0.67 |

The notebooks are already executed, so you can read the plots on GitHub without running anything.

## Quick start
```bash
git clone <your repo url> && cd tinynn
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,notebooks]"
python -m pytest -q                                      # 29 tests, about a second
jupyter lab notebooks                                    # open and run the notebooks
```

## The library in 20 lines
```python
from tinynn import mlp, Adam, SoftmaxCrossEntropy, fit, accuracy, gradient_check
from tinynn.data import make_spirals, train_test_split

X, y = make_spirals(120, classes=3)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25)

model = mlp([2, 64, 64, 3], activation="relu")            # 2 inputs -> 64 -> 64 -> 3 classes
fit(model, SoftmaxCrossEntropy(), Adam(lr=0.01), Xtr, ytr, epochs=150)
print(accuracy(model, Xte, yte))
```

## What is inside
| Module | Contents |
|---|---|
| `tinynn/layers.py` | `Dense`, `ReLU`, `Tanh`, `Sigmoid`, `Dropout`, `Sequential`, `mlp()` helper, save and load |
| `tinynn/losses.py` | `MSE`, `SoftmaxCrossEntropy` (numerically stable) |
| `tinynn/optim.py` | `SGD` (momentum, weight decay), `Adam` (bias correction, weight decay) |
| `tinynn/train.py` | `fit()` mini-batch loop with validation history, `accuracy()` |
| `tinynn/gradcheck.py` | Numerical gradient checking, the safety net for every new layer |
| `tinynn/data.py` | XOR and spiral datasets, split, standardizer, confusion matrix |
| `tinynn/timeseries.py` | Synthetic sensor signal, sliding windows, event-level precision and recall |

## How correctness is checked
Backprop is easy to get subtly wrong, so every layer and loss is verified against **finite-difference gradients**
(`tests/test_gradients.py`). The test suite also checks that the checker itself catches a deliberately broken backward pass,
that training is reproducible for a fixed seed, that dropout is the identity at inference, and that the autoencoder pipeline finds injected anomalies.

## Extend it
Add a layer by subclassing `Layer`: write `forward`, `backward`, and put weights in `self.params` and their gradients in `self.grads`.
Then add a gradient check test. See [CONTRIBUTING.md](CONTRIBUTING.md) and [ISSUES.md](ISSUES.md) for 40 ideas
(Conv1D, LSTM, BatchNorm, a VAE notebook, and more).

## Layout
```
tinynn/           the library
tests/            pytest suite (gradients, losses, optimizers, training, time series)
notebooks/        three executed notebooks
.github/workflows/ci.yml   runs the tests and executes every notebook
```
