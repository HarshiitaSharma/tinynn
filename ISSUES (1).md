# Issue ideas for tinynn

Create an issue for each line, solve it on a branch, and close it with `closes #N`.
Every new layer, loss or optimizer needs a test (a gradient check for layers and losses).
**good first issue** = small and self-contained.

## New layers and activations
- Add `LeakyReLU(alpha)` `layer` **good first issue**
- Add `ELU` and `Softplus` activations `layer` **good first issue**
- Add `BatchNorm` (running mean and variance for inference) `layer`
- Add `LayerNorm` `layer`
- Add `Flatten` and `Reshape` `layer` **good first issue**
- Add `Conv1D` for time series (valid padding, stride) `layer`
- Add `MaxPool1D` `layer`
- Add a simple `RNN` layer with backpropagation through time `layer`
- Add an `LSTM` layer `layer`
- Add `GRU` `layer`
- Add `Embedding` for integer inputs `layer`
- Add a self-attention layer `layer`

## Losses and optimizers
- Add `MeanAbsoluteError` and `Huber` losses `loss` **good first issue**
- Add `BinaryCrossEntropy` for sigmoid outputs `loss`
- Add `RMSprop` and `Adagrad` `optim` **good first issue**
- Add `AdamW` (decoupled weight decay) `optim`
- Add Nesterov momentum to `SGD` `optim`
- Add learning-rate schedulers: step decay, cosine, warm-up `optim`
- Add gradient clipping by norm `optim` **good first issue**

## Training and tools
- Early stopping with patience and restoring the best weights `train` **good first issue**
- A callback system (on epoch end) for logging and checkpoints `train`
- A `DataLoader` iterator class with shuffling and drop-last `train`
- Save and load the architecture as JSON so a model can be rebuilt from a file `train`
- K-fold cross validation helper `train`
- Weight initialisation options and a test that shows their effect on the first-epoch loss `train`
- Track gradient norms per layer to spot vanishing and exploding gradients `train`

## Notebooks
- 04: Variational autoencoder on digits (needs a sampling layer and a KL term) `notebook`
- 05: LSTM forecasting of the sensor signal `notebook`
- 06: Glacier-style multivariate anomaly detection: STL decomposition, then an autoencoder on the residuals `notebook`
- Compare tinynn with scikit-learn's `MLPClassifier` on the digits `notebook` **good first issue**
- Visualise hidden-layer activations and learned first-layer weights `notebook` **good first issue**
- Loss landscape plot for a tiny network `notebook`
- Show how label noise affects test accuracy `notebook`
- Add "Open in Colab" badges to every notebook `docs` **good first issue**
- Add `nbstripout` or a pre-commit hook policy for notebooks `chore`

## Quality
- Add type hints and run `mypy` in CI `chore`
- Add `ruff` and a pre-commit config `chore` **good first issue**
- Report test coverage in CI `testing`
- Property-based tests with `hypothesis` for shapes and gradient checks `testing`
- Benchmark against PyTorch on the digits (speed and accuracy) and publish the table in the README `docs`
- Speed up `gradient_check` with vectorised perturbations `perf`
- Add API docs generated from docstrings `docs`
