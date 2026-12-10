# Contributing

1. Pick an issue (see `ISSUES.md`) and create a branch: `git checkout -b issue-7-leaky-relu`.
2. `pip install -e ".[dev,notebooks]"`
3. Make the change **with a test**, then run `python -m pytest -q`.
4. Open a pull request that says `closes #7`.

## Adding a layer, loss or optimizer
- **Layer**: subclass `Layer`. `forward(x, training=True)` must cache what `backward` needs. `backward(grad)` receives `dL/d(output)`,
  stores weight gradients in `self.grads` (same keys as `self.params`) and returns `dL/d(input)`.
- **Gradient check is mandatory**: add a case to `tests/test_gradients.py`. `gradient_check(model, loss, X, y)` must return less than `1e-5`.
- **Loss**: callable `loss(pred, target) -> float`, and `loss.backward() -> dL/d(pred)`.
- **Optimizer**: `step(model)` loops over `model.layers` and updates `layer.params[name]` in place from `layer.grads[name]`.

## Notebooks
- Keep them runnable top to bottom with `Restart & Run All`, and commit them **executed** so the plots show on GitHub.
- Use fixed seeds. No downloads: use the bundled datasets or the synthetic generators.
- CI executes every notebook, so a notebook that errors fails the build.
