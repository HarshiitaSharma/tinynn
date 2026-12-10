.PHONY: install test notebooks lab
install:   ; pip install -e ".[dev,notebooks]"
test:      ; python -m pytest -q
notebooks: ; cd notebooks && for n in *.ipynb; do jupyter nbconvert --to notebook --execute --inplace $$n; done
lab:       ; jupyter lab notebooks
