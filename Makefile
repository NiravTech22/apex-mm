PY ?= .venv/bin/python
MODEL ?= artifacts/reproduction
STUDY ?= experiments/reproduction
.PHONY: test train study dashboard benchmark lint
test:
	$(PY) -m pytest -q --disable-plugin-autoload
train:
	$(PY) -m apex_mm.training.train $(MODEL)
study:
	$(PY) -m apex_mm.training.experiments $(STUDY) --reference $(MODEL)
dashboard:
	$(PY) -m streamlit run src/apex_mm/dashboard/app.py
benchmark:
	$(PY) scripts/benchmark.py --output artifacts/benchmark.json
lint:
	$(PY) -m ruff check src tests scripts

.PHONY: accounts
accounts:
	$(PY) -m streamlit run src/apex_mm/dashboard/accounts.py --server.address=127.0.0.1 --server.port=8502 --browser.gatherUsageStats=false --server.headless=true
