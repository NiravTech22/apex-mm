ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python.exe
else
PY ?= .venv/bin/python
endif
MODEL ?= artifacts/reproduction
STUDY ?= experiments/reproduction
.PHONY: test train study dashboard benchmark lint
test:
ifeq ($(OS),Windows_NT)
	$(PY) scripts/run_tests.py
else
	env -u PYTHONPATH -u AMENT_PREFIX_PATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PY) -m pytest -q
endif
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
