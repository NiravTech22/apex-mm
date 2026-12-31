ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python.exe
else
PY ?= .venv/bin/python
endif
MODEL ?= artifacts/reproduction
STUDY ?= experiments/reproduction
JOBS ?= 4
GATE_OUTPUT ?= artifacts/gate/test-gate.txt
.PHONY: test test-gate train study dashboard dashboard-mm demo benchmark lint
# `test` uses the quick Hypothesis profile; `test-gate` runs the full 10,000 examples
# and saves its console output as evidence.
test:
ifeq ($(OS),Windows_NT)
	$(PY) scripts/run_tests.py --jobs $(JOBS)
else
	env -u PYTHONPATH -u AMENT_PREFIX_PATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PY) scripts/run_tests.py --jobs $(JOBS)
endif
test-gate:
ifeq ($(OS),Windows_NT)
	$(PY) scripts/run_tests.py --gate --jobs $(JOBS) --output $(GATE_OUTPUT)
else
	env -u PYTHONPATH -u AMENT_PREFIX_PATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $(PY) scripts/run_tests.py --gate --jobs $(JOBS) --output $(GATE_OUTPUT)
endif
train:
	$(PY) -m apex_mm.training.train $(MODEL)
study:
	$(PY) -m apex_mm.training.experiments $(STUDY) --reference $(MODEL)
dashboard:
	$(PY) -m streamlit run src/apex_mm/dashboard/kalshi.py --server.address=127.0.0.1
dashboard-mm:
	$(PY) -m streamlit run src/apex_mm/dashboard/app.py
demo:
	$(PY) -m apex_mm.cli kalshi demo
benchmark:
	$(PY) scripts/benchmark.py --output artifacts/benchmark.json
lint:
	$(PY) -m ruff check src tests scripts

.PHONY: accounts
accounts:
	$(PY) -m streamlit run src/apex_mm/dashboard/accounts.py --server.address=127.0.0.1 --server.port=8502 --browser.gatherUsageStats=false --server.headless=true
