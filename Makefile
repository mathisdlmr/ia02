.PHONY: install test lint typecheck play selfplay bench docker-build docker-run clean

VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

$(VENV)/bin/activate: pyproject.toml
	python3 -m venv $(VENV)
	$(PIP) install --quiet --upgrade pip
	$(PIP) install --quiet -e ".[dev]"
	touch $(VENV)/bin/activate

install: $(VENV)/bin/activate

test: install
	$(PYTHON) -m pytest -q

typecheck: install
	$(PYTHON) -m mypy src

lint: typecheck

play: install
	$(PYTHON) -m ia02.cli play --n 5 --k 4 --opponent mcts --time-budget 2.0

selfplay: install
	$(PYTHON) -m ia02.cli selfplay --n 5 --k 4 --time-budget 1.0

bench: install
	$(PYTHON) benchmarks/benchmark.py

docker-build:
	docker build -t ia02-morpion .

docker-run: docker-build
	docker run -it --rm ia02-morpion

clean:
	rm -rf $(VENV) .mypy_cache .pytest_cache build dist src/*.egg-info
	find . -name "__pycache__" -type d -exec rm -rf {} +
