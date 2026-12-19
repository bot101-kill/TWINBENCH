.PHONY: install test run-all report clean

PYTHON ?= python3

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	PYTHONPATH=src $(PYTHON) -m pytest

run-all:
	PYTHONPATH=src $(PYTHON) -m twinbench run-all

report:
	PYTHONPATH=src $(PYTHON) -m twinbench report

clean:
	rm -rf artifacts/*
