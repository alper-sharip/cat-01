.PHONY: setup test lint format doctor budget urdf

setup:            ## create .venv and install the package with dev tools
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev,mujoco,analysis]"

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check . && .venv/bin/ruff format --check .

format:
	.venv/bin/ruff format . && .venv/bin/ruff check --fix .

doctor:
	.venv/bin/cat01-doctor

budget:
	.venv/bin/cat01-budget

urdf:
	.venv/bin/cat01-urdf
