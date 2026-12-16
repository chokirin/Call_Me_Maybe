install:
	curl -LsSf https://astral.sh/uv/install.sh | sh
	$$HOME/.local/bin/uv --version
	$$HOME/.local/bin/uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

clean:
	find . -path './.venv' -prune -o -type d \( -name __pycache__ -o -name .mypy_cache -o -name .pytest_cache -o -name .ruff_cache \) -prune -exec rm -rf {} +
	rm -rf data/output/*

lint:
	uv run --no-sync flake8 .
	uv run --no-sync mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run --no-sync flake8 .
	uv run --no-sync mypy . --strict
