SRC := src
PYTHON := python3

install:
	@echo "Creating venv and installing dependencies..."
	@uv sync
	@echo "Creation and installation successful!"

run:
	@echo "Running program..."
	@uv run $(PYTHON) -m $(SRC)

debug:
	@echo "Running program with Debug (pdb)..."
	@uv run $(PYTHON) -m pdb -m $(SRC)

clean:
	@echo "Deleting cache files..."
	@find src llm_sdk -type d -name "__pycache__" -exec rm -rf {} +
	@rm -rf .mypy_cache
	@echo "Cache files deleted!"

lint:
	@echo "Checking flake8 and mypy..."
	@uv run $(PYTHON) -m flake8 . --extend-exclude=.venv,llm_sdk
	@uv run $(PYTHON) -m mypy . --warn-return-any --warn-unused-ignores \
	--ignore-missing-imports \
	--disallow-untyped-defs --check-untyped-defs
	
lint-strict:
	@echo "Checking flake8 and mypy with '--strict'..."
	@uv run $(PYTHON) -m flake8 . --extend-exclude=.venv,llm_sdk
	@uv run $(PYTHON) -m mypy . --strict

.PHONY: install run debug clean lint lint-strict
