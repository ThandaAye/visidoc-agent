.PHONY: help setup install clean docker-up docker-down index query interactive test

help:
	@echo "Document Agent - Available Commands"
	@echo "===================================="
	@echo "make setup          - Setup the project environment"
	@echo "make install        - Install Python dependencies"
	@echo "make clean          - Clean up generated files"
	@echo "make docker-up      - Start Qdrant Docker container"
	@echo "make docker-down    - Stop Qdrant Docker container"
	@echo "make index          - Index documents from pdf_data/"
	@echo "make query Q=<text> - Query the document agent"
	@echo "make interactive    - Start interactive mode"
	@echo "make test           - Run tests"
	@echo "make logs           - Show Docker logs"

setup:
	@echo "Setting up project environment..."
	@bash setup.sh

install:
	@echo "Installing dependencies..."
	@pip install -r requirements.txt

clean:
	@echo "Cleaning up..."
	@rm -rf __pycache__ .pytest_cache .mypy_cache
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete
	@echo "Cleanup complete"

docker-up:
	@echo "Starting Qdrant container..."
	@docker-compose up -d
	@echo "Qdrant started. Dashboard: http://localhost:6333/dashboard"

docker-down:
	@echo "Stopping Qdrant container..."
	@docker-compose down

docker-logs:
	@docker-compose logs -f qdrant

index:
	@echo "Indexing documents..."
	@python main.py --index

query:
	@python main.py --query "$(Q)"

interactive:
	@python main.py --interactive

test:
	@echo "Running tests..."
	@python -m pytest tests/ -v

venv:
	@python3 -m venv venv
	@echo "Virtual environment created. Activate with: source venv/bin/activate"

format:
	@echo "Formatting code..."
	@black *.py
	@isort *.py

lint:
	@echo "Linting code..."
	@pylint *.py

docs:
	@echo "Documentation available in README.md"
	@open README.md

info:
	@echo "Project Information"
	@echo "===================="
	@python -c "import torch; print(f'PyTorch Version: {torch.__version__}')"
	@python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}')"
	@python -c "import torch; print(f'MPS Available: {torch.backends.mps.is_available()}')"
