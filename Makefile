.PHONY: help install lint format test test-backend test-frontend test-unit test-integration run run-backend run-frontend ingest pre-commit pre-commit-install pre-commit-update docker-build docker-up docker-down docker-clean clean

BACKEND_DIR := services/api
FRONTEND_DIR := services/web

help: ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv (Python 3.11) with dev extras + install frontend deps
	uv sync --python 3.11 --extra dev --locked
	cd $(FRONTEND_DIR) && npm ci

lint: ## Lint code
	.venv/bin/ruff check . --fix
	cd $(FRONTEND_DIR) && npm run lint

format: ## Format code
	.venv/bin/ruff format .

test: ## Run unit tests (backend + frontend); integration tests need live services: make test-integration
	@echo "Running backend tests..."
	.venv/bin/python -m pytest tests/unit/ -v --cov=packages --cov=services/api/app
	@echo "Running frontend tests..."
	cd $(FRONTEND_DIR) && npm test

test-backend: ## Run backend unit tests only
	@echo "Running backend tests..."
	.venv/bin/python -m pytest tests/unit/ -v --cov=packages --cov=services/api/app

test-frontend: ## Run frontend tests only
	@echo "Running frontend tests..."
	cd $(FRONTEND_DIR) && npm test

test-unit: ## Run unit tests only
	@echo "Running unit tests..."
	.venv/bin/python -m pytest tests/unit/ -v

test-integration: ## Run integration tests only
	@echo "Running integration tests..."
	.venv/bin/python -m pytest tests/integration/ -v

run: ## Start dev servers
	./scripts/restart-servers.sh

run-backend: ## Start backend only
	cd $(BACKEND_DIR) && ../../.venv/bin/uvicorn app.main:app --reload --port 8000

run-frontend: ## Start frontend only
	cd $(FRONTEND_DIR) && npm run dev

ingest: ## Ingest documents into vector DB (interactive - asks about cleaning)
	@echo "════════════════════════════════════════════════════════════"
	@echo "📚 Document Ingestion Pipeline"
	@echo "════════════════════════════════════════════════════════════"
	@echo ""
	@echo "Do you want to clean the database before ingestion?"
	@echo "  [y] Yes - Start fresh (delete all existing documents)"
	@echo "  [n] No  - Append to existing sources"
	@echo ""
	@read -p "Clean database? [y/N]: " clean_choice; \
	if [ "$$clean_choice" = "y" ] || [ "$$clean_choice" = "Y" ]; then \
		CLEAN_FLAG=""; \
		echo "🧹 Database will be cleaned before ingestion"; \
	else \
		CLEAN_FLAG="--no-clean"; \
		echo "📎 Appending to existing sources"; \
	fi; \
	echo ""; \
	echo "📄 [1/3] Ingesting documents from data/raw/documents/..."; \
	.venv/bin/python -m packages.ingestion.ingest --documents data/raw/documents/ $$CLEAN_FLAG || echo "⚠️  No documents found or ingestion failed"; \
	echo ""; \
	echo "📝 [2/3] Ingesting custom notes from data/raw/notes/..."; \
	.venv/bin/python -m packages.ingestion.ingest --documents data/raw/notes/ --no-clean || echo "⚠️  No notes found or ingestion failed"; \
	echo ""; \
	echo "🌐 [3/3] Ingesting scraped web content from data/processed/scraped/..."; \
	.venv/bin/python -m packages.ingestion.ingest --documents data/processed/scraped/ --no-clean || echo "⚠️  No scraped content found or ingestion failed"; \
	echo ""; \
	echo "✅ Document ingestion complete!"; \
	echo "════════════════════════════════════════════════════════════"

pre-commit: ## Run pre-commit on all files
	.venv/bin/pre-commit run --all-files

pre-commit-install: ## Install pre-commit hooks
	.venv/bin/pre-commit install

pre-commit-update: ## Update pre-commit hooks to latest versions
	.venv/bin/pre-commit autoupdate

docker-build: ## Build Docker images
	docker compose build

docker-up: ## Start Docker containers
	docker compose up -d

docker-down: ## Stop Docker containers
	docker compose down

docker-clean: ## Remove this project's containers, volumes and locally built images
	docker compose down -v --rmi local --remove-orphans

clean: ## Clean build artifacts
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	cd $(FRONTEND_DIR) && rm -rf .next/ 2>/dev/null || true
