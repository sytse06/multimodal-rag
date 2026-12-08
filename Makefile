.PHONY: help install test test-integration quality quality-fix clean pre-commit ingest ingest-report ollama-up sync-reembed sync-preflight sync-inventory sync-preview sync-plan sync-apply sync-convert sync-videos sync-split-videos sync-describe-videos promote-plan promote promote-rollback rehearsal-up rehearsal-seed rehearsal-down weaviate-compat sync-gate sources-pull sources-push sources-diff snapshot-export snapshot-backup snapshot-restore snapshot-bootstrap-cloud purge purge-source purge-video purge-web dev git-status docker-up docker-down deploy release

SHELL := /bin/bash

# Prevent a VIRTUAL_ENV inherited from the calling shell from overriding uv's
# own project environment resolution, which always targets the bare .venv.
unexport VIRTUAL_ENV

RED := \033[0;31m
GREEN := \033[0;32m
YELLOW := \033[1;33m
BLUE := \033[0;34m
PURPLE := \033[0;35m
CYAN := \033[0;36m
NC := \033[0m

help:
	@echo "Multimodal RAG - Support Knowledge Base"
	@echo "========================================"
	@echo ""
	@echo "Development:"
	@echo "  make install      - Install dependencies"
	@echo "  make test             - Run test suite with coverage (no network)"
	@echo "  make test-integration - Run integration tests (requires network)"
	@echo "  make quality      - Code quality checks (ruff, mypy)"
	@echo "  make quality-fix  - Auto-fix linting issues"
	@echo "  make clean        - Clean build artifacts"
	@echo "  make pre-commit   - Full pre-commit validation"
	@echo ""
	@echo "Environment:"
	@echo "  make dev          - Configure development environment"
	@echo ""
	@echo "Infrastructure:"
	@echo "  make docker-up    - Start Weaviate (Docker)"
	@echo "  make docker-down  - Stop Weaviate (Docker)"
	@echo ""
	@echo "Data Pipeline:"
	@echo "  make ingest                 - Run ingestion pipeline (YouTube + web)"
	@echo "  make ingest-report          - Summarise failures from latest ingest log"
	@echo "  make purge                  - Delete Weaviate collection (irreversible)"
	@echo "  make purge-source URL=...   - Delete chunks for one source URL"
	@echo "  make purge-video            - Delete all video chunks"
	@echo "  make purge-web              - Delete all web chunks"
	@echo "  make ollama-up             - Start the pinned embedding Ollama on :11435 and pull the model"
	@echo "  make sync-reembed          - Recompute every local vector with the pinned runtime (DRY=1)"
	@echo "  make sync-preflight        - Read-only readiness report (LOCAL_ONLY=1 skips cloud)"
	@echo "  make sync-inventory        - Read-only: what changed upstream since the ledger (VERIFY=1, INIT=1)"
	@echo "  make sync-preview          - Read-only: fetch changed pages and show the chunk difference"
	@echo "  make sync-plan             - Build and keep a hashed sync plan (FROM_RUN=, NO_UPLOAD=1)"
	@echo "  make sync-apply RUN=runs/<id> - Apply a reviewed plan to LOCAL (YES=1, ACCEPT_REVIEW=1,"
	@echo "                                   CONFIRM_REMOVALS='<urls>', CONFIRM_SOURCE='<hosts>')"
	@echo "  make sync-convert          - Give stored chunks their identity fields, LOCAL, metadata only (DRY=1)"
	@echo "  make sync-videos           - Ingest only registry videos with no stored chunks, LOCAL (DRY=1, ROLLBACK=runs/<id>)"
	@echo "  make sync-split-videos     - Cut the old hybrid video chunks down to their narration (local; DRY=1)"
	@echo "  make sync-describe-videos  - Add on-screen descriptions to stored video windows (local; DRY=1, VIDEO=<id>, ROLLBACK=runs/<id>)"
	@echo "  make promote-plan [TARGET=hosted|rehearsal] - Read-only plan to copy local to the target"
	@echo "  make promote RUN=runs/<id> [CANARY_ONLY=1] - Write that plan to its target (asks first)"
	@echo "  make promote-rollback SNAPSHOT_DIR=<dir> TARGET=<t> - Put the target back as a snapshot had it"
	@echo "  make rehearsal-up | rehearsal-seed SNAPSHOT_DIR=<dir> | rehearsal-down - Practice copy of hosted"
	@echo "  make weaviate-compat VERSION=<x> - Test our code on a Weaviate version in a throwaway server (CLIENT=, SNAPSHOT_DIR=, UPGRADE=1)"
	@echo "  make sync-gate             - Retrieval gate: hosted (before) against local (after)"
	@echo "  make sources-pull          - Fetch the source registry from the state bucket (FORCE=1)"
	@echo "  make sources-push          - Publish edits to the registry (INIT=1 for the first push)"
	@echo "  make sources-diff          - Show how the local registry differs from the bucket's"
	@echo "  make snapshot-export       - Export the fixed collection outside Git"
	@echo "  make snapshot-backup       - Export the collection and upload it to the state bucket"
	@echo "  make snapshot-restore      - Restore a snapshot into local Weaviate"
	@echo "  make snapshot-bootstrap-cloud - Restore a snapshot into hosted Weaviate"
	@echo ""
	@echo "Application:"
	@echo "  make run          - Start Gradio chat interface"
	@echo ""
	@echo "Deployment:"
	@echo "  make deploy       - Build and deploy to Cloud Run (see docs/gcp-deployment.txt)"
	@echo "  make release VERSION=x.y.z - Bump, commit, tag and push a release (the /release skill runs the full routine)"
	@echo ""
	@echo "Git:"
	@echo "  make git-status   - Show git overview"

install:
	@echo -e "$(BLUE)📦 Installing dependencies...$(NC)"
	@uv sync
	@echo -e "$(GREEN)✅ Dependencies installed$(NC)"

test:
	@echo -e "$(BLUE)🧪 Running test suite...$(NC)"
	@uv run pytest tests/ -v --cov=src/multimodal_rag -m "not integration"
	@echo -e "$(GREEN)✅ Tests complete$(NC)"

test-integration:
	@echo -e "$(BLUE)🧪 Running integration tests (requires network)...$(NC)"
	@uv run pytest tests/ -v -m "integration"
	@echo -e "$(GREEN)✅ Integration tests complete$(NC)"

quality:
	@echo -e "$(BLUE)🎨 Running code quality checks...$(NC)"
	@uv run ruff check src/ tests/
	@uv run mypy src/
	@echo -e "$(GREEN)✅ Quality checks complete$(NC)"

quality-fix:
	@echo -e "$(BLUE)🔧 Auto-fixing code quality issues...$(NC)"
	@uv run ruff check src/ tests/ --fix
	@echo -e "$(GREEN)✅ Auto-fixable issues resolved$(NC)"

clean:
	@echo -e "$(BLUE)🧹 Cleaning artifacts...$(NC)"
	@rm -rf .venv/ .pytest_cache/ .mypy_cache/ .ruff_cache/ htmlcov/ dist/ *.egg-info/
	@find . -name __pycache__ -delete 2>/dev/null || true
	@echo -e "$(GREEN)✅ Cleanup complete$(NC)"

pre-commit:
	@echo -e "$(CYAN)🔍 Pre-commit Quality Gate$(NC)"
	@echo "=========================="
	@$(MAKE) quality
	@$(MAKE) test
	@echo -e "$(GREEN)✅ All pre-commit checks passed$(NC)"

dev:
	@echo -e "$(BLUE)🛠️ Configuring development environment...$(NC)"
	@if [ ! -f "config/development.env" ]; then \
		echo -e "$(RED)❌ config/development.env not found$(NC)"; \
		exit 1; \
	fi
	@cp config/development.env .env
	@echo -e "$(GREEN)✅ Development environment configured$(NC)"

docker-up:
	@echo -e "$(BLUE)🐳 Starting Weaviate...$(NC)"
	@docker compose up -d
	@echo -e "$(GREEN)✅ Weaviate running at http://localhost:8080$(NC)"

docker-down:
	@echo -e "$(BLUE)🐳 Stopping Weaviate...$(NC)"
	@docker compose down
	@echo -e "$(GREEN)✅ Weaviate stopped$(NC)"

purge:
	@echo -e "$(RED)⚠️  Deleting Weaviate collection...$(NC)"
	@read -p "Are you sure? This cannot be undone. [y/N] " confirm && [ "$$confirm" = "y" ]
	@uv run python -c "\
from multimodal_rag.store.weaviate import WeaviateStore; \
from multimodal_rag.models.config import AppSettings; \
from multimodal_rag.models.llm import create_embeddings; \
settings = AppSettings(); \
embeddings = create_embeddings(settings); \
store = WeaviateStore(weaviate_url=settings.weaviate_url, embeddings=embeddings); \
store.delete_collection(); \
store.close(); \
print('Collection deleted.')"
	@echo -e "$(GREEN)✅ Weaviate collection purged$(NC)"

purge-source:
	@if [ -z "$(URL)" ]; then echo -e "$(RED)❌ Usage: make purge-source URL=https://...$(NC)"; exit 1; fi
	@echo -e "$(RED)⚠️  Deleting all chunks for: $(URL)$(NC)"
	@read -p "Are you sure? [y/N] " confirm && [ "$$confirm" = "y" ]
	@uv run python -c "\
from multimodal_rag.store.weaviate import WeaviateStore; \
from multimodal_rag.models.config import AppSettings; \
from multimodal_rag.models.llm import create_embeddings; \
settings = AppSettings(); \
embeddings = create_embeddings(settings); \
store = WeaviateStore(weaviate_url=settings.weaviate_url, embeddings=embeddings); \
n = store.delete_by_source('$(URL)'); \
store.close(); \
print(f'Deleted {n} chunks.')"
	@echo -e "$(GREEN)✅ Source purged$(NC)"

purge-video:
	@echo -e "$(RED)⚠️  Deleting all video chunks from Weaviate...$(NC)"
	@read -p "Are you sure? [y/N] " confirm && [ "$$confirm" = "y" ]
	@uv run python -c "\
from multimodal_rag.store.weaviate import WeaviateStore; \
from multimodal_rag.models.config import AppSettings; \
from multimodal_rag.models.llm import create_embeddings; \
settings = AppSettings(); \
embeddings = create_embeddings(settings); \
store = WeaviateStore(weaviate_url=settings.weaviate_url, embeddings=embeddings); \
n = store.delete_by_source_type('video'); \
store.close(); \
print(f'Deleted {n} video chunks.')"
	@echo -e "$(GREEN)✅ Video chunks purged$(NC)"

purge-web:
	@echo -e "$(RED)⚠️  Deleting all web chunks from Weaviate...$(NC)"
	@read -p "Are you sure? [y/N] " confirm && [ "$$confirm" = "y" ]
	@uv run python -c "\
from multimodal_rag.store.weaviate import WeaviateStore; \
from multimodal_rag.models.config import AppSettings; \
from multimodal_rag.models.llm import create_embeddings; \
settings = AppSettings(); \
embeddings = create_embeddings(settings); \
store = WeaviateStore(weaviate_url=settings.weaviate_url, embeddings=embeddings); \
n = store.delete_by_source_type('web'); \
store.close(); \
print(f'Deleted {n} web chunks.')"
	@echo -e "$(GREEN)✅ Web chunks purged$(NC)"

ingest-report:
	@if [ -z "$$(ls -A logs/ 2>/dev/null)" ]; then \
		echo -e "$(RED)❌ No log files found in logs/$(NC)"; exit 1; \
	fi
	@latest=$$(ls -t logs/ingest-*.log 2>/dev/null | head -1); \
	echo -e "$(CYAN)📋 Ingest report: $$latest$(NC)"; \
	echo ""; \
	echo -e "$(YELLOW)--- Failures & warnings ---$(NC)"; \
	grep -E "ERROR|failed, skipping|No chunks produced|IP blocked|not available" "$$latest" \
		| grep -v "^$$" || echo "  None"; \
	echo ""; \
	echo -e "$(YELLOW)--- Summary ---$(NC)"; \
	grep "Ingestion complete" "$$latest" || echo "  No summary line found"

ingest:
	@echo -e "$(BLUE)📥 Running ingestion pipeline...$(NC)"
	@if [ ! -f ".env" ]; then \
		echo -e "$(RED)❌ No .env file found. Run make dev first$(NC)"; \
		exit 1; \
	fi
	@mkdir -p logs
	@uv run python -m multimodal_rag.ingest 2>&1 | tee logs/ingest-$$(date +%Y%m%d-%H%M%S).log
	@echo -e "$(GREEN)✅ Ingestion complete$(NC)"

ollama-up:
	@docker compose up -d ollama
	@until curl -sf http://127.0.0.1:11435/api/tags >/dev/null; do sleep 1; done
	@docker compose exec -T ollama ollama pull nomic-embed-text
	@docker compose exec -T ollama ollama --version
	@docker compose exec -T ollama ollama show nomic-embed-text --modelfile | grep -m1 '^FROM'

sync-reembed:
	@uv run python -m multimodal_rag.sync.reembed $(if $(DRY),--dry-run,) $(if $(NO_SNAPSHOT),--no-snapshot,)

sync-preflight:
	@uv run python -m multimodal_rag.preflight $(if $(LOCAL_ONLY),--local-only,)

sync-inventory:
	@uv run python -m multimodal_rag.sync.report $(if $(VERIFY),--verify,) $(if $(INIT),--init-ledger,)

sync-preview:
	@uv run python -m multimodal_rag.sync.preview $(if $(VERIFY),--verify,) $(if $(ONLY),--only $(ONLY),) $(if $(FROM_RUN),--from-run $(FROM_RUN),)

sync-plan:
	@uv run python -m multimodal_rag.sync.plan_cli $(if $(VERIFY),--verify,) $(if $(ONLY),--only $(ONLY),) $(if $(FROM_RUN),--from-run $(FROM_RUN),) $(if $(NO_UPLOAD),--no-upload,)

sync-apply:
	@if [ -z "$(RUN)" ]; then echo "Usage: make sync-apply RUN=runs/<id>"; exit 1; fi
	@uv run python -m multimodal_rag.sync.apply_cli --run $(RUN) $(if $(YES),--yes,) $(if $(ACCEPT_REVIEW),--accept-review,) $(if $(BREAK_LOCK),--break-lock,) $(if $(NO_SNAPSHOT),--no-snapshot,) $(if $(CONFIRM_REMOVALS),--confirm-removals $(CONFIRM_REMOVALS),) $(if $(CONFIRM_SOURCE),--confirm-source $(CONFIRM_SOURCE),)

sync-convert:
	@uv run python -m multimodal_rag.sync.convert_cli $(if $(DRY),--dry,) $(if $(YES),--yes,) $(if $(BREAK_LOCK),--break-lock,)

sync-split-videos:
	@uv run python -m multimodal_rag.sync.split_videos_cli $(if $(DRY),--dry,) $(if $(YES),--yes,) $(if $(BREAK_LOCK),--break-lock,)

sync-describe-videos:
	@if [ -n "$(ROLLBACK)" ]; then uv run python -m multimodal_rag.sync.describe_videos_cli --rollback $(ROLLBACK) $(if $(YES),--yes,); else uv run python -m multimodal_rag.sync.describe_videos_cli $(if $(DRY),--dry,) $(if $(YES),--yes,) $(if $(VIDEO),--video $(VIDEO),) $(if $(BREAK_LOCK),--break-lock,); fi

sync-videos:
	@if [ -n "$(ROLLBACK)" ]; then uv run python -m multimodal_rag.sync.videos_cli --rollback $(ROLLBACK) $(if $(YES),--yes,); else uv run python -m multimodal_rag.sync.videos_cli $(if $(DRY),--dry,) $(if $(YES),--yes,) $(if $(ALLOW_NO_VISION),--allow-no-vision,) $(if $(BREAK_LOCK),--break-lock,); fi

promote-plan:
	@uv run python -m multimodal_rag.sync.promote_cli plan --target $(or $(TARGET),hosted)

promote:
	@if [ -z "$(RUN)" ]; then echo "Usage: make promote RUN=runs/<id>"; exit 1; fi
	@uv run python -m multimodal_rag.sync.promote_cli run --run $(RUN) $(if $(YES),--yes,) $(if $(ACCEPT_REVIEW),--accept-review,) $(if $(CANARY_ONLY),--canary-only,) $(if $(NO_BACKUP),--no-backup,) $(if $(BREAK_LOCK),--break-lock,)

promote-rollback:
	@if [ -z "$(SNAPSHOT_DIR)" ] || [ -z "$(TARGET)" ]; then echo "Usage: make promote-rollback SNAPSHOT_DIR=<dir> TARGET=hosted|rehearsal"; exit 1; fi
	@uv run python -m multimodal_rag.sync.promote_cli rollback --snapshot $(SNAPSHOT_DIR) --target $(TARGET) $(if $(YES),--yes,)

rehearsal-up:
	@docker compose --profile rehearsal up -d weaviate-rehearsal
	@until curl -sf http://127.0.0.1:8081/v1/.well-known/ready >/dev/null; do sleep 1; done
	@echo "rehearsal Weaviate ready on :8081"

rehearsal-seed:
	@if [ -z "$(SNAPSHOT_DIR)" ]; then echo "Usage: make rehearsal-seed SNAPSHOT_DIR=<hosted backup dir>"; exit 1; fi
	@uv run python -m multimodal_rag.sync.rehearsal --snapshot $(SNAPSHOT_DIR)

rehearsal-down:
	@docker compose --profile rehearsal rm -sf weaviate-rehearsal
	@docker volume rm multimodal-rag_weaviate_rehearsal_data >/dev/null 2>&1 || true

weaviate-compat:
	@if [ -z "$(VERSION)" ]; then echo "Usage: make weaviate-compat VERSION=<x.y.z> [CLIENT=<weaviate-client version>] [SNAPSHOT_DIR=<dir>] [UPGRADE=1]"; exit 1; fi
	@$(if $(CLIENT),uv run --with "weaviate-client==$(CLIENT)",uv run) python -m multimodal_rag.store.compat --version $(VERSION) $(if $(SNAPSHOT_DIR),--snapshot-dir $(SNAPSHOT_DIR),) $(if $(UPGRADE),--upgrade,)

sync-gate:
	@uv run python -m multimodal_rag.retrieval_gate

sources-pull:
	@uv run python -m multimodal_rag.ingest.registry pull $(if $(FORCE),--force,)

sources-push:
	@uv run python -m multimodal_rag.ingest.registry push $(if $(INIT),--init,)

sources-diff:
	@uv run python -m multimodal_rag.ingest.registry diff

snapshot-export:
	@echo -e "$(BLUE)📦 Exporting Weaviate snapshot...$(NC)"
	@uv run python -m multimodal_rag.store.snapshot \
		--output "$${OUTPUT_DIR:-../multimodal-rag-weaviate-snapshot}"
	@echo -e "$(GREEN)✅ Snapshot exported$(NC)"

snapshot-backup:
	@echo -e "$(BLUE)☁️  Backing up Weaviate snapshot to the state bucket...$(NC)"
	@uv run python -m multimodal_rag.store.backup $(if $(TARGET),--target $(TARGET),)
	@echo -e "$(GREEN)✅ Snapshot backed up$(NC)"

snapshot-restore:
	@echo -e "$(BLUE)📦 Restoring Weaviate snapshot...$(NC)"
	@uv run python -m multimodal_rag.store.restore \
		--snapshot-dir "$${SNAPSHOT_DIR:-../multimodal-rag-weaviate-snapshot}" \
		$(if $(REPLACE),--replace,)
	@echo -e "$(GREEN)✅ Snapshot restored$(NC)"

snapshot-bootstrap-cloud:
	@echo -e "$(BLUE)☁️  Bootstrapping hosted Weaviate...$(NC)"
	@uv run python -m multimodal_rag.store.restore \
		--target cloud \
		--snapshot-dir "$${SNAPSHOT_DIR:-../multimodal-rag-weaviate-snapshot}"
	@echo -e "$(GREEN)✅ Hosted snapshot restored$(NC)"

run:
	@echo -e "$(BLUE)🚀 Starting Multimodal RAG...$(NC)"
	@if [ ! -f ".env" ]; then \
		echo -e "$(RED)❌ No .env file found. Run make dev first$(NC)"; \
		exit 1; \
	fi
	@uv run python -m multimodal_rag.app
	@echo -e "$(GREEN)✅ Application stopped$(NC)"

deploy:
	@echo -e "$(BLUE)☁️  Deploying to Cloud Run...$(NC)"
	@if ! command -v gcloud >/dev/null 2>&1; then \
		echo -e "$(RED)❌ gcloud CLI not found. Install the Google Cloud SDK first$(NC)"; \
		exit 1; \
	fi
	@project="$${GCP_PROJECT:-$$(grep -E '^GCP_PROJECT=' .env 2>/dev/null | tail -1 | cut -d= -f2- | tr -d "\"'")}"; \
	if [ -z "$$project" ]; then \
		echo -e "$(RED)❌ GCP_PROJECT is not set. Export it or add GCP_PROJECT=<project-id> to .env$(NC)"; \
		exit 1; \
	fi; \
	gcloud run deploy $${CLOUD_RUN_SERVICE:-multimodal-rag} \
		--source . \
		--project="$$project" \
		--region=$${GCP_REGION:-europe-west4} \
		--port=7860 \
		--quiet
	@echo -e "$(GREEN)✅ Deployed to Cloud Run$(NC)"
	@echo "Env vars and secrets are managed separately - see docs/gcp-deployment.txt"

release:
	@if [ -z "$(VERSION)" ]; then \
		echo -e "$(RED)Usage: make release VERSION=x.y.z$(NC)"; exit 1; \
	fi
	@if ! echo "$(VERSION)" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$$'; then \
		echo -e "$(RED)VERSION must look like 1.2.3$(NC)"; exit 1; \
	fi
	@if [ "$$(git branch --show-current)" != main ]; then \
		echo -e "$(RED)Releases are cut from main$(NC)"; exit 1; \
	fi
	@if [ -n "$$(git status --porcelain --untracked-files=no | grep -v '^ M CHANGELOG.md$$')" ]; then \
		echo -e "$(RED)Only CHANGELOG.md may have uncommitted changes: commit or stash the rest$(NC)"; exit 1; \
	fi
	@if ! grep -q '^## \[$(VERSION)\]' CHANGELOG.md; then \
		echo -e "$(RED)CHANGELOG.md has no '## [$(VERSION)]' entry: write it first$(NC)"; exit 1; \
	fi
	@if git rev-parse -q --verify "refs/tags/v$(VERSION)" >/dev/null; then \
		echo -e "$(RED)Tag v$(VERSION) already exists$(NC)"; exit 1; \
	fi
	@if [ -n "$$(git log origin/main..HEAD --oneline 2>/dev/null)" ]; then \
		echo -e "$(RED)Unpushed commits: run git push first$(NC)"; exit 1; \
	fi
	@echo -e "$(BLUE)Releasing v$(VERSION)...$(NC)"
	sed -i.bak '/^\[project\]/,/^\[/ s/^version = ".*"/version = "$(VERSION)"/' pyproject.toml && rm pyproject.toml.bak
	uv lock
	git add CHANGELOG.md pyproject.toml uv.lock
	git commit -m "chore: release v$(VERSION)"
	git tag -a v$(VERSION) -m "Release v$(VERSION)"
	git push
	git push origin v$(VERSION)
	@echo -e "$(GREEN)Released v$(VERSION). Next: make deploy, then gh release create v$(VERSION)$(NC)"

git-status:
	@echo -e "$(CYAN)📊 Git Status Overview$(NC)"
	@current_branch=$$(git branch --show-current); \
	echo "Current branch: $$current_branch"; \
	if [ "$$current_branch" = "main" ]; then \
		echo -e "$(RED)⚠️  You are on MAIN branch$(NC)"; \
	fi
	@echo "Recent commits:"
	@git log --oneline -5
