# Include deployment configuration (if exists)
-include .deploy.env

# Default values
DEPLOY_HOST ?= assist-prod
DEPLOY_PATH ?= /opt/assist
SERVICE_NAME ?= assist-web
PYTHON ?= python3.14

# Function to run commands with development environment
define with-dev-env
	@if [ -f .dev.env ]; then \
		echo "→ Loading development environment from .dev.env"; \
		export $$(grep -v '^#' .dev.env | grep -v '^$$' | xargs) && $(1); \
	else \
		echo "⚠  Warning: .dev.env not found"; \
		$(1); \
	fi
endef

# Function to run commands with production environment
define with-prod-env
	@if [ -f .deploy.env ]; then \
		echo "→ Loading production environment from .deploy.env"; \
		export $$(grep -v '^#' .deploy.env | grep -v '^$$' | xargs) && $(1); \
	else \
		echo "⚠  Warning: .deploy.env not found"; \
		$(1); \
	fi
endef

.PHONY: eval test web smoke deploy deploy-code deploy-sandbox-build deploy-hermes-runtime-build deploy-service deploy-install deploy-speech-models restart status logs setup-sudo help sandbox-build browser-build browser-smoke browser-docker-test egress-proxy-build hermes-runtime-build pi-runtime-build pi-preview-enable pi-preview-disable pi-preview-status sandbox-smoke sandbox-shell pull-eval-history vacuum-now searxng-up searxng-down deploy-searxng

eval:
	$(call with-dev-env,./scripts/run-evals.sh)

test:
	$(call with-dev-env,.venv/bin/pytest --junit-xml=tests/history/results-$$(date +%Y%m%d-%H%M).xml tests)

web: sandbox-build hermes-runtime-build
	$(call with-dev-env,.venv/bin/python -m manage.web)

smoke:
	$(call with-dev-env,./scripts/smoke_test.sh)

pull-eval-history:
	@echo "→ Pulling eval history from $(DEPLOY_HOST):$(DEPLOY_PATH)/edd/history/ ..."
	@mkdir -p edd/history
	@rsync -avz $(DEPLOY_HOST):$(DEPLOY_PATH)/edd/history/ edd/history/
	@echo "✓ Eval history synced"

sandbox-build: egress-proxy-build
	docker build -t assist-sandbox -f dockerfiles/Dockerfile.sandbox .

browser-build:
	docker build -t assist-browser -f dockerfiles/Dockerfile.browser .

browser-smoke: browser-build
	bash dockerfiles/test-browser-runtime.sh

browser-docker-test:
	@: "$${ASSIST_BROWSER_TEST_SANDBOX_IMAGE:?set an isolated sandbox image tag}"
	@: "$${ASSIST_BROWSER_TEST_PROXY_IMAGE:?set an isolated proxy image tag}"
	ASSIST_BROWSER_DOCKER_TEST=1 .venv/bin/pytest -q tests/test_browser_docker.py

# Egress allowlist proxy. Tiny stdlib Python image, shared by shell and
# browser containers. SandboxManager starts it for exact-host policy. See
# dockerfiles/egress-proxy.py and docs/2026-05-08-sandbox-network-allowlist.org.
egress-proxy-build:
	docker build -t assist-egress-proxy -f dockerfiles/Dockerfile.egress-proxy .

hermes-runtime-build: sandbox-build
	docker build -t assist-hermes-runtime -f dockerfiles/Dockerfile.hermes-runtime .

# Historical Pi image tooling; the server no longer admits Pi execution.
pi-runtime-build:
	docker build -t assist-pi-runtime -f dockerfiles/Dockerfile.pi-runtime .

pi-preview-enable:
	$(call with-dev-env,$(PYTHON) scripts/pi-preview.py enable)

pi-preview-disable:
	$(call with-dev-env,$(PYTHON) scripts/pi-preview.py disable)

pi-preview-status:
	$(call with-dev-env,$(PYTHON) scripts/pi-preview.py status)

# Build-time smoke. Shell and browser-runtime checks, fail-on-first-regression:
#   - test-sandbox-shim.sh: 18 push-bypass variants + privilege-drop checks
#   - test-sandbox-egress.sh: positive (pip install via proxy) +
#     negative (off-allowlist host, direct-IP, raw TCP) probes
#   - test_sandbox_egress_integration.py: e2e through SandboxManager.
#     get_sandbox_backend → DockerSandboxBackend.execute("curl ..."),
#     the same call path the agent's tool hits.  Requires Docker;
#     fails loudly if missing (no skip — too important).
#   - TestPerTurnTeardownRealDocker: real container cleanup and absence proof.
#
# `deploy-sandbox-build` runs the two shell harnesses on the remote (no venv
# there); use `make sandbox-smoke` locally / in CI for shell egress integration.
# The turn-scoped Chromium/proxy proof uses isolated images and an explicit
# Docker test invocation before deployment.
sandbox-smoke: sandbox-build
	bash dockerfiles/test-sandbox-shim.sh
	bash dockerfiles/test-sandbox-egress.sh
	.venv/bin/pytest -o addopts= tests/test_sandbox_egress_integration.py -v
	.venv/bin/pytest -o addopts= tests/test_sandbox_per_turn.py::TestPerTurnTeardownRealDocker -v

sandbox-shell:
	docker run --rm -it assist-sandbox bash

# === Deployment Targets ===

deploy: deploy-code deploy-sandbox-build deploy-hermes-runtime-build deploy-searxng deploy-install deploy-speech-models restart
	@echo "✓ Deployed everything EXCEPT the systemd service."
	@echo "  The service unit is left untouched (installing it needs interactive sudo)."
	@echo "  To apply service/unit changes, run: make deploy-service"
	@echo "Check status with: make status"
	@echo "View logs with: make logs"

deploy-code:
	@echo "→ Deploying code to $(DEPLOY_HOST):$(DEPLOY_PATH)..."
	@rsync -avz --delete \
		--filter=':- .gitignore' \
		--exclude '.git' \
		--filter='H /.claude/' \
		--filter='H /edd/eval-history/' \
		--filter='H /edd/eval/cassettes/' \
		--filter='H /edd/eval/test_shared_docs_skill.py' \
		--filter='H /improvements/' \
		--filter='H /roadmap.org_archive' \
		./ $(DEPLOY_HOST):$(DEPLOY_PATH)/
	@echo "✓ Code deployed"

deploy-sandbox-build:
	@echo "→ Building egress-proxy image on $(DEPLOY_HOST)..."
	@ssh $(DEPLOY_HOST) 'cd $(DEPLOY_PATH) && docker build -t assist-egress-proxy -f dockerfiles/Dockerfile.egress-proxy .'
	@echo "→ Building sandbox image on $(DEPLOY_HOST)..."
	@ssh $(DEPLOY_HOST) 'cd $(DEPLOY_PATH) && docker build -t assist-sandbox -f dockerfiles/Dockerfile.sandbox .'
	@echo "→ Running sandbox-smoke on $(DEPLOY_HOST) (push-refusal regression gate)..."
	@ssh $(DEPLOY_HOST) 'cd $(DEPLOY_PATH) && bash dockerfiles/test-sandbox-shim.sh'
	@echo "→ Running egress-smoke on $(DEPLOY_HOST) (allowlist regression gate)..."
	@ssh $(DEPLOY_HOST) 'cd $(DEPLOY_PATH) && bash dockerfiles/test-sandbox-egress.sh'
	@echo "✓ Sandbox + egress-proxy images built and smoked"

deploy-hermes-runtime-build: deploy-sandbox-build
	@echo "→ Building Hermes runtime image on $(DEPLOY_HOST)..."
	@ssh $(DEPLOY_HOST) 'cd $(DEPLOY_PATH) && docker build -t assist-hermes-runtime -f dockerfiles/Dockerfile.hermes-runtime .'
	@echo "✓ Hermes runtime image built"

# Migrate pre-non-root-sandbox thread workspaces to the deploy
# user's ownership.  Idempotent.  Required after the first deploy
# of the non-root sandbox layer (docs/2026-05-08-...) — without it,
# legacy threads with root-owned files fail
# SandboxManager.get_sandbox_backend's "uid != 0" check on first
# turn.  Also wired into install-service.sh so it runs on every
# install; this target is for ad-hoc re-application.
deploy-migrate-workspaces:
	@echo "→ Migrating thread workspaces on $(DEPLOY_HOST) to deploy-user ownership..."
	@ssh $(DEPLOY_HOST) 'sudo chown -R $$USER:$$USER $(ASSIST_THREADS_DIR)'
	@echo "✓ Workspace ownership migrated"

export DEPLOY_PATH SERVICE_NAME ASSIST_THREADS_DIR ASSIST_PORT ASSIST_BASE_URL ASSIST_MODEL_URL ASSIST_HERMES_SYSTEM_MESSAGE ASSIST_DOMAINS ASSIST_SEARCH_URL TAVILY_API_KEY TAVILY_API_KEY_FILE ASSIST_ROUTING_URL ASSIST_GEOCODER_URL TRAVEL_INFRA_DIR ASSIST_EGRESS_APPROVALS_DIR ASSIST_EGRESS_CLIENT_MAP_DIR ASSIST_SSL_CERT ASSIST_SSL_KEY ASSIST_SMS_SECRET ASSIST_SMS_OUTBOUND_URL ASSIST_SMS_ARCHIVE_DIR ASSIST_VOICE_SECRET ASSIST_VOICE_PIN ASSIST_VOICE_CALLERS ASSIST_VOICE_CALL_LOG_DIR ASSIST_VOICE_PIPER_MODEL ASSIST_VOICE_WHISPER_MODEL EMAIL_RESEND_API_KEY_FILE EMAIL_FROM_ADDRESS EMAIL_FROM_NAME EMAIL_ALWAYS_CC ASSIST_THREAD_QUANTUM_S ASSIST_GMAIL_TOKEN_FILE

ifneq ($(origin ASSIST_EGRESS_RUNTIME_DIR),undefined)
export ASSIST_EGRESS_RUNTIME_DIR
endif

deploy-service:
	@echo "→ Installing systemd service..."
	@./scripts/deploy-service.sh "$(DEPLOY_HOST)"
	@echo "✓ Service installed"

# --- Self-hosted SearXNG metasearch (search backend) ---------------------
# Local: JSON API on loopback and the discovered private Docker bridge gateway.
# No LAN/public bind; gateway discovery must succeed before container removal. Prod:
# deploy-searxng pulls the image and (re)starts the container idempotently;
# it's folded into the `deploy` chain.  search_internet has NO fallback — if
# SearXNG is down, search fails loudly rather than silently degrading — so the
# container is a hard dependency.  Requires the docker daemon to be enabled on
# boot (`systemctl enable docker`) for the container to survive a reboot.  Note
# `up` does rm+run, so the SearXNG container is briefly down during that
# recreate (independent of the later `make restart`, which restarts assist-web).
searxng-up:
	@./scripts/searxng.sh up

searxng-down:
	@./scripts/searxng.sh down

deploy-searxng:
	@echo "→ Pulling + starting SearXNG on $(DEPLOY_HOST)..."
	@# Resolve the image in Make ($(or …) → pin or default) so `docker pull`
	@# gets the right one, and put the env assignments directly on the
	@# searxng.sh command (not as an ssh prefix — that would only apply to the
	@# first `cd` in the && chain) so the script actually sees the port/image.
	@ssh $(DEPLOY_HOST) \
		'cd $(DEPLOY_PATH) && docker pull $(or $(SEARXNG_IMAGE),searxng/searxng:latest) && SEARXNG_IMAGE=$(SEARXNG_IMAGE) SEARXNG_PORT=$(SEARXNG_PORT) ./scripts/searxng.sh up'
	@echo "✓ SearXNG running on $(DEPLOY_HOST) (see ASSIST_SEARCH_URL)"

deploy-install:
	@echo "→ Installing dependencies on remote server..."
	@ssh $(DEPLOY_HOST) 'cd $(DEPLOY_PATH) && \
		$(PYTHON) -m venv .venv && \
		.venv/bin/pip install --upgrade pip && \
		.venv/bin/pip install -e . && \
		.venv/bin/pip install -r requirements.txt'
	@echo "✓ Dependencies installed"

deploy-speech-models:
	@echo "→ Provisioning pinned speech models on remote server..."
	@ssh $(DEPLOY_HOST) 'cd $(DEPLOY_PATH) && \
		.venv/bin/python scripts/provision-speech-models.py models/voice'
	@echo "✓ Speech models provisioned"

restart:
	@echo "→ Restarting $(SERVICE_NAME) service..."
	@ssh $(DEPLOY_HOST) 'sudo systemctl restart $(SERVICE_NAME)'
	@sleep 2
	@echo "→ Following service logs (Press Ctrl+C to exit)..."
	@ssh $(DEPLOY_HOST) 'sudo journalctl -u $(SERVICE_NAME) -f'

status:
	@ssh $(DEPLOY_HOST) 'sudo systemctl status $(SERVICE_NAME) --no-pager'

logs:
	@echo "→ Tailing logs from $(SERVICE_NAME)..."
	@echo "  (Press Ctrl+C to exit)"
	@ssh $(DEPLOY_HOST) 'sudo journalctl -u $(SERVICE_NAME) -f'

setup-sudo:
	@echo "→ Setting up passwordless sudo on $(DEPLOY_HOST)..."
	@echo "  This requires entering your password ONCE"
	@# Copy the script over and run it via a real PTY.  Piping the script on
	@# stdin ('bash -s' < file) steals ssh's stdin, so `ssh -t` can't allocate a
	@# terminal ("Pseudo-terminal will not be allocated") and the sudo inside has
	@# no TTY to read the password from.  Sending the script as a file leaves
	@# stdin = the terminal, so sudo can prompt.
	@scp -q scripts/setup-passwordless-sudo.sh $(DEPLOY_HOST):/tmp/assist-setup-sudo.sh
	@ssh -t $(DEPLOY_HOST) "SERVICE_NAME='$(SERVICE_NAME)' DEPLOY_PATH='$(DEPLOY_PATH)' ASSIST_THREADS_DIR='$(ASSIST_THREADS_DIR)' bash /tmp/assist-setup-sudo.sh; rm -f /tmp/assist-setup-sudo.sh"
	@echo ""
	@echo "✓ Setup complete! You can now deploy from Emacs without password prompts."

# Run the threads.db VACUUM script on the deploy host — the same
# script the weekly user-cron entry invokes.  Stops assist-web for
# the duration; expect minutes on a small DB, hours on a >100 GB
# one.  Uses the existing passwordless sudo entries for systemctl
# stop/start assist-web.
#
# Paths come from .deploy.env (ASSIST_THREADS_DIR, SERVICE_NAME) so
# the committed script holds no host-specific defaults.
vacuum-now:
	@echo "→ Triggering vacuum-prod-db.sh on $(DEPLOY_HOST) (synchronous)..."
	@ssh $(DEPLOY_HOST) \
		ASSIST_THREADS_DIR=$(ASSIST_THREADS_DIR) \
		SERVICE_NAME=$(SERVICE_NAME) \
		DEPLOY_PATH=$(DEPLOY_PATH) \
		MIN_THREADS=$(or $(MIN_THREADS),100) \
		'$(DEPLOY_PATH)/scripts/vacuum-prod-db.sh'

help:
	@echo "Assist Commands:"
	@echo ""
	@echo "Development:"
	@echo "  make web            - Run web server locally (uses .dev.env)"
	@echo "  make test           - Run tests"
	@echo "  make eval           - Run evals"
	@echo "  make smoke          - Run Deep smoke (ASSIST_SMOKE_HERMES=1 also checks Hermes)"
	@echo "  make sandbox-build  - Build Docker sandbox image"
	@echo "  make browser-build  - Build headless browser image"
	@echo "  make browser-smoke  - Build and launch sandboxed Chromium once"
	@echo "  make browser-docker-test - Test explicit isolated sandbox/proxy image tags"
	@echo "  make sandbox-shell  - Run interactive sandbox shell"
	@echo "  make pull-eval-history - Pull eval results from deploy server"
	@echo ""
	@echo "Deployment:"
	@echo "  make deploy         - Full code, image, dependency, model, and restart deployment (no unit install)"
	@echo "  make deploy-code    - Deploy code only (no restart)"
	@echo "  make deploy-service - Install/update systemd unit before restart"
	@echo "  make install-prod   - Install dependencies on remote"
	@echo "  make restart        - Restart the service"
	@echo "  make status         - Check service status"
	@echo "  make logs           - View service logs (live tail)"
	@echo "  make setup-sudo     - Setup passwordless sudo (optional)"
	@echo "  make vacuum-now     - Run threads.db VACUUM now (stops assist-web ~10–30 min)"
	@echo ""
	@echo "Configuration:"
	@echo "  Development: Copy .dev.env.example to .dev.env"
	@echo "  Deployment:  Copy .deploy.env.example to .deploy.env"
	@echo "  SSH:         Configure host alias in ~/.ssh/config"
	@echo ""
	@echo "Note: All deployment commands work from Emacs."
	@echo "      Run 'make setup-sudo' once for passwordless operation."
