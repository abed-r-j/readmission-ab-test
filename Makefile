# Readmission A/B test - developer entry points (Linux / macOS / CI).
# Windows users: ./tasks.ps1 <target> offers exactly the same targets.
#
# Everything runs in Docker; the only host requirements are Docker Compose v2.24+ and make.

SHELL := /bin/sh
.DEFAULT_GOAL := help

COMPOSE ?= docker compose
ALL_PROFILES := --profile train --profile sim --profile tools

# Recorded as a tag on the registered model versions so that a model can be traced to its code.
export GIT_COMMIT ?= $(shell git rev-parse --short HEAD 2>/dev/null)

# Demo sizing: small enough to finish in about three minutes, paced so that one simulated
# day lasts DEMO_DAY_SECONDS on screen and the dashboard visibly moves.
DEMO_N_USERS ?= 60000
DEMO_DAYS ?= 28
DEMO_DAY_SECONDS ?= 6
# FRESH=1 wipes the exposure log first (needed to replay a demo: first exposure wins).
FRESH ?= 0
# Extra simulator flags for `make simulate`, e.g. SIM_ARGS="--mode single --rate 200".
SIM_ARGS ?=
# Extra arguments for `make analyze` / `make test`, e.g. ARGS="--only peeking,bandit".
ARGS ?=

# Exits 0 only when both registry aliases resolve. The excepthook keeps the "not trained
# yet" case quiet: a missing alias is an expected answer here, not an error to print.
MODEL_CHECK = $(COMPOSE) run --rm -T trainer python -c "import os, sys; sys.excepthook = lambda *exc: None; from mlflow import MlflowClient; c = MlflowClient(); n = os.environ.get('MODEL_NAME', 'readmission'); [c.get_model_version_by_alias(n, a) for a in ('champion', 'challenger')]"

.PHONY: help build up train simulate demo analyze promote rollback test lint format down clean reset-state ps logs config

help: ## Show this help
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

build: ## Build the single project image (readmit-ab)
	$(COMPOSE) build mlflow

up: ## Start the core stack (MLflow, variants, router, analyzer, Prometheus, Grafana)
	$(COMPOSE) up -d
	@echo "Grafana http://localhost:3000   MLflow http://localhost:5000   Prometheus http://localhost:9090   Router http://localhost:8080/docs"

train: ## Fit A and B, register them, set the champion / challenger aliases
	$(COMPOSE) run --rm trainer

simulate: ## Replay the full pre-registered experiment through the router (SIM_ARGS="...")
	$(COMPOSE) run --rm simulator $(SIM_ARGS)

demo: ## Live demo: stack up, train if needed, paced simulation (FRESH=1 to restart from zero)
	$(COMPOSE) up -d --wait --wait-timeout 300 mlflow
	@if [ "$(FRESH)" = "1" ]; then $(MAKE) --no-print-directory reset-state; fi
	$(COMPOSE) up -d
	@if $(MODEL_CHECK); then echo "Models already registered - skipping training."; \
	else echo "No registered model yet - training."; $(MAKE) --no-print-directory train; fi
	@# Restart the variants so their health probe starts a fresh grace period with the aliases in place.
	$(COMPOSE) restart variant-a variant-b
	$(COMPOSE) up -d --wait --wait-timeout 300
	@echo "Open http://localhost:3000 - the dashboard refreshes every 5 s."
	$(COMPOSE) run --rm simulator --n-users $(DEMO_N_USERS) --days $(DEMO_DAYS) --day-seconds $(DEMO_DAY_SECONDS)

analyze: ## Run the offline studies and the analysis of the live exposure log (ARGS="--only ...")
	$(COMPOSE) run --rm tools python -m readmit_ab.analysis.run_all $(ARGS)

promote: ## Move the champion alias to the challenger (refused unless decision.json says ship_b)
	$(COMPOSE) --profile tools run --rm tools python -m readmit_ab.promote

rollback: ## Restore the champion alias to the version it had before the last promotion
	$(COMPOSE) --profile tools run --rm tools python -m readmit_ab.promote --rollback

test: ## Run the unit tests inside the project image
	$(COMPOSE) run --rm tools python -m pytest $(ARGS)

lint: ## Static checks: ruff lint + formatting on the whole repository (same as CI)
	$(COMPOSE) run --rm -v "$(CURDIR):/repo:ro" -w /repo tools sh -c "ruff check . && ruff format --check ."

format: ## Apply ruff fixes and formatting to the working tree
	$(COMPOSE) run --rm -v "$(CURDIR):/repo" -w /repo tools sh -c "ruff check --fix . && ruff format ."

reset-state: ## Delete the exposure log (state volume) and restart router + analyzer
	$(COMPOSE) rm -sf router analyzer
	docker volume rm -f readmit-ab_state
	$(COMPOSE) up -d router analyzer

ps: ## Show the state and health of the services
	$(COMPOSE) ps

logs: ## Follow the logs of the core services
	$(COMPOSE) logs -f --tail 100

config: ## Validate compose.yaml
	$(COMPOSE) $(ALL_PROFILES) config -q

down: ## Stop the stack (volumes are kept)
	$(COMPOSE) $(ALL_PROFILES) down --remove-orphans

clean: ## Stop the stack and DELETE its volumes (MLflow registry, exposure log, metrics)
	$(COMPOSE) $(ALL_PROFILES) down --volumes --remove-orphans
