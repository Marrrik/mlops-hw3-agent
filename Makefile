SHELL := /bin/bash
COMPOSE := docker compose
CONFIG ?= baseline
CONCURRENCY ?= 4
ATTEMPTS ?= 2
CASES ?= data/cases_eval.jsonl,data/custom/cases_custom.jsonl
# git commit of the build; a copied tree without .git uses the VERSION file written when it was exported
APP_VERSION ?= $(shell (git rev-parse --short HEAD 2>/dev/null && (git diff --quiet HEAD -- . ':!results' 2>/dev/null || echo -dirty)) | tr -d '\n' || true)
ifeq ($(strip $(APP_VERSION)),)
APP_VERSION := $(shell cat VERSION 2>/dev/null || echo dev)
endif
export APP_VERSION
TOOLS := $(COMPOSE) --profile tools run --rm --no-deps tools

.PHONY: env up health seed test eval judge score load down clean llm-up llm-down release rollback release-check \
        release-check-llm export-traces traces-import demo logs validate-data

env:
	@bash scripts/init_env.sh

up: env
	$(COMPOSE) up -d --build --wait postgres qdrant phoenix domain app
	@echo "app: http://127.0.0.1:$${APP_PORT:-8080}  traces: http://127.0.0.1:$${PHOENIX_PORT:-6006}"

health:
	$(TOOLS) python -m nimbus.ops.health

seed:
	$(TOOLS) python -m nimbus.ops.seed

validate-data:
	python3 tools/validate_data.py

test: env
	$(COMPOSE) up -d --wait postgres qdrant
	$(COMPOSE) --profile test build tests
	$(COMPOSE) --profile test run --rm tests

eval:
	$(TOOLS) python -m nimbus.evaluation.run_eval --config $(CONFIG) --attempts $(ATTEMPTS) --cases $(CASES)

judge:
	$(TOOLS) python -m nimbus.evaluation.judge --run $(RUN)

score:
	$(TOOLS) python -m nimbus.evaluation.score $(RUNS)

load:
	$(TOOLS) python -m nimbus.evaluation.load --config $(CONFIG) --concurrency $(CONCURRENCY)

export-traces:
	$(TOOLS) python -m nimbus.evaluation.export_traces $(REQUESTS)

# Load saved spans (e.g. results/traces/final_eval_spans.jsonl.gz) into the local Phoenix: http://127.0.0.1:6006
traces-import:
	$(TOOLS) python -m nimbus.evaluation.replay_spans replay $(or $(FILE),results/traces/final_eval_spans.jsonl.gz)

demo:
	bash scripts/demo_run.sh

release-check:          # stage 1: tests on the simulator, no secrets needed
	bash scripts/release_check.sh $(CONFIG)

release-check-llm:      # stage 2 (manual): compact gate scenarios with the real model
	bash scripts/release_check.sh $(CONFIG) --llm

release:
	bash scripts/release.sh $(CONFIG)

rollback:
	bash scripts/release.sh --rollback

llm-up:
	$(COMPOSE) --profile llm up -d vllm

llm-down:
	$(COMPOSE) --profile llm stop vllm

logs:
	$(COMPOSE) logs --tail=200 app domain

down:   # containers are removed, named volumes (all data) are kept
	$(COMPOSE) --profile llm --profile tools --profile test down

# Removes containers, networks, the named volumes of THIS compose project (Postgres data with dialogs,
# memory and tickets; Qdrant indexes; Phoenix traces; JSONL spans; the embedding-model cache) and the
# locally built image. Nothing outside the project "nimbus-hw3" is touched; ./results stays.
clean:
	$(COMPOSE) --profile llm --profile tools --profile test down -v --remove-orphans
	-docker image rm nimbus-hw3-py:$(APP_VERSION)
