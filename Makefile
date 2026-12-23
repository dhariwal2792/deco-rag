.PHONY: sync test lint up down eval-v0 shootout pareto

sync:
	uv sync --extra dev

test:
	uv run pytest -v

lint:
	uv run ruff check src tests

up:
	docker compose up -d

down:
	docker compose down

eval-v0:
	uv run decorag eval --pipeline v0 --dataset data/benchmarks/scope_conflict_v0.json --split all --output results/v0_baseline.json

shootout:
	uv run decorag shootout --dataset data/benchmarks/scope_conflict_v0.json --split test --alpha 0.10 --out-dir results

pareto:
	uv run decorag pareto --dataset data/benchmarks/scope_conflict_v0.json --split test
