.PHONY: help verify lint test replay charts demo-offline

help:
	@echo "Chesterton — Full-history Git review & empirical 4M-vs-128k benchmark"
	@echo ""
	@echo "Targets (zero API key required):"
	@echo "  make verify        Run ruff format/check + pytest unit suite"
	@echo "  make replay        Verify SHA-256 receipts and replay all 172 benchmark calls offline"
	@echo "  make charts        Regenerate 300 DPI publication charts from frozen receipts"
	@echo "  make demo-offline  Render formatted consultative PR advisory from frozen showcase"

lint:
	uv run --extra dev ruff format --check src tests scripts
	uv run --extra dev ruff check src tests scripts

test:
	uv run --extra dev pytest -q

verify: lint test

replay:
	uv run python scripts/replay_all.py

charts:
	uv run --with matplotlib --with pillow python scripts/generate_charts.py

demo-offline:
	uv run python scripts/replay_all.py
	@if [ -f receipts/live_pr_showcase.json ]; then \
		echo ""; \
		echo "=== Sample Consultative PR Advisory (from receipts/live_pr_showcase.json) ==="; \
		uv run python -c "import json, pathlib, sys; sys.path.insert(0, 'scripts'); from format_pr_comment import render_comment; d=json.loads(pathlib.Path('receipts/live_pr_showcase.json').read_text()); chosen=next((r for r in d['results'] if r['verdict']['findings']), d['results'][0]); print(f'PR: {chosen[\"repo\"]} #{chosen[\"pr_number\"]} — {chosen[\"pr_title\"]}\n'); print(render_comment(chosen))"; \
	fi
