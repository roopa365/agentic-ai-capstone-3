# Capstone 3 — ECE Literature Benchmark Agent

Checks research abstracts against edge latency and F1 score targets, isolates bad rows, and recalls AAR rules across runs.

## Run Baseline
```powershell
uv run python capstone_3_research/ingest.py
uv run python capstone_3_research/agent.py --mock-llm
uv run python capstone_3_research/agent.py
uv run pytest capstone_3_research/test_tools.py -v
```

## Day 4 Mandatory Extensions (Required for Originality Score)
1. **Expand `data/`**: Add 10+ realistic Edge AI / TinyML / ECE paper records to `paper_abstracts.json` (including Pareto trade-offs across latency, F1, SRAM footprint, and power) plus 1 new `.md` benchmark guideline document.
2. **Add 2 Custom Registered Tools in `tools.py` (`TOOL_REGISTRY`)** — ideas (define your own spec using C-S-F-V):
   - `find_pareto_frontier(workdir, records)` — return non-dominated papers optimizing lower latency and higher F1 simultaneously, rejecting NaN/null metrics safely.
   - `export_bibtex_summary(workdir, qualified_records, filepath)` — generate clean BibTeX citation entries inside `out/` with strict path sandboxing.
3. **Hardening & Custom Unit Tests**: Verify `read_papers`, `list_dir`, and `write_report` reject `null`, `"NaN"`, wrong root JSON types, and `../../` path escapes cleanly; add custom tests in `test_tools.py`.
