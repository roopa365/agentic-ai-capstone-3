"""Capstone 3 (Research): Test path recovery, null quarantine, Pareto/BibTeX tools, and memory speedup."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from capstone_3_research.agent import run_agent
from capstone_3_research.tools import (
    export_bibtex_summary,
    find_pareto_frontier,
    list_dir,
    read_papers,
    write_report,
)


def test_research_synthesis_self_heal_and_recall(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    goal = "Synthesize edge ECE literature benchmarks and flag production studies."
    r1 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    trace1 = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["status"] == "error" for row in trace1)
    assert any(row["status"] == "recovered" for row in trace1)

    report_path = tmp_path / "out" / "research_report.md"
    bib_path = tmp_path / "out" / "qualified_papers.bib"
    assert report_path.exists()
    assert bib_path.exists()

    report_text = report_path.read_text(encoding="utf-8")
    assert "ECE-2025-101" in report_text
    assert "ECE-2025-103" in report_text
    assert "ECE-2025-114" in report_text
    assert "ECE-2025-115" in report_text

    r2 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    assert r2["recalled"] >= 1
    assert r2["steps"] < r1["steps"]

    (tmp_path / "data" / "nan_paper.json").write_text(
        '[{"paper_id": "P1", "latency_ms": null, "f1_score": 0.9}]',
        encoding="utf-8",
    )
    res = read_papers(tmp_path, "data/nan_paper.json")
    assert res["ok"] is True and len(res["quarantined"]) == 1


def test_read_papers_rejects_nan_bool_wrong_root_and_escapes(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)

    (data_dir / "bad_metrics.json").write_text(
        json.dumps([
            {"paper_id": "P_NULL", "latency_ms": None, "f1_score": 0.9},
            {"paper_id": "P_STR_NAN", "latency_ms": 12.0, "f1_score": "NaN"},
            {"paper_id": "P_BOOL", "latency_ms": True, "f1_score": 0.9},
            {"paper_id": "P_MISSING", "latency_ms": 15.0},
            {"paper_id": "P_OK", "latency_ms": 15.0, "f1_score": 0.91},
        ]),
        encoding="utf-8",
    )
    res = read_papers(tmp_path, "data/bad_metrics.json")
    assert res["ok"] is True
    assert [r["paper_id"] for r in res["records"]] == ["P_OK"]
    assert len(res["quarantined"]) == 4

    (data_dir / "wrong_root.json").write_text('{"paper_id": "P1"}', encoding="utf-8")
    bad_root = read_papers(tmp_path, "data/wrong_root.json")
    assert bad_root["ok"] is False and bad_root["error"] == "SchemaError"

    assert read_papers(tmp_path, "../../etc/passwd")["error"] == "PermissionError"
    assert list_dir(tmp_path, "../../")["error"] == "PermissionError"
    assert write_report(tmp_path, "../../escape.md", "nope")["error"] == "PermissionError"


def test_find_pareto_frontier_and_bibtex_export(tmp_path: Path):
    records = [
        {"paper_id": "P_FAST", "title": "Fast Net", "latency_ms": 5.0, "f1_score": 0.86},
        {"paper_id": "P_BALANCED", "title": "Balanced Net", "latency_ms": 15.0, "f1_score": 0.94},
        {"paper_id": "P_DOMINATED", "title": "Dominated Net", "latency_ms": 20.0, "f1_score": 0.90},
        {"paper_id": "P_SLOW_HIGH", "title": "Slow High Net", "latency_ms": 70.0, "f1_score": 0.98},
        {"paper_id": "P_NAN", "title": "Corrupt Net", "latency_ms": 10.0, "f1_score": "NaN"},
    ]
    pareto = find_pareto_frontier(tmp_path, records)
    assert pareto["ok"] is True
    assert [r["paper_id"] for r in pareto["pareto_frontier"]] == ["P_FAST", "P_BALANCED", "P_SLOW_HIGH"]
    assert pareto["qualified_pareto_ids"] == ["P_FAST", "P_BALANCED"]
    assert len(pareto["quarantined"]) == 1

    qualified = [r for r in pareto["pareto_frontier"] if r["paper_id"] in pareto["qualified_pareto_ids"]]
    bib = export_bibtex_summary(tmp_path, qualified, "out/custom.bib")
    assert bib["ok"] is True and bib["entries_exported"] == 2
    bib_text = (tmp_path / "out" / "custom.bib").read_text(encoding="utf-8")
    assert "@article{P_FAST," in bib_text
    assert "@article{P_BALANCED," in bib_text

    escaped = export_bibtex_summary(tmp_path, qualified, "../../escape.bib")
    assert escaped["ok"] is False and escaped["error"] == "PermissionError"
