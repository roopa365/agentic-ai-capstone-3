"""Capstone 3 (Research): Sandboxed benchmark, Pareto, and BibTeX tools."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

import chromadb


def _resolve_safe(workdir: Path, rel_path: str) -> Path:
    """Resolve rel_path strictly inside workdir, rejecting escapes."""
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise ValueError("Path must be a non-empty string.")
    root = workdir.resolve()
    candidate = Path(rel_path)
    target = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if root not in target.parents and target != root:
        raise PermissionError(f"Path '{rel_path}' escapes workspace.")
    return target


def _is_valid_metric(value: Any) -> bool:
    """Return True only for finite real numbers (excluding bool, null, NaN, inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _partition_papers(raw: list[Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split paper records into validated rows and quarantined bad rows."""
    valid: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    for idx, row in enumerate(raw):
        if not isinstance(row, dict) or not isinstance(row.get("paper_id"), str) or not row["paper_id"].strip():
            quarantined.append({"index": idx, "reason": "malformed_row"})
            continue
        if "latency_ms" not in row or "f1_score" not in row:
            quarantined.append({"index": idx, "paper_id": row.get("paper_id"), "reason": "missing_metric"})
            continue
        if not (_is_valid_metric(row["latency_ms"]) and _is_valid_metric(row["f1_score"])):
            quarantined.append({"index": idx, "paper_id": row.get("paper_id"), "reason": "NaN_or_non_numeric"})
            continue
        valid.append(row)
    return valid, quarantined


def list_dir(workdir: Path, directory: str = ".") -> dict[str, Any]:
    """List files and folders inside workdir safely."""
    try:
        target = _resolve_safe(workdir, directory)
        if not target.is_dir():
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing directory '{directory}'."}
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
        return {"ok": True, "entries": entries}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def read_papers(workdir: Path, filepath: str) -> dict[str, Any]:
    """Read and validate paper benchmark JSON, quarantining null/NaN/malformed rows."""
    try:
        target = _resolve_safe(workdir, filepath)
        if not target.is_file():
            data_dir = workdir / "data"
            hints = sorted(f"data/{p.name}" for p in data_dir.iterdir()) if data_dir.is_dir() else []
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing '{filepath}'.", "hints": hints}
        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected JSON array of paper abstracts."}
        valid, quarantined = _partition_papers(raw)
        return {"ok": True, "filepath": filepath, "records": valid, "quarantined": quarantined}
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": "SchemaError", "detail": f"Invalid JSON: {exc}"}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def query_standards(workdir: Path, query_text: str) -> dict[str, Any]:
    """Search the ChromaDB research standards collection."""
    try:
        if not isinstance(query_text, str) or not query_text.strip():
            return {"ok": True, "hits": []}
        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("research_specs")
        count = col.count()
        if count == 0:
            return {"ok": True, "hits": []}
        res = col.query(
            query_texts=[query_text],
            n_results=min(4, count),
            include=["documents", "metadatas", "distances"],
        )
        metas = (res.get("metadatas") or [[]])[0]
        return {
            "ok": True,
            "hits": [
                {
                    "source": (meta or {}).get("source", "unknown"),
                    "text": d,
                    "distance": round(float(dist), 4),
                }
                for d, meta, dist in zip(res["documents"][0], metas, res["distances"][0])
            ],
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def write_report(workdir: Path, filepath: str, content: str) -> dict[str, Any]:
    """Write a markdown/text report strictly inside workdir."""
    try:
        target = _resolve_safe(workdir, filepath)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def find_pareto_frontier(
    workdir: Path,
    records: list[dict[str, Any]],
    max_latency_ms: float = 50.0,
    min_f1: float = 0.85,
) -> dict[str, Any]:
    """Return non-dominated papers minimizing latency_ms and maximizing f1_score."""
    try:
        _ = workdir.resolve()
        if not isinstance(records, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected list of paper records."}

        valid, quarantined = _partition_papers(records)
        frontier: list[dict[str, Any]] = []
        for candidate in valid:
            c_lat = float(candidate["latency_ms"])
            c_f1 = float(candidate["f1_score"])
            dominated = any(
                float(other["latency_ms"]) <= c_lat
                and float(other["f1_score"]) >= c_f1
                and (float(other["latency_ms"]) < c_lat or float(other["f1_score"]) > c_f1)
                for other in valid
            )
            if not dominated:
                frontier.append(candidate)

        frontier.sort(key=lambda r: (float(r["latency_ms"]), -float(r["f1_score"])))
        qualified_pareto_ids = [
            r["paper_id"]
            for r in frontier
            if float(r["latency_ms"]) <= max_latency_ms and float(r["f1_score"]) >= min_f1
        ]
        return {
            "ok": True,
            "total_valid": len(valid),
            "pareto_frontier": frontier,
            "qualified_pareto_ids": qualified_pareto_ids,
            "quarantined": quarantined,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def _sanitize_bibtex_key(paper_id: str) -> str:
    """Convert paper_id to a valid BibTeX citation key."""
    cleaned = re.sub(r"[^A-Za-z0-9_:-]+", "_", paper_id.strip())
    return cleaned or "unknown_paper"


def export_bibtex_summary(
    workdir: Path,
    qualified_records: list[dict[str, Any]],
    filepath: str = "out/qualified_papers.bib",
) -> dict[str, Any]:
    """Generate BibTeX citations for qualified studies inside workdir."""
    try:
        target = _resolve_safe(workdir, filepath)
        if not isinstance(qualified_records, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected list of qualified paper records."}

        valid, quarantined = _partition_papers(qualified_records)
        entries: list[str] = []
        for rec in valid:
            key = _sanitize_bibtex_key(rec["paper_id"])
            title = rec.get("title", rec["paper_id"])
            authors = rec.get("authors", "ECE Research Group")
            year = rec.get("year", 2025)
            venue = rec.get("venue", "Edge AI Benchmark Proceedings")
            note_parts = [f"latency_ms={rec['latency_ms']}", f"f1_score={rec['f1_score']}"]
            if _is_valid_metric(rec.get("sram_kb")):
                note_parts.append(f"sram_kb={rec['sram_kb']}")
            if _is_valid_metric(rec.get("power_mw")):
                note_parts.append(f"power_mw={rec['power_mw']}")
            entries.append(
                f"@article{{{key},\n"
                f"  title = {{{title}}},\n"
                f"  author = {{{authors}}},\n"
                f"  journal = {{{venue}}},\n"
                f"  year = {{{year}}},\n"
                f"  note = {{{', '.join(note_parts)}}}\n"
                f"}}"
            )

        bib_text = "\n\n".join(entries) + ("\n" if entries else "")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(bib_text, encoding="utf-8")
        return {
            "ok": True,
            "filepath": filepath,
            "entries_exported": len(entries),
            "quarantined_skipped": len(quarantined),
            "bytes_written": len(bib_text.encode("utf-8")),
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_papers": read_papers,
    "query_standards": query_standards,
    "find_pareto_frontier": find_pareto_frontier,
    "export_bibtex_summary": export_bibtex_summary,
    "write_report": write_report,
}
