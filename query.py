"""Retrieve matching multi-format chunks from ChromaDB and write cited replies."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
from typing import Any

import chromadb
import requests
from dotenv import load_dotenv

DEFAULT_DB_DIR = Path(__file__).resolve().parent / "chroma_db"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "with",
}


def _extract_query_terms(question: str) -> list[str]:
    """Extract normalized alphanumeric keywords for lightweight lexical reranking."""
    tokens = re.findall(r"[a-z0-9._%-]{2,}", question.lower())
    return [tok for tok in tokens if tok not in _STOPWORDS]


def _build_where_filter(
    source_filter: str | None = None,
    file_type_filter: str | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB metadata filter from optional source/file_type constraints."""
    clauses: list[dict[str, Any]] = []
    if source_filter:
        clauses.append({"source": source_filter})
    if file_type_filter:
        normalized = file_type_filter.lower().strip()
        if normalized != "no_ext" and not normalized.startswith("."):
            normalized = f".{normalized}"
        clauses.append({"file_type": normalized})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def retrieve_context(
    question: str,
    db_dir: Path = DEFAULT_DB_DIR,
    top_k: int = 5,
    max_distance: float = 1.65,
    collection_name: str = "ece_knowledge",
    source_filter: str | None = None,
    file_type_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Query ChromaDB with optional metadata filters and keyword-aware reranking."""
    if not question.strip() or not db_dir.exists():
        return []

    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection(collection_name)
    count = collection.count()
    if count == 0:
        return []

    where = _build_where_filter(source_filter=source_filter, file_type_filter=file_type_filter)
    candidate_k = min(max(top_k * 5, 25), count)

    query_kwargs: dict[str, Any] = {
        "query_texts": [question],
        "n_results": candidate_k,
        "include": ["documents", "metadatas", "distances"],
    }
    if where is not None:
        query_kwargs["where"] = where

    res = collection.query(**query_kwargs)
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    terms = _extract_query_terms(question)
    id_terms = [t for t in terms if any(ch.isdigit() for ch in t) or len(t) >= 8]
    scored_hits: list[tuple[float, dict[str, Any]]] = []

    for doc, meta, dist in zip(docs, metas, dists):
        dist_val = float(dist)
        if dist_val > max_distance:
            continue

        meta = meta or {}
        source = str(meta.get("source", "unknown"))
        haystack = f"{source.lower()} {doc.lower()}"
        overlap_ratio = (
            sum(1 for t in terms if t in haystack) / len(terms)
            if terms
            else 0.0
        )
        id_ratio = (
            sum(1 for t in id_terms if t in haystack) / len(id_terms)
            if id_terms
            else 0.0
        )
        rank_score = dist_val - (0.15 * overlap_ratio) - (0.25 * id_ratio)

        hit: dict[str, Any] = {
            "source": source,
            "distance": round(dist_val, 4),
            "text": doc,
        }
        if meta.get("file_type"):
            hit["file_type"] = meta["file_type"]
        if meta.get("location"):
            hit["location"] = meta["location"]
        scored_hits.append((rank_score, hit))

    scored_hits.sort(key=lambda item: (item[0], item[1]["distance"]))
    return [hit for _, hit in scored_hits[:top_k]]


def _format_citation(chunk: dict[str, Any]) -> str:
    """Format a source citation with optional page/sheet/slide location."""
    loc = chunk.get("location")
    return f"{chunk['source']} | {loc}" if loc else str(chunk["source"])


def synthesize_answer(
    question: str,
    chunks: list[dict[str, Any]],
    mock_llm: bool = False,
    max_tokens: int = 700,
) -> str:
    """Write a cited answer using only retrieved knowledge base chunks."""
    if not chunks:
        return "Insufficient evidence in the indexed knowledge base to answer that question."

    context_block = "\n\n".join(
        f"[{_format_citation(c)}] (dist={c['distance']}): {c['text']}"
        for c in chunks
    )
    load_dotenv()
    api_key = os.environ.get("GROQ_API_KEY", "").strip()

    if mock_llm or not api_key or api_key == "gsk_replace_with_your_real_key":
        top = chunks[0]
        header = f"Grounded Answer (from [{top['source']}]"
        if top.get("location"):
            header += f", {top['location']}"
        header += f", dist={top['distance']}):\n{top['text']}"
        if len(chunks) == 1:
            return header
        extras = "\n".join(
            f"- [{_format_citation(c)}] (dist={c['distance']}): {c['text']}"
            for c in chunks[1:]
        )
        return f"{header}\n\nAdditional Retrieved Context:\n{extras}"

    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer strictly using the provided knowledge base context "
                    "(which may include documents, PDFs, spreadsheets, resumes, code, or notes). "
                    "Cite the exact source filename in brackets, e.g. [irf540n_mosfet.md] or "
                    "[ROOPA RESUME-2022u.pdf]. If context is missing, say 'Insufficient evidence'."
                ),
            },
            {"role": "user", "content": f"Context:\n{context_block}\n\nQuestion: {question}"},
        ],
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }
    if "qwen" in model.lower():
        payload["reasoning_effort"] = "none"

    try:
        import time

        resp = None
        for attempt in range(4):
            resp = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=30,
            )
            if resp.status_code != 429 or attempt == 3:
                break
            wait_s = min(float(resp.headers.get("Retry-After", 4 * (attempt + 1))), 25.0)
            time.sleep(wait_s)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]
    except requests.RequestException as exc:
        return f"Groq API request failed ({exc}). Retrieved context:\n\n{context_block}"


def _run_single_query(question: str, args: argparse.Namespace) -> None:
    """Execute retrieval + synthesis for a single question and print results."""
    chunks = retrieve_context(
        question,
        db_dir=args.db_dir,
        top_k=args.top_k,
        max_distance=args.max_distance,
        collection_name=args.collection,
        source_filter=args.source,
        file_type_filter=args.file_type,
    )
    print(f"Retrieved {len(chunks)} chunks:")
    for c in chunks:
        print(f" - [{_format_citation(c)}] dist={c['distance']}")
    print(
        "\n"
        + synthesize_answer(
            question,
            chunks,
            mock_llm=args.mock_llm,
            max_tokens=args.max_tokens,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Query multi-format Vector RAG pipeline.")
    parser.add_argument("question", nargs="?", type=str, help="Question to ask the knowledge base.")
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--collection", type=str, default="ece_knowledge")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-distance", type=float, default=1.65)
    parser.add_argument("--source", type=str, default=None, help="Filter by exact relative source path.")
    parser.add_argument("--file-type", type=str, default=None, help="Filter by file extension (e.g. .pdf, .xlsx).")
    parser.add_argument("--max-tokens", type=int, default=700)
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument("--interactive", action="store_true", help="Start an interactive Q&A prompt.")
    args = parser.parse_args()

    if args.interactive:
        print("Interactive RAG query mode (type 'exit' or 'quit' to stop).")
        while True:
            try:
                q = input("\nQuestion> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q or q.lower() in {"exit", "quit"}:
                break
            _run_single_query(q, args)
        return

    if not args.question:
        parser.error("Provide a question or use --interactive.")

    _run_single_query(args.question, args)


if __name__ == "__main__":
    main()
