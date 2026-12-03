"""Test chunk overlap, idempotent upsert, and grounded citations."""

from __future__ import annotations

from pathlib import Path
from ingest import chunk_text, ingest_directory
from query import retrieve_context, synthesize_answer


def test_chunk_overlap_preserves_boundary():
    sample = " ".join(f"word{i}" for i in range(150))
    chunks = chunk_text(sample, chunk_size=200, overlap=40)
    assert len(chunks) >= 3
    # Verify tail of chunk 0 overlaps head of chunk 1
    assert any(tok in chunks[1] for tok in chunks[0].split()[-4:])


def test_ingest_is_idempotent(tmp_path: Path):
    kb = Path(__file__).resolve().parent / "knowledge_base"
    db = tmp_path / "chroma_test"
    first_count = ingest_directory(kb_dir=kb, db_dir=db)
    second_count = ingest_directory(kb_dir=kb, db_dir=db)
    assert first_count > 0
    assert first_count == second_count


def test_retrieval_hits_irf540n_and_cites_source(tmp_path: Path):
    kb = Path(__file__).resolve().parent / "knowledge_base"
    db = tmp_path / "chroma_test"
    ingest_directory(kb_dir=kb, db_dir=db)

    hits = retrieve_context("What is the maximum drain-source voltage Vds of IRF540N MOSFET?", db_dir=db, top_k=3)
    assert hits, "Expected at least one semantic match"
    assert hits[0]["source"] == "irf540n_mosfet.md"
    assert "100 V" in hits[0]["text"]

    ans = synthesize_answer("What is max Vds of IRF540N?", hits, mock_llm=True)
    assert "[irf540n_mosfet.md]" in ans


def test_retrieval_hits_pdf_and_xlsx_in_kb(tmp_path: Path):
    import pytest

    kb = Path(__file__).resolve().parent / "knowledge_base"
    pdf_path = kb / "ROOPA RESUME-2022u.pdf"
    xlsx_path = kb / "lessthan 65% as on 19.11.26.xlsx"
    if not (pdf_path.exists() and xlsx_path.exists()):
        pytest.skip("Local untracked PDF/XLSX sample files not present")

    pytest.importorskip("pymupdf")
    pytest.importorskip("openpyxl")

    db = tmp_path / "chroma_multi"
    ingest_directory(kb_dir=kb, db_dir=db)

    pdf_hits = retrieve_context(
        "What is Roopa's M.Tech CGPA?",
        db_dir=db,
        top_k=3,
        file_type_filter="pdf",
    )
    assert pdf_hits
    assert pdf_hits[0]["source"] == "ROOPA RESUME-2022u.pdf"
    assert "8.23" in pdf_hits[0]["text"]

    xlsx_hits = retrieve_context(
        "Which student has AUID AIT26BECS008 in CSE branch?",
        db_dir=db,
        top_k=3,
        file_type_filter=".xlsx",
    )
    assert xlsx_hits
    assert xlsx_hits[0]["source"] == "lessthan 65% as on 19.11.26.xlsx"
    assert "DISHAN P" in xlsx_hits[0]["text"]
    assert "BRANCH -CSE" in xlsx_hits[0]["text"]


def test_ingest_supports_diverse_formats_and_cleanup(tmp_path: Path):
    import json

    kb = tmp_path / "kb"
    nested = kb / "nested"
    nested.mkdir(parents=True)
    db = tmp_path / "db"

    # CSV, JSON, HTML, extensionless text, empty file, binary image
    (kb / "sensors.csv").write_text("Sensor,Protocol,Voltage\nBME280,I2C,3.3V\n", encoding="utf-8")
    (kb / "config.json").write_text(json.dumps({"device": "ESP32-C6", "wifi": "Wi-Fi 6"}), encoding="utf-8")
    (kb / "note.html").write_text("<html><body><h1>Lab Safety</h1><p>Wear ESD strap.</p></body></html>", encoding="utf-8")
    (nested / "README").write_text("Extensionless guide: use 115200 baud for UART.", encoding="utf-8")
    (kb / "empty_file").write_bytes(b"")
    (kb / "diagram.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    expected_count = 4

    try:
        from docx import Document as DocxDocument

        doc = DocxDocument()
        doc.add_paragraph("Project Alpha uses an STM32H7 microcontroller.")
        doc.save(str(kb / "spec.docx"))
        has_docx = True
        expected_count += 1
    except ImportError:
        has_docx = False

    try:
        from pptx import Presentation

        prs = Presentation()
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = "Power Budget"
        slide.placeholders[1].text = "Total sleep current is 18 microamps."
        prs.save(str(kb / "slides.pptx"))
        has_pptx = True
        expected_count += 1
    except ImportError:
        has_pptx = False

    try:
        import openpyxl

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Inventory"
        ws.append(["Part", "Qty"])
        ws.append(["LM358", 42])
        wb.save(str(kb / "parts.xlsx"))
        has_xlsx = True
        expected_count += 1
    except ImportError:
        has_xlsx = False

    count1 = ingest_directory(kb_dir=kb, db_dir=db)
    assert count1 >= expected_count

    assert "BME280" in retrieve_context("What voltage does BME280 use?", db_dir=db, top_k=1)[0]["text"]
    assert "Wi-Fi 6" in retrieve_context("ESP32-C6 wifi", db_dir=db, top_k=1)[0]["text"]
    assert "ESD strap" in retrieve_context("Lab safety ESD", db_dir=db, top_k=1)[0]["text"]
    assert "115200" in retrieve_context("UART baud rate", db_dir=db, top_k=1)[0]["text"]
    if has_docx:
        assert "STM32H7" in retrieve_context("Project Alpha microcontroller", db_dir=db, top_k=1)[0]["text"]
    if has_pptx:
        assert "18 microamps" in retrieve_context("Total sleep current", db_dir=db, top_k=1)[0]["text"]
    if has_xlsx:
        assert "42" in retrieve_context("LM358 inventory qty", db_dir=db, top_k=1)[0]["text"]

    # Deleting a file removes its stale chunks on next ingest.
    (kb / "note.html").unlink()
    count2 = ingest_directory(kb_dir=kb, db_dir=db)
    assert count2 < count1
    assert not retrieve_context("Wear ESD strap", db_dir=db, source_filter="note.html")

