"""Ingest one document (a local PDF or plain-text file) into the
`documents` table.

    python -m src.documents.ingest --pdf path/to/report.pdf --source-type report
    python -m src.documents.ingest --text path/to/notes.txt --source-type project_website

No web fetching here yet -- no real report/PDF/project-website source
has been identified for this project (unlike the listing collectors in
src/collection/, which each went through a robots.txt check before
being built; a URL-fetching path for documents should get the same
treatment once a real source exists, not before). This CLI covers the
part that's real right now: storing and extracting from a document
someone already has, e.g. a downloaded project brochure PDF.

Raw text is always stored, even if extraction fails or Ollama is
unreachable -- extraction_source stays NULL in that case rather than
blocking ingestion, the same "raw survives regardless" principle as
the listing pipeline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.db.connection import connect
from src.documents.extract import DocumentExtractionError, extract_document_fields
from src.documents.pdf_text import extract_pdf_text
from src.extraction.llm import is_ollama_reachable


def _document_id(source_type: str, identity: str) -> str:
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return f"{source_type}_{digest}"


def ingest_file(
    file_path: Path,
    source_type: str,
    title: Optional[str] = None,
    property_id: Optional[str] = None,
    use_llm: bool = True,
) -> str:
    if file_path.suffix.lower() == ".pdf":
        raw_text = extract_pdf_text(file_path)
    else:
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")

    if not raw_text.strip():
        raise ValueError(
            f"{file_path} produced no extractable text (a scanned/image-only PDF has no OCR here)"
        )

    document_id = _document_id(source_type, str(file_path.resolve()))
    extraction_source: Optional[str] = None
    extracted_fields: Optional[dict] = None

    if use_llm and is_ollama_reachable():
        try:
            extracted_fields = extract_document_fields(raw_text)
            extraction_source = "llm"
        except DocumentExtractionError as exc:
            print(f"Extraction failed for {file_path} ({exc}); storing raw text only")
    elif use_llm:
        print("Ollama not reachable; storing raw text only, no extraction")

    conn = connect()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO documents
                    (document_id, source_type, source_url, file_path, title, retrieved_at,
                     raw_text, extraction_source, extracted_fields, property_id)
                VALUES (%(document_id)s, %(source_type)s, NULL, %(file_path)s, %(title)s, %(retrieved_at)s,
                        %(raw_text)s, %(extraction_source)s, %(extracted_fields)s, %(property_id)s)
                ON CONFLICT (document_id) DO UPDATE SET
                    raw_text = EXCLUDED.raw_text,
                    extraction_source = EXCLUDED.extraction_source,
                    extracted_fields = EXCLUDED.extracted_fields
                """,
                {
                    "document_id": document_id,
                    "source_type": source_type,
                    "file_path": str(file_path),
                    "title": title,
                    "retrieved_at": datetime.now(timezone.utc),
                    "raw_text": raw_text,
                    "extraction_source": extraction_source,
                    "extracted_fields": json.dumps(extracted_fields) if extracted_fields else None,
                    "property_id": property_id,
                },
            )
        conn.commit()
    finally:
        conn.close()

    return document_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pdf", type=Path, help="Path to a local PDF file")
    group.add_argument("--text", type=Path, help="Path to a local plain-text file")
    parser.add_argument(
        "--source-type", required=True, choices=["report", "pdf", "project_website"]
    )
    parser.add_argument("--title", default=None)
    parser.add_argument("--property-id", default=None, help="Link to an existing properties.property_id")
    parser.add_argument("--no-llm", action="store_true", help="Store raw text only, skip extraction")
    args = parser.parse_args()

    file_path = args.pdf or args.text
    document_id = ingest_file(
        file_path,
        source_type=args.source_type,
        title=args.title,
        property_id=args.property_id,
        use_llm=not args.no_llm,
    )
    print(f"Ingested {file_path} -> documents.document_id = {document_id}")


if __name__ == "__main__":
    main()
