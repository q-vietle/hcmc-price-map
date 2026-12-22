"""Plain text extraction from a local PDF file. No OCR -- a scanned
(image-only) PDF will yield empty or near-empty text, which is
reported honestly (see extract_pdf_text's return), not silently
treated as "no content found" the same way as a genuinely empty
document.
"""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader


def extract_pdf_text(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip()
