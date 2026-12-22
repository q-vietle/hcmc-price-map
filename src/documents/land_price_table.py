"""Read the official land price table of Ho Chi Minh City from its PDF.

    python -m src.documents.cli ingest --pdf FILE --source-url URL \\
        --published-at 2025-12-26 --effective-at 2026-01-01

Resolution 87/2025/NQ-HDND of the People's Council. Legal texts are not
protected by copyright in Viet Nam (Law on Intellectual Property, article 15).
Every page gets a status: processed, out of scope or not processed. The table
is not used for the estimates.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional

import psycopg
import pypdf

DOCUMENT_TYPE = "official_land_price_table"
VERIFICATION_LEVEL = "official_government_source"
LICENSE_BASIS = (
    "Legal/administrative document (Nghi quyet of HCMC People's Council) -- "
    "excluded from copyright protection under Vietnam's Law on Intellectual "
    "Property Article 15 ('van ban quy pham phap luat, van ban hanh chinh'); "
    "fetched from the official Government Portal CDN (xdcs.cdnchinhphu.vn)."
)

_APPENDIX_HEADER_RE = re.compile(r"^\s*Phụ lục\s+([IVX]+)\s*$", re.MULTILINE)
_WARD_HEADER_RE = re.compile(r"BẢNG GIÁ ĐẤT\s+(.+?)\s*\n", re.IGNORECASE)
_ROW_START_RE = re.compile(r"^\s*(\d{1,4})\s+[A-Za-zÀ-ỹ]")
_PRICE_TOKEN_RE = r"\d{1,3}(?:\.\d{3})+"
_ROW_3PRICE_RE = re.compile(
    rf"^\s*(\d{{1,4}})\s+(.+?)\s+({_PRICE_TOKEN_RE})\s+({_PRICE_TOKEN_RE})\s+({_PRICE_TOKEN_RE})\s*$"
)
_ROW_2PRICE_RE = re.compile(
    rf"^\s*(\d{{1,4}})\s+(.+?)\s+({_PRICE_TOKEN_RE})\s+({_PRICE_TOKEN_RE})\s*$"
)

# "Phu luc II" pages cover HCMC's traditional (pre-2025-merger) extent --
# the only appendix parsed into structured rows. III/IV cover the newly
# merged Binh Duong / Ba Ria-Vung Tau wards -- same street-table format,
# deliberately out of scope (see module docstring).
IN_SCOPE_APPENDIX = "II"
KNOWN_TABLE_APPENDICES = ("II", "III", "IV")


def _price_to_int(token: str) -> int:
    return int(token.replace(".", ""))


@dataclass(frozen=True)
class PriceRow:
    page_number: int
    row_stt: Optional[int]
    ward_raw: str
    location_raw: str
    price_residential_thousand_vnd_per_m2: Optional[int]
    price_commercial_thousand_vnd_per_m2: Optional[int]
    price_production_thousand_vnd_per_m2: Optional[int]


@dataclass
class PageResult:
    page_number: int
    processing_status: str  # 'processed' | 'out_of_scope' | 'unprocessed'
    section_label: Optional[str]
    raw_text: str
    rows: list[PriceRow] = field(default_factory=list)
    n_row_start_lines: int = 0
    n_rows_matched: int = 0


@dataclass
class IngestSummary:
    document_id: str
    n_pages: int
    n_pages_processed: int
    n_pages_out_of_scope: int
    n_pages_unprocessed: int
    n_rows_extracted: int
    n_row_start_lines_in_scope: int
    n_rows_matched_in_scope: int


def read_pdf_page_texts(pdf_path: Path) -> list[str]:
    """Layout-mode extraction -- preserves column spacing far better than
    plain extract_text() for this document's multi-column tables (plain
    mode interleaves cells unpredictably; layout mode keeps a row's
    street name and its trailing price numbers on a recognizable line).
    """
    reader = pypdf.PdfReader(str(pdf_path))
    return [page.extract_text(extraction_mode="layout") for page in reader.pages]


def file_sha256(pdf_path: Path) -> str:
    digest = hashlib.sha256()
    with pdf_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def classify_appendix_ranges(page_texts: list[str]) -> dict[int, Optional[str]]:
    """Which appendix (roman numeral) each page belongs to, by scanning
    for real "Phụ lục <ROMAN>" heading lines (anchored to a line by
    itself, not a stray roman-numeral substring inside body text) and
    carrying the current appendix forward until the next heading.
    """
    current: Optional[str] = None
    result: dict[int, Optional[str]] = {}
    for i, text in enumerate(page_texts):
        match = _APPENDIX_HEADER_RE.search(text)
        if match:
            current = match.group(1)
        result[i] = current
    return result


def _extract_ward(text: str) -> Optional[str]:
    match = _WARD_HEADER_RE.search(text)
    return match.group(1).strip() if match else None


def parse_page_rows(page_number: int, text: str, ward_raw: str) -> tuple[list[PriceRow], int, int]:
    """Row-level parse of one Phụ lục II page. Returns (rows, n_row_start_lines,
    n_matched) -- the coverage denominator/numerator this module reports
    honestly rather than assuming every row-start line parsed.
    """
    collapsed = re.sub(r"\s+", " ", text).upper()
    has_residential = "ĐẤT Ở" in collapsed
    rows: list[PriceRow] = []
    n_starts = 0
    n_matched = 0
    for line in text.split("\n"):
        if not _ROW_START_RE.match(line):
            continue
        n_starts += 1
        match = _ROW_3PRICE_RE.match(line) if has_residential else _ROW_2PRICE_RE.match(line)
        if not match:
            continue
        n_matched += 1
        stt = int(match.group(1))
        location_raw = match.group(2).strip()
        if has_residential:
            res, comm, prod = (_price_to_int(match.group(i)) for i in (3, 4, 5))
        else:
            res = None
            comm, prod = (_price_to_int(match.group(i)) for i in (3, 4))
        rows.append(PriceRow(
            page_number=page_number, row_stt=stt, ward_raw=ward_raw, location_raw=location_raw,
            price_residential_thousand_vnd_per_m2=res,
            price_commercial_thousand_vnd_per_m2=comm,
            price_production_thousand_vnd_per_m2=prod,
        ))
    return rows, n_starts, n_matched


def process_document(page_texts: list[str]) -> list[PageResult]:
    appendix_by_page = classify_appendix_ranges(page_texts)
    results = []
    for i, text in enumerate(page_texts):
        appendix = appendix_by_page[i]
        if appendix == IN_SCOPE_APPENDIX:
            ward_raw = _extract_ward(text) or "(unknown ward on this page)"
            rows, n_starts, n_matched = parse_page_rows(i, text, ward_raw)
            results.append(PageResult(
                page_number=i, processing_status="processed",
                section_label=f"Phụ lục {appendix} -- {ward_raw}", raw_text=text,
                rows=rows, n_row_start_lines=n_starts, n_rows_matched=n_matched,
            ))
        elif appendix in KNOWN_TABLE_APPENDICES:
            # Same street-table format, but the newly-merged (non-traditional-
            # HCMC) wards -- readable, deliberately out of this project's scope.
            results.append(PageResult(
                page_number=i, processing_status="out_of_scope",
                section_label=f"Phụ lục {appendix} (out of scope -- outside traditional HCMC extent)",
                raw_text=text,
            ))
        else:
            results.append(PageResult(
                page_number=i, processing_status="unprocessed",
                section_label=f"Phụ lục {appendix}" if appendix else None, raw_text=text,
            ))
    return results


def store_document(
    conn: psycopg.Connection, document_id: str, title: str, source_url: str, sha256: str, n_pages: int,
    published_at: Optional[date], effective_at: Optional[date],
) -> None:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO reference_documents
                (document_id, document_type, title, source_url, file_sha256, n_pages,
                 published_at, effective_at, verification_level, license_basis)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (document_id, DOCUMENT_TYPE, title, source_url, sha256, n_pages,
             published_at, effective_at, VERIFICATION_LEVEL, LICENSE_BASIS),
        )
    conn.commit()


def store_pages_and_rows(conn: psycopg.Connection, document_id: str, results: list[PageResult]) -> IngestSummary:
    n_processed = n_out_of_scope = n_unprocessed = 0
    n_rows_total = 0
    n_starts_total = n_matched_total = 0
    with conn.cursor() as cur:
        for page in results:
            cur.execute(
                "INSERT INTO reference_document_pages (document_id, page_number, section_label, processing_status, raw_text) "
                "VALUES (%s, %s, %s, %s, %s)",
                (document_id, page.page_number, page.section_label, page.processing_status, page.raw_text),
            )
            if page.processing_status == "processed":
                n_processed += 1
                n_starts_total += page.n_row_start_lines
                n_matched_total += page.n_rows_matched
                for row in page.rows:
                    cur.execute(
                        """
                        INSERT INTO official_land_prices
                            (document_id, page_number, row_stt, ward_raw, location_raw,
                             price_residential_thousand_vnd_per_m2, price_commercial_thousand_vnd_per_m2,
                             price_production_thousand_vnd_per_m2)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        (document_id, row.page_number, row.row_stt, row.ward_raw, row.location_raw,
                         row.price_residential_thousand_vnd_per_m2, row.price_commercial_thousand_vnd_per_m2,
                         row.price_production_thousand_vnd_per_m2),
                    )
                    n_rows_total += 1
            elif page.processing_status == "out_of_scope":
                n_out_of_scope += 1
            else:
                n_unprocessed += 1
    conn.commit()
    return IngestSummary(
        document_id=document_id, n_pages=len(results), n_pages_processed=n_processed,
        n_pages_out_of_scope=n_out_of_scope, n_pages_unprocessed=n_unprocessed,
        n_rows_extracted=n_rows_total, n_row_start_lines_in_scope=n_starts_total,
        n_rows_matched_in_scope=n_matched_total,
    )


def ingest(
    conn: psycopg.Connection, pdf_path: Path, document_id: str, title: str, source_url: str,
    published_at: Optional[date], effective_at: Optional[date],
) -> IngestSummary:
    sha256 = file_sha256(pdf_path)
    page_texts = read_pdf_page_texts(pdf_path)
    results = process_document(page_texts)
    store_document(conn, document_id, title, source_url, sha256, len(page_texts), published_at, effective_at)
    return store_pages_and_rows(conn, document_id, results)
