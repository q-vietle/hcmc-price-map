"""An Excel sheet for a person to label listings by hand, and its scoring.

    python -m src.qa.label_sheet make --n 150
    python -m src.qa.label_sheet score

`make` draws a simple random sample of real listings, so the accuracy it
leads to applies to the whole dataset. It writes two files in labels/,
which git ignores because the sheet contains listing text:

    listings_to_label.xlsx   what the person reads and fills in
    system_answers.json      what the pipeline extracted, kept apart so
                             that it cannot influence the person

`score` compares the two and prints the share the pipeline got right.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Optional

from src.entity_resolution.standardize import standardize_street, standardize_ward
from src.normalization import strip_accents
from src.qa.redaction import redact_contacts

FOLDER = Path("labels")
SHEET = "listings_to_label.xlsx"
ANSWERS = "system_answers.json"

NOT_STATED = "not stated"
TYPES = ("land", "house", "apartment", "other")
# column heading -> field
QUESTIONS = {
    "Property type": "property_type",
    "Price (billion VND)": "total_price_vnd",
    "Area (m2)": "area_m2",
    "Street": "street",
    "Ward": "ward",
}
_READ = ("No.", "Title", "Listing text", "Price as written", "Area as written", "Location as written")
_WIDTHS = (6, 38, 90, 18, 18, 34, 16, 18, 12, 26, 22, 34)
_NAME_RE = re.compile(r"(?i)\b((?:lien he|liên hệ|lh|gặp|gap)\s*[:.]?\s*)((?:(?:anh|chị|chi|em|mr|ms|mrs)\.?\s+)?[^\W\d_]+(?:\s+[^\W\d_]+){0,2})")

_TITLED_RE = re.compile(r"\b(?:Mr|Ms|Mrs)\.?\s+[^\W\d_]+")
# "0909 123 456 Tùng", once the number is hidden
_UPPER = "A-Z" + "".join(c for c in map(chr, range(0xC0, 0x1EFA)) if c.isupper())
_AFTER_PHONE_RE = re.compile(
    rf"(\[phone removed\][\s\-–:]*(?:[ac]\.\s?)?)(?!Hiện)[{_UPPER}][^\W\d_]*(?:\s+[{_UPPER}][^\W\d_]*){{0,2}}"
)


def clean(text: Optional[str]) -> str:
    """Listing text without phone numbers, emails or "contact <name>"."""
    text = re.sub(r"<[^>]+>", " ", redact_contacts(text) or "")
    text = _NAME_RE.sub(lambda m: m.group(1) + "[name removed]", text)
    text = _TITLED_RE.sub("[name removed]", text)
    text = _AFTER_PHONE_RE.sub(lambda m: m.group(1) + "[name removed]", text)
    text = re.sub(r"[ \t]+", " ", text).strip()
    return "'" + text if text[:1] in "=+-@" and text else text  # never an Excel formula


def draw(rows: list[dict], n: int, skip: frozenset[str] = frozenset(), seed: int = 2026) -> list[dict]:
    pool = sorted((r for r in rows if r["listing_id"] not in skip), key=lambda r: r["listing_id"])
    return random.Random(seed).sample(pool, min(n, len(pool)))


def make(rows: list[dict], folder: Path = FOLDER) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    folder.mkdir(parents=True, exist_ok=True)
    if (folder / SHEET).exists():
        raise SystemExit(f"{folder / SHEET} already exists. Move or rename it first, so no labels are lost.")
    book = Workbook()
    guide = book.active
    guide.title = "How to label"
    for line in (
        "Read each listing and fill in the five yellow columns on the next tab.",
        "Write what the listing says, even if it looks wrong. Do not look anything up.",
        f'If the listing does not say, type "{NOT_STATED}". Leave a cell empty only if you have not done it yet.',
        "Price: the total price in billion VND, for example 5.35. If only a price per m2 is given, multiply it by the area.",
        "Area: the land area for land and houses, the flat size for apartments.",
        "Street and ward: just the name, for example Nguyen Van Qua. Accents and capital letters do not matter.",
        "Notes are optional. Save the file and close it before scoring.",
    ):
        guide.append([line])
    guide.column_dimensions["A"].width = 110

    ws = book.create_sheet("Listings")
    ws.append([*_READ, *QUESTIONS, "Notes"])
    yellow, first = PatternFill("solid", fgColor="FFF7D6"), len(_READ) + 1
    for i, r in enumerate(rows, 1):
        ws.append([i, clean(r["title_raw"]), clean(r["description_raw"])[:6000], clean(r["price_text_raw"]),
                   clean(r["area_text_raw"]), clean(r["location_text_raw"])])
        text = str(ws.cell(i + 1, 3).value or "")
        lines = text.count("\n") + len(text) // 95 + 2
        ws.row_dimensions[i + 1].height = min(400, max(60, 15 * lines))
        for c in range(1, first + len(QUESTIONS) + 1):
            cell = ws.cell(i + 1, c)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if first <= c < first + len(QUESTIONS):
                cell.fill = yellow
    for c, width in enumerate(_WIDTHS, 1):
        ws.column_dimensions[get_column_letter(c)].width = width
        ws.cell(1, c).font = Font(bold=True)
        ws.cell(1, c).alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "C2"
    options = DataValidation(type="list", formula1='"' + ",".join((*TYPES, NOT_STATED)) + '"', allow_blank=True)
    ws.add_data_validation(options)
    column = get_column_letter(first)
    options.add(f"{column}2:{column}{len(rows) + 1}")
    book.active = 1
    book.save(folder / SHEET)

    answers = [{"no": i, "listing_id": r["listing_id"], **{f: r.get(f) for f in QUESTIONS.values()}} for i, r in enumerate(rows, 1)]
    (folder / ANSWERS).write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")


def _number(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"\d+(?:[.,]\d+)?", str(value))
    return float(match.group().replace(",", ".")) if match else None


def agrees(field: str, person: Any, system: Any) -> bool:
    missing = system is None or system != system or system == ""
    if strip_accents(str(person)).strip().lower() == NOT_STATED:
        return missing
    if missing:
        return False
    if field in ("total_price_vnd", "area_m2"):
        said = _number(person)
        if said is None:
            raise ValueError(f"{person!r} is not a number")
        said *= 1e9 if field == "total_price_vnd" else 1
        return abs(said - float(system)) <= 0.01 * max(said, float(system))
    if field in ("street", "ward"):
        fold = standardize_street if field == "street" else standardize_ward
        said, extracted = (re.sub(r"^(?:xa|thi tran)\s+", "", fold(str(v)) or "") for v in (person, system))
        return said == extracted
    return str(person).strip().lower() == str(system).strip().lower()


def interval(right: int, n: int) -> tuple[float, float]:
    """95% Wilson interval for a share."""
    z, p = 1.96, right / n
    mid, half = p + z * z / (2 * n), z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5
    return (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)


def score(folder: Path = FOLDER) -> dict:
    from openpyxl import load_workbook

    system = {a["no"]: a for a in json.loads((folder / ANSWERS).read_text(encoding="utf-8"))}
    ws = load_workbook(folder / SHEET, read_only=True, data_only=True)["Listings"]
    rows = ws.iter_rows(values_only=True)
    head = list(next(rows))
    done, wrong = {f: [0, 0] for f in QUESTIONS.values()}, []
    for row in rows:
        if row[0] is None:
            continue
        for title, field in QUESTIONS.items():
            person = row[head.index(title)]
            if person is None or not str(person).strip():
                continue
            try:
                ok = agrees(field, person, system[row[0]][field])
            except ValueError as error:
                raise SystemExit(f"Row {row[0]}, {title}: {error}") from None
            done[field][0] += ok
            done[field][1] += 1
            if not ok:
                wrong.append({"no": row[0], "field": field, "person": person, "system": system[row[0]][field]})
    fields = {}
    for field, (right, n) in done.items():
        if n:
            low, high = interval(right, n)
            fields[field] = {"labelled": n, "right": right, "share": round(right / n, 3), "low": round(low, 3), "high": round(high, 3)}
    return {"listings": len(system), "fields": fields, "wrong": wrong}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("make", "score"))
    parser.add_argument("--n", type=int, default=150)
    parser.add_argument("--skip", type=Path, help="JSONL of listings labelled before, to leave out")
    args = parser.parse_args()
    if args.command == "make":
        from src.db.connection import connect
        from src.qa.cli import fetch_candidate_rows

        skip = frozenset()
        if args.skip:
            skip = frozenset(json.loads(line)["listing_id"] for line in args.skip.read_text(encoding="utf-8").splitlines() if line.strip())
        conn = connect()
        try:
            rows = draw(fetch_candidate_rows(conn), args.n, skip)
        finally:
            conn.close()
        make(rows)
        print(f"{len(rows)} listings -> {FOLDER / SHEET}")
        return
    result = score()
    for field, r in result["fields"].items():
        print(f"{field:16} {r['share']:.0%} right ({r['right']} of {r['labelled']}), 95% interval {r['low']:.0%} to {r['high']:.0%}")
    (FOLDER / "score.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Every disagreement is listed in {FOLDER / 'score.json'}")


if __name__ == "__main__":
    main()
