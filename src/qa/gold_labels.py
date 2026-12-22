"""The gold-label record schema, and I/O for the annotation
sample and the filled-in labels.

GoldLabel is deliberately schema-light (a dict of field_name -> gold
value, not one column per extraction field) -- an annotator only fills
in the fields they actually judged, and a field never judged stays
genuinely absent rather than defaulting to some placeholder that could
be mistaken for a real "no annotator disagreed" signal.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from src.qa.redaction import redact_contacts
from src.qa.sampling import SampleResult, difficulty_tags

# Fields a person can label.
ANNOTATABLE_FIELDS = (
    "property_type", "transaction_type", "total_price_vnd", "area_m2", "area_basis",
    "street", "ward", "district_raw", "legal_status", "project_name",
)


class FieldLabel(BaseModel):
    gold_value: Optional[Any] = Field(default=None, description="The annotator's judged correct value, or null if genuinely undeterminable from the source text")
    reviewed: bool = False
    confidence: Optional[str] = Field(default=None, description="'high'/'medium'/'low' -- the annotator's own confidence, not a computed score")
    notes: Optional[str] = None

    @property
    def is_judged(self) -> bool:
        # Non-null values retain compatibility with the original label format.
        return self.reviewed or self.gold_value is not None


class GoldLabel(BaseModel):
    listing_id: str
    split: Literal["dev", "audit"] = Field(description="'dev' or 'audit' -- see sampling.select_stratified_sample")
    difficulty_tags: list[str] = Field(default_factory=list)
    annotator: Optional[str] = Field(default=None, description="Who judged this record -- null until actually annotated")
    annotated_at: Optional[str] = None
    annotation_version: Optional[str] = None
    review_flags: list[str] = Field(default_factory=list)
    fields: dict[str, FieldLabel] = Field(default_factory=dict)
    disagreement_notes: Optional[str] = Field(
        default=None,
        description="How a disagreement between two annotators (if a record was double-labeled) was resolved .",
    )


def write_sample_for_annotation(sample: SampleResult, path: Path) -> None:
    """Writes one JSON line per sampled row: the raw text and current
    extraction (for context), an EMPTY `fields` dict ready for an
    annotator to fill in, and the difficulty tags that got it selected.
    Never pre-fills a gold_value -- that would defeat the point of an
    independent check. Phone numbers and emails are hidden, because the
    sample may be shared (see src/qa/redaction.py).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for split_name, rows in (("dev", sample.dev), ("audit", sample.audit)):
            for row in rows:
                record = GoldLabel(
                    listing_id=row["listing_id"],
                    split=split_name,
                    difficulty_tags=difficulty_tags(row),
                    fields={name: FieldLabel() for name in ANNOTATABLE_FIELDS},
                )
                out = record.model_dump(mode="json")
                out["_context"] = {
                    "source": row.get("source"),
                    "title_raw": redact_contacts(row.get("title_raw")),
                    "description_raw": redact_contacts(row.get("description_raw")),
                    "price_text_raw": row.get("price_text_raw"),
                    "area_text_raw": row.get("area_text_raw"),
                    "location_text_raw": row.get("location_text_raw"),
                    "current_extraction": {name: row.get(name) for name in ANNOTATABLE_FIELDS},
                }
                handle.write(json.dumps(out, ensure_ascii=False) + "\n")


def load_gold_labels(path: Path) -> list[GoldLabel]:
    labels = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            data.pop("_context", None)
            labels.append(GoldLabel.model_validate(data))
    ids = [label.listing_id for label in labels]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate listing IDs in gold labels would inflate QA counts")
    return labels


def annotated_only(labels: list[GoldLabel]) -> list[GoldLabel]:
    """Filters to labels an annotator has actually touched (annotator
    set, at least one judged field, including explicitly reviewed nulls) -- a report
    computed over the full sample would silently count every
    not-yet-annotated placeholder as "0 fields checked", understating
    how much real annotation work remains rather than showing it.
    """
    return [
        label
        for label in labels
        if label.annotator and any(f.is_judged for f in label.fields.values())
    ]
