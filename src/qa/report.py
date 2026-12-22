"""Compute the per-field accuracy/evidence/missing-rate report from
whatever gold labels actually exist. Computed only over annotated_only()
records -- see gold_labels.py's docstring for why an un-annotated
placeholder must never silently count as "checked, no error".
"""

from __future__ import annotations

from dataclasses import dataclass, field
import unicodedata

from src.qa.gold_labels import ANNOTATABLE_FIELDS, GoldLabel, annotated_only

# Kinds of disagreement.
_SEVERE_FIELDS = ("property_type", "transaction_type")


@dataclass
class FieldReport:
    n_judged: int = 0
    n_match: int = 0
    n_gold_present_but_extracted_missing: int = 0
    n_severe_mismatch: int = 0
    n_gold_present: int = 0
    n_gold_null: int = 0
    n_gold_null_but_extracted_present: int = 0

    @property
    def accuracy(self) -> float | None:
        return None if self.n_judged == 0 else self.n_match / self.n_judged


@dataclass
class QAReport:
    n_sample_total: int = 0
    n_annotated: int = 0
    fields: dict = field(default_factory=dict)  # field_name -> FieldReport
    evidence_supported: int = 0
    evidence_checked: int = 0
    missing_extraction_ids: list[str] = field(default_factory=list)
    mismatches: list[dict] = field(default_factory=list)

    @property
    def evidence_support_rate(self) -> float | None:
        return None if self.evidence_checked == 0 else self.evidence_supported / self.evidence_checked

    def as_dict(self) -> dict:
        return {
            "n_sample_total": self.n_sample_total,
            "n_annotated": self.n_annotated,
            "annotation_coverage": None if self.n_sample_total == 0 else self.n_annotated / self.n_sample_total,
            "evidence_support_rate": self.evidence_support_rate,
            "evidence_checked": self.evidence_checked,
            "evidence_supported": self.evidence_supported,
            "evidence_metric_definition": "Stored evidence_verified checks quote occurrence, not whether the quote supports the field value or external truth.",
            "missing_extraction_ids": self.missing_extraction_ids,
            "mismatches": self.mismatches,
            "fields": {
                name: {
                    "n_judged": r.n_judged,
                    "n_match": r.n_match,
                    "accuracy": r.accuracy,
                    "n_gold_present_but_extracted_missing": r.n_gold_present_but_extracted_missing,
                    "n_severe_mismatch": r.n_severe_mismatch,
                    "n_gold_present": r.n_gold_present,
                    "n_gold_null": r.n_gold_null,
                    "n_gold_null_but_extracted_present": r.n_gold_null_but_extracted_present,
                    "missing_rate_when_gold_present": None if not r.n_gold_present else r.n_gold_present_but_extracted_missing / r.n_gold_present,
                }
                for name, r in self.fields.items()
            },
        }


def _comparison_value(field_name: str, value):
    # The extraction layer uses null for the same unknown basis that the
    # validated layer represents explicitly as 'unknown'.
    if field_name == "area_basis" and value is None:
        return "unknown"
    if isinstance(value, str):
        return " ".join(unicodedata.normalize("NFC", value).casefold().split())
    return value


def compute_qa_report(all_labels: list[GoldLabel], extracted_lookup: dict) -> QAReport:
    """extracted_lookup: listing_id -> {field_name: value, ..., "evidence_verified": {field: bool}}."""
    report = QAReport(n_sample_total=len(all_labels))
    labels = annotated_only(all_labels)
    report.n_annotated = len(labels)

    for name in ANNOTATABLE_FIELDS:
        report.fields[name] = FieldReport()

    for label in labels:
        if label.listing_id not in extracted_lookup:
            report.missing_extraction_ids.append(label.listing_id)
            continue
        extracted = extracted_lookup[label.listing_id]
        evidence_verified = extracted.get("evidence_verified") or {}

        for field_name, field_label in label.fields.items():
            if not field_label.is_judged or field_name not in report.fields:
                continue
            field_report = report.fields[field_name]
            field_report.n_judged += 1
            extracted_value = extracted.get(field_name)
            if field_label.gold_value is None:
                field_report.n_gold_null += 1
                if extracted_value is not None:
                    field_report.n_gold_null_but_extracted_present += 1
            else:
                field_report.n_gold_present += 1
            if extracted_value is None and field_label.gold_value is not None and _comparison_value(field_name, field_label.gold_value) != _comparison_value(field_name, None):
                field_report.n_gold_present_but_extracted_missing += 1
            matches = _comparison_value(field_name, extracted_value) == _comparison_value(field_name, field_label.gold_value)
            if matches:
                field_report.n_match += 1
            else:
                severe = field_name in _SEVERE_FIELDS
                if severe:
                    field_report.n_severe_mismatch += 1
                report.mismatches.append({
                    "listing_id": label.listing_id, "split": label.split,
                    "field": field_name, "gold_value": field_label.gold_value,
                    "extracted_value": extracted_value, "severe": severe,
                    "notes": field_label.notes,
                })

            if field_name in evidence_verified:
                report.evidence_checked += 1
                if evidence_verified[field_name]:
                    report.evidence_supported += 1

    return report
