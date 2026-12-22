"""LLM-based structured extraction from a document (report, PDF, or
project website), following the exact same discipline already applied
to listings (src/extraction/llm.py): extract only what's explicitly
stated, return null for anything not stated, and never let the model
compute a price or area number itself -- any price/area text it points
to is parsed afterward by src/normalization.py's deterministic parser,
the same as a listing's price_text_raw/area_text_raw.

Deliberately NOT chunking or embedding this text -- retrieval/RAG was
explicitly ruled out for this project. A document's raw_text is stored
whole; extraction runs over it directly, truncated to
_MAX_CHARS if needed (a real, documented limitation for very long
documents -- see the module-level comment below -- not a silent
failure).
"""

from __future__ import annotations

from typing import Optional

from src.extraction.llm import OllamaConfig, call_ollama, default_ollama_config
from src.normalization import parse_area_m2, parse_price_text

import json

# Ollama's default context window (4096 tokens, ~3 chars/token for mixed
# Vietnamese/English text) means a very long report can't be extracted
# in one pass without either truncating or chunking. Chunking would be
# the first step toward the RAG architecture this project explicitly
# ruled out, so truncation -- an honest, visible limitation -- is
# preferred over silently reintroducing it. Extraction over the first
# _MAX_CHARS of a document is a real, documented gap for long documents,
# not a hidden one.
_MAX_CHARS = 8000

_ALLOWED_FIELDS = {
    "document_title",
    "project_name",
    "developer_name",
    "property_types_mentioned",
    "location_mentioned",
    "price_text_mentioned",
    "area_text_mentioned",
    "legal_status_mentioned",
}

_SYSTEM_PROMPT = """You are a precise information-extraction assistant for real-estate-related documents: project reports, PDFs, and project websites (Vietnamese or English text).

Extract ONLY information explicitly stated in the source text below.
Never infer, estimate, or guess. If a field is not explicitly stated,
its value MUST be null.

Do NOT compute, convert, or output any price or area as a number --
copy the price/area text exactly as written in the source (e.g. "5 ty",
"120 trieu/m2", "1.5 ha"); a separate deterministic step converts it,
not you.

Do NOT translate street, ward, district, or project names -- keep them
in their original spelling exactly as written.

Return a single JSON object with exactly these keys, in this order,
and nothing else:

{
  "document_title": <string, the document's own title if stated, or null>,
  "project_name": <string, the real-estate project/development name, or null>,
  "developer_name": <string, the developer/investor company name, or null>,
  "property_types_mentioned": [<"land" | "house" | "apartment" | "other">, ...],
  "location_mentioned": <string, the fullest location/address text as written, or null>,
  "price_text_mentioned": <string, a price exactly as written in the text, or null>,
  "area_text_mentioned": <string, an area exactly as written in the text, or null>,
  "legal_status_mentioned": <string, a legal/ownership status phrase exactly as written, or null>
}

Return ONLY the JSON object. No explanation, no markdown fences, no extra keys."""


class DocumentExtractionError(Exception):
    """The LLM was unreachable, or its output could not be trusted/parsed."""


def extract_document_fields(raw_text: str, config: Optional[OllamaConfig] = None) -> dict:
    """Extract structured fields from a document's raw text.

    Returns a plain dict suitable for storing in documents.extracted_fields
    (JSONB) -- includes both the LLM's verbatim text spans AND the
    deterministically-computed numeric price/area derived from those
    spans (never the reverse; the LLM's own price/area computation, if
    it produced one anyway, is never used -- same as src/extraction/__init__.py's
    unconditional override for listings).
    """
    config = config or default_ollama_config()
    truncated = raw_text[:_MAX_CHARS]
    raw_output = call_ollama(_SYSTEM_PROMPT, truncated, config)

    try:
        data = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise DocumentExtractionError(f"Model did not return valid JSON: {exc!r}") from exc
    if not isinstance(data, dict):
        raise DocumentExtractionError(f"Model JSON was not an object: {data!r}")

    fields = {key: value for key, value in data.items() if key in _ALLOWED_FIELDS}

    parsed_price = parse_price_text(fields.get("price_text_mentioned"))
    fields["total_price_vnd_computed"] = None if parsed_price.is_per_sqm else parsed_price.amount_vnd
    fields["price_per_m2_quoted_vnd_computed"] = parsed_price.amount_vnd if parsed_price.is_per_sqm else None
    fields["area_m2_computed"] = parse_area_m2(fields.get("area_text_mentioned"))

    return fields
