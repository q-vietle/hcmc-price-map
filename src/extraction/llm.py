"""Field extraction from Vietnamese listings with a local Ollama model.

The model classifies the listing and copies text fields such as street, ward
and district. It is never asked for a price or an area: in trials it misread
"ty" (billion) and added parts of a price twice, so src/normalization.py
parses those numbers from the site's own price and area fields. Every value
comes with a quote, which src/extraction/evidence.py looks up in the text.

If the model is unreachable or returns invalid output, extract_listing() uses
the rule-based parser in src/extraction/deterministic.py.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import yaml
from pydantic import ValidationError

from src.schemas import ExtractedListing, ExtractionSource, RawListing

_SETTINGS_PATH = Path("config/settings.yaml")

# Stored with every extraction run. Change it when the prompt changes.
PROMPT_VERSION = "v2-2026-09-16"

# Price and area are left out on purpose (see above). Any other key is dropped.
_ALLOWED_FIELDS = {
    "property_type",
    "transaction_type",
    "street",
    "ward",
    "district_raw",
    "frontage_m",
    "road_width_m",
    "legal_status",
    "address_raw",
    "project_name",
    "bedrooms",
    "bathrooms",
    "floor",
    "orientation",
    "view",
    "listing_date",
    "developer",
    "handover_date",
    "evidence",
}

_SYSTEM_PROMPT = """You are a precise information-extraction assistant for Vietnamese real-estate listing text covering land, houses, and apartments.

Extract ONLY information explicitly stated in the source text below.
Never infer, estimate, or guess. If a field is not explicitly stated,
its value MUST be null.

Do NOT compute, convert, or output any price or area number -- those
are handled separately and are not part of your task. Price and area
text are given to you only as context to help classify the listing and
understand it, not for you to convert into numbers.

Read the Vietnamese text directly and reason about it yourself; you do
not need a separate translation step. Respond with English field names,
but do NOT translate street, ward, district, or project names -- keep
those in their original Vietnamese spelling exactly as written, since
street/ward/district will be used for geocoding.

Classify the listing itself:

- property_type: "land" (dat / dat nen / dat tho cu), "house" (nha /
  nha pho / biet thu), "apartment" (can ho / chung cu), or "other" if
  genuinely unclear -- never guess between land/house/apartment if the
  text doesn't support it, use "other" instead.
- transaction_type: "sale" (ban) or "rent" (cho thue). If the text
  genuinely offers both, or neither is stated, use null rather than
  guessing -- do not default to "sale".

bedrooms/bathrooms must be whole numbers taken from an explicit count
in the text (e.g. "2PN" = 2 bedrooms, "2WC" = 2 bathrooms) -- never
inferred from area or property type.

Then extract the rest. Return a single JSON object with exactly these
keys, in this order, and nothing else:

{
  "property_type": "land" | "house" | "apartment" | "other" | null,
  "transaction_type": "sale" | "rent" | null,
  "street": <string street name exactly as written, or null>,
  "ward": <string ward name exactly as written, or null>,
  "district_raw": <string district name exactly as written, or null>,
  "frontage_m": <number, frontage width in meters (land/house only), or null>,
  "road_width_m": <number, road width in meters, or null>,
  "legal_status": <string legal status as written (e.g. "so hong rieng"), or null>,
  "address_raw": <string, the fullest address as written, or null>,
  "project_name": <string, the named development/project if one is stated, exactly as written, or null>,
  "bedrooms": <integer count if explicitly stated (e.g. "2PN" = 2), or null>,
  "bathrooms": <integer count if explicitly stated (e.g. "2WC" = 2), or null>,
  "floor": <string floor/level exactly as written, or null>,
  "orientation": <string facing direction exactly as written (e.g. "Dong Nam"), or null>,
  "view": <string view description exactly as written, or null>,
  "listing_date": <string date the listing was posted/updated, exactly as written, or null>,
  "developer": <string developer/investor company name if explicitly stated, or null>,
  "handover_date": <string handover/completion date if explicitly stated, exactly as written, or null>,
  "evidence": <object mapping each non-null field name above to a short verbatim quote from the source text that supports it -- omit keys for fields you left null>
}

Return ONLY the JSON object. No explanation, no markdown fences, no extra keys."""


class LLMExtractionError(Exception):
    """The LLM was unreachable, or its output could not be trusted/parsed.

    Callers (see src.extraction.extract_listing) should catch this and
    fall back to the deterministic extractor rather than propagate it.
    """


@dataclass(frozen=True)
class OllamaConfig:
    host: str = "http://localhost:11434"
    model: str = "qwen2.5:7b"
    timeout_s: float = 60.0


def _load_config_from_settings() -> dict:
    if not _SETTINGS_PATH.exists():
        return {}
    with _SETTINGS_PATH.open("r", encoding="utf-8") as handle:
        settings = yaml.safe_load(handle) or {}
    return settings.get("llm", {}) or {}


def default_ollama_config() -> OllamaConfig:
    """Settings from config/settings.yaml, overridden by OLLAMA_BASE_URL and OLLAMA_MODEL."""
    cfg = _load_config_from_settings()
    return OllamaConfig(
        host=os.environ.get("OLLAMA_BASE_URL", cfg.get("host", OllamaConfig.host)),
        model=os.environ.get("OLLAMA_MODEL", cfg.get("model", OllamaConfig.model)),
        timeout_s=float(cfg.get("timeout_seconds", OllamaConfig.timeout_s)),
    )


def _build_user_prompt(raw: RawListing) -> str:
    lines = [f"Title: {raw.title_raw}"]
    if raw.description_raw:
        lines.append(f"Description: {raw.description_raw}")
    if raw.price_text_raw:
        lines.append(f"Price text: {raw.price_text_raw}")
    if raw.area_text_raw:
        lines.append(f"Area text: {raw.area_text_raw}")
    if raw.location_text_raw:
        lines.append(f"Location text: {raw.location_text_raw}")
    return "\n".join(lines)


# Ollama runs locally, so system proxy settings do not apply.
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call_ollama(system_prompt: str, user_prompt: str, config: OllamaConfig) -> str:
    """Send one request to Ollama and return the text of the answer."""
    payload = {
        "model": config.model,
        "system": system_prompt,
        "prompt": user_prompt,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0},
    }
    request = urllib.request.Request(
        f"{config.host}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with _NO_PROXY_OPENER.open(request, timeout=config.timeout_s) as response:
            body = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMExtractionError(f"Could not reach Ollama at {config.host}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise LLMExtractionError(f"Ollama returned a non-JSON HTTP response: {exc}") from exc

    text = body.get("response")
    if not text:
        raise LLMExtractionError("Ollama response had no 'response' field")
    return text


def is_ollama_reachable(config: Optional[OllamaConfig] = None, timeout_s: float = 2.0) -> bool:
    """Whether Ollama answers. Call it once per run rather than once per listing."""
    config = config or default_ollama_config()
    request = urllib.request.Request(f"{config.host}/api/tags", method="GET")
    try:
        with _NO_PROXY_OPENER.open(request, timeout=timeout_s) as response:
            return 200 <= response.status < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def extract_llm(raw: RawListing, config: Optional[OllamaConfig] = None) -> ExtractedListing:
    """Fields read by the model. Raises LLMExtractionError rather than return a partial result."""
    config = config or default_ollama_config()
    user_prompt = _build_user_prompt(raw)
    raw_output = call_ollama(_SYSTEM_PROMPT, user_prompt, config)

    try:
        data = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise LLMExtractionError(f"Model did not return valid JSON: {exc!r}") from exc

    if not isinstance(data, dict):
        raise LLMExtractionError(f"Model JSON was not an object: {data!r}")

    filtered = {key: value for key, value in data.items() if key in _ALLOWED_FIELDS}

    try:
        return ExtractedListing(
            listing_id=raw.listing_id,
            extraction_source=ExtractionSource.LLM,
            **filtered,
        )
    except ValidationError as exc:
        raise LLMExtractionError(f"Model output failed schema validation: {exc}") from exc
