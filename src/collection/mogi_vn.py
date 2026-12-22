"""Collector for mogi.vn, sale listings in Ho Chi Minh City.

robots.txt (checked 2026-09-11) allows the search and listing pages used here.
The pages are plain HTML. Only "mua-*" (buy) sections are read, so rentals are
excluded before any text is classified.
"""

from __future__ import annotations

import hashlib
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional
from urllib.parse import urljoin

import yaml
from bs4 import BeautifulSoup
from pydantic import ValidationError

from src.collection.base import CollectionConfig, FetchError, FetchStats, PoliteFetcher
from src.normalization import mentions_monthly_rent_price, strip_accents
from src.schemas import RawListing

logger = logging.getLogger(__name__)

_SETTINGS_PATH = Path("config/settings.yaml")
_ID_RE = re.compile(r"-id(\d+)(?:[/?#]|$)")
# Detail-page URLs embed the search category right in the path, e.g.
# ".../quan-2/mua-dat-tho-cu/..." or ".../quan-1/mua-can-ho-chung-cu/...".
# Capturing it directly from the URL means source_category doesn't need
# to be threaded through the pagination/discovery code separately.
_CATEGORY_RE = re.compile(r"/((?:mua|thue)-[a-z0-9-]+)/")


def default_collection_config() -> CollectionConfig:
    """Build a CollectionConfig from config/settings.yaml, falling back to defaults."""
    if not _SETTINGS_PATH.exists():
        return CollectionConfig()
    with _SETTINGS_PATH.open("r", encoding="utf-8") as handle:
        settings = yaml.safe_load(handle) or {}
    cfg = settings.get("collection_mogi_vn", {}) or {}
    return CollectionConfig(
        source_name=cfg.get("source_name", CollectionConfig.source_name),
        base_url=cfg.get("base_url", CollectionConfig.base_url),
        search_paths=tuple(cfg.get("search_paths", CollectionConfig.search_paths)),
        user_agent=cfg.get("user_agent", CollectionConfig.user_agent),
        request_delay_seconds=float(
            cfg.get("request_delay_seconds", CollectionConfig.request_delay_seconds)
        ),
        html_cache_dir=cfg.get("html_cache_dir", CollectionConfig.html_cache_dir),
        timeout_seconds=float(cfg.get("timeout_seconds", CollectionConfig.timeout_seconds)),
        max_pages_per_category=int(
            cfg.get("max_pages_per_category", CollectionConfig.max_pages_per_category)
        ),
        search_page_cache_ttl_seconds=cfg.get(
            "search_page_cache_ttl_seconds", CollectionConfig.search_page_cache_ttl_seconds
        ),
        detail_page_cache_ttl_seconds=cfg.get(
            "detail_page_cache_ttl_seconds", CollectionConfig.detail_page_cache_ttl_seconds
        ),
        max_retries=int(cfg.get("max_retries", CollectionConfig.max_retries)),
        retry_backoff_seconds=float(
            cfg.get("retry_backoff_seconds", CollectionConfig.retry_backoff_seconds)
        ),
    )


def extract_listing_urls(search_page_html: str, base_url: str) -> list[str]:
    """Pull detail-page URLs out of a mogi.vn search results page."""
    soup = BeautifulSoup(search_page_html, "html.parser")
    urls = []
    for a in soup.select("a.link-overlay[href]"):
        urls.append(urljoin(base_url, a["href"]))
    return urls


def _text_or_none(el) -> Optional[str]:
    if el is None:
        return None
    text = el.get_text(" ", strip=True)
    return text or None


def _listing_id_from_url(url: str) -> str:
    match = _ID_RE.search(url)
    if match:
        return f"mogi_{match.group(1)}"
    return f"mogi_{hashlib.sha256(url.encode('utf-8')).hexdigest()[:16]}"


def _category_from_url(url: str) -> Optional[str]:
    match = _CATEGORY_RE.search(url)
    return match.group(1) if match else None


def _find_area_text(soup: BeautifulSoup) -> Optional[str]:
    """The detail page lists area as a label/value pair inside .info-attr
    (label "Dien tich dat"), not under a dedicated class -- so find it by
    matching the (accent-folded) label text rather than a CSS selector.
    """
    for attr in soup.select(".info-attr"):
        spans = attr.find_all("span")
        if len(spans) < 2:
            continue
        label = strip_accents(spans[0].get_text(" ", strip=True)).lower()
        if "dien tich" in label:
            return spans[1].get_text(" ", strip=True)
    return None


def parse_listing_html(html: str, source_url: str, source_name: str) -> RawListing:
    """Parse a mogi.vn detail page into a RawListing.

    Never invents a field: anything not found on the page is left null
    (title_raw excepted, which RawListing requires -- an empty string if
    genuinely absent, not a guess).
    """
    soup = BeautifulSoup(html, "html.parser")

    title = _text_or_none(soup.select_one("h1")) or ""
    price_text = _text_or_none(soup.select_one(".price"))
    location_text = _text_or_none(soup.select_one(".address"))
    description = _text_or_none(soup.select_one(".info-content-body")) or ""
    area_text = _find_area_text(soup)

    return RawListing(
        listing_id=_listing_id_from_url(source_url),
        source=source_name,
        source_url=source_url,
        source_category=_category_from_url(source_url),
        retrieved_at=datetime.now(timezone.utc),
        title_raw=title,
        description_raw=description,
        price_text_raw=price_text,
        area_text_raw=area_text,
        location_text_raw=location_text,
    )


def collect_listing_urls(
    fetcher: PoliteFetcher, limit: int, max_pages_per_category: Optional[int] = None
) -> list[str]:
    """Paginate every configured search category until `limit` total
    unique listing URLs are found, split evenly across categories.

    Each category stops independently on a fetch error, an empty page,
    a REPEATED page (Every URL on it already seen -- the site
    re-serving its last page past the true end, rather than an empty
    one), or hitting its own share of the limit -- one category running
    dry (or being blocked) doesn't stop the others from being collected.

    max_pages_per_category defaults to fetcher.config.max_pages_per_category
    (Config-driven) when not given explicitly.
    """
    config = fetcher.config
    if max_pages_per_category is None:
        max_pages_per_category = config.max_pages_per_category
    n_categories = max(len(config.search_paths), 1)
    per_category_limit = -(-limit // n_categories)  # ceil division

    urls: list[str] = []
    seen: set[str] = set()

    for search_path in config.search_paths:
        category_count = 0
        page = 1
        while category_count < per_category_limit and page <= max_pages_per_category:
            page_url = (
                f"{config.base_url}{search_path}"
                if page == 1
                else f"{config.base_url}{search_path}?cp={page}"
            )
            try:
                html = fetcher.fetch(page_url)
            except FetchError as exc:
                logger.warning(
                    "Stopping URL discovery for %s at page %d: %s", search_path, page, exc
                )
                break

            page_urls = extract_listing_urls(html, config.base_url)
            if not page_urls:
                logger.info("No listings found on %s page %d; stopping", search_path, page)
                break

            new_urls = [url for url in page_urls if url not in seen]
            if not new_urls:
                logger.info(
                    "Page %d for %s repeated only already-seen URLs; stopping", page, search_path
                )
                break

            # The limit applies to the whole run, so stop as soon as it is reached.
            for url in new_urls[: per_category_limit - category_count]:
                seen.add(url)
                urls.append(url)
                category_count += 1
            page += 1

    return urls[:limit]


def collect_listings(
    limit: int, config: Optional[CollectionConfig] = None, stats: Optional[FetchStats] = None
) -> Iterator[RawListing]:
    """Collect up to `limit` land/house/apartment-for-sale listings from
    mogi.vn, split evenly across config.search_paths' categories.

    Yields RawListing records one at a time as they're fetched and parsed.
    A page that fails to fetch, fails to parse, or explicitly quotes a
    rent price (see module docstring) is logged and skipped -- one bad
    or out-of-scope listing does not abort the run.

    `stats`, when given, is the SAME FetchStats instance shared
    across every source in one collection run (see
    src/collection/collect.py's run manifest) -- created fresh here only
    so this function still works called standalone.
    """
    config = config or default_collection_config()
    stats = stats if stats is not None else FetchStats()
    fetcher = PoliteFetcher(config, stats=stats)
    urls = collect_listing_urls(fetcher, limit)
    logger.info("Discovered %d candidate listing URLs", len(urls))

    for url in urls:
        try:
            html = fetcher.fetch(url)
        except FetchError as exc:
            logger.warning("Skipping %s: %s", url, exc)
            continue
        try:
            raw = parse_listing_html(html, url, config.source_name)
        except ValidationError as exc:
            stats.parse_errors += 1
            logger.warning("Skipping %s: failed schema validation (%s)", url, exc)
            continue
        if mentions_monthly_rent_price(f"{raw.title_raw} {raw.description_raw}"):
            logger.info("Skipping %s: listing text quotes a monthly rent price", url)
            continue
        yield raw
