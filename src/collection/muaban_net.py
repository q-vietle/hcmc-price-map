"""Collector for muaban.net, sale listings in Ho Chi Minh City.

robots.txt (checked 2026-09-12) allows these pages for all user agents. The
site embeds its data as JSON in a <script id="__NEXT_DATA__"> tag, which is
read instead of the page layout.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional
from urllib.parse import urljoin

import yaml
from pydantic import ValidationError

from src.collection.base import CollectionConfig, FetchError, FetchStats, PoliteFetcher
from src.normalization import mentions_monthly_rent_price
from src.schemas import RawListing

logger = logging.getLogger(__name__)

_SETTINGS_PATH = Path("config/settings.yaml")
_NEXT_DATA_RE = re.compile(
    r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.DOTALL
)
# Detail/search URLs look like ".../bat-dong-san/ban-dat-ho-chi-minh/..."
# or "...ban-dat-tho-cu-huyen-cu-chi-ho-chi-minh/..." -- the category
# slug is always the path segment right after "/bat-dong-san/".
_CATEGORY_RE = re.compile(r"/bat-dong-san/((?:ban|cho-thue)-[a-z0-9-]+)")


def default_collection_config() -> CollectionConfig:
    """Build a CollectionConfig from config/settings.yaml, falling back to defaults."""
    default = CollectionConfig(
        source_name="muaban_net",
        base_url="https://muaban.net",
        search_paths=(
            "/bat-dong-san/ban-dat-ho-chi-minh",
            "/bat-dong-san/ban-nha-ho-chi-minh",
            "/bat-dong-san/ban-can-ho-chung-cu-ho-chi-minh",
        ),
    )
    if not _SETTINGS_PATH.exists():
        return default
    with _SETTINGS_PATH.open("r", encoding="utf-8") as handle:
        settings = yaml.safe_load(handle) or {}
    cfg = settings.get("collection_muaban_net", {}) or {}
    return CollectionConfig(
        source_name=cfg.get("source_name", default.source_name),
        base_url=cfg.get("base_url", default.base_url),
        search_paths=tuple(cfg.get("search_paths", default.search_paths)),
        user_agent=cfg.get("user_agent", default.user_agent),
        request_delay_seconds=float(
            cfg.get("request_delay_seconds", default.request_delay_seconds)
        ),
        html_cache_dir=cfg.get("html_cache_dir", default.html_cache_dir),
        timeout_seconds=float(cfg.get("timeout_seconds", default.timeout_seconds)),
        max_pages_per_category=int(cfg.get("max_pages_per_category", default.max_pages_per_category)),
        search_page_cache_ttl_seconds=cfg.get(
            "search_page_cache_ttl_seconds", default.search_page_cache_ttl_seconds
        ),
        detail_page_cache_ttl_seconds=cfg.get(
            "detail_page_cache_ttl_seconds", default.detail_page_cache_ttl_seconds
        ),
        max_retries=int(cfg.get("max_retries", default.max_retries)),
        retry_backoff_seconds=float(cfg.get("retry_backoff_seconds", default.retry_backoff_seconds)),
    )


def _extract_next_data(html: str) -> Optional[dict]:
    match = _NEXT_DATA_RE.search(html)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def _category_from_url(url: str) -> Optional[str]:
    match = _CATEGORY_RE.search(url)
    return match.group(1) if match else None


def extract_listing_urls(search_page_html: str, base_url: str) -> list[str]:
    """Pull detail-page URLs out of a muaban.net search-results page's
    embedded __NEXT_DATA__ JSON (props.pageProps.classified.items).
    """
    data = _extract_next_data(search_page_html)
    if data is None:
        return []
    try:
        items = data["props"]["pageProps"]["classified"]["items"]
    except (KeyError, TypeError):
        return []

    urls = []
    for item in items:
        url = item.get("url")
        if url:
            urls.append(urljoin(base_url, url))
    return urls


def _area_text_from_attributes(attributes: Any) -> Optional[str]:
    """The detail record's `attributes` list has no field names -- area is
    conventionally first, but only trust it if it actually looks like an
    area (contains "m" for m²) rather than assuming position blindly.
    """
    if not isinstance(attributes, list):
        return None
    for attr in attributes:
        value = attr.get("value") if isinstance(attr, dict) else None
        if isinstance(value, str) and "m" in value.lower():
            return value
    return None


def parse_listing_html(html: str, source_url: str, source_name: str) -> RawListing:
    """Parse a muaban.net detail page into a RawListing from its embedded
    __NEXT_DATA__ JSON (props.pageProps.classified) -- see module
    docstring for why this is read directly rather than via CSS
    selectors.

    Never invents a field: anything not found in the record is left null
    (title_raw excepted, which RawListing requires -- an empty string if
    genuinely absent, not a guess).
    """
    data = _extract_next_data(html)
    if data is None:
        raise ValueError(f"No __NEXT_DATA__ found in page: {source_url}")
    try:
        classified = data["props"]["pageProps"]["classified"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unexpected page structure (no classified record): {source_url}") from exc

    listing_id = f"muaban_{classified.get('id')}" if classified.get("id") else None
    if not listing_id:
        raise ValueError(f"No listing id in classified record: {source_url}")

    title = classified.get("title") or ""
    description = classified.get("body") or ""
    price_text = classified.get("price_display")
    area_text = _area_text_from_attributes(classified.get("attributes"))
    location_text = classified.get("address") or classified.get("location")

    return RawListing(
        listing_id=listing_id,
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
    """Paginate every configured search category (via ?page=N) until
    `limit` total unique listing URLs are found, split evenly across
    categories -- same approach (including repeated-page guard and
    config-driven default depth) as src/collection/mogi_vn.py.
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
                else f"{config.base_url}{search_path}?page={page}"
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

            # Capped at the category's remaining share, not just at
            # `limit` overall -- see src/collection/mogi_vn.py's
            # collect_listing_urls() for the real-pilot bug this closes
            # (a category's own search page can return more items on
            # one fetch than that category has budget left for).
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
    muaban.net, split evenly across config.search_paths' categories.

    Yields RawListing records one at a time. A page that fails to fetch,
    fails to parse, or explicitly quotes a rent price is logged and
    skipped -- one bad or out-of-scope listing does not abort the run.

    `stats`: see src/collection/mogi_vn.py's collect_listings()
    docstring -- same shared-counter pattern.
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
        except (ValueError, ValidationError) as exc:
            stats.parse_errors += 1
            logger.warning("Skipping %s: failed to parse (%s)", url, exc)
            continue
        if mentions_monthly_rent_price(f"{raw.title_raw} {raw.description_raw}"):
            logger.info("Skipping %s: listing text quotes a monthly rent price", url)
            continue
        yield raw
