"""Collector for homedy.com, sale listings in Ho Chi Minh City.

robots.txt (checked 2026-09-18) allows these pages for this user agent. The
pages are plain HTML. A listing URL is recognized by its "-es<digits>" ending,
and search pages are numbered in the path (/p2).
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
_ID_RE = re.compile(r"-es(\d+)(?:[/?#]|$)")
# The first path segment carries the category+scope together, e.g.
# "ban-dat-tp-ho-chi-minh" or "ban-can-ho-quan-go-vap-tp-ho-chi-minh" --
# captured verbatim rather than decomposed, same principle as mogi.vn's
# _category_from_url capturing e.g. "mua-dat-tho-cu" as-is.
_CATEGORY_RE = re.compile(r"^/([a-z0-9-]+)/")


def default_collection_config() -> CollectionConfig:
    """Build a CollectionConfig from config/settings.yaml, falling back to defaults."""
    if not _SETTINGS_PATH.exists():
        return CollectionConfig(source_name="homedy", base_url="https://homedy.com")
    with _SETTINGS_PATH.open("r", encoding="utf-8") as handle:
        settings = yaml.safe_load(handle) or {}
    cfg = settings.get("collection_homedy", {}) or {}
    defaults = CollectionConfig(source_name="homedy", base_url="https://homedy.com")
    return CollectionConfig(
        source_name=cfg.get("source_name", defaults.source_name),
        base_url=cfg.get("base_url", defaults.base_url),
        search_paths=tuple(cfg.get("search_paths", defaults.search_paths)),
        user_agent=cfg.get("user_agent", defaults.user_agent),
        request_delay_seconds=float(cfg.get("request_delay_seconds", defaults.request_delay_seconds)),
        html_cache_dir=cfg.get("html_cache_dir", defaults.html_cache_dir),
        timeout_seconds=float(cfg.get("timeout_seconds", defaults.timeout_seconds)),
        max_pages_per_category=int(cfg.get("max_pages_per_category", defaults.max_pages_per_category)),
        search_page_cache_ttl_seconds=cfg.get(
            "search_page_cache_ttl_seconds", defaults.search_page_cache_ttl_seconds
        ),
        detail_page_cache_ttl_seconds=cfg.get(
            "detail_page_cache_ttl_seconds", defaults.detail_page_cache_ttl_seconds
        ),
        max_retries=int(cfg.get("max_retries", defaults.max_retries)),
        retry_backoff_seconds=float(cfg.get("retry_backoff_seconds", defaults.retry_backoff_seconds)),
    )


def extract_listing_urls(search_page_html: str, base_url: str) -> list[str]:
    """Pull detail-page URLs out of a homedy.com search results page.

    No anchor carries a stable class (unlike mogi.vn's "a.link-overlay"),
    so this matches on the URL's own "-es<digits>" id suffix instead --
    every href on the page is a candidate, filtered by that pattern.
    """
    soup = BeautifulSoup(search_page_html, "html.parser")
    seen: set[str] = set()
    urls: list[str] = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if not _ID_RE.search(href):
            continue
        full_url = urljoin(base_url, href)
        if full_url not in seen:
            seen.add(full_url)
            urls.append(full_url)
    return urls


def _text_or_none(el) -> Optional[str]:
    if el is None:
        return None
    text = el.get_text(" ", strip=True)
    return text or None


def _listing_id_from_url(url: str) -> str:
    match = _ID_RE.search(url)
    if match:
        return f"homedy_{match.group(1)}"
    return f"homedy_{hashlib.sha256(url.encode('utf-8')).hexdigest()[:16]}"


def _category_from_url(url: str) -> Optional[str]:
    from urllib.parse import urlparse

    path = urlparse(url).path
    match = _CATEGORY_RE.match(path)
    return match.group(1) if match else None


def _find_area_text(soup: BeautifulSoup) -> Optional[str]:
    """The detail page lists area as a label/value pair inside
    .product-short-info .short-item (label "Dien tich"), not under a
    dedicated class -- found by matching the (accent-folded) label text,
    same approach as mogi.vn's _find_area_text.
    """
    for item in soup.select(".product-short-info .short-item"):
        label_span = item.find("span")
        if label_span is None:
            continue
        label = strip_accents(label_span.get_text(" ", strip=True)).lower()
        if "dien tich" in label:
            strong = item.find("strong")
            return _text_or_none(strong)
    return None


def parse_listing_html(html: str, source_url: str, source_name: str) -> RawListing:
    """Parse a homedy.com detail page into a RawListing.

    Never invents a field: anything not found on the page is left null
    (title_raw excepted, which RawListing requires -- an empty string if
    genuinely absent, not a guess).
    """
    soup = BeautifulSoup(html, "html.parser")

    title = _text_or_none(soup.select_one("h1")) or ""
    price_text = _text_or_none(soup.select_one(".product-price .price"))
    location_text = _text_or_none(soup.select_one(".address"))
    description = _text_or_none(soup.select_one(".description-content .description")) or ""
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


def _page_url(base_url: str, search_path: str, page: int) -> str:
    if page == 1:
        return f"{base_url}{search_path}"
    return f"{base_url}{search_path}/p{page}"


def collect_listing_urls(
    fetcher: PoliteFetcher, limit: int, max_pages_per_category: Optional[int] = None
) -> list[str]:
    """Paginate every configured search category until `limit` total
    unique listing URLs are found, split evenly across categories.

    Same stopping rules as mogi.vn's collect_listing_urls: a category
    stops independently on a fetch error, an empty page, a page that
    contributes zero NEW urls (the site re-serving its last page past
    the true end), or hitting its own share of the limit.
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
            page_url = _page_url(config.base_url, search_path, page)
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
    homedy.com, split evenly across config.search_paths' categories.

    Yields RawListing records one at a time as they're fetched and
    parsed. A page that fails to fetch, fails to parse, or explicitly
    quotes a rent price is logged and skipped -- one bad or
    out-of-scope listing does not abort the run.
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
