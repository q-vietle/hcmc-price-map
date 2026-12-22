"""Polite fetching, shared by all collectors.

Every request goes through PoliteFetcher, which checks robots.txt, waits
between requests and keeps a copy of each page on disk so that it is not
requested again. Collectors never open a URL themselves.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


class FetchError(Exception):
    """A page could not be fetched: network failure, or robots.txt disallows it.

    Never bypassed -- callers are expected to skip the URL and move on,
    not retry around this or force the fetch anyway.
    """


@dataclass(frozen=True)
class CollectionConfig:
    source_name: str = "mogi_vn"
    base_url: str = "https://mogi.vn"
    # One search path per property-type category (all "buy" categories --
    # never a "thue"/rent category -- so sale-vs-rent is filtered
    # structurally at the URL level first, with the LLM/deterministic
    # transaction_type classification as a secondary check on top).
    search_paths: tuple[str, ...] = (
        "/ho-chi-minh/mua-dat",
        "/ho-chi-minh/mua-nha",
        "/ho-chi-minh/mua-can-ho-chung-cu",
    )
    user_agent: str = "HCMCLandIntelligenceBot/0.1 (portfolio research project)"
    request_delay_seconds: float = 1.5
    html_cache_dir: str = "data/raw/html_cache"
    timeout_seconds: float = 15.0
    # Bounded pagination depth per category, config-driven rather
    # than a hardcoded function default -- see collect_listing_urls() in
    # src/collection/mogi_vn.py / muaban_net.py.
    max_pages_per_category: int = 20
    # Separate cache TTLs for search/listing pages vs detail pages --
    # None (the default) preserves the original "cache forever" behavior.
    # A search page changes far more often than a listing's own detail
    # page (new listings appear constantly; a given listing's content
    # only changes when its owner edits it), so the two need independent
    # policies, not one shared TTL.
    search_page_cache_ttl_seconds: Optional[float] = None
    detail_page_cache_ttl_seconds: Optional[float] = None
    # Bounded retry for transient failures only -- never for a
    # robots.txt refusal, and never for 403/429 (retrying past an
    # access-denied or rate-limit response is exactly the kind of
    # "ignore the block to hit quota" behavior this project avoids).
    max_retries: int = 2
    retry_backoff_seconds: float = 2.0


@dataclass
class FetchStats:
    """Counts of requests, cache hits and errors, shared by all collectors in one run."""

    cache_hits: int = 0
    network_fetches: int = 0
    robots_blocked: int = 0
    retries: int = 0
    other_errors: int = 0
    parse_errors: int = 0
    http_error_counts: dict[int, int] = field(default_factory=dict)

    def record_http_error(self, status_code: int) -> None:
        self.http_error_counts[status_code] = self.http_error_counts.get(status_code, 0) + 1

    def as_dict(self) -> dict:
        return {
            "cache_hits": self.cache_hits,
            "network_fetches": self.network_fetches,
            "robots_blocked": self.robots_blocked,
            "retries": self.retries,
            "other_errors": self.other_errors,
            "parse_errors": self.parse_errors,
            "http_error_counts": dict(self.http_error_counts),
        }


@dataclass(frozen=True)
class _RobotsRule:
    path: str
    allow: bool


def _parse_robots_txt(text: str) -> dict[str, list[_RobotsRule]]:
    """Group Allow/Disallow rules by the user-agent(s) they're declared under."""
    groups: dict[str, list[_RobotsRule]] = {}
    current_agents: list[str] = []
    group_open = True  # a run of User-agent lines still accepting more agents

    for raw_line in text.lstrip("\ufeff").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        field, _, value = line.partition(":")
        field = field.strip().lower()
        value = value.strip()

        if field == "user-agent":
            if not group_open:
                current_agents = []
            agent = value.lower()
            if not agent:
                continue
            current_agents.append(agent)
            groups.setdefault(agent, [])
            group_open = True
        elif field in ("allow", "disallow"):
            group_open = False
            for agent in current_agents:
                groups[agent].append(_RobotsRule(path=value, allow=(field == "allow")))

    return groups


def _select_rules(groups: dict[str, list[_RobotsRule]], user_agent: str) -> list[_RobotsRule]:
    ua = user_agent.lower()
    matching_agents = [agent for agent in groups if agent and agent != "*" and agent in ua]
    if not matching_agents:
        return groups.get("*", [])
    specificity = max(len(agent) for agent in matching_agents)
    return [
        rule
        for agent in matching_agents if len(agent) == specificity
        for rule in groups[agent]
    ]


def _is_allowed(rules: list[_RobotsRule], path_and_query: str) -> bool:
    """Match path/query prefixes, '*' wildcards and a terminal '$' anchor.

    More literal UTF-8 bytes take precedence; Allow breaks equal-specificity
    ties. Pattern metacharacters do not contribute to specificity. Other
    characters are literal, including '?' in query strings. This matcher
    does not canonicalize percent-encoded URL/rule octets.
    """
    best: Optional[tuple[int, bool]] = None
    for rule in rules:
        if not rule.path:
            continue
        anchored = rule.path.endswith("$")
        pattern = rule.path[:-1] if anchored else rule.path
        parts = pattern.split("*")
        expression = "^" + ".*".join(re.escape(part) for part in parts)
        if anchored:
            expression += r"\Z"
        if re.match(expression, path_and_query):
            candidate = (sum(len(part.encode("utf-8")) for part in parts), rule.allow)
            if best is None or candidate > best:
                best = candidate
    return True if best is None else best[1]


class RobotsChecker:
    """Fetches and evaluates a site's robots.txt for our user-agent."""

    def __init__(self, base_url: str, user_agent: str):
        self._robots_url = f"{base_url.rstrip('/')}/robots.txt"
        self._user_agent = user_agent
        self._rules: Optional[list[_RobotsRule]] = None

    def _ensure_loaded(self) -> None:
        if self._rules is not None:
            return
        request = urllib.request.Request(
            self._robots_url, headers={"User-Agent": self._user_agent}
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                text = response.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.warning("Could not load robots.txt (%s); refusing to crawl", exc)
            raise FetchError(f"Could not load robots.txt: {exc}") from exc
        groups = _parse_robots_txt(text)
        if not groups or re.search(r"<(?:!doctype\s+html|html|head|body)\b", text, re.IGNORECASE):
            logger.warning("robots.txt has no recognizable groups or contains HTML; refusing to crawl")
            raise FetchError("robots.txt has no recognizable groups or contains HTML")
        self._rules = _select_rules(groups, self._user_agent)

    def can_fetch(self, url: str) -> bool:
        self._ensure_loaded()
        parsed = urlparse(url)
        path_and_query = f"{parsed.path or '/'}{'?' + parsed.query if parsed.query else ''}"
        return _is_allowed(self._rules, path_and_query)


class PageCache:
    """Disk cache keyed by a hash of the URL, so a page already fetched in
    a prior run is never re-fetched needlessly -- unless a caller-supplied
    TTL says the cached copy is now stale (A cache with no TTL at
    all means a listing's price change is never seen again once its page
    is cached once, forever).
    """

    def __init__(self, cache_dir: Path):
        self._cache_dir = cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, url: str) -> Path:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self._cache_dir / f"{digest}.html"

    def _meta_path_for(self, url: str) -> Path:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self._cache_dir / f"{digest}.meta.json"

    def get(self, url: str, ttl_seconds: Optional[float] = None) -> Optional[str]:
        path = self._path_for(url)
        if not path.exists():
            return None
        if ttl_seconds is not None:
            meta_path = self._meta_path_for(url)
            if not meta_path.exists():
                # A cache entry written before TTL tracking existed (no
                # fetched_at recorded) -- its age can't be checked, so
                # treat it as stale rather than trusting it silently
                # forever, same as any other TTL-expired entry.
                return None
            fetched_at = datetime.fromisoformat(json.loads(meta_path.read_text(encoding="utf-8"))["fetched_at"])
            age_seconds = (datetime.now(timezone.utc) - fetched_at).total_seconds()
            if age_seconds > ttl_seconds:
                return None
        return path.read_text(encoding="utf-8")

    def put(self, url: str, html: str) -> None:
        self._path_for(url).write_text(html, encoding="utf-8")
        self._meta_path_for(url).write_text(
            json.dumps({"fetched_at": datetime.now(timezone.utc).isoformat()}), encoding="utf-8"
        )


class RateLimiter:
    """Enforces a minimum delay between successive requests."""

    def __init__(self, delay_seconds: float):
        self._delay = delay_seconds
        self._last_request_at: Optional[float] = None

    def wait(self) -> None:
        if self._last_request_at is not None:
            elapsed = time.monotonic() - self._last_request_at
            remaining = self._delay - elapsed
            if remaining > 0:
                time.sleep(remaining)
        self._last_request_at = time.monotonic()


class PoliteFetcher:
    """robots.txt check + disk cache + rate limit, around a single GET.

    Cache hits skip both the robots.txt check and the rate limiter --
    re-reading a page already saved to disk makes no new request at all.
    """

    def __init__(self, config: CollectionConfig, stats: Optional[FetchStats] = None):
        self.config = config
        self._robots = RobotsChecker(config.base_url, config.user_agent)
        self._cache = PageCache(Path(config.html_cache_dir))
        self._rate_limiter = RateLimiter(config.request_delay_seconds)
        # Shared across every fetcher in one collection run when the
        # caller passes its own FetchStats (see src/collection/collect.py) --
        # created fresh here only so a fetcher used standalone still works.
        self.stats = stats if stats is not None else FetchStats()

    def _is_search_page(self, url: str) -> bool:
        """Which of the two cache TTLs applies. Determined from the
        URL's path against config.search_paths (not a caller-supplied
        flag) so this stays invisible to every existing call site --
        collect_listing_urls() and collect_listings() call fetch() with
        the same one-argument signature either way.
        """
        path = urlparse(url).path
        search_page_paths = {urlparse(f"{self.config.base_url}{sp}").path for sp in self.config.search_paths}
        return path in search_page_paths

    def fetch(self, url: str) -> str:
        ttl_seconds = (
            self.config.search_page_cache_ttl_seconds
            if self._is_search_page(url)
            else self.config.detail_page_cache_ttl_seconds
        )
        cached = self._cache.get(url, ttl_seconds=ttl_seconds)
        if cached is not None:
            self.stats.cache_hits += 1
            logger.debug("Cache hit: %s", url)
            return cached

        if not self._robots.can_fetch(url):
            self.stats.robots_blocked += 1
            raise FetchError(f"robots.txt disallows fetching {url}")

        html = self._fetch_with_retry(url)
        self.stats.network_fetches += 1
        self._cache.put(url, html)
        logger.info("Fetched %s", url)
        return html

    def _fetch_with_retry(self, url: str) -> str:
        """Bounded retry for TRANSIENT failures only. A 403/429 is
        never retried -- see CollectionConfig.max_retries' docstring for
        why hammering an access-denied/rate-limited response would be
        exactly the "ignore the block" behavior this project forbids.
        """
        attempt = 0
        while True:
            self._rate_limiter.wait()
            request = urllib.request.Request(url, headers={"User-Agent": self.config.user_agent})
            try:
                with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                    return response.read().decode("utf-8", errors="replace")
            except urllib.error.HTTPError as exc:
                self.stats.record_http_error(exc.code)
                if exc.code in (403, 429) or attempt >= self.config.max_retries:
                    raise FetchError(f"Could not fetch {url}: {exc}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt >= self.config.max_retries:
                    self.stats.other_errors += 1
                    raise FetchError(f"Could not fetch {url}: {exc}") from exc
            attempt += 1
            self.stats.retries += 1
            time.sleep(self.config.retry_backoff_seconds)
