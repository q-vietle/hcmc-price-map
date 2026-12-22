"""Tests for the shared collection infrastructure: robots.txt compliance,
disk caching, and rate limiting. No live network access -- robots.txt and
page fetches are mocked via urllib.request.urlopen, same pattern as
tests/test_extraction_llm.py.
"""

import urllib.error
from unittest.mock import patch

import pytest

from datetime import datetime, timedelta, timezone

from src.collection.base import (
    CollectionConfig,
    FetchError,
    FetchStats,
    PageCache,
    PoliteFetcher,
    RateLimiter,
    RobotsChecker,
    _is_allowed,
    _parse_robots_txt,
    _select_rules,
)


class _FakeResponse:
    def __init__(self, body: str):
        self._body = body.encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# --- robots.txt rule parsing/matching (the part urllib.robotparser gets
# wrong for the common "Allow: /" + specific "Disallow:" pattern) ---


def test_parse_robots_txt_groups_rules_by_user_agent():
    text = "User-agent: *\nAllow: /\nDisallow: /private/\n"
    groups = _parse_robots_txt(text)
    assert "*" in groups
    assert len(groups["*"]) == 2


def test_is_allowed_longest_match_wins_over_file_order():
    # This is exactly mogi.vn's robots.txt shape: a blanket "Allow: /"
    # listed BEFORE a more specific "Disallow:". The longest matching
    # rule must win, not whichever rule appears first in the file --
    # urllib.robotparser's can_fetch() gets this wrong (verified
    # separately against the stdlib directly).
    groups = _parse_robots_txt("User-agent: *\nAllow: /\nDisallow: /api/\n")
    rules = _select_rules(groups, "AnyBot/1.0")

    assert _is_allowed(rules, "/ho-chi-minh/mua-dat") is True
    assert _is_allowed(rules, "/api/something") is False


def test_is_allowed_defaults_to_allowed_when_nothing_matches():
    groups = _parse_robots_txt("User-agent: *\nDisallow: /private/\n")
    rules = _select_rules(groups, "AnyBot/1.0")
    assert _is_allowed(rules, "/public/page") is True


@pytest.mark.parametrize("query", ["gclid=click", "page=2&gclid=click", "wbraid=click", "gclid="])
def test_mogi_tracking_parameter_wildcards_are_disallowed(query):
    rules = _parse_robots_txt(
        "User-agent: *\nAllow: /\nDisallow: /*gclid=\nDisallow: /*wbraid=\n"
    )["*"]
    assert _is_allowed(rules, f"/ho-chi-minh/mua-dat?{query}") is False
    assert _is_allowed(rules, "/ho-chi-minh/mua-dat?page=2") is True


def test_wildcards_match_empty_spans_and_end_anchor_is_exact():
    rules = _parse_robots_txt("User-agent: *\nDisallow: /private/*.pdf$\n")["*"]
    assert _is_allowed(rules, "/private/.pdf") is False
    assert _is_allowed(rules, "/private/folder/report.pdf") is False
    assert _is_allowed(rules, "/private/report.pdf?download=1") is True
    assert _is_allowed(rules, "/private/report.pdfx") is True
    assert _is_allowed(rules, "/public/report.pdf") is True


@pytest.mark.parametrize("directives", [
    "Disallow: /same\nAllow: /same",
    "Allow: /same\nDisallow: /same",
    "Disallow: /same***\nAllow: /same",
])
def test_allow_breaks_equal_literal_specificity_ties(directives):
    rules = _parse_robots_txt(f"User-agent: *\n{directives}\n")["*"]
    assert _is_allowed(rules, "/same/page") is True


def test_more_specific_literal_rule_beats_wildcard_and_regex_symbols_are_literal():
    rules = _parse_robots_txt(
        "User-agent: *\nDisallow: /private/*\nAllow: /private/public/\n"
        "Disallow: /search?q=[a].+\n"
    )["*"]
    assert _is_allowed(rules, "/private/secret") is False
    assert _is_allowed(rules, "/private/public/info") is True
    assert _is_allowed(rules, "/search?q=[a].+&page=2") is False
    assert _is_allowed(rules, "/search?q=aaaa") is True


def test_select_rules_falls_back_to_wildcard_group():
    groups = _parse_robots_txt(
        "User-agent: SomeOtherBot\nDisallow: /x/\n\nUser-agent: *\nDisallow: /y/\n"
    )
    rules = _select_rules(groups, "HCMCLandIntelligenceBot/0.1")
    assert any(r.path == "/y/" for r in rules)
    assert not any(r.path == "/x/" for r in rules)


def test_select_rules_prefers_specific_agent_and_merges_repeated_groups():
    groups = _parse_robots_txt(
        "User-agent: Bot\nDisallow: /generic/\n"
        "User-agent: TestBot\nDisallow: /private/\n"
        "User-agent: TESTBOT\nDisallow: /api/\n"
        "User-agent: *\nDisallow: /fallback/\n"
    )
    rules = _select_rules(groups, "TestBot/1.0")
    assert {rule.path for rule in rules} == {"/private/", "/api/"}


def test_select_rules_combines_equally_specific_matching_agents():
    groups = _parse_robots_txt(
        "User-agent: TestBot\nDisallow: /one/\n"
        "User-agent: DemoBot\nDisallow: /two/\n"
    )
    rules = _select_rules(groups, "TestBot/1.0 (DemoBot)")
    assert {rule.path for rule in rules} == {"/one/", "/two/"}


# --- RobotsChecker (fetches + caches the parsed rules) ---


def test_robots_checker_allows_and_disallows_correctly():
    robots_txt = "User-agent: *\nAllow: /\nDisallow: /private/\n"
    checker = RobotsChecker("https://example.com", "TestBot/1.0")

    with patch("urllib.request.urlopen", return_value=_FakeResponse(robots_txt)) as mock_urlopen:
        assert checker.can_fetch("https://example.com/public/page") is True
        assert checker.can_fetch("https://example.com/private/page") is False
        # robots.txt must be fetched once, not once per can_fetch() call
        assert mock_urlopen.call_count == 1


def test_robots_checker_raises_fetch_error_when_robots_txt_unreachable():
    checker = RobotsChecker("https://example.com", "TestBot/1.0")
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")):
        with pytest.raises(FetchError):
            checker.can_fetch("https://example.com/anything")


@pytest.mark.parametrize("body", [
    "",
    "# no recognizable groups\nSitemap: https://example.com/sitemap.xml",
    "User-agent: \nAllow: /",
    "<html><body>Access denied</body></html>",
    "User-agent: *\nAllow: /\n<html><body>Challenge</body></html>",
])
def test_robots_checker_rejects_invalid_documents_without_caching_them(body):
    checker = RobotsChecker("https://example.com", "TestBot/1.0")
    with patch("urllib.request.urlopen", return_value=_FakeResponse(body)):
        with pytest.raises(FetchError, match="no recognizable groups or contains HTML"):
            checker.can_fetch("https://example.com/anything")
    assert checker._rules is None


def test_robots_checker_accepts_explicit_empty_disallow_and_utf8_bom():
    checker = RobotsChecker("https://example.com", "TestBot/1.0")
    with patch("urllib.request.urlopen", return_value=_FakeResponse("\ufeffUser-agent: *\nDisallow:\n")):
        assert checker.can_fetch("https://example.com/anything") is True


# --- PageCache ---


def test_page_cache_roundtrip(tmp_path):
    cache = PageCache(tmp_path / "html_cache")
    url = "https://example.com/listing/1"

    assert cache.get(url) is None
    cache.put(url, "<html>hello</html>")
    assert cache.get(url) == "<html>hello</html>"


def test_page_cache_distinguishes_urls(tmp_path):
    cache = PageCache(tmp_path / "html_cache")
    cache.put("https://example.com/a", "A")
    cache.put("https://example.com/b", "B")

    assert cache.get("https://example.com/a") == "A"
    assert cache.get("https://example.com/b") == "B"


def test_page_cache_no_ttl_never_expires(tmp_path):
    cache = PageCache(tmp_path / "html_cache")
    url = "https://example.com/listing/1"
    cache.put(url, "<html>hello</html>")
    assert cache.get(url, ttl_seconds=None) == "<html>hello</html>"


def test_page_cache_expires_after_ttl(tmp_path):
    # A cache with no expiry at all means a listing's price change
    # is never seen again once its page is cached once, forever.
    cache = PageCache(tmp_path / "html_cache")
    url = "https://example.com/listing/1"
    old_fetched_at = datetime.now(timezone.utc) - timedelta(seconds=100)
    with patch("src.collection.base.datetime") as mock_datetime:
        mock_datetime.now.return_value = old_fetched_at
        cache.put(url, "<html>stale</html>")

    assert cache.get(url, ttl_seconds=10) is None  # 100s old > 10s TTL
    assert cache.get(url, ttl_seconds=1000) == "<html>stale</html>"  # still fresh enough


def test_page_cache_entry_with_no_meta_treated_as_expired(tmp_path):
    # A cache entry written before TTL tracking existed has no .meta.json
    # sidecar -- its age can't be checked, so it must not be trusted
    # silently forever.
    cache_dir = tmp_path / "html_cache"
    cache = PageCache(cache_dir)
    url = "https://example.com/legacy"
    cache._path_for(url).write_text("<html>legacy, no meta</html>", encoding="utf-8")

    assert cache.get(url, ttl_seconds=None) == "<html>legacy, no meta</html>"  # no TTL: still fine
    assert cache.get(url, ttl_seconds=3600) is None  # TTL requested: can't verify age, so expired


# --- RateLimiter ---


def test_rate_limiter_waits_between_calls():
    limiter = RateLimiter(delay_seconds=10.0)
    times = iter([0.0, 1.0, 1.0])

    with patch("time.monotonic", side_effect=lambda: next(times, 11.0)), patch(
        "time.sleep"
    ) as mock_sleep:
        limiter.wait()  # first call: no prior request, no sleep
        limiter.wait()  # second call: elapsed=1s < 10s delay, must sleep ~9s

    assert mock_sleep.called
    slept_for = mock_sleep.call_args[0][0]
    assert 8.9 <= slept_for <= 9.1


# --- PoliteFetcher (robots check + cache + rate limit around one GET) ---


def test_polite_fetcher_returns_cached_page_without_robots_check_or_sleep(tmp_path):
    config = CollectionConfig(
        base_url="https://example.com", html_cache_dir=str(tmp_path / "cache")
    )
    fetcher = PoliteFetcher(config)
    fetcher._cache.put("https://example.com/listing/1", "<html>cached</html>")

    with patch.object(fetcher._robots, "can_fetch") as mock_can_fetch, patch(
        "time.sleep"
    ) as mock_sleep:
        result = fetcher.fetch("https://example.com/listing/1")

    assert result == "<html>cached</html>"
    assert not mock_can_fetch.called
    assert not mock_sleep.called


def test_polite_fetcher_refuses_disallowed_url(tmp_path):
    config = CollectionConfig(
        base_url="https://example.com", html_cache_dir=str(tmp_path / "cache")
    )
    fetcher = PoliteFetcher(config)

    with patch.object(fetcher._robots, "can_fetch", return_value=False):
        with pytest.raises(FetchError):
            fetcher.fetch("https://example.com/private/page")


def test_polite_fetcher_fetches_and_caches_new_page(tmp_path):
    config = CollectionConfig(
        base_url="https://example.com",
        html_cache_dir=str(tmp_path / "cache"),
        request_delay_seconds=0,
    )
    fetcher = PoliteFetcher(config)

    with patch.object(fetcher._robots, "can_fetch", return_value=True), patch(
        "urllib.request.urlopen", return_value=_FakeResponse("<html>fresh</html>")
    ):
        result = fetcher.fetch("https://example.com/listing/2")

    assert result == "<html>fresh</html>"
    # second call must come from cache, not trigger another robots check
    with patch.object(fetcher._robots, "can_fetch") as mock_can_fetch:
        cached_result = fetcher.fetch("https://example.com/listing/2")
    assert cached_result == "<html>fresh</html>"
    assert not mock_can_fetch.called


def test_polite_fetcher_retries_transient_error_then_succeeds(tmp_path):
    config = CollectionConfig(
        base_url="https://example.com",
        html_cache_dir=str(tmp_path / "cache"),
        request_delay_seconds=0,
        max_retries=2,
    )
    fetcher = PoliteFetcher(config)

    with patch.object(fetcher._robots, "can_fetch", return_value=True), patch(
        "urllib.request.urlopen",
        side_effect=[urllib.error.URLError("timeout"), _FakeResponse("<html>ok</html>")],
    ), patch("time.sleep") as mock_sleep:
        result = fetcher.fetch("https://example.com/listing/4")

    assert result == "<html>ok</html>"
    assert mock_sleep.called  # backed off once before the successful retry
    assert fetcher.stats.retries == 1
    assert fetcher.stats.network_fetches == 1


def test_polite_fetcher_never_retries_403_or_429(tmp_path):
    # Retrying past an access-denied/rate-limited response is the
    # "ignore the block to hit quota" behavior this project avoids.
    config = CollectionConfig(
        base_url="https://example.com", html_cache_dir=str(tmp_path / "cache"),
        request_delay_seconds=0, max_retries=2,
    )
    fetcher = PoliteFetcher(config)
    http_error = urllib.error.HTTPError(
        "https://example.com/listing/5", 429, "Too Many Requests", hdrs=None, fp=None
    )

    with patch.object(fetcher._robots, "can_fetch", return_value=True), patch(
        "urllib.request.urlopen", side_effect=http_error
    ) as mock_urlopen, patch("time.sleep") as mock_sleep:
        with pytest.raises(FetchError):
            fetcher.fetch("https://example.com/listing/5")

    assert mock_urlopen.call_count == 1  # no retry attempted
    assert not mock_sleep.called
    assert fetcher.stats.http_error_counts == {429: 1}


def test_polite_fetcher_tracks_cache_hits_in_shared_stats(tmp_path):
    stats = FetchStats()
    config = CollectionConfig(base_url="https://example.com", html_cache_dir=str(tmp_path / "cache"))
    fetcher = PoliteFetcher(config, stats=stats)
    fetcher._cache.put("https://example.com/listing/1", "<html>cached</html>")

    fetcher.fetch("https://example.com/listing/1")

    assert stats.cache_hits == 1
    assert stats is fetcher.stats  # the SAME shared object was mutated, not a private copy


def test_polite_fetcher_wraps_connection_error(tmp_path):
    config = CollectionConfig(
        base_url="https://example.com",
        html_cache_dir=str(tmp_path / "cache"),
        request_delay_seconds=0,
    )
    fetcher = PoliteFetcher(config)

    with patch.object(fetcher._robots, "can_fetch", return_value=True), patch(
        "urllib.request.urlopen", side_effect=urllib.error.URLError("connection refused")
    ), patch("time.sleep"):
        with pytest.raises(FetchError):
            fetcher.fetch("https://example.com/listing/3")
    # Exhausted its retry budget (max_retries=2 -> 3 attempts total)
    # rather than failing on the first try.
    assert fetcher.stats.other_errors == 1
