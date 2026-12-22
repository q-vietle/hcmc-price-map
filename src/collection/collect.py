"""Collect listings from one or all sites into JSONL.

    python -m src.collection.collect --limit 100
    python -m src.collection.collect --limit 50 --source mogi_vn
    python -m src.collection.collect --source mogi_vn --urls-file my_urls.txt

Listings that quote a monthly rent are skipped.
"""

from __future__ import annotations

import argparse
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Optional

from src.collection import homedy, mogi_vn, muaban_net
from src.collection.base import CollectionConfig, FetchError, FetchStats, PoliteFetcher
from src.normalization import mentions_monthly_rent_price
from src.schemas import RawListing

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("data/raw")

# Each module here exposes the same interface: collect_listings(limit,
# config=None, stats=None), default_collection_config(),
# parse_listing_html(html, url, source_name) -- adding a new source
# means adding one entry here, not changing any dispatch logic below.
_COLLECTORS: dict[str, ModuleType] = {
    "mogi_vn": mogi_vn,
    "muaban_net": muaban_net,
    "homedy": homedy,
}


def generate_run_id(now: Optional[datetime] = None) -> str:
    """A run ID unique down to the second plus a short random
    suffix -- NOT just a calendar date (see output_path_for_run's
    docstring for the bug this replaces).
    """
    now = now or datetime.now(timezone.utc)
    return f"{now:%Y%m%dT%H%M%S}Z-{uuid.uuid4().hex[:8]}"


def output_path_for_run(run_id: str) -> Path:
    """Replaces the old output_path_for_today(), which named
    every file for a given calendar day identically
    (listings_YYYYMMDD.jsonl) and write_jsonl() opens in truncating "w"
    mode -- running the collector twice in the same day silently
    OVERWROTE the first run's output. A run_id unique per invocation
    means two runs can never collide.
    """
    return OUTPUT_DIR / f"listings_{run_id}.jsonl"


def manifest_path_for_run(run_id: str) -> Path:
    return OUTPUT_DIR / f"run_manifest_{run_id}.json"


def write_run_manifest(
    run_id: str,
    sources: list[str],
    records: list[RawListing],
    stats: FetchStats,
    started_at: datetime,
    output_path: Path,
) -> Path:
    """Save what a run collected and which errors it met."""
    manifest = {
        "run_id": run_id,
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "sources": sources,
        "output_path": str(output_path),
        "records_collected": len(records),
        "records_by_source": {name: sum(1 for r in records if r.source == name) for name in sources},
        "fetch_stats": stats.as_dict(),
    }
    path = manifest_path_for_run(run_id)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def collect_from_sources(
    limit: int, sources: Optional[list[str]] = None, stats: Optional[FetchStats] = None
) -> list[RawListing]:
    """Crawl one or more registered sources, splitting `limit` evenly
    across them. One source failing entirely (e.g. a site-wide outage)
    doesn't stop the others -- src/collection/base.py's PoliteFetcher
    already isolates per-page failures within a source; this isolates
    at the source level too.

    `stats`, when given, is shared across every source so the run
    manifest reports one combined picture rather than per-source
    fragments the caller would have to add up itself.
    """
    sources = sources or list(_COLLECTORS)
    per_source_limit = -(-limit // len(sources))  # ceil division

    records: list[RawListing] = []
    for name in sources:
        module = _COLLECTORS[name]
        try:
            source_records = list(module.collect_listings(per_source_limit, stats=stats))
        except FetchError as exc:
            logger.warning("Source %s failed entirely: %s", name, exc)
            continue
        logger.info("Collected %d listings from %s", len(source_records), name)
        records.extend(source_records)
    return records


def collect_from_urls_file(
    urls_file: Path, source: str = "mogi_vn", config: Optional[CollectionConfig] = None
) -> list[RawListing]:
    """Manual-import pathway: fetch listing URLs supplied by hand, one per
    line (blank lines and '#'-prefixed lines ignored), all from the same
    `source`. Still goes through the same robots.txt check, cache, and
    rate limiter as the crawler.
    """
    module = _COLLECTORS[source]
    config = config or module.default_collection_config()
    fetcher = PoliteFetcher(config)
    urls = [
        line.strip()
        for line in urls_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]

    records: list[RawListing] = []
    for url in urls:
        try:
            html = fetcher.fetch(url)
        except FetchError as exc:
            logger.warning("Skipping %s: %s", url, exc)
            continue
        raw = module.parse_listing_html(html, url, config.source_name)
        if mentions_monthly_rent_price(f"{raw.title_raw} {raw.description_raw}"):
            logger.info("Skipping %s: listing text quotes a monthly rent price", url)
            continue
        records.append(raw)
    return records


def write_jsonl(records: list[RawListing], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(record.model_dump_json() + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit", type=int, default=50, help="Target number of listings to collect (default: 50)"
    )
    parser.add_argument(
        "--source",
        choices=[*sorted(_COLLECTORS), "all"],
        default="all",
        help="Which source to crawl (default: all registered sources, limit split evenly)",
    )
    parser.add_argument(
        "--urls-file",
        type=Path,
        default=None,
        help="Manual-import pathway: fetch these listing URLs instead of crawling (one per "
        "line, all from --source, which must name one source, not 'all')",
    )
    parser.add_argument("--output", type=Path, default=None, help="Override output JSONL path")
    args = parser.parse_args()

    run_id = generate_run_id()
    started_at = datetime.now(timezone.utc)
    stats = FetchStats()
    sources_used = [args.source] if args.source != "all" else list(_COLLECTORS)

    if args.urls_file:
        if args.source == "all":
            parser.error("--urls-file requires --source to name one source, not 'all'")
        # Manual-import: a short, hand-supplied list of URLs -- no
        # pagination/discovery to track, so stats stay unused here.
        records = collect_from_urls_file(args.urls_file, source=args.source)
    elif args.source == "all":
        records = collect_from_sources(args.limit, stats=stats)
    else:
        records = collect_from_sources(args.limit, sources=[args.source], stats=stats)

    output_path = args.output or output_path_for_run(run_id)
    write_jsonl(records, output_path)
    manifest_path = write_run_manifest(run_id, sources_used, records, stats, started_at, output_path)

    logger.info("Wrote %d listings to %s", len(records), output_path)
    print(f"Collected {len(records)} listings -> {output_path}")
    print(f"Run manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
