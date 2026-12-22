"""Create the database if needed and apply the SQL migrations in order.

    python -m src.db.migrate                             # the main database
    python -m src.db.migrate --database hcmc_land_test   # the one used by the tests

Applied files are recorded in schema_migrations, so running it again is safe.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import psycopg
from psycopg import sql

from src.db.connection import DbConfig, connect

MIGRATIONS = Path(__file__).with_name("migrations")


def ensure_database(config: DbConfig) -> None:
    conn = connect(replace(config, dbname="postgres"))
    conn.autocommit = True
    try:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (config.dbname,)).fetchone():
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(config.dbname)))
    finally:
        conn.close()


def migrate(conn: psycopg.Connection) -> list[str]:
    conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY, applied_at TIMESTAMPTZ DEFAULT now())")
    done = {name for (name,) in conn.execute("SELECT name FROM schema_migrations").fetchall()}
    conn.commit()
    applied = []
    for path in sorted(MIGRATIONS.glob("*.sql")):
        if path.name in done:
            continue
        conn.execute(path.read_text(encoding="utf-8"))
        conn.execute("INSERT INTO schema_migrations (name) VALUES (%s)", (path.name,))
        conn.commit()
        applied.append(path.name)
    return applied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--database", default=None, help="default: HCMC_LAND_DB_NAME or hcmc_land")
    args = parser.parse_args()
    config = DbConfig() if args.database is None else DbConfig(dbname=args.database)
    ensure_database(config)
    conn = connect(config)
    try:
        applied = migrate(conn)
    finally:
        conn.close()
    print(f"{config.dbname}: applied {len(applied)} migrations" + (f" ({applied[0]} to {applied[-1]})" if applied else ", already up to date"))


if __name__ == "__main__":
    main()
