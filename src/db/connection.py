"""PostgreSQL connection for the local database in docker-compose.yml.

The defaults match docker-compose.yml. Set HCMC_LAND_DB_HOST, _PORT, _NAME,
_USER or _PASSWORD to use another server.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import psycopg


def _setting(name: str, default: str):
    return field(default_factory=lambda: os.environ.get(f"HCMC_LAND_DB_{name}", default))


@dataclass(frozen=True)
class DbConfig:
    host: str = _setting("HOST", "localhost")
    port: int = field(default_factory=lambda: int(os.environ.get("HCMC_LAND_DB_PORT", 5432)))
    dbname: str = _setting("NAME", "hcmc_land")
    user: str = _setting("USER", "hcmc_land")
    password: str = _setting("PASSWORD", "hcmc_land_dev_only")


def connect(config: DbConfig | None = None) -> psycopg.Connection:
    config = config or DbConfig()
    return psycopg.connect(
        host=config.host, port=config.port, dbname=config.dbname, user=config.user, password=config.password,
    )
