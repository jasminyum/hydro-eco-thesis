"""Market and SCADA collection boundary.

Operational downloads need credentials supplied outside the repository, in
environment variables or a private .env file. This module does not open a
network connection and does not embed a host, account, or password.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class MarketSettings:
    base_url: str
    username: str
    password: str
    db_host: str
    db_port: str
    db_name: str
    db_user: str
    db_password: str

    @property
    def complete(self) -> bool:
        return bool(self.base_url and self.username and self.password)


def load_market_settings() -> MarketSettings:
    return MarketSettings(
        base_url=os.getenv("MARKET_API_BASE_URL", ""),
        username=os.getenv("MARKET_USERNAME", ""),
        password=os.getenv("MARKET_PASSWORD", ""),
        db_host=os.getenv("DB_HOST", "localhost"),
        db_port=os.getenv("DB_PORT", "5432"),
        db_name=os.getenv("DB_NAME", ""),
        db_user=os.getenv("DB_USER", ""),
        db_password=os.getenv("DB_PASSWORD", ""),
    )


def fetch_prices(_settings: MarketSettings | None = None):
    """Live download is disabled in the public build."""
    raise RuntimeError(
        "Live market and SCADA collection is disabled. "
        "Use a CSV that follows data/sample/SCHEMA.md, stored outside git."
    )
