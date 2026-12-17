"""Config + environment loading and a tiny shared logger."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
CACHE = DATA / "cache"
OUTPUT = ROOT / "output"

for _d in (RAW, CACHE, OUTPUT):
    _d.mkdir(parents=True, exist_ok=True)

load_dotenv(ROOT / ".env")

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)-7s | %(name)-18s | %(message)s",
    datefmt="%H:%M:%S",
)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


@dataclass
class Ticker:
    symbol: str
    name: str
    exchange: str
    keywords: list[str]
    moomoo: str | None = None
    naver: str | None = None


@dataclass
class Exchange:
    code: str
    name: str
    timezone: str
    close_local: str
    currency: str
    social_sources: list[str]
    telegram_channels: list[str]
    tickers: list[Ticker] = field(default_factory=list)


@dataclass
class Settings:
    raw: dict
    exchanges: dict[str, Exchange]

    @property
    def all_tickers(self) -> list[Ticker]:
        return [t for ex in self.exchanges.values() for t in ex.tickers]

    def ticker(self, symbol: str) -> Ticker:
        return next(t for t in self.all_tickers if t.symbol == symbol)

    def __getitem__(self, key):
        return self.raw[key]


def load_settings(path: Path | None = None) -> Settings:
    path = path or ROOT / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    exchanges: dict[str, Exchange] = {}
    for code, ex in raw["exchanges"].items():
        tickers = [Ticker(exchange=code, **t) for t in ex["tickers"]]
        exchanges[code] = Exchange(
            code=code,
            name=ex["name"],
            timezone=ex["timezone"],
            close_local=ex["close_local"],
            currency=ex["currency"],
            social_sources=ex["social_sources"],
            telegram_channels=ex.get("telegram_channels", []),
            tickers=tickers,
        )
    return Settings(raw=raw, exchanges=exchanges)


def env(name: str) -> str | None:
    v = os.getenv(name, "").strip()
    return v or None
