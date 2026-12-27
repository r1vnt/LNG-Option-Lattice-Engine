"""Underlying dataclass and registry loaded directly from config/tickers.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pricer.collectors.tickers import AssetClass, OptionStyle, SettlementType
from pricer.config import DEFAULT_TICKERS_CONFIG_PATH, load_tickers_yaml


@dataclass(frozen=True, slots=True)
class Underlying:
    """Single tradeable/benchmark series loaded from ``config/tickers.yaml``."""

    symbol: str
    file_stem: str
    name: str
    asset_class: AssetClass
    units: str
    exercise_style: OptionStyle
    settlement: SettlementType
    dividend_source: str
    snapshot: bool
    used_for: str
    fallback_source: str | None = None
    is_auxiliary: bool = False
    dividend_override_ex_date: str | None = None
    dividend_override_amount: float | None = None

    @property
    def is_american(self) -> bool:
        return self.exercise_style == OptionStyle.AMERICAN

    @property
    def is_european(self) -> bool:
        return self.exercise_style == OptionStyle.EUROPEAN

    @property
    def has_options(self) -> bool:
        return self.exercise_style != OptionStyle.NONE

    @property
    def has_dividends(self) -> bool:
        return self.dividend_source.lower() != "none"


class UnderlyingRegistry:
    """Typed lookup registry of underlyings built from ``config/tickers.yaml``."""

    def __init__(self, underlyings: tuple[Underlying, ...]) -> None:
        self._items = underlyings
        self._by_symbol: dict[str, Underlying] = {u.symbol.upper(): u for u in underlyings}
        self._by_stem: dict[str, Underlying] = {u.file_stem.upper(): u for u in underlyings}

    @classmethod
    def from_yaml(cls, path: Path | str | None = None) -> UnderlyingRegistry:
        raw = load_tickers_yaml(path or DEFAULT_TICKERS_CONFIG_PATH)
        items: list[Underlying] = []
        sections = (
            ("option_underlyings", False),
            ("context_series", False),
            ("underlyings", False),
            ("auxiliary", True),
        )
        for section, is_aux in sections:
            for row in raw.get(section, []):
                div_ov = row.get("dividend_override") or {}
                items.append(
                    Underlying(
                        symbol=str(row["symbol"]),
                        file_stem=str(row["file_stem"]),
                        name=str(row["name"]),
                        asset_class=AssetClass(str(row["asset_class"]).lower()),
                        units=str(row["units"]),
                        exercise_style=OptionStyle(str(row["exercise_style"]).lower()),
                        settlement=SettlementType(str(row.get("settlement", "none")).lower()),
                        dividend_source=str(row.get("dividend_source", "none")),
                        snapshot=bool(row.get("snapshot", False)),
                        used_for=str(row.get("used_for", "")),
                        fallback_source=row.get("fallback_source"),
                        is_auxiliary=is_aux,
                        dividend_override_ex_date=(
                            str(div_ov["ex_date"]) if div_ov.get("ex_date") else None
                        ),
                        dividend_override_amount=(
                            float(div_ov["amount"])
                            if div_ov.get("amount") is not None
                            else None
                        ),
                    )
                )
        return cls(tuple(items))

    def get(self, symbol_or_stem: str) -> Underlying:
        key = symbol_or_stem.strip().upper()
        if key in self._by_symbol:
            return self._by_symbol[key]
        if key in self._by_stem:
            return self._by_stem[key]
        raise KeyError(
            f"Unknown underlying {symbol_or_stem!r}. Available: {list(self._by_symbol.keys())}"
        )

    def all(self, *, include_auxiliary: bool = False) -> tuple[Underlying, ...]:
        if include_auxiliary:
            return self._items
        return tuple(u for u in self._items if not u.is_auxiliary)

    def snapshot_underlyings(self) -> tuple[Underlying, ...]:
        return tuple(u for u in self._items if u.snapshot)

    def dividend_underlyings(self) -> tuple[Underlying, ...]:
        return tuple(u for u in self._items if u.has_dividends)


def load_underlyings(path: Path | str | None = None) -> UnderlyingRegistry:
    """Load the default ``UnderlyingRegistry`` from ``config/tickers.yaml``."""
    return UnderlyingRegistry.from_yaml(path)
