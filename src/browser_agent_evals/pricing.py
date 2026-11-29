"""Turn token usage into an API-equivalent cost using a price table you edit.

The table ships empty on purpose: prices change, and a made-up price would
put a wrong number in every report. Unknown stays unknown (None).
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from browser_agent_evals.models import Usage


class Price(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_per_mtok: float
    output_per_mtok: float
    cache_write_per_mtok: float | None = None
    cache_read_per_mtok: float | None = None


def load_prices(path: Path | None) -> dict[str, Price]:
    if path is None or not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(model): Price.model_validate(p) for model, p in (raw.get("models") or {}).items()}


def cost_usd(usage: Usage | None, model: str | None, prices: dict[str, Price]) -> float | None:
    if usage is None or model is None or model not in prices:
        return None
    if usage.input_tokens is None or usage.output_tokens is None:
        return None
    p = prices[model]
    total = usage.input_tokens * p.input_per_mtok + usage.output_tokens * p.output_per_mtok
    for tokens, rate in (
        (usage.cache_creation_input_tokens, p.cache_write_per_mtok),
        (usage.cache_read_input_tokens, p.cache_read_per_mtok),
    ):
        if tokens:
            if rate is None:
                return None  # tokens we cannot price make the whole cost unknown
            total += tokens * rate
    return round(total / 1_000_000, 6)
