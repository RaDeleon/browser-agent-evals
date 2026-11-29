"""Registered adapters. Add yours here or pass an import path to the CLI."""

from __future__ import annotations

import importlib

from browser_agent_evals.adapters.base import Adapter, NotSupported, TaskContext
from browser_agent_evals.adapters.baseline import BaselineAdapter
from browser_agent_evals.adapters.browserhelm import BrowserHelmAdapter
from browser_agent_evals.adapters.reference import ReferenceAdapter

BUILTIN: dict[str, type[Adapter]] = {
    "reference": ReferenceAdapter,
    "baseline": BaselineAdapter,
    "browserhelm": BrowserHelmAdapter,
}


def get_adapter(spec: str) -> Adapter:
    """Return a built-in adapter by name, or load ``package.module:ClassName``."""
    if spec in BUILTIN:
        return BUILTIN[spec]()
    if ":" not in spec:
        raise KeyError(f"Unknown adapter {spec!r}; built-ins: {', '.join(sorted(BUILTIN))}")
    module_name, _, attr = spec.partition(":")
    cls = getattr(importlib.import_module(module_name), attr)
    adapter = cls()
    if not isinstance(adapter, Adapter):
        raise TypeError(f"{spec} does not implement the Adapter interface")
    return adapter


__all__ = ["BUILTIN", "Adapter", "NotSupported", "TaskContext", "get_adapter"]
