"""Configuration loading for the RAG pipeline.

Loads and validates the ``strategies`` section of config/config.yaml. That
section is the single source of truth for chunking and retrieval parameters,
so a change there actually reaches the chunker.

Note: the ``vector_store`` and ``metrics`` sections are *not* consumed by any
code path yet — they are placeholders for the retrieval and evaluation
layers, which are not implemented. A typo in them is silently accepted.
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List

import yaml

DEFAULT_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "config.yaml",
)

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 3
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@dataclass(frozen=True)
class Strategy:
    """One retrieval strategy as declared in config.yaml."""

    name: str
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    top_k: int
    rerank: bool = False


@lru_cache(maxsize=None)
def _load_raw(resolved_path: str) -> Dict[str, Any]:
    """Parse config.yaml once per resolved absolute path."""
    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"config not found: {resolved_path}")
    with open(resolved_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"config root must be a mapping, got {type(data).__name__}")
    return data


def load_config(path: str | None = None) -> Dict[str, Any]:
    """Return a deep copy of the parsed config.

    The cache is keyed on the resolved absolute path, so the same file is
    parsed once however the caller spells it. A deep copy is returned so a
    caller mutating the result cannot change the cached configuration for
    every later call in the same process.
    """
    resolved = os.path.abspath(path or DEFAULT_CONFIG_PATH)
    return copy.deepcopy(_load_raw(resolved))


def _load_strategies(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and return the ``strategies`` mapping.

    Raises ValueError with a message that distinguishes a missing section
    from a malformed one.
    """
    if "strategies" not in cfg:
        raise ValueError("config.yaml does not define a 'strategies' section")

    strategies = cfg["strategies"]

    if strategies is None:
        raise ValueError("config.yaml declares no strategies")

    if not isinstance(strategies, dict):
        raise ValueError(
            f"config.yaml 'strategies' must be a mapping, got {type(strategies).__name__}"
        )

    if not strategies:
        raise ValueError("config.yaml declares no strategies")

    for key in strategies:
        if not isinstance(key, str):
            raise ValueError(
                f"config.yaml strategy names must be strings, got {key!r}"
            )

    return strategies


def _coerce_int(name: str, field: str, value: Any, default: int) -> int:
    """Coerce a config value to int, treating null as 'not provided'.

    Raises ValueError naming the strategy, field and raw value so the message
    reports what the file actually says rather than a silently truncated
    number.
    """
    if value is None:
        return default

    if isinstance(value, bool):
        raise ValueError(f"strategy {name!r}: {field} must be an integer, got {value!r}")

    if isinstance(value, int):
        return value

    if isinstance(value, float):
        raise ValueError(f"strategy {name!r}: {field} must be an integer, got {value!r}")

    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError as exc:
            raise ValueError(
                f"strategy {name!r}: {field} must be an integer, got {value!r}"
            ) from exc

    raise ValueError(f"strategy {name!r}: {field} must be an integer, got {value!r}")


def _coerce_str(name: str, field: str, value: Any, default: str) -> str:
    """Coerce to a non-empty string, treating null as 'not provided'."""
    if value is None:
        return default
    if not isinstance(value, str):
        raise ValueError(f"strategy {name!r}: {field} must be a string, got {value!r}")
    if not value.strip():
        raise ValueError(f"strategy {name!r}: {field} must not be empty")
    return value


def _coerce_bool(name: str, field: str, value: Any, default: bool) -> bool:
    """Coerce to a real bool.

    Rejects strings rather than truthiness-testing them: ``bool("false")``
    is True in Python, so a strategy explicitly written as *not* reranking
    would silently get rerank=True.
    """
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    raise ValueError(
        f"strategy {name!r}: {field} must be a boolean (true/false), got {value!r}"
    )


def get_strategy(name: str, path: str | None = None) -> Strategy:
    """Return a validated Strategy by name.

    Raises KeyError for an unknown name and ValueError for a strategy whose
    values are invalid.
    """
    strategies = _load_strategies(load_config(path))

    if name not in strategies:
        available = ", ".join(sorted(strategies))
        raise KeyError(f"unknown strategy {name!r}; available: {available}")

    entry = strategies[name]

    # Distinguish "absent" from "present but falsy": `baseline: false` must
    # not silently become a full default strategy the file never declared.
    if entry is None:
        entry = {}
    if not isinstance(entry, dict):
        raise ValueError(
            f"strategy {name!r} must be a mapping, got {type(entry).__name__}"
        )

    chunk_size = _coerce_int(name, "chunk_size", entry.get("chunk_size"), DEFAULT_CHUNK_SIZE)

    if entry.get("chunk_overlap") is None:
        # Scale the default to the declared chunk size rather than rejecting
        # a small chunk_size over an overlap the file never wrote.
        overlap = min(DEFAULT_CHUNK_OVERLAP, max(chunk_size // 2, 1))
    else:
        overlap = _coerce_int(name, "chunk_overlap", entry["chunk_overlap"], DEFAULT_CHUNK_OVERLAP)

    if chunk_size <= 0:
        raise ValueError(f"strategy {name!r}: chunk_size must be > 0, got {chunk_size}")
    if overlap < 0:
        raise ValueError(f"strategy {name!r}: chunk_overlap must be >= 0, got {overlap}")
    if overlap >= chunk_size:
        raise ValueError(
            f"strategy {name!r}: chunk_overlap ({overlap}) must be < "
            f"chunk_size ({chunk_size}) or chunking never advances"
        )

    top_k = _coerce_int(name, "top_k", entry.get("top_k"), DEFAULT_TOP_K)
    if top_k <= 0:
        raise ValueError(f"strategy {name!r}: top_k must be > 0, got {top_k}")

    embedding_model = _coerce_str(
        name, "embedding_model", entry.get("embedding_model"), DEFAULT_EMBEDDING_MODEL
    )

    rerank = _coerce_bool(name, "rerank", entry.get("rerank"), False)

    return Strategy(
        name=name,
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        embedding_model=embedding_model,
        top_k=top_k,
        rerank=rerank,
    )


def list_strategies(path: str | None = None) -> List[str]:
    """Strategy names declared in config, sorted for stable output.

    Validates the section first, so a malformed config raises the same clean
    ValueError here as it does in get_strategy rather than an AttributeError.
    """
    strategies = _load_strategies(load_config(path))
    return sorted(strategies)


def clear_cache() -> None:
    """Drop cached config. Needed by tests that write a temp config."""
    _load_raw.cache_clear()