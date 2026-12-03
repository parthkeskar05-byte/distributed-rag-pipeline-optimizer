"""Document chunking driven by config.yaml strategies.

Previously this module hardcoded chunk_size/overlap, so the strategies
declared in config/config.yaml never reached the chunker and switching a
strategy changed nothing at runtime. It now resolves its defaults from the
named strategy.
"""
from __future__ import annotations

from typing import List, Optional

from src.config import get_strategy


def chunk_text(
    text: str,
    chunk_size: Optional[int] = None,
    overlap: Optional[int] = None,
    strategy: Optional[str] = None,
) -> List[str]:
    """Chunk ``text`` into overlapping segments.

    Precedence: explicit args > named strategy > "baseline" strategy from
    config.yaml. A named strategy is always validated, so a typo raises
    rather than silently chunking with the wrong geometry.

    When only ``chunk_size`` is explicit, the strategy's overlap is clamped
    to ``chunk_size - 1`` so an explicit size is never rejected because of a
    config value the caller never passed.
    """
    resolved = get_strategy(strategy) if strategy is not None else get_strategy("baseline")

    if chunk_size is None:
        chunk_size = resolved.chunk_size
    elif overlap is None:
        overlap = min(resolved.chunk_overlap, chunk_size - 1)

    if overlap is None:
        overlap = resolved.chunk_overlap

    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if overlap < 0:
        raise ValueError(f"overlap must be >= 0, got {overlap}")
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be < chunk_size ({chunk_size}) "
            "or the window never advances"
        )

    chunks: List[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        # Skip whitespace-only pieces — they carry no content, and indexing
        # them would write a meaningless vector and inflate the chunk count.
        piece = text[start:end]
        if piece.strip():
            chunks.append(piece)
        # Stop once a chunk reaches the end. Continuing would emit a final
        # chunk that duplicates the previous chunk's tail whenever the
        # remaining span is shorter than `overlap`.
        if end == text_len:
            break
        start += chunk_size - overlap

    return chunks


def chunk_text_for_strategy(text: str, strategy: str) -> List[str]:
    """Chunk ``text`` using the named strategy from config.yaml.

    This is the path the API and the indexing script should use: it makes
    the config value the only thing that decides chunk geometry.
    """
    resolved = get_strategy(strategy)
    return chunk_text(text, chunk_size=resolved.chunk_size, overlap=resolved.chunk_overlap)