"""Tiny, dependency-free retrieval over the local markdown corpus.

Deliberately simple (keyword overlap, no embeddings) so the demo is deterministic and has no
extra dependencies. The point of the project is the *eval gate*, not the retriever.
"""
from __future__ import annotations

import re
from pathlib import Path

CORPUS_DIR = Path(__file__).parent / "corpus"

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def load_corpus() -> dict[str, str]:
    """Return {doc_id: text} for every .md file in the corpus directory (doc_id = filename stem)."""
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted(CORPUS_DIR.glob("*.md"))}


def search(query: str, k: int = 3) -> list[dict]:
    """Length-normalized keyword-overlap search. Returns up to k hits as {doc_id, score, excerpt}."""
    query_terms = set(_tokens(query))
    scored: list[tuple[float, str, str]] = []
    for doc_id, text in load_corpus().items():
        toks = _tokens(text)
        if not toks:
            continue
        overlap = sum(1 for t in toks if t in query_terms)
        if overlap:
            scored.append((overlap / (len(toks) ** 0.5), doc_id, text))
    scored.sort(reverse=True)
    return [
        {"doc_id": doc_id, "score": round(score, 3), "excerpt": text.strip()}
        for score, doc_id, text in scored[:k]
    ]


def load_sources(citations: list[str]) -> str:
    """Concatenate the cited docs' text for the judge.

    Missing citations are surfaced explicitly as [SOURCE NOT FOUND: ...] rather than silently
    dropped — a fabricated citation should be *visible* to the judge, not swallowed.
    """
    docs = load_corpus()
    if not citations:
        return "[NO CITATIONS PROVIDED]"
    parts = []
    for cid in citations:
        if cid in docs:
            parts.append(f"[SOURCE: {cid}]\n{docs[cid].strip()}")
        else:
            parts.append(f"[SOURCE NOT FOUND: {cid}]")
    return "\n\n".join(parts)
