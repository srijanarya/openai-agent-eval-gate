"""Structured I/O schemas shared by the agent and the judge (kept separate to avoid a circular import)."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Answer(BaseModel):
    """The research agent's structured output."""

    answer: str = Field(description="The answer, grounded only in the provided documents.")
    citations: list[str] = Field(
        default_factory=list,
        description="doc_ids of the sources actually used to support the answer.",
    )


class Verdict(BaseModel):
    """The independent judge's faithfulness ruling."""

    reasoning: str = Field(description="Brief explanation of the faithfulness judgment.")
    supported: bool = Field(
        description="True only if EVERY claim in the answer is supported by the sources."
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Claims in the answer that the sources do not support.",
    )
