"""The grounded research agent: answers only from the corpus, gated by the faithfulness guardrail."""
from __future__ import annotations

from agents import Agent, function_tool

from .corpus_index import search
from .judge import faithfulness_guardrail
from .schemas import Answer


@function_tool
def search_docs(query: str) -> str:
    """Search the local document corpus.

    Returns the most relevant passages, each tagged with its doc_id. Cite the doc_id of any
    passage you rely on.
    """
    hits = search(query, k=3)
    if not hits:
        return "No documents matched the query."
    return "\n\n---\n\n".join(f"[doc_id: {h['doc_id']}]\n{h['excerpt']}" for h in hits)


INSTRUCTIONS = """You answer questions using ONLY the local document corpus.
Always call search_docs first, then base every claim strictly on the returned passages.
Put the doc_id of every source you used in the citations field.
If the documents do not contain the answer, say so plainly — do not use outside knowledge.
Never invent facts, numbers, or sources."""

research_agent = Agent(
    name="Grounded research agent",
    instructions=INSTRUCTIONS,
    tools=[search_docs],
    output_type=Answer,
    output_guardrails=[faithfulness_guardrail],
)
