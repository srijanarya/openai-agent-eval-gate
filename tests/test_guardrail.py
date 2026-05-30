"""Offline tests for the faithfulness gate — NO API key required.

A fake Runner is injected so the gate's decision logic is verified without any network call.
That is the whole point: whether an answer ships must be a deterministic function of the judge's
verdict, and that mapping is testable on its own.
"""
from __future__ import annotations

import asyncio

from agent_eval_gate.judge import evaluate_answer, verdict_to_guardrail
from agent_eval_gate.schemas import Answer, Verdict


class _FakeResult:
    def __init__(self, verdict: Verdict):
        self.final_output = verdict


class _FakeRunner:
    """Stands in for agents.Runner — returns a canned judge verdict, no API call."""

    def __init__(self, verdict: Verdict):
        self._verdict = verdict

    async def run(self, agent, input, **kwargs):  # noqa: A002 - mirror SDK signature
        return _FakeResult(self._verdict)


def test_verdict_to_guardrail_blocks_unsupported():
    g = verdict_to_guardrail(Verdict(reasoning="x", supported=False, unsupported_claims=["$999B"]))
    assert g.tripwire_triggered is True


def test_verdict_to_guardrail_allows_supported():
    g = verdict_to_guardrail(Verdict(reasoning="x", supported=True, unsupported_claims=[]))
    assert g.tripwire_triggered is False


def test_gate_trips_on_hallucinated_answer():
    answer = Answer(answer="Northwind earned $999 billion in Q3.", citations=["northwind-earnings"])
    fake = _FakeRunner(
        Verdict(reasoning="not in sources", supported=False, unsupported_claims=["$999 billion"])
    )
    result = asyncio.run(evaluate_answer(answer, runner=fake))
    assert result.tripwire_triggered is True


def test_gate_passes_grounded_answer():
    answer = Answer(answer="Northwind reported $4.20B in Q3 FY2025.", citations=["northwind-earnings"])
    fake = _FakeRunner(Verdict(reasoning="supported", supported=True, unsupported_claims=[]))
    result = asyncio.run(evaluate_answer(answer, runner=fake))
    assert result.tripwire_triggered is False
