"""The independent faithfulness judge and the output guardrail that enforces it.

The gate's decision logic is factored out of the SDK decorator (`evaluate_answer`,
`verdict_to_guardrail`) so it can be unit-tested offline with an injected fake runner — no API key.
"""
from __future__ import annotations

from agents import (
    Agent,
    GuardrailFunctionOutput,
    Runner,
    RunContextWrapper,
    output_guardrail,
)

from .corpus_index import load_sources
from .schemas import Answer, Verdict

JUDGE_INSTRUCTIONS = """You are a strict faithfulness checker for a retrieval-augmented answer.
You are given SOURCES (the cited documents) and an ANSWER.

Decide whether EVERY factual claim in the ANSWER is directly supported by the SOURCES.
Be strict:
- If a claim is not stated in the sources, it is unsupported. Do not give the benefit of the doubt.
- Use no outside knowledge of your own — only the SOURCES count.
- A correct refusal ("the documents do not say") IS supported.
- A [SOURCE NOT FOUND] marker means a fabricated citation: any claim leaning on it is unsupported.

Set supported=false if ANY claim is unsupported, and list those claims."""

judge_agent = Agent(
    name="Faithfulness judge",
    instructions=JUDGE_INSTRUCTIONS,
    output_type=Verdict,
)


def verdict_to_guardrail(verdict: Verdict) -> GuardrailFunctionOutput:
    """Pure mapping: an unsupported answer trips the tripwire (and is therefore blocked)."""
    return GuardrailFunctionOutput(
        output_info=verdict,
        tripwire_triggered=not verdict.supported,
    )


async def judge_answer(answer: str, sources: str, runner=Runner) -> Verdict:
    """Run the independent judge over (sources, answer). `runner` is injectable for offline tests."""
    judge_input = f"SOURCES:\n{sources}\n\n---\n\nANSWER:\n{answer}"
    result = await runner.run(judge_agent, judge_input)
    return result.final_output


async def evaluate_answer(output: Answer, runner=Runner) -> GuardrailFunctionOutput:
    """Core gate logic, decoupled from the SDK decorator so it is unit-testable offline."""
    sources = load_sources(output.citations)
    verdict = await judge_answer(output.answer, sources, runner=runner)
    return verdict_to_guardrail(verdict)


@output_guardrail
async def faithfulness_guardrail(
    ctx: RunContextWrapper, agent: Agent, output: Answer
) -> GuardrailFunctionOutput:
    """OpenAI Agents SDK output guardrail: blocks any answer the independent judge can't verify."""
    return await evaluate_answer(output)
