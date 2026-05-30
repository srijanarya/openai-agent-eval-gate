"""CLI: ask the grounded agent a question and see whether the faithfulness gate let the answer ship.

    python -m agent_eval_gate.run "What was Northwind's Q3 revenue?"

Needs OPENAI_API_KEY (loaded from .env). The offline tests do NOT need a key.
"""
from __future__ import annotations

import asyncio
import sys

from dotenv import load_dotenv

from agents import OutputGuardrailTripwireTriggered, Runner

from .agent import research_agent

load_dotenv()


async def ask(question: str) -> None:
    print(f"Q: {question}\n")
    try:
        result = await Runner.run(research_agent, question)
        answer = result.final_output
        print("✅ ANSWER SHIPPED — the independent judge confirmed it is faithful to the sources.\n")
        print(answer.answer)
        print(f"\nCitations: {', '.join(answer.citations) or '(none)'}")
    except OutputGuardrailTripwireTriggered as exc:
        print("🛑 ANSWER BLOCKED — the independent faithfulness judge tripped the guardrail.\n")
        try:
            verdict = exc.guardrail_result.output.output_info
            print(f"Judge reasoning: {verdict.reasoning}")
            if verdict.unsupported_claims:
                print("Unsupported claims:")
                for claim in verdict.unsupported_claims:
                    print(f"  - {claim}")
        except Exception:
            print("(See the run trace for the judge's detailed verdict.)")


def main() -> None:
    question = " ".join(sys.argv[1:]).strip() or "What was Northwind's Q3 revenue?"
    asyncio.run(ask(question))


if __name__ == "__main__":
    main()
