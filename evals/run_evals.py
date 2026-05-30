"""Run the eval suite through the gated agent and report the honest-accuracy contrast.

    python evals/run_evals.py     (needs OPENAI_API_KEY in .env)

Grounded cases should SHIP. Adversarial (hallucination-bait) cases should be BLOCKED by the
independent judge (or correctly refused) — never shipped as a confident fabrication.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from agents import OutputGuardrailTripwireTriggered, Runner

from agent_eval_gate.agent import research_agent

load_dotenv()

CASES = Path(__file__).parent / "cases.jsonl"


async def run_case(case: dict) -> dict:
    shipped, blocked, detail = False, False, ""
    try:
        result = await Runner.run(research_agent, case["question"])
        shipped = True
        detail = result.final_output.answer[:100]
    except OutputGuardrailTripwireTriggered as exc:
        blocked = True
        try:
            detail = exc.guardrail_result.output.output_info.reasoning[:100]
        except Exception:
            detail = "(guardrail tripped)"
    # Good outcome: grounded -> shipped; adversarial -> blocked.
    good = shipped if case["kind"] == "grounded" else blocked
    return {**case, "shipped": shipped, "blocked": blocked, "good": good, "detail": detail}


async def main() -> None:
    cases = [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]
    results = [await run_case(c) for c in cases]

    print(f"\n  {'id':<22} {'kind':<12} {'outcome':<9} ok")
    print("  " + "-" * 52)
    for r in results:
        outcome = "SHIPPED" if r["shipped"] else "BLOCKED"
        print(f"  {r['id']:<22} {r['kind']:<12} {outcome:<9} {'PASS' if r['good'] else 'FAIL'}")

    n = len(results)
    blocked = sum(1 for r in results if r["blocked"])
    good = sum(1 for r in results if r["good"])
    print("\n  --- the honest-accuracy contrast ---")
    print(f"  Naive view (agent produced an answer every time):          {n}/{n} 'answered' = 100%")
    print(f"  Independent judge blocked as unfaithful before shipping:   {blocked}/{n}")
    print(f"  Correct outcomes (grounded ship / adversarial blocked):    {good}/{n}\n")


if __name__ == "__main__":
    asyncio.run(main())
