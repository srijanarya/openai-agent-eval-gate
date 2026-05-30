# openai-agent-eval-gate

**A document-grounded research agent whose every answer must clear an independent faithfulness judge before it ships.**

Most agent demos show the happy path. The failure mode that actually breaks production is an agent that's *confidently wrong*. This project makes **independent verification a hard precondition for shipping an answer** — the answer's own confidence doesn't count, only an independent judge does.

I built this because I once caught a production LLM pipeline reporting **100% accuracy that was actually 22%** — the eval was grading itself. This is that same instinct, rebuilt on the **OpenAI Agents SDK**.

---

## How it works

```
question ─▶ Research Agent ──────────────▶ Answer{text, citations}
              │  tool: search_docs(query)        │
              │  output_type: Answer (Pydantic)   │
              ▼                                    ▼
         local corpus                    ┌─ Output Guardrail ─────────────┐
                                         │  load the cited sources         │
                                         │  run an INDEPENDENT judge agent │
                                         │  → Verdict{supported, claims}   │
                                         │  tripwire = not supported       │
                                         └────────────┬───────────────────┘
                                                      │
                              supported ──────────────┴──────── unsupported
                              ✅ answer ships                 🛑 OutputGuardrailTripwireTriggered
                                                               (answer blocked)
```

The research agent answers **only** from a local document corpus via a `search_docs` function tool, returning a structured `Answer` (text + citations). Before that answer is allowed out, an **OpenAI Agents SDK output guardrail** runs a *separate* judge agent that checks every claim against the cited sources. If anything isn't supported, the guardrail trips and the answer is blocked — the hallucination never reaches the user.

The judge is **independent of the agent's own confidence** — exactly the lesson from catching a pipeline that was grading its own homework.

## Built on (OpenAI Agents SDK primitives)
- `Agent` + `function_tool` + `output_type` — the agent loop, tool-calling, structured outputs
- `@output_guardrail` → independent judge `Agent` → `OutputGuardrailTripwireTriggered` — the eval gate
- Built-in **tracing** for debugging every run

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .

# logic tests run WITHOUT an API key (the gate logic is verified offline)
pip install pytest && pytest -q

# live run + evals need your OpenAI key
cp .env.example .env   # then put your key in .env
python -m agent_eval_gate.run "What was Northwind's Q3 revenue?"
python evals/run_evals.py
```

`run_evals.py` runs a suite of grounded and adversarial (hallucination-bait) questions and reports the groundedness pass-rate and how many unfaithful answers the independent judge blocked — versus the "naive" view where the agent always reports itself done.

## Why this design
A faithfulness gate is the cheapest, highest-leverage reliability control for a RAG/agent system headed to production: it turns "the model sounded sure" into "an independent check confirmed it." The guardrail pattern generalizes — swap the judge's rubric for policy compliance, PII, or tool-call correctness.

---

*Built by Srijan Arya — founder/founding engineer, [Treum AlgoTech](https://srijan-portfolio-eta.vercel.app/). Three years shipping production AI solo: **AKSH** (400K+ LOC live NSE trading platform; self-recovered from 377 broker-feed failovers, zero downtime), **EarningsIQ** (eval-gated LLM extraction over 20K+ filings — where the real 100%-vs-22% catch happened). Portfolio: https://srijan-portfolio-eta.vercel.app/*
