# OpenAI Agents SDK — overview

The OpenAI Agents SDK is a framework for building agentic applications with a small set of primitives.

- **Agents** are LLMs configured with instructions, tools, and an optional structured `output_type`.
- **Function tools** turn any Python function into a tool, with the JSON schema generated automatically and arguments validated with Pydantic.
- **The agent loop** handles tool invocation, sends results back to the model, and repeats until the task is complete.
- **Guardrails** run validation checks. Input guardrails run in parallel with the agent; output guardrails run after the agent produces its final output and can raise a tripwire to block it.
- **Handoffs** let one agent delegate to another.
- **Sessions** provide a persistent memory layer across turns.
- **Tracing** is built in for visualizing, debugging, and monitoring runs.

Output guardrails are the recommended mechanism for enforcing that a final answer meets a policy before it is returned to the user.
