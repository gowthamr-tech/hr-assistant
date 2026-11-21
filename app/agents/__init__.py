"""The agent team. Each agent is an LLM with its own tools and tool loop (``app.agents.runtime``);
they hand conversations to each other and consult each other directly.

- ``triage``  the front desk: greetings, scope, routing
- ``policy``  answers from the HR documents (retrieval, precedence, citations)
- ``leave``   leave balances, requests, team leave; apply / cancel proposals
- ``ticket``  HR support tickets: raise, follow up, comment, close / reopen; the HR queue

The supervisor (``app.orchestration.orchestrator``) runs them as nodes of a LangGraph graph.
"""
