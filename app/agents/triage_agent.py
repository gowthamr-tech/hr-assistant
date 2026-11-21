"""Triage agent: the front desk. Greets, keeps the chat in scope, and hands each request to the right
colleague. It has no data tools of its own, only the team's communication tools."""
from __future__ import annotations

from app.agents.runtime import AgentDef
from app.llm import prompts

NAME = "triage"


def agent() -> AgentDef:
    return AgentDef(
        name=NAME, title="triage agent (front desk)",
        description="the front desk: greetings, requests outside the other agents' areas, routing.",
        instructions=prompts.TRIAGE_SYSTEM,
        tools=[],
        router_model=True,
    )
