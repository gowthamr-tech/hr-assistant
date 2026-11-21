"""Types shared by the supervisor and the agents.

Every turn ends in one ``ChatResult``. Agents never talk to the HTTP layer and never decide who the
requester is.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

log = logging.getLogger("app.agents")


@dataclass
class ChatResult:
    answer: str
    route: str
    citations: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    pending_confirmation: bool = False
    # A write proposal to persist. It is stored together with the turn, after the response is
    # built, so a failed or timed-out request never leaves a hidden proposal behind.
    proposal: Optional[tuple[str, dict]] = None
    # Which agents produced the answer: the owner, then any consulted ("leave+policy").
    # Logged and counted in metrics; not part of the /chat response body.
    agent: str = "supervisor"


def refuse(msg: str, agent: str = "supervisor") -> ChatResult:
    log.info("refused", extra={"reason": msg, "agent": agent})
    return ChatResult(answer=msg, route="refuse", agent=agent)


def clarify(msg: str, agent: str = "supervisor") -> ChatResult:
    return ChatResult(answer=msg, route="clarify", agent=agent)
