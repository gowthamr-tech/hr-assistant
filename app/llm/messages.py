"""Provider-neutral messages for native tool calling.

An agent conversation is a list of these messages. Each provider adapter in ``app.llm.client``
translates them to its own SDK format and parses the reply back into an ``AssistantMessage``.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Union


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call: name, what it does, and a JSON schema for its arguments."""
    name: str
    description: str
    parameters: dict


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class UserMessage:
    text: str


@dataclass
class AssistantMessage:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # The provider's own reply object, replayed verbatim on the next call when the same provider and
    # model continue the conversation (Gemini needs its thought signatures back, Anthropic its
    # thinking blocks). Never logged.
    raw: Any = None
    raw_model: str = ""


@dataclass
class ToolResultMessage:
    call_id: str
    name: str
    content: str
    # True when the content is derived from the document corpus: it counts against the per-call
    # corpus token budget.
    corpus: bool = False


Message = Union[UserMessage, AssistantMessage, ToolResultMessage]


def new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:16]}"


def render_text(messages: list[Message]) -> str:
    """Plain-text view of a conversation (tests and debugging; never sent to a provider)."""
    out = []
    for m in messages:
        if isinstance(m, UserMessage):
            out.append(f"[user]\n{m.text}")
        elif isinstance(m, AssistantMessage):
            calls = "; ".join(f"{c.name}({c.args})" for c in m.tool_calls)
            out.append(f"[assistant]\n{m.text}" + (f"\n[calls] {calls}" if calls else ""))
        else:
            out.append(f"[tool {m.name}]\n{m.content}")
    return "\n\n".join(out)
