"""Ticket agent: HR support tickets over chat.

Reads (list, view) run immediately. Writes (create, comment, status change) only run as a dry run
here and become the turn's proposal, so nothing is filed or changed until the employee replies "yes"
(``execute``). Ticket text is written by employees, so the model sees it marked as quoted data.
"""
from __future__ import annotations

import logging
import sqlite3

from app.agents.base import ChatResult
from app.agents.runtime import AgentDef, AgentTool, Conversation, ToolOutcome, view
from app.llm import prompts
from app.llm.messages import ToolSpec
from app.orchestration import responses as R
from app.security.access import can_work_tickets
from app.tools import ticket_tools as tt
from app.tools.leave_tools import ToolResult

log = logging.getLogger(__name__)

NAME = "ticket"
WRITE_TOOLS = ("create_ticket", "comment_ticket", "update_ticket_status")
_TICKET_ID = {"type": "string", "description": "Looks like TKT-1A2B3C4D."}


def _record(conv: Conversation, res: ToolResult) -> ToolOutcome:
    conv.turn.record(res)
    return ToolOutcome(view(res, untrusted=True))


def _propose(conv: Conversation, check: ToolResult) -> ToolOutcome:
    if check.status == "error":
        return _record(conv, check)
    with conv.turn.lock:
        conv.turn.proposal = check
    return ToolOutcome({"status": "proposed", "message": "The employee will be asked to confirm."}, stop="proposal")


# ====================================================================== reads
def _list(conv: Conversation, args: dict) -> ToolOutcome:
    ctx = conv.turn.ctx
    scope = str(args.get("scope") or "mine")
    if scope != "mine" and not can_work_tickets(ctx.requester):
        conv.turn.refuse("queue_hr_only")
        return ToolOutcome({"error": "queue_hr_only", "message": tt.QUEUE_HR_ONLY})
    return _record(conv, tt.list_tickets(ctx, scope, str(args.get("status") or "") or None))


def _get(conv: Conversation, args: dict) -> ToolOutcome:
    return _record(conv, tt.get_ticket(conv.turn.ctx, str(args.get("ticket_id") or "")))


# ====================================================================== proposals
def _create(conv: Conversation, args: dict) -> ToolOutcome:
    subject = tt.clean_text(args.get("subject"), tt.MAX_SUBJECT)
    description = tt.clean_text(args.get("description"), tt.MAX_TEXT)
    if not subject and not description:
        return ToolOutcome({"error": "missing_details", "message": R.TICKET_NEED_DETAILS})
    subject = subject or tt.clean_text(description, 80)
    description = description or subject
    category = args.get("category") if args.get("category") in tt.CATEGORIES else "other"
    priority = args.get("priority") if args.get("priority") in tt.PRIORITIES else "normal"
    return _propose(conv, tt.create_ticket(conv.turn.ctx, category, priority, subject, description, dry_run=True))


def _comment(conv: Conversation, args: dict) -> ToolOutcome:
    comment = tt.clean_text(args.get("comment"), tt.MAX_TEXT)
    if not comment:
        return ToolOutcome({"error": "missing_comment", "message": R.TICKET_NEED_COMMENT})
    return _propose(conv, tt.comment_ticket(conv.turn.ctx, str(args.get("ticket_id") or ""), comment, dry_run=True))


def _status(conv: Conversation, args: dict) -> ToolOutcome:
    status = str(args.get("status") or "")
    if status not in tt.STATUSES:
        return ToolOutcome({"error": "missing_status", "message": R.TICKET_NEED_STATUS})
    return _propose(conv, tt.update_ticket_status(conv.turn.ctx, str(args.get("ticket_id") or ""), status,
                                                  str(args.get("note") or ""), dry_run=True))


# ====================================================================== executing a confirmed proposal
def execute(ctx, name: str, args: dict) -> ChatResult:
    try:
        if name == "create_ticket":
            res = tt.create_ticket(ctx, args.get("category"), args.get("priority"), args.get("subject"),
                                   args.get("description"))
            text = R.ticket_created(res)
        elif name == "comment_ticket":
            res = tt.comment_ticket(ctx, args.get("ticket_id"), args.get("comment"))
            text = R.ticket_commented(res)
        else:
            res = tt.update_ticket_status(ctx, args.get("ticket_id"), args.get("status"), args.get("note", ""))
            text = R.ticket_status_done(res)
    except sqlite3.Error:
        log.exception("ticket write failed", extra={"tool": name})
        res = ToolResult(name=name, args=args, status="error", error="database error")
        text = R.SAVE_FAILED
    return ChatResult(answer=text, route="tool", tool_calls=[res.as_call()], agent=NAME)


PROPOSAL_TEXT = {"create_ticket": R.ticket_create_proposal, "comment_ticket": R.ticket_comment_proposal,
                 "update_ticket_status": R.ticket_status_proposal}


def agent() -> AgentDef:
    obj = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}  # noqa: E731
    return AgentDef(
        name=NAME, title="ticket agent",
        description="HR support tickets: raising one (also escalating a question to HR), ticket status and "
                    "history, comments, closing or reopening; the HR team's queue.",
        instructions=prompts.TICKET_SYSTEM,
        tools=[
            AgentTool(ToolSpec("list_tickets", "List tickets.", obj({
                "scope": {"type": "string", "enum": list(tt.SCOPES),
                          "description": '"mine" (raised by the requester); "queue" and "assigned" are HR only.'},
                "status": {"type": "string", "enum": ["", *tt.STATUSES]},
            }, ["scope"])), _list, uses_db=True),
            AgentTool(ToolSpec("get_ticket", "One ticket's details, status and history.",
                               obj({"ticket_id": _TICKET_ID}, ["ticket_id"])), _get, uses_db=True),
            AgentTool(ToolSpec("propose_create_ticket", "Propose raising a ticket for the requester. Changes "
                                                        "nothing until the employee confirms.", obj({
                "category": {"type": "string", "enum": list(tt.CATEGORIES)},
                "priority": {"type": "string", "enum": list(tt.PRIORITIES)},
                "subject": {"type": "string"}, "description": {"type": "string"},
            }, ["category", "priority", "subject", "description"])), _create, owner_only=True, uses_db=True),
            AgentTool(ToolSpec("propose_comment_ticket", "Propose adding a comment to a ticket.",
                               obj({"ticket_id": _TICKET_ID, "comment": {"type": "string"}},
                                   ["ticket_id", "comment"])), _comment, owner_only=True, uses_db=True),
            AgentTool(ToolSpec("propose_ticket_status", "Propose changing a ticket's status.", obj({
                "ticket_id": _TICKET_ID, "status": {"type": "string", "enum": list(tt.STATUSES)},
                "note": {"type": "string", "description": 'Resolution or closing note, or "".'},
            }, ["ticket_id", "status"])), _status, owner_only=True, uses_db=True),
        ],
    )
