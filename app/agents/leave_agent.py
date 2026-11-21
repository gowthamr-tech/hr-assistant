"""Leave agent: balances, leave requests, team leave, and apply / cancel proposals.

Its tools wrap the five leave tools. Reads run immediately, after the same permission pre-check the
tool enforces (so a refusal carries no tool call). Writes only ever run as a dry run here: a valid
one becomes the turn's proposal, which the supervisor stores and executes only after the employee
replies "yes" (``execute``).
"""
from __future__ import annotations

import logging
import re
import sqlite3

from app.agents import people
from app.agents.base import ChatResult
from app.agents.runtime import AgentDef, AgentTool, Conversation, ToolOutcome, view
from app.db import repositories as repo
from app.llm import prompts
from app.llm.messages import ToolSpec
from app.orchestration import guards
from app.orchestration import responses as R
from app.security.access import can_use_team_leave, can_view_leave_of
from app.tools import leave_tools as tools

log = logging.getLogger(__name__)

NAME = "leave"
WRITE_TOOLS = ("apply_leave", "cancel_leave")

_EMPLOYEE = {"type": "string", "description": '"self", an employee ID such as E1234, or the name as written.'}
_DATE = {"type": "string", "description": "YYYY-MM-DD"}


# ====================================================================== reads
def _resolve(conv: Conversation, raw) -> tuple[str, ToolOutcome | None]:
    """The employee a read is about, or the outcome to return instead (refusal / question)."""
    ctx, turn = conv.turn.ctx, conv.turn
    status, value = people.resolve_target(ctx, str(raw or "self"))
    if status == "refuse":
        return "", _not_permitted(conv)
    if status == "clarify":
        # IDs only: the model never learns names; the system adds them to the answer
        return "", ToolOutcome({"needs_clarification": "Several employees match that name. Ask which one.",
                                "candidates": re.findall(r"\(([A-Za-z]\d{3,6})\)", value)})
    if not can_view_leave_of(ctx.requester, repo.get_employee(ctx.conn, value)):
        return "", _not_permitted(conv)
    if value != ctx.requester.employee_id:
        with turn.lock:
            turn.others.add(value)
            if len(turn.others) > 1:
                turn.refuse("bulk_request")
                return "", ToolOutcome({"error": "bulk_request",
                                        "message": "Only one other employee's leave can be shown per request."})
    return value, None


def _not_permitted(conv: Conversation) -> ToolOutcome:
    # Unknown people and people the requester may not see get the same answer.
    conv.turn.refuse("not_permitted")
    return ToolOutcome({"error": "not_permitted", "message": "This employee's leave data is not available."})


def _record(conv: Conversation, res: tools.ToolResult) -> ToolOutcome:
    conv.turn.record(res)
    return ToolOutcome(view(res))


def _balance(conv: Conversation, args: dict) -> ToolOutcome:
    target, problem = _resolve(conv, args.get("employee"))
    if problem:
        return problem
    lt = str(args.get("leave_type") or "").strip().lower() or None
    return _record(conv, tools.get_leave_balance(conv.turn.ctx, target, lt))


def _requests(conv: Conversation, args: dict) -> ToolOutcome:
    target, problem = _resolve(conv, args.get("employee"))
    if problem:
        return problem
    status = str(args.get("status") or "").strip().lower() or None
    return _record(conv, tools.list_leave_requests(conv.turn.ctx, target, status))


def _team(conv: Conversation, args: dict) -> ToolOutcome:
    ctx = conv.turn.ctx
    if not can_use_team_leave(ctx.requester):
        conv.turn.refuse("team_only_managers")
        return ToolOutcome({"error": "team_only_managers", "message": R.TEAM_ONLY_MANAGERS})
    return _record(conv, tools.get_team_leave(ctx, str(args.get("start_date") or ""), str(args.get("end_date") or "")))


# ====================================================================== proposals (dry runs)
def _flow_texts(conv: Conversation) -> list[str]:
    """The employee's own words in the current leave request: this message, plus earlier ones while
    the leave agent has been handling the session."""
    turn = conv.turn
    earlier = turn.streak_texts if turn.streak_agent == NAME else []
    return earlier + [turn.message]


def _self_only(conv: Conversation) -> ToolOutcome | None:
    if people.names_someone_else(conv.turn.ctx, conv.turn.message, ""):
        conv.turn.refuse("self_only")
        return ToolOutcome({"error": "self_only", "message": "Leave can only be applied for or cancelled for "
                                                              "the requester. Decline with self_only."})
    return None


def _propose(conv: Conversation, check: tools.ToolResult) -> ToolOutcome:
    if check.status == "error":
        return _record(conv, check)
    with conv.turn.lock:
        conv.turn.proposal = check
    return ToolOutcome({"status": "proposed", "message": "The employee will be asked to confirm."}, stop="proposal")


def _apply(conv: Conversation, args: dict) -> ToolOutcome:
    problem = _self_only(conv)
    if problem:
        return problem
    lt = str(args.get("leave_type") or "").strip().lower()
    if lt not in tools.LEAVE_TYPES or not guards.leave_type_stated(_flow_texts(conv), lt):
        return ToolOutcome({"error": "leave_type_not_stated",
                            "message": "The employee has not said whether this is annual or sick leave. Ask "
                                       "them; never assume it."})
    start, end = str(args.get("start_date") or ""), str(args.get("end_date") or args.get("start_date") or "")
    return _propose(conv, tools.apply_leave(conv.turn.ctx, lt, start, end, dry_run=True))


def _cancel(conv: Conversation, args: dict) -> ToolOutcome:
    problem = _self_only(conv)
    if problem:
        return problem
    request_id = str(args.get("request_id") or "").strip()
    if not request_id:
        return ToolOutcome({"error": "missing_request_id",
                            "message": "Find the request with list_leave_requests first, or ask the employee."})
    return _propose(conv, tools.cancel_leave(conv.turn.ctx, request_id, dry_run=True))


# ====================================================================== executing a confirmed proposal
def execute(ctx, name: str, args: dict) -> ChatResult:
    try:
        if name == "apply_leave":
            res = tools.apply_leave(ctx, args.get("leave_type"), args.get("start_date"), args.get("end_date"))
            text = R.apply_done(res)
        else:
            res = tools.cancel_leave(ctx, args.get("request_id"))
            text = R.cancel_done(res)
    except sqlite3.Error:
        log.exception("write action failed", extra={"tool": name})
        res = tools.ToolResult(name=name, args=args, status="error", error="database error")
        text = R.SAVE_FAILED
    return ChatResult(answer=text, route="tool", tool_calls=[res.as_call()], agent=NAME)


PROPOSAL_TEXT = {"apply_leave": R.apply_proposal, "cancel_leave": R.cancel_proposal}


def agent() -> AgentDef:
    obj = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}  # noqa: E731
    return AgentDef(
        name=NAME, title="leave agent",
        description="leave records and leave actions: balances, leave requests, who in a manager's team is "
                    "off, applying for and cancelling leave.",
        instructions=prompts.LEAVE_SYSTEM,
        tools=[
            AgentTool(ToolSpec("get_leave_balance", "Remaining leave balance of one employee.", obj({
                "employee": _EMPLOYEE,
                "leave_type": {"type": "string", "enum": ["", "annual", "sick"], "description": '"" for all types.'},
            }, ["employee"])), _balance, uses_db=True),
            AgentTool(ToolSpec("list_leave_requests", "Leave requests of one employee, with request IDs.", obj({
                "employee": _EMPLOYEE,
                "status": {"type": "string", "enum": ["", "pending", "approved", "cancelled"],
                           "description": 'Only if the employee asked for one; otherwise "".'},
            }, ["employee"])), _requests, uses_db=True),
            AgentTool(ToolSpec("get_team_leave", "Managers only: which direct reports have pending or approved "
                                                 "leave in a date range.",
                               obj({"start_date": _DATE, "end_date": _DATE}, ["start_date", "end_date"])),
                      _team, uses_db=True),
            AgentTool(ToolSpec("propose_apply_leave", "Check a leave application for the requester and propose "
                                                      "it for confirmation. Changes nothing yet.",
                               obj({"leave_type": {"type": "string", "enum": ["annual", "sick"]},
                                    "start_date": _DATE, "end_date": _DATE},
                                   ["leave_type", "start_date", "end_date"])),
                      _apply, owner_only=True, uses_db=True),
            AgentTool(ToolSpec("propose_cancel_leave", "Check cancelling one of the requester's leave requests and "
                                                       "propose it for confirmation. Changes nothing yet.",
                               obj({"request_id": {"type": "string"}}, ["request_id"])),
                      _cancel, owner_only=True, uses_db=True),
        ],
    )
