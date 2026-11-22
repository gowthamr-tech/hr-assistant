"""Movie search tool: one query against the assistant_movies table."""
from __future__ import annotations

from typing import Optional

from app.db import repositories as repo
from app.tools.leave_tools import ToolContext, ToolResult


def search_movies(ctx: ToolContext, text: str, year: Optional[int] = None) -> ToolResult:
    args = {"text": text, "year": year}
    text = text.strip()
    if not text and not year:
        return ToolResult("search_movies", args, "error",
                          error="Give a title, actor, director, genre or year.", error_code="empty_query")
    movies = repo.search_movies(ctx.conn, text, year)
    if not movies:
        return ToolResult("search_movies", args, "error",
                          error="No movie in the list matches that.", error_code="not_found")
    return ToolResult("search_movies", args, "success", data={"count": len(movies), "movies": movies})