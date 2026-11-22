

from app.agents.runtime import AgentDef, AgentTool, Conversation, ToolOutcome, view
from app.llm import prompts
from app.llm.messages import ToolSpec
from app.tools import movie_tools

NAME = "movie"
def _search(conv: Conversation, args: dict) -> ToolOutcome:
    try:
        year = int(args.get("year") or 0) or None
    except (TypeError, ValueError):
        year = None
    res = movie_tools.search_movies(conv.turn.ctx, str(args.get("text") or ""), year)
    conv.turn.record(res)
    return ToolOutcome(view(res))


def agent() -> AgentDef:
    return AgentDef(
        name=NAME, title="movie agent",
        description="movies: finding films by title, actor, director, genre or year, and their details.",
        instructions=prompts.MOVIE_SYSTEM,
        tools=[
            AgentTool(ToolSpec("search_movies", "Search the movie list by title, actor, director, genre or year.", {
                "type": "object",
                "properties": {
                    "text": {"type": "string",
                             "description": 'ONE title, name or genre, e.g. "Inception", "Nolan", "Comedy". '
                                            '"" when searching by year only.'},
                    "year": {"type": "integer", "description": "Release year if the employee gave one, else 0."},
                },
                "required": ["text"],
            }), _search, uses_db=True),
        ],
    )