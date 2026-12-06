"""The text tool protocol: the spec the model is shown, the `<tool_call>` parser, and the
`<tool_response>` rendering of results.
"""

from __future__ import annotations

import json
import re

from comptail.agent.provider import SearchResult
from comptail.eval.prompts import REASONING_SYSTEM

TOOL_NAME = "search"

# Appended to `REASONING_SYSTEM` so the only difference from the no-search run is tool availability.
TOOL_SPEC = f"""

You may use one tool to look things up on the web:

  {TOOL_NAME}(query: string) -> a numbered list of web search results

To use it, emit exactly one line of the form:
<tool_call>{{"name": "{TOOL_NAME}", "arguments": {{"query": "your query"}}}}</tool_call>
The line MUST end with the literal closing tag </tool_call> or the call is dropped; write that tag
and then stop, and the results are returned to you so you may continue reasoning or search again.
When you are ready, answer without emitting a tool call."""

SEARCH_SYSTEM = REASONING_SYSTEM + TOOL_SPEC

# Told to the model when its emitted call could not be parsed, in place of results.
MALFORMED_CALL_NOTE = (
    "Your tool call could not be parsed. Emit exactly "
    f'<tool_call>{{"name": "{TOOL_NAME}", "arguments": {{"query": "..."}}}}</tool_call>, '
    "or answer without a tool call."
)

# Told to the model once its thinking budget is spent, forcing a scorable final turn.
FORCED_ANSWER_NOTE = (
    "You are out of time and may not search again; give your best final answer now on its own "
    "line in the form 'Answer: <answer>'."
)

# The closing `</tool_call>` is not required here even though the spec demands it, so a model that
# stops after the JSON is still parsed.
_TOOL_OPEN_RE = re.compile(r"<tool_call>\s*", re.IGNORECASE)
# Deliberately looser than `_TOOL_OPEN_RE`: an unparseable body is still an attempt to call.
_TOOL_ATTEMPT_RE = re.compile(r"<tool_call>", re.IGNORECASE)
_DECODER = json.JSONDecoder()


def parse_tool_call(text: str) -> str | None:
    """The query from the last usable `<tool_call>` in `text`, closing tag or not, or None if there
    is none.
    """
    for m in reversed(list(_TOOL_OPEN_RE.finditer(text))):
        brace = text.find("{", m.end())
        if brace == -1:
            continue
        # `raw_decode` reads one balanced object and ignores any trailing `</tool_call>` or nothing.
        try:
            payload, _ = _DECODER.raw_decode(text, brace)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or payload.get("name") != TOOL_NAME:
            continue
        args = payload.get("arguments")
        if not isinstance(args, dict):
            continue
        query = args.get("query")
        if isinstance(query, str) and query.strip():
            return query.strip()
    return None


def has_tool_call(text: str) -> bool:
    """True if the model tried to call a tool at all, whether or not the call parsed."""
    return bool(_TOOL_ATTEMPT_RE.search(text))


def format_results(results: list[SearchResult]) -> str:
    """Render search results as the numbered `<tool_response>` turn the model reads next."""
    if not results:
        body = "No results."
    else:
        body = "\n".join(
            f"{i}. {r.title} — {r.snippet}" + (f" ({r.link})" if r.link else "")
            for i, r in enumerate(results, start=1)
        )
    return f"<tool_response>\n{body}\n</tool_response>"


def results_text(results: list[SearchResult]) -> str:
    """All searchable text in a result set, for the gold-leakage check."""
    return " ".join(f"{r.title} {r.snippet}" for r in results)
