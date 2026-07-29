"""The official BrowseComp query template plus the effort ladder rebuilt around it (see
CLAUDE.md).
"""

from __future__ import annotations

from comptail.eval.runner import EFFORT_LEVELS, EffortLevel

# The upstream simple-evals response format, appended after the question verbatim.
QUERY_SUFFIX = """

Your response should be in the following format:
Explanation: {your explanation for your final answer}
Exact Answer: {your succinct, final answer}
Confidence: {your confidence score between 0% and 100% for your answer}"""

# The `none` rung's 64-token cap cannot fit three labelled lines, the one documented deviation.
NONE_MAX_NEW_TOKENS = 256

# Same rungs and the same enforced thinking budgets, with only the instruction swapped.
BROWSECOMP_EFFORT_LEVELS: dict[str, EffortLevel] = {
    name: level._replace(
        instruction=QUERY_SUFFIX,
        max_new_tokens=NONE_MAX_NEW_TOKENS if name == "none" else level.max_new_tokens,
    )
    for name, level in EFFORT_LEVELS.items()
}

# Replaces the repo's note, which demands an 'Answer: <answer>' line the grader cannot read.
BROWSECOMP_FORCED_ANSWER_NOTE = (
    "You are out of time and may not search again; give your best final answer now in the "
    "required Explanation / Exact Answer / Confidence format."
)


def build_query(question: str) -> str:
    """The full user-turn text for one item, matching the `f'{question}{instruction}'` shape."""
    return f"{question}{QUERY_SUFFIX}"
