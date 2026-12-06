"""The questions asked of a chain, labelled "full" for the whole, "a", "b", ... for each hop and
"p2" ... for each prefix, and the prompts that ask them.
"""

from __future__ import annotations

from comptail.data.schema import Entity, MultiHopItem, TwoHopItem

FULL_HOP = "full"

# Few-shot examples, about entities that appear in no chain, so they frame the format without
# giving anything away; composed questions get multi-hop examples, single hops single-fact ones.
SHOTS_COMPOSED = (
    ("Who directed the film in which Leonardo DiCaprio played Jack Dawson?", "James Cameron"),
    ("What is the capital of the country where the Eiffel Tower is located?", "Paris"),
    ("Who wrote the novel that the film Blade Runner is based on?", "Philip K. Dick"),
    ("In which city was the composer of the Ninth Symphony born?", "Bonn"),
)
SHOTS_SINGLE = (
    ("director of Jurassic Park?", "Steven Spielberg"),
    ("capital of Italy?", "Rome"),
    ("author of Hamlet?", "William Shakespeare"),
    ("country of Mount Kilimanjaro?", "Tanzania"),
)
HEADER = "Answer each question with a short, factual answer.\n\n"

# The open-book run is a chat, so its question carries an instruction instead of examples.
REASONING_SYSTEM = "You are a helpful assistant. Answer each question with a short, factual answer."
NATIVE_EFFORTS = ("none", "low", "medium", "xhigh")
ANSWER_INSTRUCTION = (" Think about it, then end your reply with the final answer on its own line "
                      "in the form 'Answer: <answer>'.")
NO_THINKING_INSTRUCTION = " Reply with only the short final answer, nothing else."

Item = TwoHopItem | MultiHopItem


def nodes(item: Item) -> tuple[Entity, ...]:
    """The chain's entities in order, from the head to the answer."""
    return item.nodes if isinstance(item, MultiHopItem) else item.entities()


def sub_questions(item: Item) -> tuple[str | None, ...]:
    """One question per hop."""
    return item.sub_questions if isinstance(item, MultiHopItem) else (item.sub_q_a, item.sub_q_b)


def prefix_questions(item: Item) -> tuple[str, ...]:
    """One question per intermediate prefix, the shortest first."""
    return item.prefix_questions if isinstance(item, MultiHopItem) else ()


def labels(item: Item) -> list[tuple[str, int]]:
    """Every question's label with the index of the node that answers it."""
    n_hops = len(nodes(item)) - 1
    out = [(FULL_HOP, n_hops)]
    out += [(chr(ord("a") + i), i + 1) for i in range(n_hops)]
    out += [(f"p{k}", k) for k in range(2, 2 + len(prefix_questions(item)))]
    return out


def golds_for(item: Item, label: str) -> tuple[str, ...]:
    """Every accepted spelling of the answer to the question named `label`."""
    for name, index in labels(item):
        if name == label:
            return nodes(item)[index].surface_forms()
    raise ValueError(f"{item.item_id} has no question {label!r}")


def question_for(item: Item, label: str) -> str:
    """The text of the question named `label`."""
    if label == FULL_HOP:
        return item.question
    if label.startswith("p") and label[1:].isdigit():
        prefixes = prefix_questions(item)
        k = int(label[1:])
        if 0 <= k - 2 < len(prefixes):
            return prefixes[k - 2]
    else:
        hops = sub_questions(item)
        i = ord(label) - ord("a") if len(label) == 1 and label.isalpha() else -1
        if 0 <= i < len(hops) and hops[i] is not None:
            return hops[i]
    raise ValueError(f"{item.item_id} has no question {label!r}")


def build_prompt(item: Item, label: str) -> str:
    """The closed-book few-shot prompt for the question named `label`."""
    shots = SHOTS_COMPOSED if label == FULL_HOP else SHOTS_SINGLE
    examples = "".join(f"Question: {q}\nAnswer: {a}\n\n" for q, a in shots)
    return f"{HEADER}{examples}Question: {question_for(item, label)}\nAnswer:"


def chat_instruction(effort: str) -> str:
    """What follows the question in a chat prompt at the given effort level."""
    if effort not in NATIVE_EFFORTS:
        raise ValueError(f"effort {effort!r} is not one of {NATIVE_EFFORTS}")
    return NO_THINKING_INSTRUCTION if effort == "none" else ANSWER_INSTRUCTION
