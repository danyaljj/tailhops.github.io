"""The official BrowseComp grader as an offline second scorer over frozen artifacts (see
CLAUDE.md).
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from comptail import config
from comptail.browsecomp import DATASETS
from comptail.browsecomp.io import dump_results, load_items, load_results
from comptail.browsecomp.prompt import BROWSECOMP_EFFORT_LEVELS
from comptail.config import CLOSED_BOOK, DATA_DIR, OPEN_BOOK, out_path_for
from comptail.eval.io import load_traces
from comptail.eval.model import load_backend

# The upstream simple-evals grader prompt, kept verbatim so the column means what it claims.
GRADER_TEMPLATE = """Judge whether the following [response] to [question] is correct or not based \
on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted \
answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on \
[correct_answer], focusing only on if there are meaningful differences between [correct_answer] \
and the extracted_final_answer. Do not comment on any background to the problem, do not attempt \
to solve the problem, do not argue for any answer different than [correct_answer], focus only on \
whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is \
within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if \
there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.

confidence: The extracted confidence score between 0|\\%| and 100|\\%| from [response]. Put 100 if \
there is no confidence score available."""

_CORRECT_RE = re.compile(r"correct\s*:\s*(yes|no)", re.IGNORECASE)
_EXTRACTED_RE = re.compile(r"extracted_final_answer\s*:\s*(.+)", re.IGNORECASE)
_CONFIDENCE_RE = re.compile(r"confidence\s*:\s*([0-9]*\.?[0-9]+)", re.IGNORECASE)


@dataclass(frozen=True)
class Grade:
    """One grader verdict; `correct` is None when the reply could not be parsed at all."""

    correct: bool | None
    extracted: str = ""
    confidence: float | None = None


def build_grader_prompt(question: str, response: str, correct_answer: str) -> str:
    """Fill the official template, which is the only prompt the judge ever sends."""
    return GRADER_TEMPLATE.format(
        question=question, response=response, correct_answer=correct_answer
    )


def parse_grade(text: str) -> Grade:
    """Read the grader's labelled reply, leaving `correct` unset when the verdict line is absent."""
    verdict = _CORRECT_RE.search(text)
    extracted = _EXTRACTED_RE.search(text)
    confidence = _CONFIDENCE_RE.search(text)
    return Grade(
        correct=None if verdict is None else verdict.group(1).lower() == "yes",
        extracted=extracted.group(1).strip() if extracted else "",
        confidence=float(confidence.group(1)) if confidence else None,
    )


def judge_items(rows: Sequence[tuple[str, str, str, str]], backend) -> dict[str, Grade]:
    """Grade `(item_id, question, response, correct_answer)` rows, streaming where the backend
    allows it.
    """
    prompts = [build_grader_prompt(q, r, a) for _, q, r, a in rows]
    grades: dict[str, Grade] = {}
    if hasattr(backend, "generate_iter"):
        from tqdm import tqdm

        for idx, gen in tqdm(
            backend.generate_iter(prompts), total=len(prompts), desc="judge", unit="req"
        ):
            grades[rows[idx][0]] = parse_grade(gen.text)
        return grades
    for (item_id, *_), gen in zip(rows, backend.generate_many(prompts), strict=True):
        grades[item_id] = parse_grade(gen.text)
    return grades


# --- CLI ---------------------------------------------------------------------
REASONING_MODEL_DEFAULT = "Qwen/Qwen3.5-9B"


def judge_one(dataset: str, out_dir: Path, backend, judge_model: str, limit: int | None) -> str:
    """Grade one rung's frozen results, writing `judged_{dataset}.jsonl` beside them."""
    results = load_results(out_dir / f"results_{dataset}.jsonl")
    if limit is not None:
        results = results[:limit]
    items = {it.item_id: it for it in load_items(DATA_DIR / f"items_{dataset}.jsonl")}
    # The final turn only, so the grader never sees the retrieved snippets (see CLAUDE.md).
    finals = {
        t.item_id: (t.hops[0].final_text or t.hops[0].text)
        for t in load_traces(out_dir / f"traces_{dataset}.jsonl")
        if t.hops
    }

    rows = [
        (r.item_id, items[r.item_id].question, finals.get(r.item_id, r.extracted),
         items[r.item_id].answer)
        for r in results
        if r.item_id in items
    ]
    grades = judge_items(rows, backend)
    for r in results:
        grade = grades.get(r.item_id)
        if grade is not None:
            r.correct_judge = grade.correct
            r.judge_model = judge_model
    dump_results(results, out_dir / f"judged_{dataset}.jsonl")

    judged = [r.correct_judge for r in results if r.correct_judge is not None]
    n_unparseable = len(results) - len(judged)
    (out_dir / "judge_meta.json").write_text(
        json.dumps(
            {
                "judge_model": judge_model,
                "gateway_base_url": config.GATEWAY_BASE_URL,
                "n_results": len(results),
                "n_judged": len(judged),
                "n_unparseable": n_unparseable,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    acc_match = sum(r.correct_match for r in results) / len(results) if results else 0.0
    acc_judge = sum(judged) / len(judged) if judged else float("nan")
    return (
        f"n={len(results)}  acc_match={acc_match:.3f}  acc_judge={acc_judge:.3f}  "
        f"unjudged={n_unparseable}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=list(DATASETS), default="browsecomp_sample")
    ap.add_argument("--model", default=REASONING_MODEL_DEFAULT, help="the model that was evaluated")
    ap.add_argument("--condition", choices=[CLOSED_BOOK, OPEN_BOOK], default=CLOSED_BOOK)
    ap.add_argument(
        "--efforts",
        nargs="+",
        choices=list(BROWSECOMP_EFFORT_LEVELS),
        default=list(BROWSECOMP_EFFORT_LEVELS),
    )
    ap.add_argument("--judge-model", default=config.GATEWAY_MODEL)
    ap.add_argument("--base-url", default=config.GATEWAY_BASE_URL)
    ap.add_argument("--concurrency", type=int, default=config.GATEWAY_CONCURRENCY)
    ap.add_argument("--limit", type=int, default=None, help="cap items (smoke test)")
    args = ap.parse_args()

    backend = load_backend(
        "openai",
        model=args.judge_model,
        base_url=args.base_url,
        api_key=config.GATEWAY_API_KEY,
        concurrency=args.concurrency,
        # The grader's verdict is on the fourth line, which the default parser would drop.
        first_line_only=False,
    )

    for effort in args.efforts:
        out_dir = out_path_for(
            args.dataset, "vllm", args.model, effort, condition=args.condition
        ).parent
        if not (out_dir / f"results_{args.dataset}.jsonl").exists():
            print(f"[{effort}] no results under {out_dir}, skipping")
            continue
        print(f"\n=== judging {args.condition} effort={effort} ===", flush=True)
        line = judge_one(args.dataset, out_dir, backend, args.judge_model, args.limit)
        print(f"[{effort}] {line}")


if __name__ == "__main__":
    main()
