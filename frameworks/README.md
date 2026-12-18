# TailHop project page

Serve the root of the gh-pages branch with `python3 -m http.server 8765 --bind 127.0.0.1`
and open [the project page](http://127.0.0.1:8765/). No build step is required.
The plots read the existing evaluation results from `data/`.
Bulma 1.0.4 and IBM Plex Mono are bundled with their licenses in
`frameworks/bulma/` and `fonts/`. Image credits appear in the article.

The explorer places its current page of evaluation questions on a
single distribution for the selected hop count. Only the hop selector changes
the underlying corpus. The other filters change which questions are marked.
The square-root vertical scale includes both extremes. The head accounts
for half the sum of the original popularity scores, before scaling.

`question-ranks.json` is derived from the release's `corpus/depth*.parquet`
files. Sort descending by `pv_geomean` within each depth and separately
across all depths. Each evaluation question ID maps to its two zero-based
ranks in that order, with ties assigned the first matching position.
Each curve stores the full count, the smallest number of top questions
whose cumulative score reaches half the total, and sampled pairs of rank
and score. Rebuild the file when the corpus or evaluation IDs change.

The Findings 3D view shows all four models without web search in
a two-column grid that stacks on narrow screens. Rotate any plot to turn all
four together. Accuracy by popularity uses the same grid order and a shared
0–100% axis, with a separate effort legend for each model.
The search section (`#search-study`) compares Qwen with and without search
on the same 2,243 questions (`qwen_open` and `qwen_on_open`). Its default
view shows the 388 rarest questions. The other views compare popularity
ranges and all effort levels in 3D. Each 3D figure has its own shared camera and a
0–100% color scale. The evaluation explorer keeps all five configurations
available and lets readers filter questions by hop count.

The “Accuracy by popularity” view (`#accuracy-popularity`) uses the
same all-depth grids as the 3D comparison. It compares the first and last effort
settings for each model, except GPT-6-Astra, where it compares low and high
to retain broad coverage. Its samples differ slightly in the two rarest
ranges. The plotted differences use unrounded accuracies in percentage points.

The failure section features four cases from `data/failures.json`.
The remaining cases appear under “More examples”.

The effort diagrams pair Qwen’s medium and xhigh answers by question.
Each of the six pageview ranges shows outcomes as a percentage of the
questions flagged as declines at medium effort in that range. Selecting
a ribbon or percentage updates the shared example below the grid.
Run `node frameworks/build-effort-flow.mjs` after updating the evaluation
files to regenerate `frameworks/effort-flow.json`. Counts include every match
in each popularity range. Each diagram keeps up to four short examples per
outcome. Declines use a phrase match on the saved excerpts because the
individual results do not include the aggregate analysis’s decline labels.
