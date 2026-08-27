"""The staged driver from a screened candidate to a rendered report, each stage gated on its own
output so a rerun costs nothing and a kill resumes.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from comptail.config import CLOSED_BOOK, DATA_DIR, OPEN_BOOK
from comptail.data.chains import CHAIN_SPECS
from comptail.data.paths import freq_table_path, items_path, out_path_for
from comptail.eval.runner import EFFORT_LEVELS

# The default model for the sweep stages, matching what the sweep slurm files already run.
DEFAULT_SWEEP_MODEL = "Qwen/Qwen3.5-9B"
# Where the approved default stops, so no GPU time is committed before the design is reviewed.
DEFAULT_LAST_STAGE = "stratify"
_SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@dataclass(frozen=True)
class Config:
    """Everything the stages need to build their commands."""

    dataset: str
    model: str = DEFAULT_SWEEP_MODEL
    per_cell: int = 2000
    seed: int = 0
    limit: int | None = None
    efforts: tuple[str, ...] = tuple(EFFORT_LEVELS)
    force: bool = False

    @property
    def design(self) -> str:
        """The stratified subset every eval stage runs against."""
        return f"{self.dataset}_stratified"

    @property
    def items_path(self) -> Path:
        return items_path(self.dataset)

    @property
    def freq_csv(self) -> Path:
        return freq_table_path(self.dataset)

    @property
    def design_items(self) -> Path:
        return items_path(self.design)


@dataclass(frozen=True)
class Stage:
    """One step: the commands it runs, and whether its output already exists."""

    name: str
    commands: Callable[[Config], list[list[str]]]
    done: Callable[[Config], bool] = lambda _cfg: False
    needs_gpu: bool = False
    # A slurm file covering this stage, which is what `--submit` chains instead of running inline.
    slurm: str | None = None
    # Runs before the commands; any return value is for the caller's benefit, not the stage's.
    setup: Callable[[Config], object] | None = None


def _mod(module: str, *args: str) -> list[str]:
    """One `python -m` command, the pattern every CLI in this package is run with."""
    return [sys.executable, "-m", module, *args]


# --- gates and guards --------------------------------------------------------
def count_lines(path: Path) -> int:
    """Rows in a jsonl file, or 0 when it does not exist."""
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def freq_table_complete(cfg: Config) -> bool:
    """Whether the pageview table covers every item, which is what makes the stage resumable."""
    if not cfg.freq_csv.exists():
        return False
    with cfg.freq_csv.open(encoding="utf-8", newline="") as fh:
        rows = sum(1 for _ in csv.reader(fh)) - 1
    return rows >= count_lines(cfg.items_path) > 0


def archive_stale_freq_table(cfg: Config) -> Path | None:
    """Move a pageview table older than its item file aside, since the two no longer describe the
    same pool.
    """
    csv_path = cfg.freq_csv
    if not (csv_path.exists() and cfg.items_path.exists()):
        return None
    if cfg.items_path.stat().st_mtime <= csv_path.stat().st_mtime:
        return None
    stale = csv_path.with_suffix(f".csv.stale-{time.strftime('%Y%m%d-%H%M%S')}")
    csv_path.rename(stale)
    # The parquet is rebuilt wholesale from the csv, so it must not outlive it.
    csv_path.with_suffix(".parquet").unlink(missing_ok=True)
    print(f"[pipeline] items are newer than the pageview table -> archived {stale.name}")
    return stale


def sweep_complete(cfg: Config, condition: str) -> bool:
    """Whether every rung of a ladder wrote the `run_meta.json` it writes strictly last."""
    return all(
        out_path_for(cfg.design, "vllm", cfg.model, effort, condition=condition)
        .parent.joinpath("run_meta.json").exists()
        for effort in cfg.efforts
    )


def screened_ok(cfg: Config) -> bool:
    """Whether the screen report already carries a verdict for this dataset."""
    report = DATA_DIR / "screen_report.csv"
    if not report.exists():
        return False
    with report.open(encoding="utf-8", newline="") as fh:
        return any(row["key"] == cfg.dataset for row in csv.DictReader(fh))


def has_scenarios(cfg: Config) -> bool:
    """Whether the design's freq table carries the factorial letters the 2^k figures need."""
    table = freq_table_path(cfg.design)
    if not table.exists():
        return False
    with table.open(encoding="utf-8", newline="") as fh:
        return "scenario" in (next(csv.reader(fh), []) or [])


# --- the stages --------------------------------------------------------------
def _stratify_cmd(cfg: Config) -> list[list[str]]:
    """Take exactly `per_cell` per cell, and assert the pool can supply it rather than silently
    shipping a thin design.
    """
    return [_mod(
        "comptail.analysis.stratification", "--dataset", cfg.dataset,
        "--per-cell", str(cfg.per_cell), "--min-cell", str(cfg.per_cell),
        "--seed", str(cfg.seed),
    )]


def _build_cmd(cfg: Config) -> list[list[str]]:
    args = ["--spec", cfg.dataset]
    if cfg.limit is not None:
        args += ["--limit", str(cfg.limit)]
    return [_mod("comptail.data.chains", *args)]


def _sweep_cmd(module: str, condition: str) -> Callable[[Config], list[list[str]]]:
    def commands(cfg: Config) -> list[list[str]]:
        args = ["--dataset", cfg.design, "--model", cfg.model,
                "--efforts", *cfg.efforts, "--seed", str(cfg.seed)]
        if cfg.limit is not None:
            args += ["--limit", str(cfg.limit)]
        return [_mod(module, *args)]
    return commands


def figure_commands(cfg: Config) -> list[list[str]]:
    """Every figure a completed ladder supports, gated the way the sweep slurm tails gate them."""
    cmds: list[list[str]] = []
    for condition in (CLOSED_BOOK, OPEN_BOOK):
        if not sweep_complete(cfg, condition):
            continue
        common = ["--dataset", cfg.design, "--model", cfg.model, "--condition", condition]
        cmds.append(_mod("comptail.analysis.plots", "acc-vs-reasoning", *common))
        cmds.append(_mod("comptail.analysis.plots", "acc-vs-geomean", *common))
        cmds.append(_mod("comptail.analysis.plots", "grouped-acc-reasoning", *common))
        cmds.append(_mod("comptail.analysis.traces", *common))
        # An unstratified pool has no design to render.
        if has_scenarios(cfg):
            cmds.append(_mod("comptail.analysis.plots", "factorial-all", *common))
    # Whichever ladder finishes second draws the cross-condition figures.
    if all(sweep_complete(cfg, c) for c in (CLOSED_BOOK, OPEN_BOOK)):
        both = ["--dataset", cfg.design, "--model", cfg.model]
        # The geomean axis is a freq-table column, so it needs no factorial design.
        cmds.append(_mod("comptail.analysis.plots", "acc-vs-geomean-conditions", *both))
        if has_scenarios(cfg):
            cmds.append(_mod("comptail.analysis.plots", "factorial-compare", *both))
    return cmds


STAGES: list[Stage] = [
    Stage("screen",
          lambda cfg: [_mod("comptail.data.screen", "--candidates", cfg.dataset)],
          done=screened_ok, slurm="run_pipeline.slurm"),
    Stage("build", _build_cmd,
          done=lambda cfg: count_lines(cfg.items_path) > 0, slurm="run_pipeline.slurm"),
    # Validation is a check rather than an artifact, so it always runs and aborts on a hard error.
    Stage("validate",
          lambda cfg: [_mod("comptail.data.validate", str(cfg.items_path))],
          slurm="run_pipeline.slurm"),
    Stage("pageviews",
          lambda cfg: [_mod("comptail.freq.pvtable", "--dataset", cfg.dataset)],
          done=freq_table_complete, setup=archive_stale_freq_table,
          slurm="run_pipeline.slurm"),
    Stage("stratify", _stratify_cmd,
          done=lambda cfg: count_lines(cfg.design_items) > 0, slurm="run_pipeline.slurm"),
    Stage("budget-check",
          lambda cfg: [_mod("comptail.eval.budget_check", "--model", cfg.model,
                            "--dataset", cfg.design)],
          needs_gpu=True),
    Stage("sweep-closed", _sweep_cmd("comptail.eval.sweep", CLOSED_BOOK),
          done=lambda cfg: sweep_complete(cfg, CLOSED_BOOK), needs_gpu=True,
          slurm="run_reasoning_sweep.slurm"),
    Stage("sweep-open", _sweep_cmd("comptail.agent.sweep", OPEN_BOOK),
          done=lambda cfg: sweep_complete(cfg, OPEN_BOOK), needs_gpu=True,
          slurm="run_search_sweep.slurm"),
    Stage("figures", figure_commands),
    Stage("report",
          lambda cfg: [_mod("comptail.analysis.report", "--dataset", cfg.design,
                            "--model", cfg.model)]),
]
STAGE_NAMES = [s.name for s in STAGES]


def select(first: str | None, last: str | None, only: list[str] | None) -> list[Stage]:
    """The stages to run, as a contiguous range or an explicit set."""
    if only:
        unknown = [n for n in only if n not in STAGE_NAMES]
        if unknown:
            raise SystemExit(f"unknown stage(s) {unknown}, expected {STAGE_NAMES}")
        return [s for s in STAGES if s.name in only]
    lo = STAGE_NAMES.index(first) if first else 0
    hi = STAGE_NAMES.index(last) if last else STAGE_NAMES.index(DEFAULT_LAST_STAGE)
    if lo > hi:
        raise SystemExit(f"--from {first!r} comes after --to {last!r}")
    return STAGES[lo : hi + 1]


def sbatch_plan(cfg: Config, stages: list[Stage]) -> list[list[str]]:
    """The distinct slurm files covering these stages, in order, each chained on the last."""
    seen: dict[str, str] = {}
    for stage in stages:
        # The data half builds the pool; every eval stage runs against its stratified subset.
        if stage.slurm:
            seen.setdefault(stage.slurm, cfg.design if stage.needs_gpu else cfg.dataset)
    plan = []
    for i, (script, dataset) in enumerate(seen.items()):
        args = ["sbatch"]
        if i:
            args.append("--dependency=afterok:$PREV")
        plan.append([*args, str(_SCRIPTS / script), dataset, cfg.model, str(cfg.seed)])
    return plan


@dataclass
class Runner:
    """Executes a plan, recording what it skipped so the summary is honest."""

    dry_run: bool = False
    ran: list[list[str]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    def run(self, cfg: Config, stages: list[Stage]) -> None:
        for stage in stages:
            if stage.done(cfg) and not cfg.force:
                print(f"[pipeline] {stage.name}: already done, skipping")
                self.skipped.append(stage.name)
                continue
            if stage.setup and not self.dry_run:
                stage.setup(cfg)
            commands = stage.commands(cfg)
            if not commands:
                print(f"[pipeline] {stage.name}: nothing to do")
                self.skipped.append(stage.name)
                continue
            for cmd in commands:
                print(f"\n=== {stage.name} ===\n$ {' '.join(cmd)}", flush=True)
                self.ran.append(cmd)
                if not self.dry_run:
                    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=sorted(CHAIN_SPECS),
                    help="the base pool; eval stages run against its _stratified subset")
    ap.add_argument("--model", default=DEFAULT_SWEEP_MODEL)
    ap.add_argument("--per-cell", type=int, default=2000,
                    help="items per factorial cell, asserted against the pool rather than assumed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="cap items (smoke test)")
    ap.add_argument("--from", dest="first", choices=STAGE_NAMES, default=None)
    ap.add_argument("--to", dest="last", choices=STAGE_NAMES, default=None,
                    help=f"last stage to run (default: {DEFAULT_LAST_STAGE})")
    ap.add_argument("--only", nargs="+", choices=STAGE_NAMES, default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the plan without running it")
    ap.add_argument("--force", action="store_true", help="rerun stages whose output exists")
    ap.add_argument("--submit", action="store_true",
                    help="print the sbatch chain covering these stages instead of running them")
    args = ap.parse_args()

    cfg = Config(dataset=args.dataset, model=args.model, per_cell=args.per_cell,
                 seed=args.seed, limit=args.limit, force=args.force)
    stages = select(args.first, args.last, args.only)
    print(f"[pipeline] {cfg.dataset} -> {' -> '.join(s.name for s in stages)}")

    if args.submit:
        print("\n# submit in order, capturing each job id as PREV:")
        for cmd in sbatch_plan(cfg, stages):
            print(" ".join(cmd))
        return

    runner = Runner(dry_run=args.dry_run)
    runner.run(cfg, stages)
    print(f"\n[pipeline] {len(runner.ran)} command(s)"
          + (" planned (dry run)" if args.dry_run else " run")
          + (f", skipped {', '.join(runner.skipped)}" if runner.skipped else ""))
    if not args.dry_run and stages[-1].name == DEFAULT_LAST_STAGE:
        print("[pipeline] review the design before committing GPU time, then: "
              "--from budget-check --to report")


if __name__ == "__main__":
    main()
