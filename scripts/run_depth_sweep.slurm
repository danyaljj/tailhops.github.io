#!/bin/bash
#SBATCH -A ia1
#SBATCH --partition debug
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=144:00:00
#SBATCH --job-name=comptail-depth
#SBATCH --output=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.out
#SBATCH --error=/home/mbrownr1/comptail/scripts/outputs/slurm-%A_%a.err
#SBATCH --array=0-3

# comptail DEPTH LADDER: one N-hop question asked at every leading truncation, so the
# accuracy decay reads off the SAME items and a drop is the cost of ADDING a hop rather
# than a harder question. Freezes, per (rung, depth),
#   data/results/{model_tag}/{n}-hop/{dataset}/{condition}/{effort}/depth/{d}/results_{dataset}.jsonl
#   (+ run_meta.json, written strictly last, which is the completion marker)
#
# ONE JOB = ONE DEPTH. The array index picks the effort rung, so the four ladders run in
# PARALLEL on four GPUs; the depths within one rung are chained by the submitter with
# `--dependency=aftercorr`, which pairs array task i with task i of the job below. So
# depth d of rung `low` waits only on depth d-1 of rung `low`, never on another rung.
# `afterok` would serialize everything and is the wrong primitive here.
#
# The rungs are none/low/medium/high — `xhigh` is deliberately off the ladder, since this
# sweep costs one run per depth per rung and the widest budget buys the least per GPU-hour.
#
# Cheapest depth first is the point: a depth is its own artifact, so a walltime kill costs
# one depth rather than a whole rung the way the monolithic per-rung job does.
#
# ADOPTION. `comptail.eval.depth run` re-slices the rung's own frozen run when it has one
# (every `results_*.jsonl` already carries `correct_prefixes`, which IS this ladder), and
# generates only what nothing covers. So a depth over an already-swept rung costs no GPU at
# all. This job passes --generate (it holds a GPU); a bare CLI run does NOT, so an unadoptable
# depth is an error rather than a login node quietly starting a sweep. REGENERATE=1 forces an
# independent measurement even where a rung could be adopted.
#
# Queue the whole chain (prints the sbatch line per depth; add --run to submit):
#   python -m comptail.eval.depth submit --dataset <ds> --to-depth 8
#   python -m comptail.eval.depth submit --dataset <ds> --to-depth 8 --run
# One depth by hand:
#   DEPTH=3 sbatch scripts/run_depth_sweep.slurm <dataset> <model>
# One rung only (array index into EFFORTS below):
#   DEPTH=3 sbatch --array=2 scripts/run_depth_sweep.slurm <dataset> <model>

set -euo pipefail
trap 'echo "ERROR: command failed at line $LINENO" >&2' ERR

REPO_DIR=/home/mbrownr1/comptail
cd "$REPO_DIR"

# Setup Environment
echo "Loading environment..."
# Conda activation scripts can reference optional unset vars, so disable nounset
# during activation only.
set +u
eval "$(conda shell.bash hook)"
conda activate comptail
set -u

# Compute nodes inherit an LD_LIBRARY_PATH (CUDA module / node .bashrc) whose
# system libstdc++.so.6 is older than the env's and lacks CXXABI_1.3.15, which
# scipy's compiled _highspy extension requires. LD_LIBRARY_PATH overrides the
# .so's RPATH, so put the env's newer libstdc++ first.
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

# vLLM's FlashInfer sampler JIT-compiles a CUDA kernel at startup using the nvcc
# on PATH. Compute nodes default to /usr/bin/nvcc (CUDA 11.5), but torch is built
# for CUDA 13, so point the build at the matching CUDA 13.2 toolkit.
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="$CUDA_HOME/bin:$PATH"

nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader || true

# The rungs, in ladder order; keep in sync with DEPTH_EFFORTS in src/comptail/eval/depth.py.
# The submitter passes EFFORTS through --export, `:`-joined: sbatch splits --export on commas
# and a shell would split on spaces, so neither can separate this list.
IFS=':' read -r -a EFFORTS <<< "${EFFORTS:-none:low:medium:high}"
IDX="${SLURM_ARRAY_TASK_ID:-0}"
EFFORT="${EFFORTS[$IDX]}"

CONDITION="${CONDITION:-closed-book}"
DEPTH="${DEPTH:?DEPTH must be exported, e.g. --export=ALL,DEPTH=3}"

DATASET="${1:-work_author_birthplace}"
MODEL="${2:-Qwen/Qwen3.5-9B}"
SEED="${3:-0}"

# Optional smoke-test cap, as in the other sweeps.
LIMIT_ARG=()
[ -n "${SMOKE_LIMIT:-}" ] && LIMIT_ARG=(--limit "$SMOKE_LIMIT")
# Force an independent measurement rather than adopting the rung's own generations.
REGEN_ARG=()
[ -n "${REGENERATE:-}" ] && REGEN_ARG=(--regenerate)

echo ">>> depth eval  dataset=$DATASET  model=$MODEL  effort=$EFFORT  depth=$DEPTH" \
     " condition=$CONDITION  seed=$SEED  limit=${SMOKE_LIMIT:-<none>}"
python -m comptail.eval.depth run \
  --dataset "$DATASET" \
  --model "$MODEL" \
  --effort "$EFFORT" \
  --depth "$DEPTH" \
  --condition "$CONDITION" \
  --gpu-mem 0.90 \
  --seed "$SEED" \
  --generate \
  "${LIMIT_ARG[@]}" "${REGEN_ARG[@]}"

echo ">>> done (effort=$EFFORT depth=$DEPTH)"

# Render once the WHOLE ladder for this condition exists. Every task checks, so the last
# depth to finish sees the full set; plotting is idempotent, so a rare double-render from
# two tasks finishing together is harmless. Gate on run_meta.json, which `run_depth` writes
# strictly last.
N_HOPS=$(python -c "from comptail.data.naming import n_hops; print(n_hops('$DATASET'))")
all_done=1
for e in "${EFFORTS[@]}"; do
  for d in $(seq 1 "$N_HOPS"); do
    ls $(python -m comptail.data.paths depth-glob "$DATASET" --condition "$CONDITION" \
           --effort "$e" --depth "$d" --relative)/run_meta.json >/dev/null 2>&1 \
      || { all_done=0; break 2; }
  done
done
if [ "$all_done" -eq 1 ]; then
  echo ">>> every rung has every depth -> rendering the decay figure"
  python -m comptail.analysis.plots acc-vs-depth \
    --dataset "$DATASET" --model "$MODEL" --condition "$CONDITION"
  python -m comptail.analysis.report --dataset "$DATASET" --model "$MODEL"
else
  echo ">>> depth ladder incomplete -> skipping the figure (the last depth will render)"
fi
