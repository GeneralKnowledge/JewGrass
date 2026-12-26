#!/usr/bin/env bash
# The whole benchmark on the laptop, one model at a time, cheapest first:
#   bash video/bench/run.sh            # every model
#   bash video/bench/run.sh ltx wan21-1.3b
# Each step holds the GPU lock (so it never overlaps a music job), runs at low
# priority, and is stopped after BENCH_HOURS (default 2.5) per model; a stopped
# run still reports its speed. Downloads happen first, outside the lock.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=~/band/tools/videobench/.venv/bin/python
export HF_HOME=${HF_HOME:-~/band/models/hf} HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false
export BENCH_OUT=${BENCH_OUT:-~/band/videobench}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less wasted GPU memory between steps
MEM=${BENCH_MEM:-6G}       # RAM cap for one model (the laptop has 8 GB; heavy.sh's 6G default matches)
HOURS=${BENCH_HOURS:-2.5}
MODELS=("$@"); [ ${#MODELS[@]} -eq 0 ] && MODELS=(animatediff ltx cogvideox-2b wan21-1.3b wan22-5b framepack)
CONTINUE=" ltx ltx095 wan22-5b "   # image-to-video models that also get the continuation test
mkdir -p "$BENCH_OUT"
LOG="$BENCH_OUT/bench.log"
low() {  # low priority, RAM-capped, killed first if memory runs out
  systemd-run --user --scope --quiet -p MemoryMax="$MEM" -p MemorySwapMax=4G -p CPUQuota=700% \
    nice -n 15 ionice -c2 -n7 "$@"
}
{
echo "== $(date) machine"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; free -g | head -2; df -h "$HF_HOME" 2>/dev/null | tail -1 || df -h ~ | tail -1
for m in "${MODELS[@]}"; do
  echo "== $(date) fetch $m"; low "$PY" "$HERE/bench.py" fetch "$m" || echo "fetch $m failed"
done
if [ ! -f "$BENCH_OUT/keyframe.png" ]; then
  echo "== $(date) keyframe"; flock ~/band/.gpu.lock bash -c "$(declare -f low); MEM=$MEM low '$PY' '$HERE/bench.py' keyframe"
fi
for m in "${MODELS[@]}"; do
  echo "== $(date) run $m"
  flock ~/band/.gpu.lock timeout --signal=INT --kill-after=120 "$(awk "BEGIN{print int($HOURS*3600)}")" \
    bash -c "$(declare -f low); MEM=$MEM low '$PY' '$HERE/bench.py' run '$m'"
  echo "   exit $?"
  if [[ "$CONTINUE" == *" $m "* && -f "$BENCH_OUT/$m/last.png" ]]; then
    echo "== $(date) continue $m"
    flock ~/band/.gpu.lock timeout --signal=INT --kill-after=120 "$(awk "BEGIN{print int($HOURS*3600)}")" \
      bash -c "$(declare -f low); MEM=$MEM low '$PY' '$HERE/bench.py' run '$m' --continue"
    echo "   exit $?"
  fi
done
echo "== $(date) report"; "$PY" "$HERE/bench.py" report
} 2>&1 | tee -a "$LOG"
