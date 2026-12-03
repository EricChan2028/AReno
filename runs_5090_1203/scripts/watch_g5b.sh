#!/usr/bin/env bash
# Stream G5 progress (one line per event): guard and job lines from g.log, one
# line per finished GSPO step with the ratio metrics and clip shares, and any
# Traceback. Exits when g5.sh has finished or is no longer running.
OUT=/root/kivi590/runs_5090_1203
EVENTS='commit gate|drop_caches|fallback|HANDOVER|G5b|start |end |STOPPING|GPU_WAIT|GPU_BUSY|G5 ends|G5_DONE|not starting|waiting for|Windows commit left|KIVI KV cache|steps\)|mean|arm |bf16 |kivi'
seen_g=0
declare -A seen_steps seen_tb
# SKIP_EXISTING=1: report only what is written after the watcher starts (for re-arming).
if [ "${SKIP_EXISTING:-0}" = 1 ]; then
  [ -f $OUT/g.log ] && seen_g=$(wc -l < $OUT/g.log)
  for log in $OUT/rl20_*/run.log $OUT/lc64_*/run.log; do
    [ -f "$log" ] && seen_steps[$log]=$(grep -c "train_stats=" "$log")
  done
fi
step_line() {  # LOG: print the train_stats lines after the first $2
  python3 -u - "$1" "$2" <<'EOF'
import re, sys
path, skip = sys.argv[1], int(sys.argv[2])
lines = [l for l in open(path, errors="replace") if "train_stats=" in l]
keys = ["ratio_mean", "logp_diff_mean", "gspo_ratio_below_clip", "gspo_ratio_above_clip",
        "gspo_clip_zero_grad", "gspo_zero_advantage", "grad_norm"]
for line in lines[skip:]:
    step = re.search(r"step=(\d+) train_stats", line)
    vals = {k: re.search(rf"'{k}': ([-+0-9.eE]+|nan|inf)", line) for k in keys}
    text = " ".join(f"{k.replace('gspo_', '')}={float(m.group(1)):.5g}" for k, m in vals.items() if m)
    flag = "" if vals["gspo_clip_zero_grad"] else " MISSING_GSPO_SHARES"
    print(f"{path.split('/')[-2]} step {step.group(1) if step else '?'}: {text}{flag}")
EOF
}
finished=""
while :; do
  if [ -f $OUT/g.log ]; then
    n=$(wc -l < $OUT/g.log)
    if [ "$n" -gt $seen_g ]; then
      sed -n "$((seen_g + 1)),${n}p" $OUT/g.log | grep -E "$EVENTS"
      sed -n "$((seen_g + 1)),${n}p" $OUT/g.log | grep -qE "G5b_DONE|G5b ends" && finished=1
      seen_g=$n
    fi
  fi
  for log in $OUT/rl20_*/run.log $OUT/lc64_*/run.log; do
    [ -f "$log" ] || continue
    m=$(grep -c "train_stats=" "$log")
    k=${seen_steps[$log]:-0}
    if [ "$m" -gt "$k" ]; then
      step_line "$log" "$k"
      seen_steps[$log]=$m
    fi
    if [ -z "${seen_tb[$log]:-}" ] && grep -qE "Traceback|CUDA error|OutOfMemory|Killed" "$log"; then
      echo "ERROR in $log: $(grep -m1 -E 'Error|error|Killed' "$log" | cut -c1-200)"
      seen_tb[$log]=1
    fi
  done
  if [ -n "$finished" ] && ! pgrep -f "kivi590_scripts/g5b?.sh" > /dev/null; then
    echo "G5 finished: $(grep -E 'G5b_DONE|G5b ends' $OUT/g.log | tail -1)"
    exit 0
  fi
  if ! pgrep -f "kivi590_scripts/g5b?.sh" > /dev/null; then
    sleep 5
    pgrep -f "kivi590_scripts/g5b?.sh" > /dev/null || { echo "g5b.sh is not running (last g.log line: $(tail -1 $OUT/g.log 2>/dev/null))"; exit 1; }
  fi
  sleep 20
done
