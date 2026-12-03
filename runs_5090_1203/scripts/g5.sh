#!/usr/bin/env bash
# G5 (KIVI #590, 2026-12-03): GSPO under #704 and the three lc64 runs frozen on
# 12-01. Tree: PR #641 head 03929ea (on main c79425b) plus the local harness
# commit 470e0b5, which only adds GSPO clip shares to examples/kivi/train_seeded.py.
#   lc  8K-token-context GSM8K rollouts (runs_5090_1201 setup): BF16 at 8
#       concurrent, KIVI-4 at 8 (same-session reference for the 12-01 run),
#       KIVI-4 at 24, KIVI-2 at 40
#   rl  GSPO, 20 steps, seed 1, 16 prompts x 4 samples, up to 2048 new tokens,
#       32 concurrent rollouts, optimizer state on disk, ARENO_OFFLOAD_ACTIVATIONS=1;
#       arms BF16, KIVI-4, KIVI-2 (R = 128), KIVI-4 with --gspo-clip-eps 3e-3
# Guards (gpu_lib.sh): one job at a time, each in a systemd scope (lc 7 GB, rl
# 10 GB; MemoryHigh = budget - 2 GB); a job starts only with budget + 17 GB + 6 GB
# of Windows commit left, no other compute process on the GPU and the GPU back
# at the desktop baseline (<= 4000 MiB); stop at 20 GB of device memory, job RSS
# above the budget, WSL above 34 GB or Windows commit below 6 GB. The commit is
# sampled once per second by commit_sampler.ps1 and checked on every guard pass
# (about 1.3 s); a guard that loses its device-memory or commit readings stops the
# job, and an interrupted script stops its running job before it exits. The
# script ends at the first job that cannot start or is stopped by a guard.
# Run it attached (wsl.exe stays open for the whole run): a detached start is
# killed with the wsl.exe session that launched it.
set -uo pipefail
export OUT=/root/kivi590/runs_5090_1203
S="${BASH_SOURCE%/*}"
source "$S/gpu_lib.sh"
STAGE=${1:-all}
EXPECTED=${EXPECTED_COMMIT:-470e0b5}
WIN_SMI=/mnt/c/Windows/System32/nvidia-smi.exe
# Optimizer state of the running GSPO arm (~5 GB); removed however the script ends,
# together with the 1 s Windows commit sampler.
CLEANUP_DIR=""
trap 'stop_commit_sampler; [ -n "$CLEANUP_DIR" ] && rm -rf "$CLEANUP_DIR"' EXIT
start_commit_sampler 6 || exit 8

head_commit=$(git -C $PR rev-parse --short=7 HEAD)
if [ "$head_commit" != "$EXPECTED" ] || [ -n "$(git -C $PR status --porcelain)" ]; then
  log "PR tree at $head_commit (dirty: $(git -C $PR status --porcelain | wc -l)), expected clean $EXPECTED; not starting"
  exit 2
fi
python -c 'import areno.accel._areno_accel' || { log "AReno extension missing"; exit 4; }
log "G5 $STAGE start at $(git -C $PR log --oneline -1) (parent $(git -C $PR log --oneline -1 HEAD~1 | cut -c1-60))"
nvidia-smi > $OUT/nvidia-smi_before_$STAGE.txt
python -c 'import torch, triton, datasets; print(torch.__version__, triton.__version__, datasets.__version__)' > $OUT/versions.txt

# Compute (type C) processes in the Windows driver's table; desktop apps are C+G.
other_compute() { "$WIN_SMI" 2>/dev/null | tr -d '\r' | grep -E '^\|\s+[0-9]+\s+\S+\s+\S+\s+[0-9]+\s+C\s' ; }

# Wait (up to MAX_MIN minutes) for no other compute process and <= 4000 MiB in use.
wait_gpu_free() {  # MAX_MIN
  local waited=0 rows used
  while :; do
    rows=$(other_compute)
    used=$(as_int "$(gpu_used_mib)")
    if [ -z "$rows" ] && [ "$used" -le 4000 ]; then return 0; fi
    if [ $waited -ge $(($1 * 60)) ]; then
      log "GPU_BUSY after $1 min: ${used} MiB in use; compute processes: ${rows:-none}"
      return 1
    fi
    [ $((waited % 300)) -eq 0 ] && log "GPU_WAIT: ${used} MiB in use; compute processes: ${rows:-none}"
    sleep 30
    waited=$((waited + 30))
  done
}

job() {  # NAME BUDGET_GB CMD...
  local name=$1 budget=$2 rc
  shift 2
  wait_gpu_free 60 || exit 3
  run_budgeted $name $budget 17 "$@"
  rc=$?
  [ $rc -eq 6 ] && { log "G5 ends: no commit headroom for $name"; exit 6; }
  [ -f $OUT/$name/STOPPED ] && { log "G5 ends: guard stopped $name ($(cat $OUT/$name/STOPPED))"; exit 5; }
  [ $rc -ne 0 ] && { log "G5 ends: $name exited with $rc"; exit 7; }
  return 0
}

if [ $STAGE = all ] || [ $STAGE = lc ]; then
  LC=$D/gsm8k_test64_ctx8k
  lc() {  # NAME DTYPE MRP
    job $1 7 timeout 2400 python examples/kivi/rollout_eval.py --model $M --dataset $LC --kv-cache-dtype $2 \
      --max-prompt-tokens 9216 --max-running-prompts $3 --output $OUT/$1
  }
  lc lc64_auto_mrp8 auto 8
  lc lc64_kivi4_mrp8 kivi4 8
  lc lc64_kivi4_mrp24 kivi4 24
  lc lc64_kivi2_mrp40 kivi2 40
  grep -h "KIVI KV cache:" $OUT/lc64_*/run.log 2>/dev/null | sed 's/.*KIVI KV cache:/KIVI KV cache:/' | sort | uniq -c | tee -a $OUT/g.log
fi

if [ $STAGE = all ] || [ $STAGE = rl ]; then
  export ARENO_OFFLOAD_ACTIVATIONS=1
  TRAIN_ARGS=(--algo gspo --ckpt $M --dataset-path $D/gsm8k_main_train --dataset-loader-fn examples/math/dataset_loader.py
    --reward-fn-path examples/math/math_verify_reward.py --world-size 1 --tp-size 1 --batch-size 16
    --n-samples 4 --mini-bs 4 --max-running-prompts 32 --max-prompt-tokens 512 --max-new-tokens 2048
    --max-steps 20)
  rl() {  # NAME DTYPE [extra areno train options]
    local name=$1 dtype=$2 state=$ROOT/cache/optstate/$1
    shift 2
    rm -rf $state && mkdir -p $state
    CLEANUP_DIR=$state
    job $name 10 timeout 4800 python examples/kivi/train_seeded.py --seed 1 --kv-cache-dtype $dtype -- \
      "${TRAIN_ARGS[@]}" --metrics-log-dir $OUT/$name/tb \
      --optimizer-state-offload disk --optimizer-state-offload-dir $state "$@"
    rm -rf $state
    CLEANUP_DIR=""
    python $S/rl_clip_table.py $OUT/$name > $OUT/$name/clip_table.txt 2>&1
    tail -3 $OUT/$name/clip_table.txt | tee -a $OUT/g.log
  }
  rl rl20_s1_auto auto
  rl rl20_s1_kivi4 kivi4
  rl rl20_s1_kivi2 kivi2
  rl rl20_s1_kivi4_eps3em3 kivi4 --gspo-clip-eps 3e-3
  python $S/rl_clip_table.py --summary bf16=$OUT/rl20_s1_auto kivi4=$OUT/rl20_s1_kivi4 kivi2=$OUT/rl20_s1_kivi2 \
    kivi4_eps3e-3=$OUT/rl20_s1_kivi4_eps3em3 2>&1 | tee $OUT/rl20_summary.txt | tee -a $OUT/g.log
fi
log G5_DONE
