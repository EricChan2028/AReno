#!/usr/bin/env bash
# G5b (KIVI #590, 2026-12-03): the remaining GSPO arms of g5.sh after its BF16 arm,
# with the commit gate approved by ant-fd at 21:48:
#   - start when Windows has >= 33 GB of commit left (10 GB host + 17 GB device + 6 GB);
#   - otherwise drop the clean page cache once (sync; echo 1 > /proc/sys/vm/drop_caches),
#     wait 10 s, re-check, and start at >= 33 GB or, after the drop, at >= 30 GB;
#   - below 30 GB wait (up to 30 min) for 30 GB, then give up.
# Everything else is g5.sh: same tree (470e0b5), arguments, scope (10 GB), guards
# (20 GB device memory, job RSS, WSL 34 GB, commit < 6 GB sampled every second, fail
# closed, interrupted script stops its job) and one job at a time. Run it attached.
#   bash g5b.sh [ARM...]   (default: rl20_s1_kivi4 rl20_s1_kivi2 rl20_s1_kivi4_eps3em3)
set -uo pipefail
export OUT=/root/kivi590/runs_5090_1203
S="${BASH_SOURCE%/*}"
if pgrep -f "kivi590_scripts/g5.sh" > /dev/null; then echo "g5.sh is still running; not starting"; exit 9; fi
source "$S/gpu_lib.sh"
EXPECTED=${EXPECTED_COMMIT:-470e0b5}
WIN_SMI=/mnt/c/Windows/System32/nvidia-smi.exe
GB_KIB=$((1000000000 / 1024))
CLEANUP_DIR=""
trap 'stop_commit_sampler; [ -n "$CLEANUP_DIR" ] && rm -rf "$CLEANUP_DIR"' EXIT
start_commit_sampler 6 || exit 8

head_commit=$(git -C $PR rev-parse --short=7 HEAD)
if [ "$head_commit" != "$EXPECTED" ] || [ -n "$(git -C $PR status --porcelain)" ]; then
  log "PR tree at $head_commit (dirty: $(git -C $PR status --porcelain | wc -l)), expected clean $EXPECTED; not starting"
  exit 2
fi
python -c 'import areno.accel._areno_accel' || { log "AReno extension missing"; exit 4; }
log "G5b start at $(git -C $PR log --oneline -1 | cut -c1-70); arms: ${*:-default}"

# g5.sh ended after its BF16 arm through a planned marker; keep it apart from guard stops.
MARK=$OUT/rl20_s1_auto/STOPPED
if [ -f $MARK ] && grep -q "planned handover" $MARK; then
  mv $MARK $OUT/rl20_s1_auto/HANDOVER
  log "rl20_s1_auto finished normally; its handover marker is now HANDOVER (not a guard stop)"
fi
if [ -d $OUT/rl20_s1_auto ] && [ ! -s $OUT/rl20_s1_auto/clip_table.txt ]; then
  python $S/rl_clip_table.py $OUT/rl20_s1_auto > $OUT/rl20_s1_auto/clip_table.txt 2>&1
  tail -3 $OUT/rl20_s1_auto/clip_table.txt | tee -a $OUT/g.log
fi

other_compute() { "$WIN_SMI" 2>/dev/null | tr -d '\r' | grep -E '^\|\s+[0-9]+\s+\S+\s+\S+\s+[0-9]+\s+C\s' ; }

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

mib() { [ -n "$1" ] && echo $(($1 / 1024)) || echo "?"; }

gspo_gate() {  # NAME
  local name=$1 full=33 floor=30 free waited=0
  free=$(commit_free_kib)
  if [ -n "$free" ] && [ "$free" -ge $((full * GB_KIB)) ]; then
    log "Windows commit left $(mib $free) MiB >= $full GB"
    return 0
  fi
  log "commit gate $name: $(mib "$free") MiB < $full GB; running sync + drop_caches (clean page cache only)"
  sync
  echo 1 > /proc/sys/vm/drop_caches
  sleep 10
  free=$(commit_free_kib)
  log "commit gate $name: $(mib "$free") MiB 10 s after drop_caches"
  while :; do
    if [ -n "$free" ] && [ "$free" -ge $((full * GB_KIB)) ]; then log "starting $name: >= $full GB"; return 0; fi
    if [ -n "$free" ] && [ "$free" -ge $((floor * GB_KIB)) ]; then
      log "starting $name: >= $floor GB after drop_caches (ant-fd fallback)"
      return 0
    fi
    [ $waited -ge 1800 ] && { log "commit gate $name: below $floor GB after 30 min ($(mib "$free") MiB)"; return 1; }
    [ $((waited % 300)) -eq 0 ] && log "waiting for $floor GB of Windows commit (now $(mib "$free") MiB)"
    sleep 30
    waited=$((waited + 30))
    free=$(commit_free_kib)
  done
}

job() {  # NAME BUDGET_GB CMD...
  local name=$1 budget=$2 rc
  shift 2
  wait_gpu_free 60 || exit 3
  sleep 15  # let the previous job's device and host memory return to Windows
  gspo_gate $name || { log "G5b ends: no commit headroom for $name"; exit 6; }
  JOB_SCOPE_BUDGET_GB=$budget JOB_RSS_LIMIT_OVERRIDE_KB=$((budget * 1024 * 1024)) run_guarded $name "$@"
  rc=$?
  [ -f $OUT/$name/STOPPED ] && { log "G5b ends: guard stopped $name ($(cat $OUT/$name/STOPPED))"; exit 5; }
  [ $rc -ne 0 ] && { log "G5b ends: $name exited with $rc"; exit 7; }
  return 0
}

export ARENO_OFFLOAD_ACTIVATIONS=1
TRAIN_ARGS=(--algo gspo --ckpt $M --dataset-path $D/gsm8k_main_train --dataset-loader-fn examples/math/dataset_loader.py
  --reward-fn-path examples/math/math_verify_reward.py --world-size 1 --tp-size 1 --batch-size 16
  --n-samples 4 --mini-bs 4 --max-running-prompts 32 --max-prompt-tokens 512 --max-new-tokens 2048
  --max-steps 20)
rl() {  # NAME DTYPE [extra areno train options]
  local name=$1 dtype=$2 state=$ROOT/cache/optstate/$1
  shift 2
  if [ -e $OUT/$name ]; then log "G5b ends: $OUT/$name exists already"; exit 10; fi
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

ARMS=("$@")
[ ${#ARMS[@]} -eq 0 ] && ARMS=(rl20_s1_kivi4 rl20_s1_kivi2 rl20_s1_kivi4_eps3em3)
for arm in "${ARMS[@]}"; do
  case $arm in
    rl20_s1_kivi4) rl $arm kivi4 ;;
    rl20_s1_kivi2) rl $arm kivi2 ;;
    rl20_s1_kivi4_eps3em3) rl $arm kivi4 --gspo-clip-eps 3e-3 ;;
    *) log "unknown arm $arm"; exit 11 ;;
  esac
done
python $S/rl_clip_table.py --summary bf16=$OUT/rl20_s1_auto kivi4=$OUT/rl20_s1_kivi4 kivi2=$OUT/rl20_s1_kivi2 \
  kivi4_eps3e-3=$OUT/rl20_s1_kivi4_eps3em3 2>&1 | tee $OUT/rl20_summary.txt | tee -a $OUT/g.log
log G5b_DONE
