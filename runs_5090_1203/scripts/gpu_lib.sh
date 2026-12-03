#!/usr/bin/env bash
# Shared setup for the KIVI #590 GPU runs on the laptop RTX 5090 (WSL).
# Limits on this shared machine (since 2026-12-01): one heavy WSL job at a time,
# VRAM <= 20 GB, job host RAM <= 10 GB inside a systemd scope (MemoryHigh =
# budget - 2G, MemoryMax = budget), stop when WSL as a whole uses more than
# 34 GB or Windows has less than 6 GB of commit left (checked every 15 s through
# powershell.exe), everything under nice/ionice and inside /root/kivi590.
ROOT=/root/kivi590
PR=$ROOT/AReno-pr
OUT=${OUT:-$ROOT/runs_5090}
M=$ROOT/models/Qwen3-0.6B
D=$ROOT/data
VRAM_LIMIT_MIB=20000
JOB_RSS_LIMIT_KB=$((10 * 1024 * 1024))
COMMIT_FREE_MIN_KIB=$((6000000000 / 1024))
SCOPE_BUDGET_GB=10
PS_EXE=/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe
WSL_USED_LIMIT_KB=$((34 * 1024 * 1024))
mkdir -p $OUT $ROOT/cache/tmp $ROOT/cache/triton $ROOT/cache/hf $ROOT/cache/modelscope
source $ROOT/venv-gpu/bin/activate
export PIP_CACHE_DIR=$ROOT/cache/pip TMPDIR=$ROOT/cache/tmp TRITON_CACHE_DIR=$ROOT/cache/triton \
  HF_HOME=$ROOT/cache/hf HF_DATASETS_CACHE=$ROOT/cache/hf/datasets MODELSCOPE_CACHE=$ROOT/cache/modelscope \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=0 PYTHONPATH=$PR PYTHONUNBUFFERED=1
if [ -d $ROOT/cuda-home ]; then export CUDA_HOME=$ROOT/cuda-home PATH=$ROOT/cuda-home/bin:$PATH; fi
# Run everything from the WSL checkout so Python never imports another copy of areno.
cd $PR

log() { echo "$(date '+%F %T') $*" | tee -a $OUT/g.log; }

# Windows commit still available in KiB (empty when powershell.exe is unavailable).
# One powershell.exe call takes about 2 s, so a script that needs 1 s samples starts
# the sampler below: a single PowerShell process writes one sample per second, and
# commit_free_kib returns the latest one, or nothing once it is older than 5 s.
COMMIT_SAMPLER_PID="" COMMIT_FILE=$ROOT/cache/tmp/commit_free_kib.$$
commit_free_kib() {
  if [ -z "$COMMIT_SAMPLER_PID" ]; then
    "$PS_EXE" -NoProfile -NonInteractive -Command '[int64](Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory' 2>/dev/null | tr -dc '0-9'
    return
  fi
  local t v
  read -r t v < $COMMIT_FILE 2>/dev/null || return 0
  [ $(($(date +%s) - t)) -le 5 ] && echo "$v"
}

# commit_sampler.ps1 reads GlobalMemoryStatusEx once per second and exits on its own
# when its stdout pipe breaks or after HOURS hours (-ExecutionPolicy applies to this
# process only).
start_commit_sampler() {  # HOURS
  ( "$PS_EXE" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File D:/ANT/kivi590_scripts/commit_sampler.ps1 \
      -Hours "$1" 2>/dev/null | while read -r v; do
      v=${v//[^0-9]/}
      if [ -n "$v" ]; then echo "$(date +%s) $v" > $COMMIT_FILE.tmp && mv -f $COMMIT_FILE.tmp $COMMIT_FILE; fi
    done ) &
  COMMIT_SAMPLER_PID=$!
  local waited=0
  until [ -s $COMMIT_FILE ] || [ $waited -ge 30 ]; do sleep 1; waited=$((waited + 1)); done
  [ -s $COMMIT_FILE ] || { log "commit sampler gave no sample in 30 s"; stop_commit_sampler; return 1; }
}

stop_commit_sampler() {
  [ -n "$COMMIT_SAMPLER_PID" ] || return 0
  kill $(tree_pids $COMMIT_SAMPLER_PID) 2>/dev/null
  COMMIT_SAMPLER_PID=""
  rm -f $COMMIT_FILE $COMMIT_FILE.tmp
}

gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -dc '0-9'; }

# Refuse to start while another job holds the GPU.
require_idle_gpu() {
  local used
  used=$(gpu_used_mib)
  if [ "${used:-99999}" -gt 1500 ]; then
    log "GPU busy (${used} MiB used); not starting"
    nvidia-smi | tee -a $OUT/g.log
    exit 3
  fi
}

tree_pids() {
  ps -eo pid=,ppid= | awk -v root="$1" '
    { parent[$1] = $2 }
    END {
      keep[root] = 1; grown = 1
      while (grown) { grown = 0; for (p in parent) if (!(p in keep) && (parent[p] in keep)) { keep[p] = 1; grown = 1 } }
      for (p in keep) print p
    }'
}

# Every process of a job: descendants of its root plus anything that carries the
# job's environment marker (covers re-parented or new-session processes).
job_pids() {  # NAME ROOT_PID
  { tree_pids "$2"; grep -l -z -s "^KIVI590_JOB=$1\$" /proc/[0-9]*/environ 2>/dev/null | cut -d/ -f3; } | sort -u
}

job_rss_kb() {  # NAME ROOT_PID; always prints exactly one number
  local pids
  pids=$(job_pids "$1" "$2" | paste -sd, -)
  if [ -z "$pids" ]; then
    echo 0
    return
  fi
  # ps fails when a listed process has just exited; awk still prints the sum.
  { ps -o rss= -p "$pids" 2>/dev/null || true; } | awk '{ s += $1 } END { print s + 0 }'
}

# First line of a value, digits only, 0 when empty: keeps the guard's arithmetic safe.
as_int() { local v=${1%%$'\n'*}; v=${v//[^0-9]/}; echo ${v:-0}; }

kill_job() {  # NAME ROOT_PID
  local pids
  pids=$(job_pids "$1" "$2")
  kill -TERM $pids 2>/dev/null
  sleep 10
  kill -KILL $(job_pids "$1" "$2") $pids 2>/dev/null
}

# The job runs in its own systemd scope, so it would outlive this script if the
# wsl.exe session that runs the script were closed. Stop the job first instead.
GUARD_JOB_NAME="" GUARD_JOB_PID=""
guard_abort() {
  if [ -n "$GUARD_JOB_PID" ] && kill -0 "$GUARD_JOB_PID" 2>/dev/null; then
    log "STOPPING $GUARD_JOB_NAME: guard script interrupted"
    echo "guard script interrupted" > $OUT/$GUARD_JOB_NAME/STOPPED
    kill_job "$GUARD_JOB_NAME" "$GUARD_JOB_PID"
  fi
  exit 130
}
trap guard_abort TERM HUP INT

wsl_used_kb() { awk '/MemTotal/ { t = $2 } /MemAvailable/ { a = $2 } END { print t - a }' /proc/meminfo; }

# Wait (up to MAX_MIN minutes) until WSL as a whole uses less than GB gigabytes.
wait_wsl_below() {  # GB MAX_MIN
  local waited=0
  while [ "$(wsl_used_kb)" -ge $(($1 * 1000 * 1000)) ]; do
    [ $waited -ge $(($2 * 60)) ] && { log "WSL still at $(( $(wsl_used_kb) / 1024 )) MiB after $2 min"; return 1; }
    [ $((waited % 300)) -eq 0 ] && log "waiting for WSL below $1 GB (now $(( $(wsl_used_kb) / 1024 )) MiB)"
    sleep 30
    waited=$((waited + 30))
  done
}

# Wait (up to MAX_MIN minutes) until Windows has at least GB gigabytes of commit left.
wait_commit_free() {  # GB MAX_MIN
  local waited=0 need=$(($1 * 1000000000 / 1024)) free
  while :; do
    free=$(commit_free_kib)
    [ -n "$free" ] && [ "$free" -ge $need ] && { log "Windows commit left $((free / 1024)) MiB >= $1 GB"; return 0; }
    [ $waited -ge $(($2 * 60)) ] && { log "Windows commit left ${free:+$((free / 1024)) MiB} after $2 min, below $1 GB"; return 1; }
    [ $((waited % 300)) -eq 0 ] && log "waiting for $1 GB of Windows commit (now ${free:+$((free / 1024)) MiB})"
    sleep 30
    waited=$((waited + 30))
  done
}

# run_budgeted NAME GB VRAM_GB CMD...: run_guarded in a GB-sized scope with a GB host-RAM
# cap, started only when Windows has GB + VRAM_GB + 6 GB of commit left. Device memory
# allocated from WSL is charged to Windows commit on this machine (measured 2026-12-01).
run_budgeted() {
  local name=$1 budget=$2 vram=$3
  shift 3
  wait_commit_free $((budget + vram + 6)) 30 || { log "not starting $name: commit headroom"; return 6; }
  JOB_SCOPE_BUDGET_GB=$budget JOB_RSS_LIMIT_OVERRIDE_KB=$((budget * 1024 * 1024)) run_guarded $name "$@"
}

# Wait for another job's device memory to drain before starting.
wait_idle_gpu() {  # MAX_SEC
  local waited=0
  while [ "$(gpu_used_mib)" -gt 1500 ] && [ $waited -lt $1 ]; do sleep 5; waited=$((waited + 5)); done
}

# run_guarded NAME CMD...: run CMD (cwd = PR tree) with a 1 Hz VRAM trace and the
# limits above; outputs land in $OUT/NAME (run.log, mem_trace.txt, peak files).
run_guarded() {
  local name=$1
  shift
  local dir=$OUT/$name
  mkdir -p $dir
  gpu_used_mib > $dir/mem_before.txt
  git -C $PR rev-parse HEAD > $dir/commit.txt
  printf '%q ' "$@" > $dir/cmd.txt
  echo >> $dir/cmd.txt
  # A caller may raise the host-RAM cap for one run (JOB_RSS_LIMIT_OVERRIDE_KB=... run_guarded ...).
  local limit_kb=${JOB_RSS_LIMIT_OVERRIDE_KB:-$JOB_RSS_LIMIT_KB}
  log "start $name (job RAM cap $((limit_kb / 1024)) MiB)"
  # The job runs in its own systemd scope so page cache counts against its budget too.
  local budget=${JOB_SCOPE_BUDGET_GB:-$SCOPE_BUDGET_GB}
  (cd $PR && export KIVI590_JOB=$name && exec systemd-run --scope --quiet --unit="kivi590-$name-$$"     -p MemoryHigh=$((budget - 2))G -p MemoryMax=${budget}G nice -n 19 ionice -c 3 "$@") > $dir/run.log 2>&1 &
  local pid=$! peak=0 peak_rss=0 peak_wsl=0 min_free=0 reason="" gpu graw rss wsl free= tick=0 start=$SECONDS
  local blind_gpu=0 blind_commit=0
  GUARD_JOB_NAME=$name GUARD_JOB_PID=$pid
  while kill -0 $pid 2>/dev/null; do
    graw=$(gpu_used_mib)
    if [ -z "$graw" ]; then blind_gpu=$((blind_gpu + 1)); else blind_gpu=0; fi
    gpu=$(as_int "$graw")
    rss=$(as_int "$(job_rss_kb $name $pid)")
    wsl=$(as_int "$(wsl_used_kb)")
    # With the 1 s sampler: every loop pass (about 1.3 s). Without it: every pass for the
    # first 90 passes, while the job allocates its caches, then every 15th pass.
    if [ -n "$COMMIT_SAMPLER_PID" ] || [ $tick -lt 90 ] || [ $((tick % 15)) -eq 0 ]; then
      free=$(commit_free_kib)
      if [ -z "$free" ]; then blind_commit=$((blind_commit + 1)); else blind_commit=0; fi
    fi
    tick=$((tick + 1))
    echo "$(date +%s) $gpu $((rss / 1024)) $((wsl / 1024)) ${free:+$((free / 1024))}" >> $dir/mem_trace.txt
    if [ -n "$free" ] && { [ $min_free -eq 0 ] || [ "$free" -lt $min_free ]; }; then min_free=$free; fi
    [ "${gpu:-0}" -gt $peak ] && peak=$gpu
    [ "$rss" -gt $peak_rss ] && peak_rss=$rss
    [ "$wsl" -gt $peak_wsl ] && peak_wsl=$wsl
    if [ "${gpu:-0}" -gt $VRAM_LIMIT_MIB ]; then reason="VRAM ${gpu} MiB > ${VRAM_LIMIT_MIB} MiB"; fi
    if [ "$rss" -gt $limit_kb ]; then reason="job RSS $((rss / 1024)) MiB > $((limit_kb / 1024)) MiB"; fi
    if [ "$wsl" -gt $WSL_USED_LIMIT_KB ]; then reason="WSL used $((wsl / 1024)) MiB > 34 GiB"; fi
    if [ -n "$free" ] && [ "$free" -lt $COMMIT_FREE_MIN_KIB ]; then reason="Windows commit left $((free / 1024)) MiB < 6 GB"; fi
    # Fail closed: a guard that cannot read its inputs stops the job.
    if [ $blind_gpu -ge 5 ]; then reason="no device-memory reading in 5 passes"; fi
    if [ $blind_commit -ge 3 ]; then reason="no Windows commit reading in 3 checks"; fi
    if [ -n "$reason" ]; then
      log "STOPPING $name: $reason"
      kill_job $name $pid
      echo "$reason" > $dir/STOPPED
      break
    fi
    sleep 1
  done
  wait $pid
  local rc=$?
  GUARD_JOB_NAME="" GUARD_JOB_PID=""
  echo $peak > $dir/peak_mem_mib.txt
  echo $((peak_rss / 1024)) > $dir/peak_job_rss_mib.txt
  echo $((peak_wsl / 1024)) > $dir/peak_wsl_used_mib.txt
  echo $((min_free / 1024)) > $dir/min_windows_commit_free_mib.txt
  log "end $name exit=$rc seconds=$((SECONDS - start)) peak_vram=${peak}MiB peak_job_rss=$((peak_rss / 1024))MiB peak_wsl_used=$((peak_wsl / 1024))MiB min_windows_commit_free=$((min_free / 1024))MiB"
  return $rc
}
