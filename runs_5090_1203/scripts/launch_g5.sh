#!/usr/bin/env bash
# Start g5.sh STAGE detached from the calling wsl.exe session and print its PID.
STAGE=${1:-all}
OUT=/root/kivi590/runs_5090_1203
mkdir -p $OUT
if pgrep -f "kivi590_scripts/g5.sh" > /dev/null; then
  echo "g5.sh already running: $(pgrep -af 'kivi590_scripts/g5.sh')"
  exit 1
fi
cd /root/kivi590
setsid nohup bash /mnt/d/ANT/kivi590_scripts/g5.sh "$STAGE" > $OUT/g5_console_$STAGE.log 2>&1 < /dev/null &
echo "g5.sh $STAGE started as PID $! at $(date '+%F %T')"
