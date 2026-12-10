#!/usr/bin/env bash
# Watchdog for level_fix.sh + rerun_all_lv.sh (2026-12-10): kills a gz sim server that outlives
# every run timeout (hang at cleanup), and reports when nothing under runs/ has changed for an hour.
cd "$(dirname "$0")" || exit 1
LOG=watchdog.log
say() { echo "$(date +%T) $*" >> $LOG; }
say "watchdog start"
stale_said=0
while pgrep -f "[l]evel_fix.sh|[r]erun_all_lv.sh" > /dev/null; do
  for p in $(pgrep -f "[g]z sim -s"); do
    age=$(ps -o etimes= -p "$p" 2>/dev/null | tr -d ' ')
    if [[ -n $age && $age -gt 2700 ]]; then
      say "HUNG gz sim pid $p age ${age}s: $(ps -o args= -p "$p" | grep -o 'batch/[^ ]*\|runs/[a-z_]*_lv' | head -1) -> kill -9"
      kill -9 "$p"
    fi
  done
  if [[ -z $(find . -newermt '-60 minutes' -type f ! -name watchdog.log -print -quit) ]]; then
    [[ $stale_said == 0 ]] && say "STALL nothing under runs/ changed for 60 min"; stale_said=1
  else stale_said=0; fi
  sleep 60
done
say "chains finished"
