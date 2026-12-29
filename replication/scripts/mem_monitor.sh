#!/bin/bash
# Every 30 s: memory footprint (includes Metal buffers) of the trainer and the response server, free memory, swap.
cd "$(dirname "$0")/.." || exit 1
while true; do
  T=$(pgrep -f "^/.*/python[0-9.]* .*scripts/train_cp.py" | tail -1); S=$(pgrep -f "(mlx_lm server|mlx_server_capped.py) --model mlx-community/Qwen3-1.7B-bf16" | tail -1)
  ft() { [ -n "$1" ] && footprint -p "$1" 2>/dev/null | awk '/Footprint:/{for(i=1;i<=NF;i++) if($i=="Footprint:") {print $(i+1)$(i+2); exit}}'; }
  echo "$(date '+%F %T') trainer=$(ft $T) server=$(ft $S) free=$(memory_pressure | awk '/free percentage/{print $5}') swap_used=$(sysctl -n vm.swapusage | awk '{print $6}')" >> logs/mem_monitor.log
  sleep 30
done
