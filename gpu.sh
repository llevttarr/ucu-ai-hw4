#!/usr/bin/env bash
cd "$(dirname "$0")"
UNIT=hw4
LOG=runs/queue.log
mkdir -p runs

case "$1" in
    start)
        shift
        [ $# -gt 0 ] || { echo "usage: ./gpu.sh start <command ...>"; exit 1; }
        systemctl --user reset-failed $UNIT 2>/dev/null
        systemd-run --user --unit=$UNIT --same-dir \
            -p MemoryMax=${MEM:-5G} -p MemorySwapMax=0 -p OOMScoreAdjust=500 -p TimeoutStopSec=300 \
            -E PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -E PYTHONUNBUFFERED=1 -E LOG=$LOG \
            bash -c '"$@" >> $LOG 2>&1; echo "queue exited with $? at $(date)" >> $LOG' queue "$@"
        echo "started, follow with: ./gpu.sh log" ;;
    stop)
        systemctl --user stop $UNIT && echo "stopped" ;;
    status)
        systemctl --user status $UNIT --no-pager | head -n 6
        nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
        tail -n 5 $LOG ;;
    log)
        tail -n 30 -f $LOG ;;
    *)
        echo "usage: ./gpu.sh start <command ...> | stop | status | log" ;;
esac
