#!/usr/bin/env bash
# Run a command holding one of GPU_SLOTS (default 3; was 2 until 2026-12-16 16:20) GPU slots, waiting for a free one. The workstation has one 12 GB
# GPU and ~7-8 GB of free RAM with swap full: more than two simulation processes at once ran out of memory, and at
# times CUDA's initialisation fails outright (cuInit error 3, "CUDA driver initialization failed") while the RAM is
# this tight (2026-12-16). So, holding a slot, it first waits until a bare cuInit succeeds (retrying every 20 s, up to
# GPU_WAIT_MIN minutes, default 90) and >= GPU_MIN_AVAIL_GB (default 4) GB of RAM is available, and only then runs
# the command. (The GPU itself has room: a 256-1024-world job uses 1.3-4 GB of its 12 GB; host RAM is the limit.) Every GPU job of the PCIA work goes through this.
#   scripts/gpu_slot.sh ./run_usb.sh python scripts/pcia_usb_online.py ...
SLOTS=${GPU_SLOTS:-3}
MIN_AVAIL_GB=${GPU_MIN_AVAIL_GB:-4}
WAIT_MIN=${GPU_WAIT_MIN:-90}
mem_ok() { (( $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) >= MIN_AVAIL_GB )); }
cuda_ok() { python3 -c "import ctypes, sys; sys.exit(ctypes.CDLL('libcuda.so.1').cuInit(0) != 0)" 2>/dev/null; }
while true; do
  for i in $(seq 0 $((SLOTS - 1))); do
    exec 9>"/tmp/pcia_gpu_slot_$i.lock"
    if flock -n 9; then
      t0=$(date +%s)
      until mem_ok && cuda_ok; do
        if (( $(date +%s) - t0 > WAIT_MIN * 60 )); then echo "[gpu_slot] CUDA did not initialise for $WAIT_MIN min" >&2; exit 97; fi
        echo "[gpu_slot] slot $i: waiting for RAM (>= ${MIN_AVAIL_GB} GB available) and a working cuInit, retrying in 20 s" >&2
        sleep 20
      done
      echo "[gpu_slot] slot $i: $*" >&2
      "$@"
      exit $?
    fi
  done
  sleep 15
done
