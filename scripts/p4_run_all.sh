#!/usr/bin/env bash
# Pha 4 — chạy mọi bước còn lại theo thứ tự; bước/hạng mục đã xong tự bỏ qua, nên bị dừng giữa chừng thì
# chỉ cần chạy lại script này (không làm lại phần đã xong).
#   bash scripts/p4_run_all.sh > reports/hoan_thien/logs/p4_run_all.log 2>&1
# B0/B1: .venv_siglip2 ; B2/B3: Python hệ thống (transformers 4.46) — theo parity Pha 4.2.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8
V=.venv_siglip2/Scripts/python.exe
SP=/c/Users/nguye/AppData/Local/Programs/Python/Python312/python.exe
py_for() { case "$1" in B0|B1) echo "$V";; *) echo "$SP";; esac; }
step() { echo "=== STEP $* ($(date '+%H:%M:%S'))"; }

for c in B0 B1 B2 B3; do
  for d in fashioniq fashion200k; do
    step build "$c" "$d"; "$(py_for "$c")" scripts/p4_build_bench_index.py --code "$c" --dataset "$d"
  done
done
step sanity; "$V" scripts/p4_sanity_recheck.py
for c in B1 B0 B2 B3; do
  for d in fashioniq fashion200k; do
    step eval "$c" "$d"; "$(py_for "$c")" scripts/p4_eval_bench.py --code "$c" --dataset "$d"
  done
done
step bootstrap; "$V" scripts/p4_bootstrap.py
step tables; "$V" scripts/p4_tables.py > /dev/null
step examples; "$V" scripts/p4_examples.py
step latency; "$V" scripts/p4_latency.py
echo "=== P4_ALL_DONE ($(date '+%H:%M:%S'))"
