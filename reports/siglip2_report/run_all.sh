#!/bin/bash
# Chạy toàn bộ đánh giá SigLIP2 cho báo cáo (02/12/2026)
cd "/d/Kì 7/Hoc_sau_ver4"
export PYTHONIOENCODING=utf-8
PY=".venv_siglip2/Scripts/python.exe -X utf8"
$PY scripts/rebuild_indexes_for_checkpoint.py --backup-tag vit2 --batch 32 merged_test_gallery || exit 1
sha256sum -c reports/siglip2_idmap_before.txt || exit 1
W="C:/Users/nguye/AppData/Local/Temp/claude/750513e404a59c9c/e0fb9132-6681-41e1-8555-d179e9df1030/scratchpad/eval_with_config.py"
echo "== vit2 test_gallery (per-query)"; INDEX_DIR=index/_backup_vit2/test_gallery OUT_FILE=reports/siglip2_report/vit2_check_test_gallery.json $PY "$W" config.yaml.bak_vit2 scripts/run_report_eval_test_gallery.py || exit 1
echo "== test_gallery"; $PY scripts/run_report_eval_test_gallery.py || exit 1
echo "== latency"; CIR_CONFIG=cir_v1_08 OUT_NAME=latency_siglip2.json $PY scripts/run_latency_best_config.py || exit 1
echo "== crawl_v2"; EVAL_NAME=crawl_v2 RUN_TAG=siglip2 $PY scripts/run_crawl_v2_eval.py || exit 1
echo "== crawl_v3"; EVAL_NAME=crawl_v3 RUN_TAG=siglip2 CRAWL_V3_SECOND_RUN=siglip2_2026-12-02 $PY scripts/run_crawl_v2_eval.py || exit 1
echo "== merged"; $PY reports/siglip2_report/run_merged_siglip2.py || exit 1
echo "ALL DONE"
