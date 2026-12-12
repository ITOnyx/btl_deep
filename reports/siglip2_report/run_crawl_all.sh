#!/bin/bash
cd "/d/Kì 7/Hoc_sau_ver4"
export PYTHONIOENCODING=utf-8
PY=".venv_siglip2/Scripts/python.exe -X utf8"
W="C:/Users/nguye/AppData/Local/Temp/claude/750513e404a59c9c/e0fb9132-6681-41e1-8555-d179e9df1030/scratchpad/eval_with_config.py"
echo "== siglip2 crawl_v2 (+latency)"; EVAL_NAME=crawl_v2 LATENCY=1 $PY scripts/run_report_eval_crawl.py || exit 1
echo "== siglip2 crawl_v3"; EVAL_NAME=crawl_v3 $PY scripts/run_report_eval_crawl.py || exit 1
echo "== siglip2 crawl_all (câu crawl_v2)"; EVAL_NAME=crawl_v2 INDEX_DIR=index/crawl_all_gallery OUT_FILE=reports/siglip2_report/crawl_all.json $PY scripts/run_report_eval_crawl.py || exit 1
echo "== vit2 crawl_v2"; EVAL_NAME=crawl_v2 INDEX_DIR=index/_backup_vit2/crawl_v2_gallery OUT_FILE=reports/siglip2_report/vit2_crawl_v2.json $PY "$W" config.yaml.bak_vit2 scripts/run_report_eval_crawl.py || exit 1
echo "ALL DONE"
