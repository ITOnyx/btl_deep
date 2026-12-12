"""Đếm độ dài token SigLIP2 (tokenizer Gemma, chữ thường) cho caption A/B/C/B_vis của 300 ảnh bộ crawl mới.

Chạy bằng .venv_siglip2:
    .venv_siglip2/Scripts/python.exe scripts/caption_tok_siglip2.py
"""
import csv
import json
import statistics as st
from pathlib import Path

import yaml
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reports/crawl_v3/caption_ab/per_item.csv"
OUT = ROOT / "reports/hoan_thien/data/caption_tok_siglip2.json"

cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
model_name = cfg["checkpoint"]["model_name"]
max_len = int(cfg["checkpoint"]["max_text_length"])
lower = bool(cfg["checkpoint"].get("text_lowercase", True))

tok = AutoTokenizer.from_pretrained(model_name)
rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))

result = {"source": str(SRC.relative_to(ROOT)), "tokenizer": model_name,
          "tokenizer_class": type(tok).__name__, "lowercase": lower,
          "max_text_length": max_len, "n": len(rows), "configs": {}}
for c in ("A", "B", "C", "B_vis"):
    lens = []
    for r in rows:
        text = r[f"cap_{c}"]
        lens.append(len(tok(text.lower() if lower else text)["input_ids"]))
    result["configs"][c] = {
        "median": st.median(lens), "mean": round(st.mean(lens), 2), "max": max(lens),
        f"over_{max_len}": sum(x > max_len for x in lens) / len(lens),
        "over_128": sum(x > 128 for x in lens) / len(lens),
    }
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result["configs"], ensure_ascii=False))
