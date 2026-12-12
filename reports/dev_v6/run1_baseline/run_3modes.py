"""Đo 3 chế độ Text->Ảnh (cfg_v5_09, cfg_v5_01, model_only) trên bộ DEV handwritten (GT hybrid chính thức)."""
import sys, json, time, os
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUT = Path(__file__).resolve().parent
from app.engine_service import AppSearchService
from src.eval.metrics import is_item_relevant, load_gender_gt_policy, compute_retrieval_summary

svc = AppSearchService(index_dir="index/test_gallery", config_path="config.yaml")
policy = load_gender_gt_policy(); strict = set(policy["policies"]["hybrid"].get("strict_categories", []))
qs = json.load(open(ROOT / "eval" / "handwritten_queries.json", encoding="utf-8"))
idm = svc.id_map
# nạp bộ truy vấn held-out KHÔNG dùng ở đây (Luật C5) -> chỉ DEV
for q in qs:
    spec = q.get("spec") or {}
    q["_rel_total"] = sum(is_item_relevant(spec, m, "hybrid", strict) for m in idm)

for _ in range(20): svc.search_text_to_image("áo thun nam", "cfg_v5_09", 10)  # warmup
out = {"n_total": len(qs), "n_with_gt": sum(q["_rel_total"] > 0 for q in qs), "configs": {}}
for cfg in ["model_only", "cfg_v5_01", "cfg_v5_09", "cfg_v5_10"]:
    rows = []; lat = []
    for q in qs:
        spec = q.get("spec") or {}
        res, parsed, ms = svc.search_text_to_image(q["query"], cfg, 10); lat.append(ms)
        rel = [int(is_item_relevant(spec, r, "hybrid", strict)) for r in res]
        rows.append({"id": q["id"], "query": q["query"], "diac": q["has_diacritics"], "rel": rel,
                     "tot": q["_rel_total"], "parsed": parsed, "top3": [(r["articleType"], r["gender"], r["baseColour"]) for r in res[:3]]})
    def summ(sub):
        sub = [r for r in sub if r["tot"] > 0]
        if not sub: return {}
        s = compute_retrieval_summary([r["rel"] for r in sub], [r["tot"] for r in sub]); s["n"] = len(sub); return s
    out["configs"][cfg] = {"all": summ(rows), "diacritics": summ([r for r in rows if r["diac"]]),
                           "no_diacritics": summ([r for r in rows if not r["diac"]]),
                           "lat_p50": float(np.percentile(lat, 50)), "lat_p95": float(np.percentile(lat, 95)), "lat_p99": float(np.percentile(lat, 99)),
                           "rows": rows}
    print(cfg, out["configs"][cfg]["all"], "p95", round(out["configs"][cfg]["lat_p95"], 1), flush=True)
json.dump(out, open(OUT / "report_3modes.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
open(OUT / "DONE_3modes.txt", "w").write("done")
