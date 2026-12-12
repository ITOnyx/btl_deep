"""Kiểm tra cuối (DEV SET): T2I (cfg_v5_10 vs cfg_v5_11 trên handwritten/test_gallery), CIR (cir_v1_05/06/07 trên cir_eval_val/val_gallery), I2I + độ trễ.
Không dùng held-out v2 / cir_eval_test."""
import sys, json, os
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
OUT = Path(__file__).resolve().parent
from app.engine_service import AppSearchService
from src.eval.metrics import is_item_relevant, load_gender_gt_policy, compute_retrieval_summary
from PIL import Image

policy = load_gender_gt_policy(); strict = set(policy["policies"]["hybrid"].get("strict_categories", []))
out = {}
svc = AppSearchService(index_dir="index/test_gallery", config_path="config.yaml")
qs = json.load(open(ROOT / "eval" / "handwritten_queries.json", encoding="utf-8"))
for q in qs: q["_tot"] = sum(is_item_relevant(q.get("spec") or {}, m, "hybrid", strict) for m in svc.id_map)
for _ in range(10): svc.search_text_to_image("áo thun nam", "cfg_v5_11", 10)
for cfg in ["model_only", "cfg_v5_09", "cfg_v5_10", "cfg_v5_11"]:
    rels, tots, lat = [], [], []
    for q in qs:
        if q["_tot"] == 0: continue
        res, _, ms = svc.search_text_to_image(q["query"], cfg, 10); lat.append(ms)
        rels.append([int(is_item_relevant(q["spec"], r, "hybrid", strict)) for r in res]); tots.append(q["_tot"])
    s = compute_retrieval_summary(rels, tots); s.update(p95_ms=float(np.percentile(lat, 95)), n=len(rels))
    out["t2i_" + cfg] = s; print("T2I", cfg, s, flush=True)

# CIR + I2I trên val_gallery (DEV; ảnh đã thấy khi train -> chỉ so sánh tương đối)
sv = AppSearchService(index_dir="index/val_gallery", config_path="config.yaml")
pairs = json.load(open(ROOT / "eval" / "cir_eval_val.json", encoding="utf-8"))["pairs"]
for cfg in ["cir_v1_01", "cir_v1_05", "cir_v1_06", "cir_v1_07"]:
    hit, rec, lat = [], [], []
    for p in pairs:
        res, _, ms = sv.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], cfg, 10); lat.append(ms)
        ids = [str(r["item_id"]) for r in res if str(r["item_id"]) != str(p["ref_product_id"])][:10]
        gt = set(map(str, p["gt_product_ids"])); h = len(set(ids) & gt)
        hit.append(h > 0); rec.append(h / min(10, len(gt)))
    out["cir_" + cfg] = dict(hit10=float(np.mean(hit)), recall10_capped=float(np.mean(rec)), p95_ms=float(np.percentile(lat, 95)))
    print("CIR", cfg, out["cir_" + cfg], flush=True)
json.dump(out, open(OUT / "report_final.json", "w", encoding="utf-8"), indent=1)
open(OUT / "DONE.txt", "w").write("done")
