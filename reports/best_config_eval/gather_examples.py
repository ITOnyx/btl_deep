"""Lấy ví dụ tính tay bằng số thật (vit-2) cho file giải thích cách tính các bảng. Ghi examples.json."""
import csv, json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); os.chdir(ROOT)
from run_best_config_official_eval import metrics, DEPTH, T2I_FILE, CIR_FILE  # noqa
from app.engine_service import AppSearchService  # noqa
from src.eval.metrics import compute_average_precision  # noqa

svc = AppSearchService(index_dir="index/test_gallery", config_path="config.yaml")
qs = json.load(open(T2I_FILE, encoding="utf-8"))["queries"]
pairs = json.load(open(CIR_FILE, encoding="utf-8"))["pairs"]
ex = {}


def detail(q_text, rel_ids, cfg="cfg_v5_11", res=None):
    if res is None:
        res, _, _ = svc.search_text_to_image(q_text, cfg, DEPTH)
    rel = set(rel_ids)
    flags = [int(r["item_id"] in rel) for r in res]
    hits, steps = 0, []
    for k, f in enumerate(flags, 1):
        if f:
            hits += 1
            steps.append({"hang": k, "so_dung_den_day": hits, "precision": round(hits / k, 4)})
    return {"query": q_text, "n_rel": len(rel), "top10": [{"hang": i + 1, "item": r["item_id"], "attr": f"{r['articleType']}/{r['gender']}/{r['baseColour']}",
                                                        "dung": flags[i]} for i, r in enumerate(res[:10])],
            "steps": steps, "sum_precision": round(sum(s["precision"] for s in steps), 4),
            "ap": round(compute_average_precision(flags, total_relevant=len(rel)), 4),
            "r1": int(any(flags[:1])), "r5": int(any(flags[:5])), "r10": int(any(flags[:10]))}


byq = {q["query"]: q for q in qs}
for name in ("áo thun nam màu xám mặc mùa hè", "giày màu be", "so mi trang nam mac thuong ngay"):
    q = byq.get(name) or next(q for q in qs if q["query"].startswith(name.split()[0]))
    ex.setdefault("t2i_examples", []).append(detail(q["query"], q["relevant_ids"]) | {"cluster": q.get("spec_cluster_id"), "dia": q.get("dia_class")})

# vector 0/1 Recall@1 của 151 câu + 5 lần bootstrap minh họa
r1 = []
for q in qs:
    res, _, _ = svc.search_text_to_image(q["query"], "cfg_v5_11", 10)
    r1.append(int(bool(res) and res[0]["item_id"] in set(q["relevant_ids"])))
r1 = np.array(r1)
rng = np.random.default_rng(42)
boots = []
for b in range(1000):
    idx = rng.integers(0, len(r1), len(r1))
    boots.append(r1[idx].mean())
    if b < 5:
        ex.setdefault("boot_demo", []).append({"lan": b + 1, "so_cau_dung": int(r1[idx].sum()), "r1": round(float(r1[idx].mean()), 4),
                                              "vi_du_chi_so_boc": idx[:12].tolist(), "so_cau_khong_duoc_boc": int(len(r1) - len(set(idx.tolist())))})
boots = np.sort(np.array(boots))
ex["boot"] = {"n": len(r1), "so_dung": int(r1.sum()), "r1": round(float(r1.mean()), 4), "p2_5": round(float(np.percentile(boots, 2.5)), 4),
              "p97_5": round(float(np.percentile(boots, 97.5)), 4), "min": round(float(boots.min()), 4), "max": round(float(boots.max()), 4),
              "hist": {f"{v:.4f}": int(c) for v, c in zip(*np.unique(np.round(boots, 4), return_counts=True))}}

# Ví dụ CIR
p = next(p for p in pairs if p["changed_attr"] == "baseColour")
res, parsed, _ = svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], "cir_v1_07", DEPTH, exclude_reference=True)
gt = set(p["gt_product_ids"]) - {p["ref_product_id"]}
flags = [int(r["item_id"] in gt) for r in res]
ex["cir_example"] = {"ref": p["ref_product_id"], "ref_attrs": p["ref_attrs"], "modifier": p["modifier_vi"], "target": p["target_attrs"], "n_gt": len(gt),
                     "top10": [{"hang": i + 1, "item": r["item_id"], "attr": f"{r['articleType']}/{r['gender']}/{r['baseColour']}", "dung": flags[i]} for i, r in enumerate(res[:10])],
                     "ap": round(compute_average_precision(flags, total_relevant=len(gt)), 4), "hits10": sum(flags[:10])}

# Ví dụ Ảnh→Ảnh
_smp = sorted(np.random.default_rng(42).choice(len(svc.id_map), 200, replace=False).tolist())
m = next(svc.id_map[j] for j in _smp[3:] if sum(1 for x in svc.id_map if x["item_id"] != svc.id_map[j]["item_id"] and x["articleType"] == svc.id_map[j]["articleType"] and x["gender"] == svc.id_map[j]["gender"] and x["baseColour"] == svc.id_map[j]["baseColour"]) >= 3)
gt = [x["item_id"] for x in svc.id_map if x["item_id"] != m["item_id"] and x["articleType"] == m["articleType"] and x["gender"] == m["gender"] and x["baseColour"] == m["baseColour"]]
res, _ = svc.search_image_to_image(Image.open(ROOT / m["path"].replace("\\", "/")).convert("RGB"), DEPTH)
ids = [r["item_id"] for r in res if r["item_id"] != m["item_id"]]
flags = [int(i in set(gt)) for i in ids]
ex["i2i_example"] = {"item": m["item_id"], "attr": f"{m['articleType']}/{m['gender']}/{m['baseColour']}", "n_gt": len(gt), "self_rank1": res[0]["item_id"] == m["item_id"],
                     "top10": [{"hang": i + 1, "item": ids[i], "attr": f"{svc.id_map[svc.item_id_to_idx[ids[i]]]['articleType']}/{svc.id_map[svc.item_id_to_idx[ids[i]]]['gender']}/{svc.id_map[svc.item_id_to_idx[ids[i]]]['baseColour']}", "dung": flags[i]} for i in range(10)],
                     "ap": round(compute_average_precision(flags, total_relevant=len(gt)), 4)}

# Độ trễ: 25 truy vấn T2I thật (sau 20 lần khởi động)
for _ in range(20):
    svc.search_text_to_image("áo thun nam", "cfg_v5_11", 10)
lat = [round(svc.search_text_to_image(q["query"], "cfg_v5_11", 10)[2], 2) for q in qs[:25]]
ex["latency_demo"] = {"values": lat, "sorted": sorted(lat), "p50": round(float(np.percentile(lat, 50)), 2), "p95": round(float(np.percentile(lat, 95)), 2),
                      "p99": round(float(np.percentile(lat, 99)), 2)}

# Ví dụ crawl (mAP@10) lấy từ per_query.csv của lần chạy vit-2
rows = [r for r in csv.DictReader(open(ROOT / "reports/crawl_v2_eval/vit2/per_query.csv", encoding="utf-8-sig")) if r["stream"] == "t2i" and r["config"] == "cfg_v5_11"]
ex["crawl_rows"] = [rows[i] for i in (0, 1, 5)]
json.dump(ex, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ok", ex["boot"], ex["latency_demo"]["p50"], ex["latency_demo"]["p95"])
for e in ex["t2i_examples"]:
    print(e["query"], e["n_rel"], e["ap"], e["steps"][:4])
print("cir", ex["cir_example"]["modifier"], ex["cir_example"]["n_gt"], ex["cir_example"]["ap"])
print("i2i", ex["i2i_example"]["attr"], ex["i2i_example"]["n_gt"], ex["i2i_example"]["ap"])
