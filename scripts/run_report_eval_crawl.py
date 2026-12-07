"""
Đo toàn bộ số liệu báo cáo trên một bộ crawl NGOÀI dataset huấn luyện (crawl_v2 / crawl_v3), cho checkpoint trong config.yaml.
Cách chấm giống scripts/run_crawl_v2_eval.py (K = 10, AP@10 chia cho min(số liên quan, 10), giới tính theo chính sách hybrid),
bổ sung: Recall@5, khoảng tin cậy bootstrap (1.000 lần, seed 42), lát cắt truy vấn, baseline CIR chỉ dùng ảnh tham chiếu,
Ảnh→Ảnh (200 ảnh có nhãn màu, seed 42; nhãn đúng = sản phẩm khác cùng loại + giới tính + màu) và độ trễ chuẩn
(20 truy vấn khởi động, 3 lượt toàn bộ truy vấn, top_k = 10).
Biến môi trường:
  EVAL_NAME  crawl_v2 | crawl_v3 (bộ truy vấn eval/<EVAL_NAME>_*, đã khóa SHA-256)
  INDEX_DIR  mặc định index/<EVAL_NAME>_gallery (có thể trỏ sang gallery lớn hơn chứa gallery gốc)
  OUT_FILE   mặc định reports/siglip2_report/<EVAL_NAME>.json
  LATENCY=1  đo thêm độ trễ chuẩn
"""
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.engine_service import AppSearchService  # noqa: E402
from src.eval.metrics import bootstrap_ci_diff, compute_average_precision, is_item_relevant, load_gender_gt_policy  # noqa: E402
from src.serve.taxonomy import get_taxonomy  # noqa: E402

NAME = os.environ.get("EVAL_NAME", "crawl_v2")
INDEX_DIR = os.environ.get("INDEX_DIR", f"index/{NAME}_gallery")
OUT_FILE = ROOT / os.environ.get("OUT_FILE", f"reports/siglip2_report/{NAME}.json")
LATENCY = os.environ.get("LATENCY") == "1"
K, N_BOOT, SEED = 10, 1000, 42
T2I_CFGS = ("model_only", "cfg_v5_09", "cfg_v5_11")
CIR_CFGS = ("cir_v1_01", "cir_v1_05", "cir_v1_08")


def verify_frozen():
    for line in (ROOT / "eval" / f"{NAME}_eval_set.sha256").read_text(encoding="utf-8").splitlines():
        digest, fname = line.split()
        if hashlib.sha256((ROOT / "eval" / fname).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{fname} đã bị sửa sau khi đóng băng — dừng.")


def ci(vals):
    rng = np.random.default_rng(SEED)
    a = np.asarray(vals, dtype=float)
    b = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(N_BOOT)]
    return [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]


def summ(rows):
    out = {}
    for k in ("r1", "r5", "r10", "ap10", "type_p10", "gender_p10", "colour_p10", "dom_err10"):
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = {"mean": round(float(np.mean(v)), 4), "ci95": ci(v)}
    out["n"] = len(rows)
    return out


def pct(lat):
    return {p: round(float(np.percentile(lat, q)), 2) for p, q in (("p50", 50), ("p95", 95), ("p99", 99))}


def diff(a, b, keys=("r10", "ap10", "dom_err10")):
    return {k: {kk: round(float(vv), 4) for kk, vv in bootstrap_ci_diff([r[k] for r in a], [r[k] for r in b]).items()}
            for k in keys}


def main():
    verify_frozen()
    t2i = json.load(open(ROOT / "eval" / f"{NAME}_t2i_queries.json", encoding="utf-8"))["queries"]
    pairs = json.load(open(ROOT / "eval" / f"{NAME}_cir_pairs.json", encoding="utf-8"))["pairs"]
    policy = load_gender_gt_policy(ROOT / "eval" / "gender_gt_policy.json")
    strict = set(policy["policies"]["hybrid"].get("strict_categories", []))
    svc = AppSearchService(index_dir=INDEX_DIR)
    id_map = svc.id_map

    def score(results, spec, exclude_id=None):
        rel = [int(is_item_relevant(spec, r, "hybrid", strict)) for r in results[:K]]
        tot = sum(is_item_relevant(spec, m, "hybrid", strict) for m in id_map if m["item_id"] != exclude_id)
        t_dom = get_taxonomy({"articleType": spec["articleType"][0]})[0]
        top = results[:K] or [{}]
        o = {"r1": float(any(rel[:1])), "r5": float(any(rel[:5])), "r10": float(any(rel[:10])),
             "ap10": compute_average_precision(rel, total_relevant=min(tot, K)) if tot else 0.0,
             "type_p10": float(np.mean([r.get("articleType") in spec["articleType"] for r in top])),
             "dom_err10": float(np.mean([r.get("domain") != t_dom for r in top]))}
        if spec.get("gender"):
            o["gender_p10"] = float(np.mean([r.get("gender") in (spec["gender"], "Unisex") for r in top]))
        if spec.get("baseColour"):
            o["colour_p10"] = float(np.mean([r.get("baseColour") in spec["baseColour"] for r in top]))
        return o

    out = {"eval_name": NAME, "index_dir": INDEX_DIR, "checkpoint_hash": svc.manifest.get("checkpoint_hash"),
           "n_gallery": len(id_map), "k": K, "t2i": {}, "t2i_slices": {}, "cir": {}, "diff": {}, "per_query": {}}
    per = {}
    for _ in range(5):
        svc.search_text_to_image("áo thun nam", "cfg_v5_11", K)
    for cfg in T2I_CFGS:
        rows, lat = [], []
        for q in t2i:
            res, _, ms = svc.search_text_to_image(q["query"], cfg, K)
            rows.append(score(res, q["spec"]) | {"id": q["id"], "kind": q["kind"], "unacc": not q["has_diacritics"],
                                                 "gender": q["spec"].get("gender"), "colour": bool(q["spec"].get("baseColour"))})
            lat.append(ms)
        per[cfg] = rows
        out["t2i"][cfg] = summ(rows) | {"latency_ms": pct(lat)}
        sl = {"template": lambda r: r["kind"] == "template", "title": lambda r: r["kind"] == "title",
              "co_dau": lambda r: not r["unacc"], "khong_dau": lambda r: r["unacc"],
              "has_colour": lambda r: r["colour"], "no_colour": lambda r: not r["colour"],
              "men": lambda r: r["gender"] == "Men", "women": lambda r: r["gender"] == "Women",
              "other_gender": lambda r: r["gender"] not in ("Men", "Women")}
        out["t2i_slices"][cfg] = {k: summ([r for r in rows if f(r)]) for k, f in sl.items()}
        print(cfg, {k: out["t2i"][cfg][k]["mean"] for k in ("r1", "r5", "r10", "ap10", "dom_err10")}, flush=True)
    out["diff"]["cfg_v5_11_minus_model_only"] = diff(per["model_only"], per["cfg_v5_11"])
    out["diff"]["cfg_v5_11_minus_cfg_v5_09"] = diff(per["cfg_v5_09"], per["cfg_v5_11"])
    for kind in ("template", "title"):
        a = [r for r in per["model_only"] if r["kind"] == kind]
        b = [r for r in per["cfg_v5_11"] if r["kind"] == kind]
        out["diff"][f"cfg_v5_11_minus_model_only_{kind}"] = diff(a, b, ("r10", "ap10"))

    # CIR
    def spec_of(p):
        t = p["target_attrs"]
        return {"articleType": [t["articleType"]], "gender": t["gender"], "baseColour": [t["baseColour"]]}
    E = np.asarray(svc.embeddings, dtype=np.float32)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    pos = {str(m["item_id"]): i for i, m in enumerate(id_map)}
    rows = []
    for p in pairs:
        ref = str(p["ref_product_id"])
        order = np.argsort(-(E @ E[pos[ref]]))[:K + 1]
        res = [id_map[i] for i in order if str(id_map[i]["item_id"]) != ref][:K]
        rows.append(score(res, spec_of(p), exclude_id=p["ref_product_id"]) | {"id": p["id"], "kind": p["changed_attr"]})
    per["cir_i2i_baseline"] = rows
    for cfg in CIR_CFGS:
        rows, lat = [], []
        for p in pairs:
            res, _, ms = svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], cfg, K, exclude_reference=True)
            rows.append(score(res, spec_of(p), exclude_id=p["ref_product_id"]) | {"id": p["id"], "kind": p["changed_attr"]})
            lat.append(ms)
        per[cfg] = rows
    for cfg in ("cir_i2i_baseline",) + CIR_CFGS:
        rows = per[cfg]
        out["cir"][cfg] = summ(rows) | {f"slice_{k}": summ([r for r in rows if r["kind"] == k]) for k in ("baseColour", "gender")}
        print(cfg, {k: out["cir"][cfg][k]["mean"] for k in ("r1", "r5", "r10", "ap10")}, flush=True)
    out["diff"]["cir_v1_08_minus_i2i_baseline"] = diff(per["cir_i2i_baseline"], per["cir_v1_08"])
    out["diff"]["cir_v1_08_minus_cir_v1_01"] = diff(per["cir_v1_01"], per["cir_v1_08"])
    out["diff"]["cir_v1_08_minus_cir_v1_05"] = diff(per["cir_v1_05"], per["cir_v1_08"])

    # Ảnh→Ảnh
    rng = np.random.default_rng(SEED)
    labelled = [i for i, m in enumerate(id_map) if m.get("baseColour") and m.get("gender") and m.get("articleType")]
    sample = sorted(rng.choice(labelled, size=200, replace=False).tolist())
    rows = []
    for j in sample:
        m = id_map[j]
        gt = {x["item_id"] for x in id_map if x["item_id"] != m["item_id"] and x["articleType"] == m["articleType"]
              and x["gender"] == m["gender"] and x["baseColour"] == m["baseColour"]}
        if not gt:
            continue
        res, _ = svc.search_image_to_image(Image.open(ROOT / m["path"]).convert("RGB"), K + 1)
        ids = [r["item_id"] for r in res if r["item_id"] != m["item_id"]][:K]
        rel = [int(i in gt) for i in ids]
        rows.append({"r1": float(any(rel[:1])), "r5": float(any(rel[:5])), "r10": float(any(rel[:10])),
                     "ap10": compute_average_precision(rel, total_relevant=min(len(gt), K)), "id": m["item_id"]})
    per["i2i"] = rows
    out["i2i"] = summ(rows) | {"n_sampled": len(sample)}
    print("i2i", {k: out["i2i"][k]["mean"] for k in ("r1", "r5", "r10", "ap10")}, out["i2i"]["n"], flush=True)

    if LATENCY:
        lat = defaultdict(list)
        imgs = [ROOT / id_map[j]["path"] for j in sample]
        for _ in range(20):
            svc.search_text_to_image("áo thun nam màu trắng", "cfg_v5_11", K)
        for p in pairs[:20]:
            svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], "cir_v1_08", K, exclude_reference=True)
        for path in imgs[:20]:
            svc.search_image_to_image(Image.open(path).convert("RGB"), K)
        for _ in range(3):
            for q in t2i:
                lat["t2i"].append(svc.search_text_to_image(q["query"], "cfg_v5_11", K)[-1])
            for p in pairs:
                lat["cir_catalog"].append(svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], "cir_v1_08", K,
                                                                 exclude_reference=True)[-1])
                img = Image.open(ROOT / id_map[pos[str(p["ref_product_id"])]]["path"]).convert("RGB")
                lat["cir_upload"].append(svc.search_cir_upload(img, p["modifier_vi"], "cir_v1_08", K)[-1])
            for path in imgs:
                lat["i2i_ram"].append(svc.search_image_to_image(Image.open(path).convert("RGB"), K)[-1])
                lat["i2i_disk"].append(svc.search_image_to_image(path, K)[-1])
        out["latency"] = {k: pct(v) | {"n": len(v)} for k, v in lat.items()}
        print("latency", out["latency"], flush=True)

    out["per_query"] = {k: [{kk: r[kk] for kk in ("id", "r1", "r10", "ap10") if kk in r} for r in v] for k, v in per.items()}
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("Xong ->", OUT_FILE, flush=True)


if __name__ == "__main__":
    main()
