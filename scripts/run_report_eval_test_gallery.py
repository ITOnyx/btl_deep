"""
Đo lại toàn bộ số liệu của báo cáo trên test_gallery (1.290 sản phẩm) cho checkpoint đang khai báo trong config.yaml,
theo đúng cách đo của run_best_config_official_eval.py (DEPTH = 100, AP chia cho tổng số liên quan, bootstrap 1.000 lần, seed 42).
Bộ đánh giá đã khóa: eval/test_queries_heldout_v2.json (151 câu), eval/cir_eval_test.json (120 cặp).
  - Text→Ảnh: model_only, cfg_v5_09, cfg_v5_11 (+ lát cắt có dấu / không dấu)
  - CIR (loại ảnh tham chiếu): cir_i2i_baseline (cosine vét cạn với vector ảnh tham chiếu, bỏ câu sửa),
    cir_v1_01, cir_v1_05, cir_v1_08 (+ lát cắt đổi màu / đổi giới tính, độ trễ catalog và upload)
  - Ảnh→Ảnh: 200 ảnh ngẫu nhiên (seed 42), nhãn đúng = sản phẩm khác cùng loại + giới tính + màu
Biến môi trường:
  INDEX_DIR (mặc định index/test_gallery), OUT_FILE (mặc định reports/siglip2_report/test_gallery.json).
Kiểm chứng cách đo: chạy với checkpoint vit-2 (config.yaml.bak_vit2 + index/_backup_vit2/test_gallery) phải ra đúng
số đã công bố trong reports/best_config_eval/baselines_vit2_v08.json và report_numbers_vit2.json.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_best_config_official_eval as B  # noqa: E402
from app.engine_service import AppSearchService  # noqa: E402
from src.eval.metrics import bootstrap_ci_diff  # noqa: E402

INDEX_DIR = os.environ.get("INDEX_DIR", "index/test_gallery")
OUT_FILE = ROOT / os.environ.get("OUT_FILE", "reports/siglip2_report/test_gallery.json")
T2I_CFGS = ("model_only", "cfg_v5_09", "cfg_v5_11")
CIR_CFGS = ("cir_v1_01", "cir_v1_05", "cir_v1_08")


def _spec(q):
    at, g, c = q["spec_cluster_id"].split("__")
    return {"gender": None if g in ("None", "") else g, "baseColour": c or None}


# Lát cắt như report_numbers_vit2.json (Hình 6.2): 85/66 dấu, 93/58 màu, 71 ngoài lexicon, 136 slot mỏng, 52/49/50 giới
SLICES = (
    ("co_dau", lambda r, q: r["dia"] == "full"),
    ("khong_dau", lambda r, q: r["dia"] != "full"),
    ("has_colour", lambda r, q: _spec(q)["baseColour"] is not None),
    ("no_colour", lambda r, q: _spec(q)["baseColour"] is None),
    ("out_of_lexicon", lambda r, q: bool(q.get("out_of_lexicon"))),
    ("thin", lambda r, q: bool(q.get("is_thin_slot"))),
    ("non_thin", lambda r, q: not q.get("is_thin_slot")),
    ("men", lambda r, q: _spec(q)["gender"] == "Men"),
    ("women", lambda r, q: _spec(q)["gender"] == "Women"),
    ("other_gender", lambda r, q: _spec(q)["gender"] not in ("Men", "Women")),
)


def pct(lat):
    return {p: round(float(np.percentile(lat, q)), 2) for p, q in (("p50", 50), ("p95", 95), ("p99", 99))}


def diff(a, b):
    return {k: {kk: round(float(vv), 4) for kk, vv in bootstrap_ci_diff([r[k] for r in a], [r[k] for r in b]).items()}
            for k in ("r10", "ap")}


def main() -> None:
    B.check_sha(B.T2I_FILE, ROOT / "eval" / "test_queries_heldout_v2.json.sha256")
    B.check_sha(B.CIR_FILE, ROOT / "eval" / "cir_eval_test.sha256")
    queries = json.load(open(B.T2I_FILE, encoding="utf-8"))["queries"]
    pairs = json.load(open(B.CIR_FILE, encoding="utf-8"))["pairs"]
    svc = AppSearchService(index_dir=INDEX_DIR)
    out = {"index_dir": INDEX_DIR, "checkpoint_hash": svc.manifest.get("checkpoint_hash"), "n_gallery": len(svc.id_map),
           "depth": B.DEPTH, "t2i": {}, "t2i_slices": {}, "cir": {}, "diff": {}}
    per = {}

    for cfg in T2I_CFGS:
        for _ in range(20):
            svc.search_text_to_image("áo thun nam màu trắng", cfg, 10)
        rows, lat = [], []
        for q in queries:
            res, _, ms = svc.search_text_to_image(q["query"], cfg, B.DEPTH)
            m = B.metrics([r["item_id"] for r in res], q["relevant_ids"])
            m["dia"] = q.get("dia_class")
            rows.append(m)
            lat.append(ms)
        per[cfg] = rows
        out["t2i"][cfg] = B.summarize(rows, lat)
        out["t2i_slices"][cfg] = {name: B.summarize([r for r, q in zip(rows, queries) if pred(r, q)], None)
                                  for name, pred in SLICES}
        print(cfg, {k: out["t2i"][cfg][k]["mean"] for k in ("r1", "r5", "r10", "ap")}, flush=True)
    out["diff"]["cfg_v5_11_minus_model_only"] = diff(per["model_only"], per["cfg_v5_11"])
    out["diff"]["cfg_v5_11_minus_cfg_v5_09"] = diff(per["cfg_v5_09"], per["cfg_v5_11"])

    # CIR baseline chỉ dùng ảnh tham chiếu: cosine vét cạn, bỏ chính ảnh tham chiếu
    E = np.asarray(svc.embeddings, dtype=np.float32)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    pos = {str(m["item_id"]): i for i, m in enumerate(svc.id_map)}
    rows = []
    for p in pairs:
        ref = str(p["ref_product_id"])
        s_ = E @ E[pos[ref]]
        ids = [str(svc.id_map[i]["item_id"]) for i in np.argsort(-s_)[:B.DEPTH + 1]]
        ids = [i for i in ids if i != ref][:B.DEPTH]
        rows.append(B.metrics(ids, [str(g) for g in p["gt_product_ids"]], exclude=ref) | {"kind": p["changed_attr"]})
    per["cir_i2i_baseline"] = rows
    out["cir"]["cir_i2i_baseline"] = B.summarize(rows, None)
    for kind in ("baseColour", "gender"):
        out["cir"]["cir_i2i_baseline"][f"slice_{kind}"] = B.summarize([r for r in rows if r["kind"] == kind], None)

    for cfg in CIR_CFGS:
        for p in pairs[:20]:
            svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], cfg, 10, exclude_reference=True)
        rows, lat, lat_up = [], [], []
        for p in pairs:
            res, _, ms = svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], cfg, B.DEPTH, exclude_reference=True)
            ids = [r["item_id"] for r in res if r["item_id"] != p["ref_product_id"]]
            rows.append(B.metrics(ids, p["gt_product_ids"], exclude=p["ref_product_id"]) | {"kind": p["changed_attr"]})
            lat.append(ms)
            img = Image.open(ROOT / p["ref_image_path"].replace("\\", "/")).convert("RGB")
            lat_up.append(svc.search_cir_upload(img, p["modifier_vi"], cfg, 10)[-1])
        per[cfg] = rows
        s = B.summarize(rows, lat)
        s["latency_upload_ms"] = pct(lat_up)
        for kind in ("baseColour", "gender"):
            s[f"slice_{kind}"] = B.summarize([r for r in rows if r["kind"] == kind], None)
        out["cir"][cfg] = s
        print(cfg, {k: s[k]["mean"] for k in ("r1", "r5", "r10", "ap")}, flush=True)
    out["diff"]["cir_v1_08_minus_i2i_baseline"] = diff(per["cir_i2i_baseline"], per["cir_v1_08"])
    out["diff"]["cir_v1_08_minus_cir_v1_01"] = diff(per["cir_v1_01"], per["cir_v1_08"])

    # Ảnh→Ảnh
    rng = np.random.default_rng(B.SEED)
    sample = sorted(rng.choice(len(svc.id_map), size=200, replace=False).tolist())
    for j in sample[:20]:
        svc.search_image_to_image(Image.open(ROOT / svc.id_map[j]["path"].replace("\\", "/")).convert("RGB"), 10)
    rows, lat = [], []
    for j in sample:
        m = svc.id_map[j]
        gt = [x["item_id"] for x in svc.id_map if x["item_id"] != m["item_id"] and x["articleType"] == m["articleType"]
              and x["gender"] == m["gender"] and x["baseColour"] == m["baseColour"]]
        res, ms = svc.search_image_to_image(Image.open(ROOT / m["path"].replace("\\", "/")).convert("RGB"), B.DEPTH)
        lat.append(ms)
        if gt:
            rows.append(B.metrics([r["item_id"] for r in res if r["item_id"] != m["item_id"]], gt))
    out["i2i"] = B.summarize(rows, lat)
    print("i2i", {k: out["i2i"][k]["mean"] for k in ("r1", "r5", "r10", "ap")}, flush=True)

    per["i2i"] = rows
    out["per_query"] = {k: [{kk: r[kk] for kk in ("r1", "r10", "ap")} for r in v] for k, v in per.items()}
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("Xong ->", OUT_FILE, flush=True)


if __name__ == "__main__":
    main()
