"""
Đánh giá BỔ SUNG trên index/merged_test_gallery (13.914 ảnh = toàn bộ phần test của merged_dataset,
mô hình vit-2 chưa thấy khi huấn luyện; 4.095 Myntra + 9.819 Shopping100k).

Dùng lại nguyên bộ đánh giá đã khóa của Chương 6, KHÔNG sửa câu/cặp:
  - Text→Ảnh: eval/test_queries_heldout_v2.json (151 câu). Nhãn đúng dựng lại trên gallery mới bằng đúng hàm GT
    của dự án (src.eval.gt.resolve_relevant_ids, chính sách giới tính hybrid) từ spec_cluster_id của từng câu.
  - CIR: eval/cir_eval_test.json (120 cặp). Nhãn đúng = sản phẩm khác ảnh tham chiếu, khớp chính xác
    (loại, giới tính, màu) đích — đúng quy tắc của scripts/build_cir_eval.py.
  - Ảnh→Ảnh: 200 ảnh ngẫu nhiên (seed 42) trong số ảnh có đủ nhãn màu; nhãn đúng = cùng loại + giới tính + màu.
Kiểm tra trước: dựng lại GT trên test_gallery cũ phải trùng khớp GT đã khóa (151 câu và 120 cặp), và chạy lại
cfg_v5_11 / cir_v1_08 trên test_gallery cũ phải ra đúng số đã công bố.

Hai cách chấm:
  - "nghiem": chấm thẳng, ảnh thiếu nhãn màu luôn bị coi là sai khi truy vấn có màu.
  - "bo_qua_thieu_mau": khi truy vấn có màu, bỏ các ảnh thiếu nhãn màu khỏi danh sách trước khi chấm
    (không biết đúng hay sai nên không tính), số còn lại xếp lên.
Chạy: python scripts/run_merged_test_gallery_eval.py  -> reports/merged_test_gallery_eval/
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_best_config_official_eval as B  # noqa: E402
from app.engine_service import AppSearchService  # noqa: E402
from src.eval.gt import resolve_relevant_ids  # noqa: E402
from src.eval.metrics import bootstrap_ci_diff  # noqa: E402

OUT = ROOT / "reports" / "merged_test_gallery_eval"
NEW = "index/merged_test_gallery"
OLD = "index/test_gallery"
T2I_CFGS = ("model_only", "cfg_v5_11")
CIR_CFGS = ("cir_v1_08",)
PUBLISHED = json.load(open(ROOT / "reports" / "best_config_eval" / "baselines_vit2_v08.json", encoding="utf-8"))


def spec_of(cluster_id: str) -> dict:
    at, g, c = cluster_id.split("__")
    return {"articleType": at, "gender": None if g in ("None", "") else g, "baseColour": c or None}


def gallery_df(svc) -> pd.DataFrame:
    return pd.DataFrame([{"id": str(m["item_id"]), "articleType": m.get("articleType") or "",
                          "gender": m.get("gender") or "", "baseColour": m.get("baseColour") or ""} for m in svc.id_map])


def cir_gt(df: pd.DataFrame, target: dict, ref: str) -> list:
    m = (df.articleType == target["articleType"]) & (df.gender == target["gender"]) & (df.baseColour == target["baseColour"])
    return [i for i in df[m].id.tolist() if i != str(ref)]


def score(ranked, relevant, exclude=None, nocolour=None):
    """nocolour: tập id thiếu nhãn màu cần bỏ khỏi danh sách (cách chấm bo_qua_thieu_mau)."""
    if nocolour:
        ranked = [i for i in ranked if i not in nocolour]
    return B.metrics(ranked, relevant, exclude=exclude)


def check_gt_reproduction(queries, pairs) -> None:
    svc_old = AppSearchService(index_dir=OLD, config_path="config.yaml")
    df = gallery_df(svc_old)
    bad_q = [q["query_id"] for q in queries
             if set(map(str, resolve_relevant_ids(spec_of(q["spec_cluster_id"]), df))) != set(map(str, q["relevant_ids"]))]
    bad_p = [p["id"] for p in pairs if set(cir_gt(df, p["target_attrs"], p["ref_product_id"])) != set(map(str, p["gt_product_ids"]))]
    print(f"Dựng lại GT trên test_gallery cũ: lệch {len(bad_q)}/151 câu, {len(bad_p)}/120 cặp", flush=True)
    if bad_q or bad_p:
        raise SystemExit(f"Quy tắc GT không tái tạo được GT đã khóa: {bad_q[:5]} {bad_p[:5]} — dừng.")
    # chạy lại trên gallery cũ để chắc chắn app/cấu hình hiện tại cho đúng số đã công bố
    for cfg in T2I_CFGS:
        v = np.mean([B.metrics([r["item_id"] for r in svc_old.search_text_to_image(q["query"], cfg, B.DEPTH)[0]],
                               q["relevant_ids"])["r10"] for q in queries])
        pub = PUBLISHED["t2i"][cfg]["r10"]["mean"]
        print(f"  test_gallery cũ {cfg}: R@10={v:.4f} (công bố {pub})", flush=True)
        if abs(v - pub) > 1e-3:
            raise SystemExit("Không khớp số công bố — dừng.")
    for cfg in CIR_CFGS:
        v = np.mean([B.metrics([r["item_id"] for r in svc_old.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], cfg, B.DEPTH,
                                                                                exclude_reference=True)[0] if r["item_id"] != p["ref_product_id"]],
                               p["gt_product_ids"], exclude=p["ref_product_id"])["r10"] for p in pairs])
        pub = PUBLISHED["cir"][cfg]["r10"]["mean"]
        print(f"  test_gallery cũ {cfg}: R@10={v:.4f} (công bố {pub})", flush=True)
        if abs(v - pub) > 1e-3:
            raise SystemExit("Không khớp số công bố — dừng.")
    del svc_old


def main() -> None:
    B.check_sha(B.T2I_FILE, ROOT / "eval" / "test_queries_heldout_v2.json.sha256")
    B.check_sha(B.CIR_FILE, ROOT / "eval" / "cir_eval_test.sha256")
    queries = json.load(open(B.T2I_FILE, encoding="utf-8"))["queries"]
    pairs = json.load(open(B.CIR_FILE, encoding="utf-8"))["pairs"]
    check_gt_reproduction(queries, pairs)

    svc = AppSearchService(index_dir=NEW, config_path="config.yaml")
    df = gallery_df(svc)
    src_of = {str(m["item_id"]): m["source"] for m in svc.id_map}
    nocol = {str(m["item_id"]) for m in svc.id_map if not m.get("baseColour")}
    summary = {"gallery": "merged_test_gallery", "n_gallery": len(svc.id_map), "by_source": dict(Counter(src_of.values())),
               "n_missing_colour": len(nocol), "depth": B.DEPTH, "t2i": {}, "cir": {}, "i2i": {}, "notes": []}
    per_rows = []

    # ---------- Text→Ảnh
    gts = {q["query_id"]: [str(i) for i in resolve_relevant_ids(spec_of(q["spec_cluster_id"]), df)] for q in queries}
    summary["t2i_gt"] = {
        "n_relevant_median_old": float(np.median([q["n_relevant"] for q in queries])),
        "n_relevant_median_new": float(np.median([len(v) for v in gts.values()])),
        "n_queries_with_s100k_relevant": sum(any(src_of[i] == "shopping100k" for i in v) for v in gts.values()),
    }
    per = {}
    for cfg in T2I_CFGS:
        for _ in range(20):
            svc.search_text_to_image("áo thun nam màu trắng", cfg, 10)
        rows = {"nghiem": [], "bo_qua_thieu_mau": []}
        lat, s100k_share = [], []
        for q in queries:
            res, _, ms = svc.search_text_to_image(q["query"], cfg, B.DEPTH)
            ids = [str(r["item_id"]) for r in res]
            lat.append(ms)
            s100k_share.append(np.mean([src_of[i] == "shopping100k" for i in ids[:10]]) if ids else 0.0)
            has_col = spec_of(q["spec_cluster_id"])["baseColour"] is not None
            for mode, nc in (("nghiem", None), ("bo_qua_thieu_mau", nocol if has_col else None)):
                m = score(ids, gts[q["query_id"]], nocolour=nc)
                m["dia"] = q.get("dia_class")
                rows[mode].append(m)
            per_rows.append({"task": "t2i", "cfg": cfg, "id": q["query_id"], "query": q["query"], "n_gt": len(gts[q["query_id"]]),
                             **{f"{k}_nghiem": rows["nghiem"][-1][k] for k in ("r1", "r10", "ap")},
                             **{f"{k}_bo_qua": rows["bo_qua_thieu_mau"][-1][k] for k in ("r1", "r10", "ap")},
                             "top10_s100k_share": round(float(s100k_share[-1]), 2)})
        per[cfg] = rows
        s = {mode: B.summarize(r, lat if mode == "nghiem" else None) for mode, r in rows.items()}
        for mode in rows:
            s[mode]["slices"] = {name: B.summarize([r for r in rows[mode] if pred(r)], None)
                                 for name, pred in (("co_dau", lambda r: r["dia"] == "full"), ("khong_dau", lambda r: r["dia"] != "full"))}
        s["top10_s100k_share_mean"] = round(float(np.mean(s100k_share)), 4)
        summary["t2i"][cfg] = s
        print(cfg, json.dumps({m: {k: s[m][k]["mean"] for k in ("r1", "r5", "r10", "ap")} for m in rows}), flush=True)
    summary["t2i_diff_cfg_v5_11_minus_model_only"] = {
        mode: {k: {kk: round(float(vv), 4) for kk, vv in bootstrap_ci_diff([r[k] for r in per["model_only"][mode]],
                                                                         [r[k] for r in per["cfg_v5_11"][mode]]).items()}
               for k in ("r10", "ap")} for mode in ("nghiem", "bo_qua_thieu_mau")}

    # ---------- CIR
    E = svc.embeddings
    pos = {str(m["item_id"]): i for i, m in enumerate(svc.id_map)}
    cgt = {p["id"]: cir_gt(df, p["target_attrs"], p["ref_product_id"]) for p in pairs}
    summary["cir_gt"] = {"n_gt_median_old": float(np.median([p["n_gt"] for p in pairs])),
                         "n_gt_median_new": float(np.median([len(v) for v in cgt.values()]))}
    cper = {}
    rows = {"nghiem": [], "bo_qua_thieu_mau": []}
    for p in pairs:
        ref = str(p["ref_product_id"])
        s_ = E @ E[pos[ref]]
        ids = [str(svc.id_map[i]["item_id"]) for i in np.argsort(-s_)[:B.DEPTH + 1]]
        ids = [i for i in ids if i != ref][:B.DEPTH]
        for mode, nc in (("nghiem", None), ("bo_qua_thieu_mau", nocol)):
            rows[mode].append(score(ids, cgt[p["id"]], exclude=ref, nocolour=nc) | {"kind": p["changed_attr"]})
    cper["cir_i2i_baseline"] = rows
    for cfg in CIR_CFGS:
        for p in pairs[:20]:
            svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], cfg, 10, exclude_reference=True)
        rows = {"nghiem": [], "bo_qua_thieu_mau": []}
        lat = []
        for p in pairs:
            ref = str(p["ref_product_id"])
            res, _, ms = svc.search_cir_catalog(ref, p["modifier_vi"], cfg, B.DEPTH, exclude_reference=True)
            lat.append(ms)
            ids = [str(r["item_id"]) for r in res if str(r["item_id"]) != ref]
            for mode, nc in (("nghiem", None), ("bo_qua_thieu_mau", nocol)):
                rows[mode].append(score(ids, cgt[p["id"]], exclude=ref, nocolour=nc) | {"kind": p["changed_attr"]})
            per_rows.append({"task": "cir", "cfg": cfg, "id": p["id"], "query": p["modifier_vi"], "n_gt": len(cgt[p["id"]]),
                             **{f"{k}_nghiem": rows["nghiem"][-1][k] for k in ("r1", "r10", "ap")},
                             **{f"{k}_bo_qua": rows["bo_qua_thieu_mau"][-1][k] for k in ("r1", "r10", "ap")},
                             "top10_s100k_share": round(float(np.mean([src_of[i] == "shopping100k" for i in ids[:10]])), 2) if ids else 0})
        cper[cfg] = rows
        cper[cfg]["_lat"] = lat
    for cfg, rows in cper.items():
        lat = rows.pop("_lat", None)
        s = {mode: B.summarize(r, lat if mode == "nghiem" else None) for mode, r in rows.items()}
        for mode in rows:
            for kind in ("baseColour", "gender"):
                s[mode][f"slice_{kind}"] = B.summarize([r for r in rows[mode] if r["kind"] == kind], None)
        summary["cir"][cfg] = s
        print(cfg, json.dumps({m: {k: s[m][k]["mean"] for k in ("r1", "r10", "ap")} for m in rows}), flush=True)
    summary["cir_diff_cir_v1_08_minus_i2i_baseline"] = {
        mode: {k: {kk: round(float(vv), 4) for kk, vv in bootstrap_ci_diff([r[k] for r in cper["cir_i2i_baseline"][mode]],
                                                                         [r[k] for r in cper["cir_v1_08"][mode]]).items()}
               for k in ("r10", "ap")} for mode in ("nghiem", "bo_qua_thieu_mau")}

    # ---------- Ảnh→Ảnh
    rng = np.random.default_rng(B.SEED)
    labelled = [i for i, m in enumerate(svc.id_map) if m.get("baseColour")]
    sample = sorted(rng.choice(labelled, size=200, replace=False).tolist())
    for j in sample[:20]:
        svc.search_image_to_image(Image.open(B.ROOT / svc.id_map[j]["path"]).convert("RGB"), 10)
    rows = {"nghiem": [], "bo_qua_thieu_mau": []}
    lat, by_src = [], Counter()
    for j in sample:
        m = svc.id_map[j]
        me = str(m["item_id"])
        gt = df[(df.articleType == m["articleType"]) & (df.gender == m["gender"]) & (df.baseColour == m["baseColour"]) & (df.id != me)].id.tolist()
        res, ms = svc.search_image_to_image(Image.open(B.ROOT / m["path"]).convert("RGB"), B.DEPTH)
        lat.append(ms)
        if not gt:
            continue
        by_src[m["source"]] += 1
        ids = [str(r["item_id"]) for r in res if str(r["item_id"]) != me]
        for mode, nc in (("nghiem", None), ("bo_qua_thieu_mau", nocol)):
            rows[mode].append(score(ids, gt, nocolour=nc) | {"src": m["source"]})
    s = {mode: B.summarize(r, lat if mode == "nghiem" else None) for mode, r in rows.items()}
    for mode in rows:
        s[mode]["by_source"] = {src: B.summarize([r for r in rows[mode] if r["src"] == src], None) for src in by_src}
    s["n_sampled"] = len(sample)
    summary["i2i"] = s
    print("i2i", json.dumps({m: {k: s[m][k]["mean"] for k in ("r1", "r10", "ap")} for m in rows}), flush=True)

    summary["published_test_gallery"] = {
        "t2i": {c: {k: PUBLISHED["t2i"][c][k]["mean"] for k in ("r1", "r5", "r10", "ap")} for c in T2I_CFGS},
        "cir": {c: {k: PUBLISHED["cir"][c][k]["mean"] for k in ("r1", "r10", "ap")} for c in ("cir_i2i_baseline", "cir_v1_08")}}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(OUT / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(OUT / "per_query.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_rows[0].keys()))
        w.writeheader()
        w.writerows(per_rows)
    print("Xong ->", OUT, flush=True)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f}s")
