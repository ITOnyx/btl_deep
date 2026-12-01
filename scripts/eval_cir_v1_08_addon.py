"""
Đo bổ sung cir_v1_08 (cấu hình CIR mặc định mới của app, 27/11/2026) trên các bộ CIR đã đóng băng, đúng cách đo cũ,
để cập nhật Bảng 6.2, 6.6, 6.9, 6.10 và Hình 6.1–6.4 của báo cáo. KHÔNG ghi đè kết quả cũ.
Mỗi lần chạy đo lại cả cir_v1_07 và các baseline bằng cùng code: số của chúng phải khớp số đã công bố
(kiểm tra tự động, lệch thì dừng), chứng tỏ cách đo không đổi.

  python scripts/eval_cir_v1_08_addon.py test        -> reports/best_config_eval/cir_v1_08_test.json
                                                        + baselines_vit2_v08.json (= baselines_vit2.json + cir_v1_08)
  EVAL_NAME=crawl_v2 python scripts/eval_cir_v1_08_addon.py crawl   -> reports/crawl_v2_eval/vit2_sau_sua3_v08/
  EVAL_NAME=crawl_v3 python scripts/eval_cir_v1_08_addon.py crawl   -> reports/crawl_v3_eval/bo_sung_v08/
Ghi chú: crawl_v3 là bộ test chạy một lần; lần đo bổ sung này chạy theo yêu cầu của người dùng sau khi đổi cấu hình
mặc định, cấu hình cir_v1_08 không được chỉnh sau khi xem kết quả.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from app.engine_service import AppSearchService  # noqa: E402
from src.eval.metrics import bootstrap_ci_diff  # noqa: E402


def close(a, b, tol=1e-3):
    return abs(float(a) - float(b)) <= tol


def run_test() -> None:
    import run_best_config_official_eval as B
    B.check_sha(B.CIR_FILE, ROOT / "eval" / "cir_eval_test.sha256")
    pairs = json.load(open(B.CIR_FILE, encoding="utf-8"))["pairs"]
    svc = AppSearchService(index_dir="index/test_gallery", config_path="config.yaml")
    old = json.load(open(B.OUT / "baselines_vit2.json", encoding="utf-8"))
    per, lat, lat_up = {}, defaultdict(list), defaultdict(list)

    # baseline chỉ dùng ảnh tham chiếu: láng giềng gần nhất của vector ảnh tham chiếu, bỏ chính nó
    E = svc.embeddings
    pos = {str(m["item_id"]): i for i, m in enumerate(svc.id_map)}
    rows = []
    for p in pairs:
        s = E @ E[pos[str(p["ref_product_id"])]]
        order = [str(svc.id_map[i]["item_id"]) for i in np.argsort(-s)[:B.DEPTH + 1]]
        ids = [i for i in order if i != str(p["ref_product_id"])][:B.DEPTH]
        rows.append(B.metrics(ids, [str(x) for x in p["gt_product_ids"]], exclude=str(p["ref_product_id"])) | {"kind": p["changed_attr"]})
    per["cir_i2i_baseline"] = rows

    for cfg in ("cir_v1_07", "cir_v1_08"):
        for p in pairs[:20]:
            svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], cfg, 10, exclude_reference=True)
        rows = []
        for p in pairs:
            res, _, ms = svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], cfg, B.DEPTH, exclude_reference=True)
            ids = [r["item_id"] for r in res if r["item_id"] != p["ref_product_id"]]
            rows.append(B.metrics(ids, p["gt_product_ids"], exclude=p["ref_product_id"]) | {"kind": p["changed_attr"]})
            lat[cfg].append(ms)
            img = Image.open(ROOT / p["ref_image_path"].replace("\\", "/")).convert("RGB")
            lat_up[cfg].append(svc.search_cir_upload(img, p["modifier_vi"], cfg, 10)[2])
        per[cfg] = rows

    out = {}
    for cfg, rows in per.items():
        s = B.summarize(rows, lat.get(cfg))
        if cfg in lat_up:
            s["latency_upload_ms"] = {k: round(float(np.percentile(lat_up[cfg], q)), 2) for k, q in (("p50", 50), ("p95", 95), ("p99", 99))}
        for kind in ("baseColour", "gender"):
            s[f"slice_{kind}"] = B.summarize([r for r in rows if r["kind"] == kind], None)
        out[cfg] = s
    for cfg in ("cir_i2i_baseline", "cir_v1_07"):
        for k in ("r1", "r10", "ap"):
            if not close(out[cfg][k]["mean"], old["cir"][cfg][k]["mean"]):
                raise SystemExit(f"{cfg} {k}: đo lại {out[cfg][k]['mean']} khác số công bố {old['cir'][cfg][k]['mean']} — dừng.")
    diff = {}
    for cfg in ("cir_v1_07", "cir_v1_08"):
        diff[f"{cfg}_minus_i2i_baseline"] = {}
        for k in ("r10", "ap"):
            a = [r[k] for r in per["cir_i2i_baseline"]]
            b = [r[k] for r in per[cfg]]
            c = bootstrap_ci_diff(a, b)
            diff[f"{cfg}_minus_i2i_baseline"][k] = {"mean_a": round(float(np.mean(a)), 4), "mean_b": round(float(np.mean(b)), 4),
                                                   **{kk: round(float(vv), 4) for kk, vv in c.items()}}
    d07 = diff["cir_v1_07_minus_i2i_baseline"]["r10"]
    print("kiểm tra diff v07:", d07, "| công bố:", old["diff"]["cir_v1_07_minus_i2i_baseline"]["r10"])
    res = {"note": "cir_v1_08 đo bổ sung 27/11/2026; cir_i2i_baseline và cir_v1_07 đo lại để đối chứng (khớp số công bố)",
           "cir": out, "diff": diff, "per_query": {k: v for k, v in per.items()}}
    json.dump(res, open(B.OUT / "cir_v1_08_test.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    new = dict(old)
    new["cir"] = {**old["cir"], "cir_v1_08": out["cir_v1_08"]}
    new["diff"] = {**old["diff"], "cir_v1_08_minus_i2i_baseline": old["diff"]["cir_v1_07_minus_i2i_baseline"] | {}}
    # diff của v08 theo cùng định dạng với bản cũ
    o = old["diff"]["cir_v1_07_minus_i2i_baseline"]
    new["diff"]["cir_v1_08_minus_i2i_baseline"] = {}
    for k in ("r10", "ap"):
        dd = diff["cir_v1_08_minus_i2i_baseline"][k]
        keys = list(o[k].keys())
        vals = {"mean_a": dd["mean_a"], "mean_b": dd["mean_b"]}
        rest = [x for x in dd if x not in ("mean_a", "mean_b")]
        print("định dạng cũ:", keys, "| hàm trả:", rest)
        new["diff"]["cir_v1_08_minus_i2i_baseline"][k] = vals | {kk: dd[kk] for kk in rest}
    json.dump(new, open(B.OUT / "baselines_vit2_v08.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for cfg in ("cir_i2i_baseline", "cir_v1_07", "cir_v1_08"):
        s = out[cfg]
        print(cfg, {k: s[k]["mean"] for k in ("r1", "r10", "ap")}, "màu", s["slice_baseColour"]["r10"]["mean"],
              "giới", s["slice_gender"]["r10"]["mean"], s.get("latency_ms"), s.get("latency_upload_ms"))


def run_crawl() -> None:
    import run_crawl_v2_eval as R
    R.verify_frozen()
    name = R.NAME
    cir = json.load(open(R.CIR_FILE, encoding="utf-8"))["pairs"]
    policy = R.load_gender_gt_policy(ROOT / "eval" / "gender_gt_policy.json")
    strict = set(policy["policies"]["hybrid"].get("strict_categories", []))
    svc = AppSearchService(index_dir=f"index/{name}_gallery")
    ref_dir = {"crawl_v2": ROOT / "reports/crawl_v2_eval/vit2_sau_sua3", "crawl_v3": ROOT / "reports/crawl_v3_eval"}[name]
    out_dir = {"crawl_v2": ROOT / "reports/crawl_v2_eval/vit2_sau_sua3_v08", "crawl_v3": ROOT / "reports/crawl_v3_eval/bo_sung_v08"}[name]
    old = json.load(open(ref_dir / "summary.json", encoding="utf-8"))
    for _ in range(5):
        svc.search_text_to_image("áo thun nam", "cfg_v5_09", R.K)
    per, lat, rows_csv = defaultdict(dict), defaultdict(list), []
    cfgs = ("cir_v1_01", "cir_v1_05", "cir_v1_07", "cir_v1_08")
    for cfg in cfgs:
        for p in cir:
            spec = {"articleType": [p["target_attrs"]["articleType"]], "gender": p["target_attrs"]["gender"],
                    "baseColour": [p["target_attrs"]["baseColour"]]}
            res, _, ms = svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], cfg, R.K, exclude_reference=True)
            m = R.score(res, spec, svc, strict, exclude_id=p["ref_product_id"])
            per[cfg][p["id"]] = m | {"kind": p["changed_attr"]}
            lat[cfg].append(ms)
            rows_csv.append(["cir", cfg, p["id"], p["changed_attr"], f"{p['ref_product_id']} + {p['modifier_vi']}",
                             m["r10"], round(m["ap10"], 4), m.get("gender_p10", ""), m.get("colour_p10", ""),
                             round(m["dom_err10"], 2), round(ms, 1)])
        print(cfg, R.agg(list(per[cfg].values())), flush=True)
    summary = {"gallery": f"{name}_gallery", "n_gallery": len(svc.id_map), "k": R.K, "reference_run": str(ref_dir.relative_to(ROOT)),
               "note": "đo bổ sung cir_v1_08 27/11/2026; cir_v1_01/05/07 đo lại để đối chứng", "configs": {}, "vs": {}}
    for cfg, d in per.items():
        rows = list(d.values())
        sl = {"all": R.agg(rows)}
        for kind in sorted({r["kind"] for r in rows}):
            sl[kind] = R.agg([r for r in rows if r["kind"] == kind])
        sl["latency_ms"] = {"p50": round(float(np.percentile(lat[cfg], 50)), 1), "p95": round(float(np.percentile(lat[cfg], 95)), 1)}
        summary["configs"][f"cir:{cfg}"] = sl
    for cfg in ("cir_v1_01", "cir_v1_05", "cir_v1_07"):
        for k in ("r1", "r10", "ap10"):
            a, b = summary["configs"][f"cir:{cfg}"]["all"][k], old["configs"][f"cir:{cfg}"]["all"][k]
            if not close(a, b):
                raise SystemExit(f"{name} {cfg} {k}: đo lại {a} khác lần chạy gốc {b} — dừng.")
    ids = sorted(per["cir_v1_01"])
    for a_cfg, b_cfg in (("cir_v1_01", "cir_v1_07"), ("cir_v1_01", "cir_v1_08"), ("cir_v1_05", "cir_v1_08"), ("cir_v1_07", "cir_v1_08")):
        summary["vs"][f"{b_cfg} - {a_cfg}"] = {
            metric: {k: round(v, 4) for k, v in bootstrap_ci_diff([per[a_cfg][i][metric] for i in ids],
                                                                 [per[b_cfg][i][metric] for i in ids]).items()}
            for metric in ("r10", "ap10")}
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out_dir / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(out_dir / "per_query.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stream", "config", "id", "kind", "query", "R@10", "AP@10", "gender_P@10", "colour_P@10", "dom_err@10", "ms"])
        w.writerows(rows_csv)
    print("Xong ->", out_dir)
    print(json.dumps(summary["vs"], ensure_ascii=False))


if __name__ == "__main__":
    {"test": run_test, "crawl": run_crawl}[sys.argv[1]]()
    _ = os  # giữ import cho EVAL_NAME
