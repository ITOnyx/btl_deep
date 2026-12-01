"""
Chạy cấu hình tốt nhất (cfg_v5_11, cir_v1_07) trên bộ đánh giá chính thức đã đóng băng:
  - Text→Ảnh: eval/test_queries_heldout_v2.json (151 câu), index/test_gallery (1.290 sản phẩm)
  - CIR: eval/cir_eval_test.json (120 cặp), quy ước chuẩn: loại ảnh tham chiếu khỏi kết quả
Đồng thời chạy lại cfg_v5_09 / cir_v1_05 theo đúng cách đo này để đối chiếu với số đã công bố ở Pha 5c.

Lưu ý: cfg_v5_11 và cir_v1_07 được chọn dựa trên bộ crawl_v2, chưa từng chạy trên hai bộ này trước lần chạy này.
Danh sách kết quả lấy 100 sản phẩm đầu (MAX_TOP_K của app); AP tính trên danh sách đó với tổng số liên quan
lấy từ ground truth, nên là cận dưới của AP trên toàn bộ xếp hạng.
Độ trễ: 20 truy vấn khởi động, sau đó đo mọi truy vấn của bộ đánh giá (ms do service trả về).

Kết quả: reports/best_config_eval/{summary.json, report.md}
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.engine_service import AppSearchService  # noqa: E402
from src.eval.metrics import bootstrap_ci_diff, compute_average_precision  # noqa: E402

OUT = ROOT / "reports" / "best_config_eval"
T2I_FILE = ROOT / "eval" / "test_queries_heldout_v2.json"
CIR_FILE = ROOT / "eval" / "cir_eval_test.json"
DEPTH = 100
N_BOOT, SEED = 1000, 42


def check_sha(path: Path, sha_file: Path) -> None:
    want = sha_file.read_text(encoding="utf-8").split()[0]
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if want != got:
        raise SystemExit(f"{path.name}: SHA-256 lệch so với bản đóng băng — dừng.")


def metrics(ranked_ids, relevant, exclude=None):
    rel_set = set(relevant) - ({exclude} if exclude else set())
    rels = [int(i in rel_set) for i in ranked_ids]
    return {"r1": float(any(rels[:1])), "r5": float(any(rels[:5])), "r10": float(any(rels[:10])),
            "ap": compute_average_precision(rels, total_relevant=len(rel_set)) if rel_set else 0.0}


def ci(vals):
    rng = np.random.default_rng(SEED)
    a = np.asarray(vals, dtype=float)
    boots = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(N_BOOT)]
    return [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]


def summarize(rows, lat):
    out = {}
    for k in ("r1", "r5", "r10", "ap"):
        v = [r[k] for r in rows]
        out[k] = {"mean": round(float(np.mean(v)), 4), "ci95": ci(v)}
    out["n"] = len(rows)
    if lat:
        out["latency_ms"] = {p: round(float(np.percentile(lat, q)), 2) for p, q in (("p50", 50), ("p95", 95), ("p99", 99))}
    return out


def main() -> None:
    check_sha(T2I_FILE, ROOT / "eval" / "test_queries_heldout_v2.json.sha256")
    check_sha(CIR_FILE, ROOT / "eval" / "cir_eval_test.sha256")
    queries = json.load(open(T2I_FILE, encoding="utf-8"))["queries"]
    pairs = json.load(open(CIR_FILE, encoding="utf-8"))["pairs"]
    svc = AppSearchService(index_dir="index/test_gallery", config_path="config.yaml")

    summary = {"gallery": "test_gallery", "n_gallery": len(svc.id_map), "depth": DEPTH, "t2i": {}, "cir": {}, "slices": {}}
    per = {}

    for cfg in ("cfg_v5_09", "cfg_v5_11"):
        for _ in range(20):
            svc.search_text_to_image("áo thun nam màu trắng", cfg, 10)
        rows, lat = [], []
        for q in queries:
            res, _, ms = svc.search_text_to_image(q["query"], cfg, DEPTH)
            m = metrics([r["item_id"] for r in res], q["relevant_ids"])
            m["dia"] = q.get("dia_class")
            rows.append(m)
            lat.append(ms)
        per[cfg] = rows
        summary["t2i"][cfg] = summarize(rows, lat)
        print(cfg, summary["t2i"][cfg], flush=True)
    sl = {}
    for name, pred in (("co_dau", lambda r: r["dia"] == "full"), ("khong_dau", lambda r: r["dia"] != "full")):
        sub = [r for r in per["cfg_v5_11"] if pred(r)]
        sl[name] = summarize(sub, None)
    summary["slices"]["cfg_v5_11"] = sl
    summary["t2i_diff_v5_11_minus_v5_09"] = {
        k: {kk: round(vv, 4) for kk, vv in bootstrap_ci_diff([r[k] for r in per["cfg_v5_09"]],
                                                              [r[k] for r in per["cfg_v5_11"]]).items()}
        for k in ("r10", "ap")}

    for cfg in ("cir_v1_05", "cir_v1_07"):
        for p in pairs[:20]:
            svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], cfg, 10, exclude_reference=True)
        rows, lat, lat_up = [], [], []
        for p in pairs:
            res, _, ms = svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], cfg, DEPTH, exclude_reference=True)
            ids = [r["item_id"] for r in res if r["item_id"] != p["ref_product_id"]]
            m = metrics(ids, p["gt_product_ids"], exclude=p["ref_product_id"])
            m["kind"] = p["changed_attr"]
            rows.append(m)
            lat.append(ms)
            img = Image.open(ROOT / p["ref_image_path"].replace("\\", "/")).convert("RGB")
            _, _, ms_up = svc.search_cir_upload(img, p["modifier_vi"], cfg, 10)
            lat_up.append(ms_up)
        per[cfg] = rows
        s = summarize(rows, lat)
        s["latency_upload_ms"] = {p_: round(float(np.percentile(lat_up, q)), 2) for p_, q in (("p50", 50), ("p95", 95), ("p99", 99))}
        for kind in ("baseColour", "gender"):
            sub = [r for r in rows if r["kind"] == kind]
            if sub:
                s[f"slice_{kind}"] = summarize(sub, None)
        summary["cir"][cfg] = s
        print(cfg, s, flush=True)
    summary["cir_diff_v1_07_minus_v1_05"] = {
        k: {kk: round(vv, 4) for kk, vv in bootstrap_ci_diff([r[k] for r in per["cir_v1_05"]],
                                                              [r[k] for r in per["cir_v1_07"]]).items()}
        for k in ("r10", "ap")}

    # Ảnh→Ảnh: 200 ảnh test gallery (seed 42); nhãn đúng = sản phẩm khác cùng loại + giới tính + màu.
    rng = np.random.default_rng(SEED)
    sample = sorted(rng.choice(len(svc.id_map), size=200, replace=False).tolist())
    rows, lat_ram, lat_disk = [], [], []
    for j in sample[:20]:
        svc.search_image_to_image(Image.open(ROOT / svc.id_map[j]["path"].replace("\\", "/")).convert("RGB"), 10)
    for j in sample:
        m = svc.id_map[j]
        path = ROOT / m["path"].replace("\\", "/")
        gt = [x["item_id"] for x in svc.id_map if x["item_id"] != m["item_id"] and x["articleType"] == m["articleType"]
              and x["gender"] == m["gender"] and x["baseColour"] == m["baseColour"]]
        img = Image.open(path).convert("RGB")
        res, ms = svc.search_image_to_image(img, DEPTH)
        lat_ram.append(ms)
        _, ms_d = svc.search_image_to_image(path, 10)
        lat_disk.append(ms_d)
        if not gt:
            continue
        rows.append(metrics([r["item_id"] for r in res if r["item_id"] != m["item_id"]], gt))
    s = summarize(rows, lat_ram)
    s["latency_disk_ms"] = {p_: round(float(np.percentile(lat_disk, q)), 2) for p_, q in (("p50", 50), ("p95", 95), ("p99", 99))}
    s["n_sampled"] = len(sample)
    summary["i2i"] = s
    print("i2i", s, flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(OUT / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("Xong ->", OUT, flush=True)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f}s")
