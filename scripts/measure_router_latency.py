"""Pha 3b, Bước 3: độ trễ đầu-cuối của router (app/search_router.run_search) theo K_UI, và độ ổn định top-10.

Đo đúng đường đi của trang người dùng trừ phần vẽ giao diện: route() -> engine (config mặc định) -> hậu xử lý router
(V7 bỏ ảnh trùng, cờ ngoài lĩnh vực, cắt về display_k). Theo AGENTS C.8: khởi động 20 lần trước mỗi ô đo,
torch.cuda.synchronize() trước/sau mỗi lần, báo p50/p95/p99. Log của router ghi ra tệp tạm (không vào log thật).

Tải công việc (đầu vào đóng băng, không tạo mới):
  T2I          : mọi câu eval/crawl_v2_<split>_t2i_queries.json
  I2I          : ảnh sản phẩm tham chiếu của eval/crawl_v2_<split>_cir_pairs.json (đọc từ đĩa như ảnh tải lên)
  SIMILAR      : mã sản phẩm tham chiếu đó (Tìm mẫu tương tự)
  CIR_CATALOG  : (mã tham chiếu, câu sửa) — "Mẫu này nhưng…"
  CIR_UPLOAD   : (ảnh tham chiếu, câu sửa)
Ổn định top-10: với mỗi truy vấn, top-10 khi lấy K ứng viên so với top-10 khi K = 10 (overlap@10, Jaccard, tỷ lệ
trùng khít thứ tự).
Chọn K_UI: K lớn nhất có p95 < 200 ms ở mọi luồng mà chính K = 10 đã < 200 ms (luồng chậm sẵn vì mã hóa ảnh thì
K không phải nguyên nhân, chỉ báo số).

Chạy: .venv_siglip2\\Scripts\\python scripts/measure_router_latency.py --gallery reference_plus_crawl_v4_s100k_gallery --split dev
      .venv_siglip2\\Scripts\\python scripts/measure_router_latency.py --gallery crawl_v2_test_gallery --split test --k-list 100
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WARMUP = 20
BUDGET_MS = 200.0
STREAMS = ("text_to_image", "image_to_image", "similar", "cir_catalog", "cir_upload")


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def workloads(service, split: str) -> dict:
    from PIL import Image

    t2i = json.loads((ROOT / "eval" / f"crawl_v2_{split}_t2i_queries.json").read_text(encoding="utf-8"))["queries"]
    pairs = json.loads((ROOT / "eval" / f"crawl_v2_{split}_cir_pairs.json").read_text(encoding="utf-8"))["pairs"]
    pairs = [p for p in pairs if service.item_details(p["ref_product_id"]) is not None]
    imgs = {}
    for p in pairs:
        pid = p["ref_product_id"]
        if pid not in imgs:
            with Image.open(service.item_image_path(pid)) as im:
                imgs[pid] = im.convert("RGB")
    return {
        "text_to_image": [dict(text=q["query"]) for q in t2i],
        "image_to_image": [dict(has_image=True, _img=imgs[p["ref_product_id"]]) for p in pairs],
        "similar": [dict(action="similar", item_id=p["ref_product_id"]) for p in pairs],
        "cir_catalog": [dict(action="modify", item_id=p["ref_product_id"], text=p["modifier_vi"]) for p in pairs],
        "cir_upload": [dict(has_image=True, text=p["modifier_vi"], _img=imgs[p["ref_product_id"]]) for p in pairs],
    }


def run_cell(service, gallery, items, k, log_path):
    import torch

    from app.search_router import route, run_search

    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)

    def one(w):
        kw = {x: v for x, v in w.items() if not x.startswith("_")}
        plan = route(k=k, **kw)
        return run_search(service, plan, w.get("_img"), gallery=gallery, log_path=log_path)

    for i in range(WARMUP):
        one(items[i % len(items)])
    lat, tops = [], []
    for w in items:
        sync()
        t0 = time.perf_counter()
        out = one(w)
        sync()
        lat.append((time.perf_counter() - t0) * 1000.0)
        tops.append([str(r["item_id"]) for r in out.results[:10]])
    a = np.array(lat)
    stats = {"n": len(a), "mean": round(float(a.mean()), 1), "p50": round(float(np.percentile(a, 50)), 1),
             "p95": round(float(np.percentile(a, 95)), 1), "p99": round(float(np.percentile(a, 99)), 1)}
    return stats, tops


def overlap(tops_k, tops_10):
    ov, jac, same = [], [], 0
    for a, b in zip(tops_k, tops_10):
        sa, sb = set(a), set(b)
        ov.append(len(sa & sb) / max(1, len(sb)))
        jac.append(len(sa & sb) / max(1, len(sa | sb)))
        same += a == b
    return {"overlap_at_10": round(float(np.mean(ov)), 4), "jaccard_at_10": round(float(np.mean(jac)), 4),
            "identical_order_rate": round(same / max(1, len(tops_k)), 4), "min_overlap_at_10": round(float(np.min(ov)), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", default="reference_plus_crawl_v4_s100k_gallery")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--k-list", default="10,20,50,100")
    ap.add_argument("--streams", default=",".join(STREAMS))
    a = ap.parse_args()
    import torch

    from app.engine_service import AppSearchService

    ks = [int(x) for x in a.k_list.split(",")]
    streams = a.streams.split(",")
    service = AppSearchService(index_dir=f"index/{a.gallery}", config_path="config.yaml")
    work = workloads(service, a.split)
    log_path = Path(tempfile.gettempdir()) / "router_latency_measure.jsonl"
    res = {"created": dt.datetime.now().isoformat(timespec="seconds"), "commit": _commit(),
           "script": "scripts/measure_router_latency.py", "gallery": a.gallery, "n_gallery": len(service.id_map),
           "split_queries": f"crawl_v2_{a.split}", "warmup": WARMUP, "budget_ms": BUDGET_MS,
           "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "latency_ms": {}, "top10_stability_vs_k10": {}}
    tops10 = {}
    for s in streams:
        res["latency_ms"][s] = {}
        for k in ks:
            stats, tops = run_cell(service, a.gallery, work[s], k, log_path)
            res["latency_ms"][s][str(k)] = stats
            if k == 10:
                tops10[s] = tops
            elif s in tops10:
                res["top10_stability_vs_k10"].setdefault(s, {})[str(k)] = overlap(tops, tops10[s])
            print(s, k, stats, res["top10_stability_vs_k10"].get(s, {}).get(str(k), ""), flush=True)
    if 10 in ks and len(ks) > 1:
        crit = [s for s in streams if res["latency_ms"][s]["10"]["p95"] < BUDGET_MS]
        ok = [k for k in ks if all(res["latency_ms"][s][str(k)]["p95"] < BUDGET_MS for s in crit)]
        res["k_ui_choice"] = {"criterion_streams": crit, "slow_regardless_of_k": [s for s in streams if s not in crit],
                              "k_passing": ok, "chosen": max(ok) if ok else None}
        print("K_UI:", res["k_ui_choice"])
    out = ROOT / "reports" / "hoan_thien" / "data" / f"router_latency_{a.gallery}_{a.split}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", out)


if __name__ == "__main__":
    main()
