"""
Đo độ trễ 4 luồng của cấu hình tốt nhất (cfg_v5_11, cir_v1_07, Ảnh→Ảnh) đúng như app chạy: top_k = 10.
test_gallery; 20 truy vấn khởi động; 3 lượt, mỗi lượt chạy toàn bộ truy vấn của bộ đánh giá
(151 câu Text→Ảnh, 120 cặp CIR, 200 ảnh Ảnh→Ảnh). Báo p50/p95/p99 gộp và p95 từng lượt.
Kết quả: reports/best_config_eval/latency.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.engine_service import AppSearchService  # noqa: E402

RUNS = 3
CIR_CFG = os.environ.get("CIR_CONFIG", "cir_v1_07")  # cir_v1_08: cấu hình mặc định từ 27/11/2026
OUT_NAME = os.environ.get("OUT_NAME", "latency.json")


def pct(v):
    return {p: round(float(np.percentile(v, q)), 2) for p, q in (("p50", 50), ("p95", 95), ("p99", 99))}


def main() -> None:
    svc = AppSearchService(index_dir="index/test_gallery", config_path="config.yaml")
    queries = [q["query"] for q in json.load(open(ROOT / "eval/test_queries_heldout_v2.json", encoding="utf-8"))["queries"]]
    pairs = json.load(open(ROOT / "eval/cir_eval_test.json", encoding="utf-8"))["pairs"]
    rng = np.random.default_rng(42)
    sample = sorted(rng.choice(len(svc.id_map), size=200, replace=False).tolist())
    paths = [ROOT / svc.id_map[j]["path"].replace("\\", "/") for j in sample]
    ref_imgs = [Image.open(ROOT / p["ref_image_path"].replace("\\", "/")).convert("RGB") for p in pairs]
    ram_imgs = [Image.open(p).convert("RGB") for p in paths]

    streams = {
        "t2i": lambda i: svc.search_text_to_image(queries[i % len(queries)], "cfg_v5_11", 10)[2],
        "cir_catalog": lambda i: svc.search_cir_catalog(pairs[i % len(pairs)]["ref_product_id"],
                                                        pairs[i % len(pairs)]["modifier_vi"], CIR_CFG, 10)[2],
        "cir_upload": lambda i: svc.search_cir_upload(ref_imgs[i % len(pairs)], pairs[i % len(pairs)]["modifier_vi"],
                                                      CIR_CFG, 10)[2],
        "i2i_ram": lambda i: svc.search_image_to_image(ram_imgs[i % len(sample)], 10)[1],
        "i2i_disk": lambda i: svc.search_image_to_image(paths[i % len(sample)], 10)[1],
    }
    n = {"t2i": len(queries), "cir_catalog": len(pairs), "cir_upload": len(pairs), "i2i_ram": len(sample), "i2i_disk": len(sample)}
    out = {}
    for name, fn in streams.items():
        for i in range(20):
            fn(i)
        all_ms, run_p95 = [], []
        for _ in range(RUNS):
            ms = [fn(i) for i in range(n[name])]
            all_ms += ms
            run_p95.append(round(float(np.percentile(ms, 95)), 2))
        out[name] = pct(all_ms) | {"p95_each_run": run_p95, "n_per_run": n[name], "runs": RUNS}
        print(name, out[name], flush=True)
    (ROOT / "reports/best_config_eval").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(ROOT / "reports/best_config_eval" / OUT_NAME, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
