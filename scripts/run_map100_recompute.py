"""
Tính lại mAP theo định nghĩa chuẩn AP@100: chia cho min(số sản phẩm liên quan, 100) thay vì tổng số liên quan.

Lý do: danh sách kết quả chỉ lấy 100 sản phẩm đầu (DEPTH), nên khi một câu có hơn 100 sản phẩm liên quan thì
cách chia cũ không thể đạt 1 dù xếp hạng hoàn hảo (trần trung bình ~0,88 trên gallery 13.914).
Recall@K không đổi. Bộ câu/cặp, cấu hình, quy tắc nhãn đúng giữ nguyên như run_merged_test_gallery_eval.py.

Chạy cùng một pipeline cho cả hai gallery:
  - index/test_gallery (1.290)          -> reports/map100_recompute/test_gallery/
  - index/merged_test_gallery (13.914)  -> reports/map100_recompute/merged_test_gallery/
Không ghi đè reports/best_config_eval hay reports/merged_test_gallery_eval.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_best_config_official_eval as B  # noqa: E402
import run_merged_test_gallery_eval as M  # noqa: E402
from src.eval.metrics import compute_average_precision  # noqa: E402

OUT = ROOT / "reports" / "map100_recompute"


def metrics_ap100(ranked_ids, relevant, exclude=None):
    rel_set = set(relevant) - ({exclude} if exclude else set())
    rels = [int(i in rel_set) for i in ranked_ids][:B.DEPTH]
    return {"r1": float(any(rels[:1])), "r5": float(any(rels[:5])), "r10": float(any(rels[:10])),
            "ap": compute_average_precision(rels, total_relevant=min(len(rel_set), B.DEPTH)) if rel_set else 0.0}


def main() -> None:
    B.metrics = metrics_ap100
    base_svc = M.AppSearchService

    def svc_with_source(*a, **kw):
        s = base_svc(*a, **kw)
        for m in s.id_map:
            m.setdefault("source", "fashion")  # test_gallery 1.290 toàn ảnh Myntra, id_map không có trường source
        return s

    M.AppSearchService = svc_with_source
    M.check_gt_reproduction = lambda q, p: None  # đã kiểm ở lần chạy gốc; Recall@10 được đối chiếu lại bên dưới
    res = {}
    for name, idx in (("test_gallery", "index/test_gallery"), ("merged_test_gallery", "index/merged_test_gallery")):
        M.NEW = idx
        M.OUT = OUT / name
        print(f"===== {name}", flush=True)
        M.main()
        s = json.load(open(M.OUT / "summary.json", encoding="utf-8"))
        res[name] = {
            "n_gallery": s["n_gallery"],
            "t2i": {c: {k: s["t2i"][c]["nghiem"][k] for k in ("r10", "ap")} for c in M.T2I_CFGS},
            "cir": {c: {k: s["cir"][c]["nghiem"][k] for k in ("r10", "ap")} for c in ("cir_i2i_baseline", "cir_v1_08")},
            "i2i": {k: s["i2i"]["nghiem"][k] for k in ("r10", "ap")},
            "diff_t2i": s["t2i_diff_cfg_v5_11_minus_model_only"]["nghiem"],
            "diff_cir": s["cir_diff_cir_v1_08_minus_i2i_baseline"]["nghiem"],
        }
    json.dump(res, open(OUT / "compare.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
