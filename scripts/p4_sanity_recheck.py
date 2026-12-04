"""
Pha 4.2 — Soát lại sanity tự truy vấn của index benchmark. Hạng 1 không phải chính ảnh truy vấn được coi là "giải thích được"
nếu ảnh hạng 1 trùng hoặc gần trùng ảnh truy vấn (cosine >= 0,999; dữ liệu gốc có ảnh giống hệt cho nhiều mã). Ghi riêng số lần
HNSW bỏ sót chính ảnh truy vấn khỏi nhóm điểm cao nhất (sai số tìm kiếm xấp xỉ).
Ghi reports/hoan_thien/data/bench_index_sanity.json
"""
from __future__ import annotations

import json
import pathlib
import random
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.index.faiss_index import FaissHNSWIndex  # noqa: E402


def main() -> None:
    out = {}
    for man_p in sorted((ROOT / "index").glob("bench_*/**/manifest.json")):
        d = man_p.parent
        idmap = json.load(open(d / "id_map.json", encoding="utf-8"))
        emb = np.load(d / "image_embeddings.npy")
        hn = FaissHNSWIndex.load(d / "faiss_hnsw.bin", ef_search=128)
        sel = random.Random(42).sample(range(len(idmap)), min(100, len(idmap)))
        D, I = hn.search(emb[sel], top_k=10)
        bad = []
        for j, s in enumerate(sel):
            if int(I[j][0]) == s:
                continue
            top = int(I[j][0])
            cos_top_self = float(emb[top] @ emb[s])
            self_in_ties = s in [int(i) for i, sc in zip(I[j], D[j]) if sc >= D[j][0] - 1e-4]
            bad.append({"query": idmap[s]["item_id"], "rank1": idmap[top]["item_id"],
                        "cos_rank1_vs_query": round(cos_top_self, 6), "query_in_tied_top": self_in_ties})
        explained = all(b["cos_rank1_vs_query"] >= 0.999 for b in bad)
        n_ann_miss = sum(not b["query_in_tied_top"] for b in bad)
        out[str(d.relative_to(ROOT)).replace("\\", "/")] = {
            "self_rank1": f"{100 - len(bad)}/100" if len(sel) == 100 else f"{len(sel) - len(bad)}/{len(sel)}",
            "not_rank1": bad, "all_explained_by_identical_images": explained, "n_hnsw_missed_self": n_ann_miss,
            "pass_after_tie_rule": explained}
        print(d.name, out[str(d.relative_to(ROOT)).replace("\\", "/")]["self_rank1"], "explained" if explained else "NOT EXPLAINED")
    p = ROOT / "reports" / "hoan_thien" / "data" / "bench_index_sanity.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
