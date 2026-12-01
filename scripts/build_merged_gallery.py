"""
Dựng KHO GỘP từ các gallery đã có (ghép vector sẵn có, KHÔNG cần GPU, không sửa gallery nguồn).

Kho định nghĩa sẵn:
  reference_plus_crawl  = reference_gallery + crawl_v2 (dev + test, nhãn đã sửa V3) [+ crawl_v3 nếu đã dựng]
                          -> kho DEMO lớn nhất. Có ảnh train (Myntra) nên KHÔNG dùng cho số liệu chính thức.
  crawl_merged          = crawl_v2 (dev + test) + crawl_v3
                          -> kho ĐÁNH GIÁ ngoài miền cỡ lớn (mọi ảnh mô hình chưa thấy khi train).

Kiểm tra: cùng checkpoint_hash với config.yaml, số vector khớp id_map, item_id không trùng giữa các nguồn.
Mỗi mục id_map được thêm trường source_gallery.

Chạy:  python scripts/build_merged_gallery.py reference_plus_crawl
       python scripts/build_merged_gallery.py crawl_merged        (cần index/crawl_v3_gallery)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.index.faiss_index import FaissHNSWIndex  # noqa: E402

PRESETS = {
    "reference_plus_crawl": {
        "required": ["reference_gallery", "crawl_v2_dev_gallery", "crawl_v2_test_gallery"],
        "optional": ["crawl_v3_gallery"],
        "purpose": "demo (có ảnh train Myntra trong reference_gallery -> chỉ ước lượng lạc quan, không báo cáo chính thức)",
    },
    "reference_plus_crawl_v4": {
        # kho demo + biến thể màu crawl_v4; KHÔNG gồm crawl_v3 (tập test: ảnh crawl_v3 dùng làm truy vấn CIR)
        "required": ["reference_gallery", "crawl_v2_dev_gallery", "crawl_v2_test_gallery", "crawl_v4_gallery"],
        "optional": [],
        "purpose": "demo: reference_plus_crawl + crawl_v4 (biến thể màu bổ sung tổ hợp loại/giới/màu còn thiếu)",
    },
    "reference_plus_crawl_v4_s100k": {
        # kho demo lớn nhất: reference_plus_crawl_v4 + Shopping100k (ảnh huấn luyện có sẵn trên máy); KHÔNG gồm crawl_v3
        "required": ["reference_gallery", "crawl_v2_dev_gallery", "crawl_v2_test_gallery", "crawl_v4_gallery",
                     "shopping100k_demo_gallery"],
        "optional": [],
        "purpose": "demo, chỉ ảnh đủ nhãn loại + màu cụ thể + giới tính (có ảnh huấn luyện -> chỉ ước lượng lạc quan)",
        "require_full_labels": True,
        "exclude_ids_file": "reports/kho_lon_s100k/exclude_group_photos.json",  # ảnh chụp nhóm nhiều người
    },
    "crawl_merged": {
        "required": ["crawl_v2_dev_gallery", "crawl_v2_test_gallery", "crawl_v3_gallery"],
        "optional": [],
        "purpose": "đánh giá ngoài miền trên kho lớn (mọi ảnh mô hình chưa thấy khi huấn luyện)",
    },
}


GENDERS_OK = {"Men", "Women", "Boys", "Girls", "Unisex"}
COLOUR_BAD = {"", "multi", "n/a", "na", "nan", "none", "needs_review"}
TYPE_BAD = {"", "n/a", "nan", "none", "needs_review", "out_of_scope"}


def full_labels(it: dict) -> bool:
    """Có loại sản phẩm, MỘT màu cụ thể (không trống, không 'Multi') và giới tính phân loại được (kể cả Unisex)."""
    return (str(it.get("articleType") or "").strip().lower() not in TYPE_BAD
            and str(it.get("baseColour") or "").strip().lower() not in COLOUR_BAD
            and str(it.get("gender") or "").strip() in GENDERS_OK)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("preset", choices=sorted(PRESETS))
    args = ap.parse_args()
    preset = PRESETS[args.preset]
    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    ckpt = cfg["checkpoint"]["checkpoint_hash"]

    sources = list(preset["required"])
    for name in preset["optional"]:
        if (ROOT / "index" / name / "manifest.json").exists():
            sources.append(name)
        else:
            print(f"(bỏ qua {name}: chưa dựng)")
    missing = [s for s in sources if not (ROOT / "index" / s / "manifest.json").exists()]
    if missing:
        raise SystemExit(f"Thiếu gallery nguồn: {missing}")

    embs, id_map, seen, counts, dropped = [], [], set(), {}, {}
    for s in sources:
        d = ROOT / "index" / s
        man = json.load(open(d / "manifest.json", encoding="utf-8"))
        if man.get("checkpoint_hash") != ckpt:
            raise SystemExit(f"{s}: checkpoint_hash khác config.yaml — không gộp vector lệch mô hình.")
        E = np.load(d / "image_embeddings.npy").astype(np.float32)
        items = json.load(open(d / "id_map.json", encoding="utf-8"))
        if len(items) != E.shape[0]:
            raise SystemExit(f"{s}: {len(items)} mục id_map nhưng {E.shape[0]} vector.")
        dup = seen & {it["item_id"] for it in items}
        if dup:
            raise SystemExit(f"{s}: {len(dup)} item_id trùng với nguồn trước (vd {sorted(dup)[:3]}).")
        if preset.get("require_full_labels") or preset.get("exclude_ids_file"):
            excl = set(json.load(open(ROOT / preset["exclude_ids_file"], encoding="utf-8"))["item_ids"]) if preset.get("exclude_ids_file") else set()
            keep = np.array([(full_labels(it) if preset.get("require_full_labels") else True) and it["item_id"] not in excl
                             for it in items], dtype=bool)
            dropped[s] = int((~keep).sum())
            items = [it for it, k in zip(items, keep) if k]
            E = E[keep]
        for it in items:
            seen.add(it["item_id"])
            id_map.append({**it, "idx": len(id_map), "source_gallery": s})
        embs.append(E)
        counts[s] = len(items)

    E = np.vstack(embs)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    out = ROOT / "index" / f"{args.preset}_gallery"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "image_embeddings.npy", E)
    json.dump(id_map, open(out / "id_map.json", "w", encoding="utf-8"), ensure_ascii=False)
    idx = FaissHNSWIndex(dim=E.shape[1], M=32, ef_construction=200, ef_search=128)
    idx.add(E.copy())
    idx.save(out / "faiss_hnsw.bin")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        commit = "unknown"
    manifest = {
        "gallery_type": f"merged_{args.preset}", "purpose": preset["purpose"], "checkpoint_hash": ckpt,
        "sources": {s: {"n": n, "manifest_sha256": hashlib.sha256((ROOT / "index" / s / "manifest.json").read_bytes()).hexdigest()}
                    for s, n in counts.items()},
        "n_vectors": int(E.shape[0]), "embedding_dim": int(E.shape[1]),
        "filter": ("chỉ ảnh đủ nhãn: loại + màu cụ thể (không trống/Multi) + giới tính" if preset.get("require_full_labels") else "không"),
        "dropped_by_filter": dropped,
        "exclude_ids_file": preset.get("exclude_ids_file"),
        "hnsw_params": {"type": "IndexHNSWFlat", "M": 32, "ef_construction": 200, "ef_search": 128, "metric": "inner_product"},
        "commit_hash": commit, "seed": 42, "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "files": {"embeddings": "image_embeddings.npy", "id_map": "id_map.json", "index_bin": "faiss_hnsw.bin"},
    }
    json.dump(manifest, open(out / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"{out.name}: {E.shape[0]:,} vector từ {counts}" + (f" | bỏ vì thiếu nhãn: {dropped}" if dropped else ""))
    print("articleType nhiều nhất:", Counter(it["articleType"] for it in id_map).most_common(5))


if __name__ == "__main__":
    main()
