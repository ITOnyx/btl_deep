"""
Dựng index/merged_test_gallery từ phần TEST của merged_dataset (tập huấn luyện vit-2):
13.914 ảnh (4.095 Myntra + 9.819 Shopping100k), không ảnh nào nằm trong train/val của lần huấn luyện.

- Vector: dùng lại vector đã có trong index/reference_plus_crawl_v4_s100k_gallery (cùng checkpoint) theo đường dẫn ảnh,
  kiểm tra tương đương trên một mẫu bằng cách mã hóa lại; ảnh chưa có vector thì mã hóa mới bằng checkpoint hiện tại.
- Nhãn (articleType, gender, baseColour) lấy từ test_clean.jsonl của merged_dataset; màu NaN -> "" (không có nhãn màu).
- item_id: Myntra giữ mã gốc (khớp bộ truy vấn/CIR cũ), Shopping100k dùng uid của merged_dataset.

Chạy: python scripts/build_merged_test_gallery.py --dataset D:/Download/Hoc_sau_ver4_merged_dataset/Hoc_sau_ver4/data/merged_dataset
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.index.faiss_index import FaissHNSWIndex  # noqa: E402
from src.model.siglip_model import load_siglip_model  # noqa: E402
from src.preprocess.pipeline import SigLIPPreprocessor  # noqa: E402

REUSE_FROM = "reference_plus_crawl_v4_s100k_gallery"
OUT = ROOT / "index" / "merged_test_gallery"
N_PARITY = 32


def clean(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    s = str(v).strip()
    return "" if s.lower() in ("nan", "none", "na") else s


def path_key(p: str) -> str:
    p = p.replace("\\", "/")
    if "fashion-dataset/images/" in p:
        return "fashion::" + p.rsplit("/", 1)[1].rsplit(".", 1)[0]
    if "Shopping100k/Images/" in p:
        return "s100k::" + p.split("Shopping100k/Images/", 1)[1]
    return "other::" + p


def encode(paths, model, pre, device, batch=16):
    out = []
    for i in range(0, len(paths), batch):
        imgs = [pre.load_image(p) for p in paths[i:i + batch]]
        with torch.no_grad():
            pv = pre.preprocess_images(imgs, device=device, half_precision=(device == "cuda"))
            out.append(model.encode_image(pv).float().cpu().numpy())
        if (i // batch) % 25 == 0:
            print(f"  mã hóa {min(i + batch, len(paths))}/{len(paths)}", flush=True)
    E = np.vstack(out).astype(np.float32)
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="thư mục merged_dataset (có annotations/, images/)")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    ds = Path(a.dataset)
    if OUT.exists() and (OUT / "manifest.json").exists():
        raise SystemExit(f"{OUT} đã tồn tại — xóa thủ công nếu muốn dựng lại.")

    cfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))
    ckpt = cfg["checkpoint"]["checkpoint_hash"]
    src_dir = ROOT / "index" / REUSE_FROM
    if json.load(open(src_dir / "manifest.json", encoding="utf-8"))["checkpoint_hash"] != ckpt:
        raise SystemExit(f"{REUSE_FROM}: checkpoint_hash khác config.yaml.")
    src_map = json.load(open(src_dir / "id_map.json", encoding="utf-8"))
    src_E = np.load(src_dir / "image_embeddings.npy", mmap_mode="r")
    key2row = {path_key(m["path"]): i for i, m in enumerate(src_map)}

    rows = [json.loads(l) for l in open(ds / "annotations" / "test_clean.jsonl", encoding="utf-8") if l.strip()]
    split = json.load(open(ds / "annotations" / "splits.json", encoding="utf-8"))
    assert set(r["uid"] for r in rows) == set(split["test"]), "test_clean.jsonl lệch splits.json"

    id_map, reuse_idx, label_diff = [], [], Counter()
    for r in rows:
        if r["source"] == "fashion":
            item_id = str(r["orig_id"])
            local = ROOT / "data" / "fashion-dataset" / "images" / f"{item_id}.jpg"
            key = "fashion::" + item_id
        else:
            item_id = r["uid"]
            local = ROOT / "data" / "Shopping100k" / "Images" / r["orig_id"]
            key = "s100k::" + r["orig_id"]
        path = str(local.relative_to(ROOT)).replace("\\", "/") if local.exists() else str((ds / r["image_path"]).resolve()).replace("\\", "/")
        it = {
            "item_id": item_id, "path": path,
            "articleType": clean(r.get("article_type")), "gender": clean(r.get("gender")), "baseColour": clean(r.get("color")),
            "usage": clean(r.get("usage")), "season": clean(r.get("season")),
            "productDisplayName": clean(r.get("title_en")) or clean(r.get("title")),
            "masterCategory": clean(r.get("master_category")), "subCategory": clean(r.get("sub_category")),
            "brand": clean(r.get("brand")), "split": "merged_test", "source": r["source"], "merged_uid": r["uid"],
            "label_group": r["label_group"], "legacy_test": bool(r.get("legacy_test")), "in_scope": bool(r.get("in_scope")),
            "idx": len(id_map),
        }
        j = key2row.get(key)
        if j is not None:
            m = src_map[j]
            for f in ("articleType", "gender", "baseColour"):
                if str(m.get(f) or "") != it[f]:
                    label_diff[f] += 1
        reuse_idx.append(j)
        id_map.append(it)
    assert len({m["item_id"] for m in id_map}) == len(id_map), "item_id trùng"
    missing_files = [m["path"] for m in id_map if not Path(m["path"]).is_absolute() and not (ROOT / m["path"]).exists()]
    assert not missing_files, f"thiếu ảnh: {missing_files[:3]}"

    n_reuse = sum(j is not None for j in reuse_idx)
    print(f"{len(id_map)} ảnh | dùng lại vector: {n_reuse} | cần mã hóa: {len(id_map) - n_reuse}", flush=True)
    print("nguồn:", Counter(m["source"] for m in id_map), "| nhãn khác kho cũ (chỉ thống kê):", dict(label_diff), flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    pre = SigLIPPreprocessor(device=device)
    model = load_siglip_model(str(ROOT / cfg["paths"]["checkpoint_file"]), expected_hash=ckpt, device=device, fp16=(device == "cuda"))

    def full(p):
        return p if Path(p).is_absolute() else str(ROOT / p)

    # Kiểm tra tương đương: mã hóa lại một mẫu vector dùng lại
    rng = np.random.default_rng(42)
    have = [i for i, j in enumerate(reuse_idx) if j is not None]
    samp = sorted(rng.choice(have, size=min(N_PARITY, len(have)), replace=False).tolist())
    fresh = encode([full(id_map[i]["path"]) for i in samp], model, pre, device, a.batch)
    old = np.asarray(src_E[[reuse_idx[i] for i in samp]], dtype=np.float32)
    old /= np.maximum(np.linalg.norm(old, axis=1, keepdims=True), 1e-12)
    cos = (fresh * old).sum(1)
    print(f"kiểm tra tương đương {len(samp)} ảnh: cosine min={cos.min():.5f} mean={cos.mean():.5f}", flush=True)
    if cos.min() < 0.999:
        raise SystemExit("Vector dùng lại lệch so với mã hóa mới (cosine < 0,999) — dừng.")

    E = np.zeros((len(id_map), src_E.shape[1]), dtype=np.float32)
    for i, j in enumerate(reuse_idx):
        if j is not None:
            E[i] = src_E[j]
    todo = [i for i, j in enumerate(reuse_idx) if j is None]
    t0 = time.time()
    if todo:
        E[todo] = encode([full(id_map[i]["path"]) for i in todo], model, pre, device, a.batch)
    print(f"mã hóa xong {len(todo)} ảnh trong {time.time() - t0:.0f}s", flush=True)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "image_embeddings.npy", E)
    json.dump(id_map, open(OUT / "id_map.json", "w", encoding="utf-8"), ensure_ascii=False)
    idx = FaissHNSWIndex(dim=E.shape[1], M=32, ef_construction=200, ef_search=128)
    idx.add(E.copy())
    idx.save(OUT / "faiss_hnsw.bin")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        commit = "unknown"
    manifest = {
        "gallery_type": "merged_test_split",
        "purpose": "đánh giá bổ sung: toàn bộ phần test của merged_dataset (mô hình vit-2 chưa thấy khi huấn luyện)",
        "checkpoint_hash": ckpt,
        "splits_sha256": hashlib.sha256((ds / "annotations" / "splits.json").read_bytes()).hexdigest(),
        "test_jsonl_sha256": hashlib.sha256((ds / "annotations" / "test_clean.jsonl").read_bytes()).hexdigest(),
        "n_vectors": int(E.shape[0]), "embedding_dim": int(E.shape[1]),
        "by_source": dict(Counter(m["source"] for m in id_map)),
        "reused_vectors_from": REUSE_FROM, "n_reused": n_reuse, "n_encoded": len(todo),
        "parity_cosine_min": round(float(cos.min()), 6),
        "n_missing_colour": sum(1 for m in id_map if not m["baseColour"]),
        "hnsw_params": {"type": "IndexHNSWFlat", "M": 32, "ef_construction": 200, "ef_search": 128, "metric": "inner_product"},
        "commit_hash": commit, "seed": 42, "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "files": {"embeddings": "image_embeddings.npy", "id_map": "id_map.json", "index_bin": "faiss_hnsw.bin"},
    }
    json.dump(manifest, open(OUT / "manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"Xong -> {OUT} ({E.shape[0]} vector)", flush=True)


if __name__ == "__main__":
    main()
