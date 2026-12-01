"""Tính trước pHash (64-bit uint64) và MD5 cho toàn bộ ảnh đã thấy (Kaggle fashion + Shopping100k + _quarantine)
để Bước D kiểm tra chống rò rỉ nhanh và bao phủ 100% ảnh đã thấy.
Lưu cache tạm vào reports/external_test/seen_hashes_cache.npz (KHÔNG ghi vào index/ hay dữ liệu train).
"""
from __future__ import annotations

import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple

import imagehash
import numpy as np
import pandas as pd
from PIL import Image


def _hash_one(path_str: str) -> Tuple[Optional[int], Optional[str]]:
    try:
        raw = Path(path_str).read_bytes()
        md5 = hashlib.md5(raw).hexdigest()
        with Image.open(path_str) as im:
            ph = int(str(imagehash.phash(im.convert("L"))), 16)
        return ph, md5
    except Exception:
        return None, None


def _hash_chunk(paths: List[str]) -> Tuple[List[int], List[str]]:
    phashes: List[int] = []
    md5s: List[str] = []
    for p in paths:
        ph, md = _hash_one(p)
        if ph is not None:
            phashes.append(ph)
        if md is not None:
            md5s.append(md)
    return phashes, md5s


def _md5_chunk(paths: List[str]) -> List[str]:
    md5s: List[str] = []
    for p in paths:
        try:
            md5s.append(hashlib.md5(Path(p).read_bytes()).hexdigest())
        except Exception:
            continue
    return md5s


def main() -> None:
    t0 = time.time()
    out_dir = Path("reports/external_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "seen_hashes_cache.npz"

    n_workers = min(8, os.cpu_count() or 4)
    all_phashes: List[int] = []
    all_md5s: List[str] = []
    source_stats: List[str] = []

    # 1. Kaggle fashion-dataset: lấy pHash sẵn từ catalog_rebuild.parquet + tính MD5 trên đĩa
    cat_p = Path("data/catalog/catalog_rebuild.parquet")
    if cat_p.exists():
        df = pd.read_parquet(cat_p, columns=["phash"])
        vals = []
        for x in df["phash"].dropna().tolist():
            s = str(x).strip()
            if len(s) == 16:
                try:
                    vals.append(int(s, 16))
                except ValueError:
                    pass
        all_phashes.extend(vals)
        source_stats.append(f"catalog_rebuild.parquet: {len(vals)} pHash")
        print(f"[1/3] catalog_rebuild.parquet: {len(vals)} pHash ({time.time()-t0:.1f}s)")

    fash_dir = Path("data/fashion-dataset/images")
    if fash_dir.exists():
        f_paths = [str(p) for p in fash_dir.glob("*.jpg")]
        chunks = [f_paths[i : i + 1000] for i in range(0, len(f_paths), 1000)]
        f_md5s: List[str] = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for res in ex.map(_md5_chunk, chunks):
                f_md5s.extend(res)
        all_md5s.extend(f_md5s)
        source_stats.append(f"data/fashion-dataset/images: {len(f_md5s)} MD5")
        print(f"[1/3] fashion-dataset MD5: {len(f_md5s)} ({time.time()-t0:.1f}s)")

    # 2. Shopping100k: tính pHash + MD5 toàn bộ ảnh
    s100k_dir = Path("data/Shopping100k/Images")
    if s100k_dir.exists():
        s_paths = [str(p) for p in s100k_dir.rglob("*.jpg")]
        print(f"[2/3] Shopping100k: tìm thấy {len(s_paths)} ảnh, đang tính pHash + MD5 ({n_workers} workers)...")
        chunks = [s_paths[i : i + 500] for i in range(0, len(s_paths), 500)]
        s_ph: List[int] = []
        s_md: List[str] = []
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for idx, (ph_c, md_c) in enumerate(ex.map(_hash_chunk, chunks), 1):
                s_ph.extend(ph_c)
                s_md.extend(md_c)
                if idx % 40 == 0 or idx == len(chunks):
                    print(f"  Shopping100k tiến độ: {len(s_ph)}/{len(s_paths)} ({time.time()-t0:.1f}s)")
        all_phashes.extend(s_ph)
        all_md5s.extend(s_md)
        source_stats.append(f"data/Shopping100k/Images: {len(s_ph)} pHash / {len(s_md)} MD5")

    # 3. Các thư mục cũ khác nếu tồn tại (data/images, data/merged_dataset, data/_quarantine ảnh)
    for extra in ("data/images", "data/merged_dataset"):
        ep = Path(extra)
        if ep.exists():
            e_paths = [str(p) for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp") for p in ep.rglob(ext)]
            if e_paths:
                chunks = [e_paths[i : i + 500] for i in range(0, len(e_paths), 500)]
                e_ph, e_md = [], []
                with ProcessPoolExecutor(max_workers=n_workers) as ex:
                    for ph_c, md_c in ex.map(_hash_chunk, chunks):
                        e_ph.extend(ph_c)
                        e_md.extend(md_c)
                all_phashes.extend(e_ph)
                all_md5s.extend(e_md)
                source_stats.append(f"{extra}: {len(e_ph)} pHash / {len(e_md)} MD5")
        else:
            source_stats.append(f"{extra}: 0 (không tồn tại trên đĩa)")

    # Deduplicate arrays to save space
    uniq_ph = np.unique(np.array(all_phashes, dtype=np.uint64))
    uniq_md5 = np.unique(np.array(all_md5s, dtype="<U32"))
    np.savez_compressed(
        cache_path,
        phashes=uniq_ph,
        md5s=uniq_md5,
        source_stats=np.array(source_stats, dtype=object),
    )
    print(f"[DONE] Đã lưu {cache_path}: {len(uniq_ph)} unique pHash, {len(uniq_md5)} unique MD5 trong {time.time()-t0:.1f}s")
    for st in source_stats:
        print("  -", st)


if __name__ == "__main__":
    main()
