"""
Pha 4.F.2 — Dựng gallery (embedding + FAISS HNSW + manifest) cho B0 (SigLIP2 gốc zero-shot)
hoặc B3 (SigLIP gốc zero-shot) trên đúng 6.926 ảnh của `index/crawl_v2_test_gallery/id_map.json`.

Tối ưu RAM thấp:
  - Dùng BenchEncoder(low_mem=True, fp16) + gc.collect() ngay sau nạp mô hình.
  - Batch ảnh nhỏ (mặc định batch_size=8), chia shard nhỏ (mặc định shard_size=500) để resume chắc chắn
    và chỉ giữ tối đa một lô ngắn ảnh PIL trong RAM.
  - Tự kiểm tra tính hợp lệ (shape + finite) của các shard đã có trước khi bỏ qua.
  - Giải phóng hoàn toàn mô hình (close + del + gc.collect + empty_cache) trước khi ghép và dựng FAISS HNSW.

Dùng:
  .venv_siglip2/Scripts/python.exe scripts/p4f_build_own_gallery.py --code B0
  python scripts/p4f_build_own_gallery.py --code B3
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import gc
import hashlib
import json
import os
import pathlib
import shutil
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks.encoders import BenchEncoder  # noqa: E402
from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402
from src.index.faiss_index import FaissHNSWIndex  # noqa: E402

SRC_IDMAPS = {
    "crawl_v2_test": ROOT / "index" / "crawl_v2_test_gallery" / "id_map.json",
    "crawl_v3": ROOT / "index" / "crawl_v3_gallery" / "id_map.json",
}


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _free_ram_gb() -> float:
    class _MemStat(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]
    ms = _MemStat()
    ms.dwLength = ctypes.sizeof(_MemStat)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return ms.ullAvailPhys / (1024 ** 3)


def _valid_shard(path: pathlib.Path, expected_rows: int) -> bool:
    if not path.is_file():
        return False
    try:
        arr = np.load(path, mmap_mode="r")
        ok = arr.shape == (expected_rows, 1152) and bool(np.all(np.isfinite(arr)))
        del arr
        return ok
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, choices=["B0", "B3", "B4"])
    ap.add_argument("--dataset", default="crawl_v2_test", choices=["crawl_v2_test", "crawl_v3"])
    ap.add_argument("--out-root", type=pathlib.Path, default=None,
                    help="Thư mục gốc chứa bench_own_<dataset>_<code> (mặc định: index/)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--shard-size", type=int, default=500)
    a = ap.parse_args()

    t0 = time.time()
    src_idmap = SRC_IDMAPS[a.dataset]
    out_base = (ROOT / a.out_root if (a.out_root and not a.out_root.is_absolute()) else a.out_root) or (ROOT / "index")
    out_dir = out_base / f"bench_own_{a.dataset}_{a.code}"
    shard_dir = out_dir / "_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    idmap_raw = src_idmap.read_bytes()
    idmap_sha = _sha256_bytes(idmap_raw)
    id_map = json.loads(idmap_raw.decode("utf-8"))
    n_total = len(id_map)
    paths = [ROOT / it["path"] for it in id_map]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit(f"Thiếu {len(missing)} ảnh trên đĩa, vd: {missing[:3]}")

    shards_plan = [(s, min(s + a.shard_size, n_total)) for s in range(0, n_total, a.shard_size)]
    pending = []
    for s, e in shards_plan:
        dst = shard_dir / f"shard_{s:05d}.npy"
        if not _valid_shard(dst, e - s):
            pending.append((s, e))

    free_before_load = _free_ram_gb()
    print(
        f"[{a.code} | {a.dataset}] Gallery {n_total} ảnh | {len(shards_plan) - len(pending)}/{len(shards_plan)} shard hợp lệ | "
        f"free RAM={free_before_load:.2f} GB | batch={a.batch_size}",
        flush=True,
    )
    if pending and free_before_load < 6.0:
        print(f"  [CẢNH BÁO RAM] RAM trống {free_before_load:.2f} GB < 6,0 GB; gọi gc và chờ 5s trước khi nạp...", flush=True)
        gc.collect()
        time.sleep(5)
        free_before_load = _free_ram_gb()
        print(f"  [RAM sau chờ] free RAM={free_before_load:.2f} GB", flush=True)

    enc_info = None
    if pending:
        enc = BenchEncoder(
            code=a.code,
            device="cuda" if torch.cuda.is_available() else "cpu",
            verify_hash=True,
            low_mem=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        enc_info = enc.info()
        print(f"  [{a.code}] Loaded model | free RAM={_free_ram_gb():.2f} GB", flush=True)

        for s, e in pending:
            ts = time.time()
            # Mã hóa từng tiểu lô 64 ảnh để PIL không tích tụ RAM
            parts = []
            for sub in range(s, e, 64):
                sub_end = min(sub + 64, e)
                v = enc.encode_images(paths[sub:sub_end], batch_size=a.batch_size, progress=False)
                parts.append(v)
                gc.collect()
            vecs = np.concatenate(parts, axis=0).astype(np.float32)
            del parts
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = (vecs / np.where(norms > 1e-12, norms, 1.0)).astype(np.float32)
            assert vecs.shape == (e - s, 1152) and np.all(np.isfinite(vecs))
            tmp = shard_dir / f"shard_{s:05d}.tmp.npy"
            dst = shard_dir / f"shard_{s:05d}.npy"
            np.save(tmp, vecs)
            os.replace(tmp, dst)
            del vecs
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(
                f"  [{a.code}] shard {s:05d}..{e:05d} xong ({time.time() - ts:.1f}s) | free RAM={_free_ram_gb():.2f} GB",
                flush=True,
            )

        enc.close()
        del enc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        from src.eval.benchmarks.encoders import SPECS
        sp = SPECS[a.code]
        enc_info = {"code": sp.code, "label": sp.label, "model_name": sp.model_name,
                    "checkpoint": sp.checkpoint, "checkpoint_hash": sp.checkpoint_hash}

    # Ghép toàn bộ shard thành image_embeddings.npy
    embs = np.concatenate([np.load(shard_dir / f"shard_{s:05d}.npy") for s, _ in shards_plan], axis=0).astype(np.float32)
    assert embs.shape == (n_total, 1152), f"Shape lệch: {embs.shape}"
    assert np.all(np.isfinite(embs)), "Embedding chứa NaN/inf"
    np.save(out_dir / "image_embeddings.npy", embs)
    shutil.copyfile(src_idmap, out_dir / "id_map.json")

    # Dựng FAISS HNSW đúng chuẩn Mục A (M=32, efConstruction=200, efSearch=128, inner product)
    hnsw = FaissHNSWIndex(dim=1152, M=32, ef_construction=200, ef_search=128)
    hnsw.add(embs)
    hnsw.save(out_dir / "faiss_hnsw.bin")

    ckpt_tag = enc_info["checkpoint_hash"] if enc_info.get("checkpoint_hash") else f"base_zero_shot:{enc_info['model_name']}"
    manifest = {
        "gallery_type": f"own_benchmark_{a.dataset}",
        "dataset": a.dataset,
        "code": a.code,
        "label": enc_info["label"],
        "model_name": enc_info["model_name"],
        "checkpoint_hash": ckpt_tag,
        "source_id_map": str(src_idmap.relative_to(ROOT)).replace("\\", "/"),
        "source_id_map_sha256": idmap_sha,
        "free_ram_before_load_gb": round(free_before_load, 2),
        "n_vectors": n_total,
        "embedding_dim": 1152,
        "hnsw_params": {
            "type": "IndexHNSWFlat",
            "M": 32,
            "ef_construction": 200,
            "ef_search": 128,
            "metric": "inner_product",
        },
        "encoder_info": enc_info,
        "commit_hash": get_git_head(ROOT),
        "seed": 42,
        "elapsed_s": round(time.time() - t0, 1),
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "files": {
            "embeddings": "image_embeddings.npy",
            "id_map": "id_map.json",
            "index_bin": "faiss_hnsw.bin",
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Xong gallery [{a.code}] -> {out_dir} ({manifest['elapsed_s']}s) | free RAM={_free_ram_gb():.2f} GB", flush=True)


if __name__ == "__main__":
    main()
