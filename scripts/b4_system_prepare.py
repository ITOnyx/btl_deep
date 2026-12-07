"""
Chuẩn bị cấu hình tạm và 3 gallery cho đánh giá mức HỆ THỐNG của B4 (SigLIP2 10 epoch):
  - data/bench_b4_tmp/system/config_b4.yaml (bản sao config.yaml, chỉ đổi checkpoint sang B4; KHÔNG sửa config.yaml gốc)
  - data/bench_b4_tmp/system/crawl_v2_test_gallery/ (6.926 ảnh: tái sử dụng embedding B4 đã mã hóa + copy colour_profile.npy)
  - data/bench_b4_tmp/system/crawl_v3_gallery/      (3.587 ảnh: tái sử dụng embedding B4 đã mã hóa + copy colour_profile.npy)
  - data/bench_b4_tmp/system/crawl_v2_gallery/      (10.057 ảnh: tái sử dụng 6.926 ảnh đã có, chỉ mã hóa 3.131 ảnh còn thiếu
                                                     theo shard 500 với BenchEncoder low_mem, dựng HNSW + copy colour_profile.npy)
"""
from __future__ import annotations

import datetime as dt
import gc
import hashlib
import json
import os
import pathlib
import random
import shutil
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks.encoders import SPECS, BenchEncoder  # noqa: E402
from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402
from src.index.faiss_index import FaissHNSWIndex  # noqa: E402

B4_HASH = SPECS["B4"].checkpoint_hash
B4_CKPT = SPECS["B4"].checkpoint
SYS_ROOT = ROOT / "data" / "bench_b4_tmp" / "system"


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest().lower()


def _write_config_b4() -> pathlib.Path:
    SYS_ROOT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    cfg["checkpoint"]["checkpoint_hash"] = B4_HASH
    cfg["paths"]["checkpoint_dir"] = "data/checkpoints_siglip2_10ep"
    cfg["paths"]["checkpoint_file"] = B4_CKPT
    out = SYS_ROOT / "config_b4.yaml"
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"Wrote temp config -> {out}", flush=True)
    return out


def _copy_ready_gallery(src_b4_dir: pathlib.Path, canon_dir: pathlib.Path, dst_dir: pathlib.Path) -> None:
    if (dst_dir / "manifest.json").is_file() and (dst_dir / "colour_profile.npy").is_file():
        print(f"{dst_dir.name} đã sẵn sàng — bỏ qua", flush=True)
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    # Kiểm tra id_map trùng khớp tuyệt đối với gallery gốc trước khi copy colour_profile.npy
    src_ids = [str(x["item_id"]) for x in json.load(open(src_b4_dir / "id_map.json", encoding="utf-8"))]
    can_ids = [str(x["item_id"]) for x in json.load(open(canon_dir / "id_map.json", encoding="utf-8"))]
    if src_ids != can_ids:
        raise RuntimeError(f"Thứ tự id_map lệch giữa {src_b4_dir} và {canon_dir}")
    for fname in ("image_embeddings.npy", "id_map.json", "faiss_hnsw.bin", "manifest.json"):
        shutil.copyfile(src_b4_dir / fname, dst_dir / fname)
    for fname in ("colour_profile.npy", "colour_profile.json"):
        if (canon_dir / fname).is_file():
            shutil.copyfile(canon_dir / fname, dst_dir / fname)
    # Xác nhận manifest checkpoint_hash khớp B4
    man = json.load(open(dst_dir / "manifest.json", encoding="utf-8"))
    assert str(man["checkpoint_hash"]).lower() == B4_HASH.lower(), man["checkpoint_hash"]
    print(f"Prepared {dst_dir} ({len(src_ids)} imgs, colour_profile={(dst_dir / 'colour_profile.npy').is_file()})", flush=True)


def _valid_shard(path: pathlib.Path, rows: int) -> bool:
    if not path.is_file():
        return False
    try:
        a = np.load(path, mmap_mode="r")
        ok = a.shape == (rows, 1152) and bool(np.all(np.isfinite(a)))
        del a
        return ok
    except Exception:  # noqa: BLE001
        return False


def _build_crawl_v2_full(
    test_b4_dir: pathlib.Path,
    canon_v2_dir: pathlib.Path,
    dst_dir: pathlib.Path,
    batch_size: int = 8,
    shard_size: int = 500,
) -> None:
    if (dst_dir / "manifest.json").is_file() and (dst_dir / "colour_profile.npy").is_file():
        man = json.load(open(dst_dir / "manifest.json", encoding="utf-8"))
        if str(man.get("checkpoint_hash", "")).lower() == B4_HASH.lower() and man.get("n_vectors") == 10057:
            print(f"{dst_dir.name} đã hoàn tất ({man['n_vectors']} vectors) — bỏ qua", flush=True)
            return

    t0 = time.time()
    dst_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = dst_dir / "_shards_missing"
    shard_dir.mkdir(parents=True, exist_ok=True)

    idmap_v2_raw = (canon_v2_dir / "id_map.json").read_bytes()
    idmap_v2 = json.loads(idmap_v2_raw.decode("utf-8"))
    idmap_test = json.load(open(test_b4_dir / "id_map.json", encoding="utf-8"))
    emb_test = np.load(test_b4_dir / "image_embeddings.npy").astype(np.float32)
    test_pos = {str(it["item_id"]): (i, it["path"]) for i, it in enumerate(idmap_test)}

    missing_indices: list[int] = []
    missing_paths: list[pathlib.Path] = []
    reused = 0
    for idx, it in enumerate(idmap_v2):
        iid = str(it["item_id"])
        if iid in test_pos and test_pos[iid][1] == it["path"]:
            reused += 1
        else:
            missing_indices.append(idx)
            p = ROOT / it["path"]
            if not p.is_file():
                raise FileNotFoundError(f"Thiếu ảnh: {p}")
            missing_paths.append(p)

    n_miss = len(missing_indices)
    print(f"[B4 | crawl_v2 full] total={len(idmap_v2)}, reused_from_test={reused}, to_encode={n_miss}", flush=True)

    shards_plan = [(s, min(s + shard_size, n_miss)) for s in range(0, n_miss, shard_size)]
    pending = [(s, e) for s, e in shards_plan if not _valid_shard(shard_dir / f"shard_{s:05d}.npy", e - s)]

    enc_info = None
    if pending:
        enc = BenchEncoder("B4", device="cuda" if torch.cuda.is_available() else "cpu", verify_hash=True, low_mem=True)
        enc_info = enc.info()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for s, e in pending:
            ts = time.time()
            parts = []
            for sub in range(s, e, 64):
                sub_e = min(sub + 64, e)
                v = enc.encode_images(missing_paths[sub:sub_e], batch_size=batch_size, progress=False)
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
            print(f"  [B4 crawl_v2] missing shard {s:05d}..{e:05d} xong ({time.time() - ts:.1f}s)", flush=True)
        enc.close()
        del enc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        sp = SPECS["B4"]
        enc_info = {"code": sp.code, "label": sp.label, "model_name": sp.model_name,
                    "checkpoint": sp.checkpoint, "checkpoint_hash": sp.checkpoint_hash}

    # Ghép đủ 10.057 embedding theo đúng thứ tự id_map.json của crawl_v2_gallery
    miss_embs = np.concatenate([np.load(shard_dir / f"shard_{s:05d}.npy") for s, _ in shards_plan], axis=0).astype(np.float32)
    assert miss_embs.shape == (n_miss, 1152)
    full_embs = np.zeros((len(idmap_v2), 1152), dtype=np.float32)
    miss_ptr = 0
    for idx, it in enumerate(idmap_v2):
        iid = str(it["item_id"])
        if iid in test_pos and test_pos[iid][1] == it["path"]:
            full_embs[idx] = emb_test[test_pos[iid][0]]
        else:
            full_embs[idx] = miss_embs[miss_ptr]
            miss_ptr += 1
    assert miss_ptr == n_miss
    norms = np.linalg.norm(full_embs, axis=1)
    assert np.all(np.isfinite(full_embs)) and float(norms.min()) > 0.999 and float(norms.max()) < 1.001

    np.save(dst_dir / "image_embeddings.npy", full_embs)
    (dst_dir / "id_map.json").write_bytes(idmap_v2_raw)
    for fname in ("colour_profile.npy", "colour_profile.json"):
        if (canon_v2_dir / fname).is_file():
            shutil.copyfile(canon_v2_dir / fname, dst_dir / fname)

    hnsw = FaissHNSWIndex(dim=1152, M=32, ef_construction=200, ef_search=128)
    hnsw.add(full_embs)
    hnsw.save(dst_dir / "faiss_hnsw.bin")

    # Sanity check: 100 self-queries (seed=42)
    sel = random.Random(42).sample(range(len(idmap_v2)), 100)
    D, I = hnsw.search(full_embs[sel], top_k=1)
    self_r1 = int(sum(int(I[j][0]) == s for j, s in enumerate(sel)))
    manifest = {
        "gallery_type": "system_eval_crawl_v2_B4",
        "dataset": "crawl_v2",
        "code": "B4",
        "checkpoint_hash": B4_HASH,
        "catalog_hash": hashlib.sha256(idmap_v2_raw).hexdigest(),
        "n_vectors": len(idmap_v2),
        "embedding_dim": 1152,
        "reused_from_crawl_v2_test": reused,
        "newly_encoded": n_miss,
        "hnsw_params": {"type": "IndexHNSWFlat", "M": 32, "ef_construction": 200, "ef_search": 128, "metric": "inner_product"},
        "encoder_info": enc_info,
        "sanity": {
            "self_query_rank1": f"{self_r1}/100",
            "self_query_min_cos": round(float(D[:, 0].min()), 6),
            "norm_min": round(float(norms.min()), 6),
            "norm_max": round(float(norms.max()), 6),
            "pass": self_r1 == 100 and float(D[:, 0].min()) >= 0.9999,
        },
        "commit_hash": get_git_head(ROOT),
        "seed": 42,
        "elapsed_s": round(time.time() - t0, 1),
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "files": {"embeddings": "image_embeddings.npy", "id_map": "id_map.json", "index_bin": "faiss_hnsw.bin"},
    }
    (dst_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.rmtree(shard_dir, ignore_errors=True)
    print(f"Xong crawl_v2 full B4 -> {dst_dir} ({manifest['elapsed_s']}s) sanity={manifest['sanity']}", flush=True)


def main() -> None:
    _write_config_b4()
    _copy_ready_gallery(
        ROOT / "data" / "bench_b4_tmp" / "bench_own_crawl_v2_test_B4",
        ROOT / "index" / "crawl_v2_test_gallery",
        SYS_ROOT / "crawl_v2_test_gallery",
    )
    _copy_ready_gallery(
        ROOT / "data" / "bench_b4_tmp" / "bench_own_crawl_v3_B4",
        ROOT / "index" / "crawl_v3_gallery",
        SYS_ROOT / "crawl_v3_gallery",
    )
    _build_crawl_v2_full(
        ROOT / "data" / "bench_b4_tmp" / "bench_own_crawl_v2_test_B4",
        ROOT / "index" / "crawl_v2_gallery",
        SYS_ROOT / "crawl_v2_gallery",
    )


if __name__ == "__main__":
    main()
