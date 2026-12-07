"""
Pha 4.F.2 — Mã hóa tách biệt truy vấn bộ crawl đầu tiên (tập test: 250 T2I + 120 CIR modifier_vi)
cho 4 cấu hình B0–B3 theo đúng tiền xử lý `BenchEncoder` (chữ thường cho SigLIP2, nguyên gốc cho SigLIP).

Đầu ra: index/bench_own_query_cache/<code>/{t2i_250.npy, cir_mod_120.npy, manifest.json}

Dùng:
  .venv_siglip2/Scripts/python.exe scripts/p4f_encode_own_queries.py --code B0
  .venv_siglip2/Scripts/python.exe scripts/p4f_encode_own_queries.py --code B1
  python scripts/p4f_encode_own_queries.py --code B2
  python scripts/p4f_encode_own_queries.py --code B3
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks.encoders import BenchEncoder  # noqa: E402
from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402
from src.eval.own_bench import verify_eval_sha256_manifest  # noqa: E402

DATASET_CFGS = {
    "crawl_v2_test": {
        "t2i": ROOT / "eval" / "crawl_v2_test_t2i_queries.json",
        "cir": ROOT / "eval" / "crawl_v2_test_cir_pairs.json",
        "sha": ROOT / "eval" / "crawl_v2_test_eval_set.sha256",
        "cache_root": ROOT / "index" / "bench_own_query_cache",
        "t2i_npy": "t2i_250.npy",
        "cir_npy": "cir_mod_120.npy",
    },
    "crawl_v3": {
        "t2i": ROOT / "eval" / "crawl_v3_t2i_queries.json",
        "cir": ROOT / "eval" / "crawl_v3_cir_pairs.json",
        "sha": ROOT / "eval" / "crawl_v3_eval_set.sha256",
        "cache_root": ROOT / "index" / "bench_own_query_cache_crawl_v3",
        "t2i_npy": "t2i_209.npy",
        "cir_npy": "cir_mod_120.npy",
    },
}


def _hash_texts(texts: list[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, choices=["B0", "B1", "B2", "B3", "B4"])
    ap.add_argument("--dataset", default="crawl_v2_test", choices=["crawl_v2_test", "crawl_v3"])
    ap.add_argument("--cache-root", type=pathlib.Path, default=None,
                    help="Thư mục gốc lưu query cache (mặc định: theo DATASET_CFGS)")
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()

    t0 = time.time()
    dcfg = DATASET_CFGS[a.dataset]
    sha_res = verify_eval_sha256_manifest(dcfg["sha"], ROOT / "eval")
    if not all(r["matched"] for r in sha_res):
        raise SystemExit(f"LỆCH SHA-256 trong {dcfg['sha']}: {sha_res}")

    t2i = json.load(open(dcfg["t2i"], encoding="utf-8"))["queries"]
    cir = json.load(open(dcfg["cir"], encoding="utf-8"))["pairs"]

    t2i_qids = [q["id"] for q in t2i]
    t2i_texts = [q["query"] for q in t2i]
    cir_pids = [p["id"] for p in cir]
    cir_mods = [p["modifier_vi"] for p in cir]

    enc = BenchEncoder(
        code=a.code,
        device="cuda" if torch.cuda.is_available() else "cpu",
        verify_hash=True,
        low_mem=True,
    )
    t2i_vecs = enc.encode_texts(t2i_texts, batch_size=a.batch_size).astype(np.float32)
    cir_vecs = enc.encode_texts(cir_mods, batch_size=a.batch_size).astype(np.float32)
    # L2-normalize chắc chắn
    for arr_name, arr in (("t2i", t2i_vecs), ("cir", cir_vecs)):
        assert np.all(np.isfinite(arr)), f"{arr_name} có NaN/inf"
    t2i_vecs = (t2i_vecs / np.linalg.norm(t2i_vecs, axis=1, keepdims=True).clip(min=1e-12)).astype(np.float32)
    cir_vecs = (cir_vecs / np.linalg.norm(cir_vecs, axis=1, keepdims=True).clip(min=1e-12)).astype(np.float32)

    cache_base = (ROOT / a.cache_root if (a.cache_root and not a.cache_root.is_absolute()) else a.cache_root) or dcfg["cache_root"]
    out_dir = cache_base / a.code
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / dcfg["t2i_npy"], t2i_vecs)
    np.save(out_dir / dcfg["cir_npy"], cir_vecs)

    info = enc.info()
    ckpt_tag = info["checkpoint_hash"] if info["checkpoint_hash"] else f"base_zero_shot:{info['model_name']}"
    manifest = {
        "dataset": a.dataset,
        "code": a.code,
        "checkpoint_hash": ckpt_tag,
        "encoder_info": info,
        "eval_sha256_verified": True,
        "t2i": {
            "file": dcfg["t2i_npy"],
            "n": len(t2i_texts),
            "qids": t2i_qids,
            "texts_sha256": _hash_texts(t2i_texts),
        },
        "cir_mod": {
            "file": dcfg["cir_npy"],
            "n": len(cir_mods),
            "pids": cir_pids,
            "texts_sha256": _hash_texts(cir_mods),
        },
        "commit": get_git_head(ROOT),
        "python": sys.executable,
        "transformers": __import__("transformers").__version__,
        "seed": 42,
        "elapsed_s": round(time.time() - t0, 1),
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    enc.close()
    print(f"Xong encode queries [{a.code}] -> {out_dir} ({manifest['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
