"""
Pha 4 (Mục B) — Chỉ mã hóa lại 2.597 câu VI Fashion200K đã đổi sau khi sửa lỗi thuật ngữ thời trang
(`bench_translations_fashion200k_v2.json`), giữ nguyên vector của 7.256 câu không đổi từ cache `f200k_t2i_vi.npy`.

Lưu `f200k_t2i_vi_v2.npy` + cập nhật entry `f200k_t2i_vi_v2` trong `index/bench_query_cache/<code>/manifest.json`.
Mục hợp lệ tự bỏ qua (không nạp mô hình).

Dùng:
  .venv_siglip2/Scripts/python.exe scripts/p4_encode_f200k_vi_v2.py --code B0
  .venv_siglip2/Scripts/python.exe scripts/p4_encode_f200k_vi_v2.py --code B1
  python scripts/p4_encode_f200k_vi_v2.py --code B2
  python scripts/p4_encode_f200k_vi_v2.py --code B3
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks import protocols as P  # noqa: E402
from src.eval.benchmarks.encoders import BenchEncoder  # noqa: E402
from src.eval.benchmarks.query_cache import (  # noqa: E402
    CACHE_ROOT,
    load_manifest,
    load_validated_entry,
    save_manifest,
    sha256_str_list,
    validate_entry,
)

DATA = ROOT / "reports" / "hoan_thien" / "data"
ENV_FOR_CODE = {"B0": "venv_siglip2", "B1": "venv_siglip2", "B2": "system", "B3": "system", "B4": "venv_siglip2"}


def _check_env(code: str) -> None:
    exp = ENV_FOR_CODE[code]
    is_venv = ".venv_siglip2" in sys.executable
    if (exp == "venv_siglip2") != is_venv:
        raise SystemExit(f"{code} phải chạy bằng môi trường {exp}; đang dùng {sys.executable}")


def _resolve(p: pathlib.Path | None, default: pathlib.Path) -> pathlib.Path:
    if p is None:
        return default
    return p if p.is_absolute() else ROOT / p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, choices=["B0", "B1", "B2", "B3", "B4"])
    ap.add_argument("--index-root", type=pathlib.Path, default=None)
    ap.add_argument("--cache-root", type=pathlib.Path, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    _check_env(a.code)
    index_root = _resolve(a.index_root, ROOT / "index")
    cache_root = _resolve(a.cache_root, CACHE_ROOT)
    idx_dir = index_root / f"bench_fashion200k_{a.code}"
    idx_man = json.load(open(idx_dir / "manifest.json", encoding="utf-8"))
    idmap = json.load(open(idx_dir / "id_map.json", encoding="utf-8"))
    ckpt_hash = idx_man["checkpoint_hash"]

    qs = P.fashion200k_t2i(idmap, drop_leak=False)
    tr_v1 = json.load(open(DATA / "bench_translations_fashion200k.json", encoding="utf-8"))["translations"]
    tr_v2 = json.load(open(DATA / "bench_translations_fashion200k_v2.json", encoding="utf-8"))["translations"]

    qids = [q["qid"] for q in qs]
    texts_v1 = [tr_v1[q["text_en"]] for q in qs]
    texts_v2 = [tr_v2[q["text_en"]] for q in qs]

    cache_dir = cache_root / a.code
    if not a.force:
        ok, _ = validate_entry(
            cache_dir,
            "f200k_t2i_vi_v2",
            expected_code=a.code,
            expected_checkpoint_hash=ckpt_hash,
            expected_qids=qids,
            expected_texts=texts_v2,
            expected_lang="vi_v2",
        )
        if ok:
            print(f"[{a.code}] f200k_t2i_vi_v2 đã hợp lệ — bỏ qua (không nạp mô hình)", flush=True)
            return

    # Nạp cache VI gốc đã xác thực
    vecs_v1 = load_validated_entry(
        cache_dir,
        "f200k_t2i_vi",
        expected_code=a.code,
        expected_checkpoint_hash=ckpt_hash,
        expected_qids=qids,
        expected_texts=texts_v1,
        expected_lang="vi",
    )
    changed_idx = [i for i, (o, n) in enumerate(zip(texts_v1, texts_v2)) if o != n]
    changed_texts = [texts_v2[i] for i in changed_idx]

    t0 = time.time()
    enc = BenchEncoder(a.code, low_mem=True)
    try:
        new_sub = enc.encode_texts(changed_texts, batch_size=64)
    finally:
        enc.close()

    vecs_v2 = vecs_v1.copy()
    vecs_v2[changed_idx] = new_sub.astype(np.float32)

    npy_name = "f200k_t2i_vi_v2.npy"
    np.save(cache_dir / npy_name, vecs_v2)
    man = load_manifest(cache_dir)
    assert man is not None
    man["entries"]["f200k_t2i_vi_v2"] = {
        "dataset": "fashion200k",
        "kind": "text",
        "lang": "vi_v2",
        "n_items": len(qids),
        "n_reencoded_delta": len(changed_idx),
        "n_reused_from_v1": len(qids) - len(changed_idx),
        "qids_sha256": sha256_str_list(qids),
        "texts_sha256": sha256_str_list(texts_v2),
        "npy_file": npy_name,
        "shape": [int(vecs_v2.shape[0]), int(vecs_v2.shape[1])],
        "dtype": "float32",
        "encoded_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    man["updated_at"] = dt.datetime.now().isoformat(timespec="seconds")
    save_manifest(cache_dir, man)
    print(
        f"DONE [{a.code}] f200k_t2i_vi_v2: re-encoded {len(changed_idx)}/{len(qids)} changed queries "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
