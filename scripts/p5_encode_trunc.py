"""
Pha 5.1 — Mã hóa tách biệt (decoupled encode) cho thí nghiệm cắt nội dung văn bản giữ nguyên độ dài đệm (pad):
  - B1 (SigLIP2, .venv_siglip2): N ∈ {8, 16, 24, 32, 48, 64}, pad_length = 64
  - B2 (SigLIP,  Python hệ thống): N ∈ {16, 32, 64, 96, 128}, pad_length = 128

Tập dữ liệu ĐỂ CHỌN N (CHỈ dev bộ crawl đầu tiên + tập con 2.000 câu Fashion200K, seed=42;
TUYỆT ĐỐI KHÔNG dùng tập test bộ crawl đầu tiên hay bộ crawl mới):
  - crawl_v2_dev_raw (B1, B2): câu truy vấn gốc trong eval/crawl_v2_dev_t2i_queries.json
  - crawl_v2_dev_v11 (chỉ B1): câu sau restore_diacritics_for_query_v3 (đúng văn bản cfg_v5_11 mã hóa)
  - f200k_sub2000_en (B1, B2): 2.000 câu ngẫu nhiên (seed=42) từ Fashion200K T2I (EN)
  - f200k_sub2000_vi_v2 (B1, B2): 2.000 câu tương ứng bản dịch VI v2

Kiểm chứng bắt buộc: tại N == pad_length (64 với B1, 128 với B2), kiểm tra input_ids trùng khít
và độ lệch vector so với đường mã hóa chuẩn `enc.encode_texts` == 0 (hoặc <= 1e-5 fp16).

Đầu ra: index/p5_trunc_cache/<code >/manifest.json + *.npy (nằm trong .gitignore).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import random
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks import protocols as P  # noqa: E402
from src.eval.benchmarks.encoders import BenchEncoder  # noqa: E402
from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402
from src.eval.p5_utils import truncate_content_keep_pad  # noqa: E402

DATA = ROOT / "reports" / "hoan_thien" / "data"
CACHE_DIR = ROOT / "index" / "p5_trunc_cache"

GRID = {
    "B1": {"pad_length": 64, "ns": [8, 16, 24, 32, 48, 64]},
    "B2": {"pad_length": 128, "ns": [16, 32, 64, 96, 128]},
}


def _select_f200k_sub2000(n_total: int, k: int = 2000, seed: int = 42) -> list[int]:
    rng = random.Random(seed)
    return sorted(rng.sample(range(n_total), k))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, choices=["B1", "B2"])
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args()

    t0 = time.time()
    cfg = GRID[a.code]
    pad_len = cfg["pad_length"]
    ns = cfg["ns"]

    # 1. Tải dữ liệu truy vấn
    dev_data = json.load(open(ROOT / "eval" / "crawl_v2_dev_t2i_queries.json", encoding="utf-8"))
    dev_qs = dev_data["queries"]
    dev_qids = [q["id"] for q in dev_qs]
    dev_raw = [q["query"] for q in dev_qs]

    splits: dict[str, tuple[list[str], list[str]]] = {
        "crawl_v2_dev_raw": (dev_qids, dev_raw),
    }

    if a.code == "B1":
        from src.serve.query_rewriter import restore_diacritics_for_query_v3
        dev_v11 = [restore_diacritics_for_query_v3(q) for q in dev_raw]
        splits["crawl_v2_dev_v11"] = (dev_qids, dev_v11)

    idmap_f200k = json.load(open(ROOT / "index" / f"bench_fashion200k_{a.code}" / "id_map.json", encoding="utf-8"))
    qs_f200k = P.fashion200k_t2i(idmap_f200k, drop_leak=False)
    sub_idxs = _select_f200k_sub2000(len(qs_f200k), k=2000, seed=42)
    sub_qs = [qs_f200k[i] for i in sub_idxs]
    sub_qids = [q["qid"] for q in sub_qs]
    tr_v2 = json.load(open(DATA / "bench_translations_fashion200k_v2.json", encoding="utf-8"))["translations"]
    splits["f200k_sub2000_en"] = (sub_qids, [q["text_en"] for q in sub_qs])
    splits["f200k_sub2000_vi_v2"] = (sub_qids, [tr_v2[q["text_en"]] for q in sub_qs])

    # 2. Nạp đúng bộ mã hóa (Luật 4 + Hash Guard)
    enc = BenchEncoder(code=a.code, device="cuda" if torch.cuda.is_available() else "cpu", verify_hash=True, low_mem=True)
    assert enc.max_length == pad_len, f"Lệch max_length: {enc.max_length} vs {pad_len}"

    out_dir = CACHE_DIR / a.code
    out_dir.mkdir(parents=True, exist_ok=True)

    verifications: dict[str, dict] = {}
    entries: dict[str, dict] = {}

    for sname, (qids, texts) in splits.items():
        print(f"[{a.code}] Encoding split={sname} (n={len(texts)}) ...", flush=True)
        # Kiểm chứng đường chuẩn tại N = pad_len
        std_vecs = enc.encode_texts(texts, batch_size=a.batch_size)
        ids_std_sample = enc.pre.preprocess_texts(texts[:64], device="cpu")["input_ids"]
        ids_full_sample = truncate_content_keep_pad(
            enc.pre.tokenizer, texts[:64], content_n=pad_len, pad_length=pad_len, lowercase=enc.lowercase
        )
        ids_exact = bool(torch.equal(ids_std_sample, ids_full_sample))
        if not ids_exact:
            raise RuntimeError(f"LỖI KIỂM CHỨNG: input_ids ở N={pad_len} KHÔNG khớp đường chuẩn trên {sname}!")

        split_files: dict[str, str] = {}
        for n in ns:
            def _make_ids(chunk, _n=n):
                return truncate_content_keep_pad(
                    enc.pre.tokenizer, chunk, content_n=_n, pad_length=pad_len, lowercase=enc.lowercase
                )

            vecs = enc.encode_texts(texts, batch_size=a.batch_size, input_ids_fn=_make_ids)
            if n == pad_len:
                max_diff = float(np.max(np.abs(vecs - std_vecs)))
                na = np.linalg.norm(vecs, axis=1).clip(min=1e-12)
                nb = np.linalg.norm(std_vecs, axis=1).clip(min=1e-12)
                min_cos = float(np.min(np.sum(vecs * std_vecs, axis=1) / (na * nb)))
                verifications[sname] = {
                    "n_checked": pad_len,
                    "input_ids_exact_match": ids_exact,
                    "max_abs_diff_vs_standard": max_diff,
                    "min_cosine_vs_standard": min_cos,
                }
                print(
                    f"  [VERIFY N={pad_len}] ids_exact={ids_exact} max_abs_diff={max_diff:.2e} min_cos={min_cos:.8f}",
                    flush=True,
                )
                if max_diff > 1e-5 or min_cos < 0.999999:
                    raise RuntimeError(f"LỖI KIỂM CHỨNG vector N={pad_len} trên {sname}: diff={max_diff}, cos={min_cos}")
            fname = f"{sname}__n{n}.npy"
            np.save(out_dir / fname, vecs.astype(np.float32))
            split_files[str(n)] = fname

        entries[sname] = {
            "n_queries": len(texts),
            "qids": qids,
            "files_by_n": split_files,
        }

    manifest = {
        "code": a.code,
        "encoder_info": enc.info(),
        "pad_length": pad_len,
        "ns": ns,
        "seed": 42,
        "f200k_sub2000_indices": sub_idxs,
        "verifications_at_full_n": verifications,
        "splits": entries,
        "commit": get_git_head(ROOT),
        "python": sys.executable,
        "transformers": __import__("transformers").__version__,
        "elapsed_s": round(time.time() - t0, 1),
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    enc.close()
    print(f"Xong [{a.code}] -> {out_dir} ({manifest['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
