"""
Pha 4.2 — Parity trước khi embed benchmark (Luật 4).

B1, B2: tái mã hóa 200 ảnh (seed 42) của index đã dựng bằng chính checkpoint đó, qua đúng đường code
        BenchEncoder (fp16, batch 16 như lúc dựng index), so cosine với vector đã lưu. min < 0,999 -> DỪNG.
B0, B3 (base, không có vector lưu sẵn) và B1, B2 trên ảnh benchmark: so batch 16 với batch 1 trên 200 ảnh
        benchmark (kiểm tính ổn định của đường code; không phải parity với index).

Dùng: python scripts/p4_parity.py --codes B1 B2 [--bench-images <danh sách ảnh .txt>] --out <json>
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks.encoders import BenchEncoder  # noqa: E402

REF_INDEX = {"B1": "index/crawl_v2_test_gallery", "B2": "index/_backup_vit2/crawl_v2_test_gallery"}


def stats(a: np.ndarray, b: np.ndarray) -> dict:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    c = (a * b).sum(1)
    return {"n": int(len(c)), "min_cos": round(float(c.min()), 6), "mean_cos": round(float(c.mean()), 6),
            "n_below_0_999": int((c < 0.999).sum()), "n_below_0_99": int((c < 0.99).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", nargs="+", required=True)
    ap.add_argument("--bench-images", default=None, help="tệp .txt, mỗi dòng một đường dẫn ảnh benchmark")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_path = ROOT / a.out
    res = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    bench = None
    if a.bench_images:
        lines = [l.strip() for l in open(a.bench_images, encoding="utf-8") if l.strip()]
        rng = random.Random(42)
        bench = rng.sample(lines, min(a.n, len(lines)))
    for code in a.codes:
        t0 = time.time()
        enc = BenchEncoder(code)
        r = {"encoder": enc.info()}
        if code in REF_INDEX:
            idx = ROOT / REF_INDEX[code]
            idmap = json.load(open(idx / "id_map.json", encoding="utf-8"))
            man = json.load(open(idx / "manifest.json", encoding="utf-8"))
            assert man["checkpoint_hash"] == enc.spec.checkpoint_hash, "manifest index khác checkpoint"
            emb = np.load(idx / "image_embeddings.npy", mmap_mode="r")
            sel = sorted(random.Random(42).sample(range(len(idmap)), a.n))
            new = enc.encode_images([ROOT / idmap[i]["path"] for i in sel], batch_size=16)
            r["vs_stored_index"] = {"index": REF_INDEX[code], **stats(new, np.asarray(emb[sel], np.float32))}
            r["vs_stored_index"]["pass"] = r["vs_stored_index"]["min_cos"] >= 0.999
        if bench:
            b16 = enc.encode_images(bench, batch_size=16)
            b1 = enc.encode_images(bench, batch_size=1)
            r["bench_batch16_vs_batch1"] = {"source": a.bench_images, **stats(b16, b1)}
        r["seconds"] = round(time.time() - t0, 1)
        enc.close()
        res[code] = r
        print(code, json.dumps({k: v for k, v in r.items() if k != "encoder"}, ensure_ascii=False), flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    fails = [c for c, r in res.items() if r.get("vs_stored_index", {}).get("pass") is False]
    if fails:
        print("PARITY FAIL:", fails)
        sys.exit(2)


if __name__ == "__main__":
    main()
