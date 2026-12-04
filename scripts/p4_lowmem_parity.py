"""
Pha 4 — Kiểm chứng đường nạp ít RAM (src/eval/benchmarks/encoders.py, low_mem=True) trước khi chạy tiếp:
mã hóa lại 200 ảnh (seed 42, batch 16 như lúc dựng index) của index benchmark ĐÃ DỰNG bằng đường nạp cũ và so cosine
với vector đã lưu. Đạt khi cosine min >= 0,999. Kèm SHA-256 checkpoint (Hash Guard) và số tensor của checkpoint.
Dùng: python scripts/p4_lowmem_parity.py --code B1 --index index/bench_fashion200k_B1
Ghi thêm vào reports/hoan_thien/data/bench_lowmem_parity.json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.benchmarks.encoders import BenchEncoder  # noqa: E402
from src.model.siglip_model import compute_file_sha256  # noqa: E402

OUT = ROOT / "reports" / "hoan_thien" / "data" / "bench_lowmem_parity.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--index", required=True, help="thư mục index; FashionIQ: thư mục cha chứa dress/shirt/toptee")
    a = ap.parse_args()
    root = ROOT / a.index
    dirs = [root] if (root / "manifest.json").exists() else sorted(p.parent for p in root.glob("*/manifest.json"))
    pool = []
    for d in dirs:
        idmap = json.load(open(d / "id_map.json", encoding="utf-8"))
        emb = np.load(d / "image_embeddings.npy", mmap_mode="r")
        pool += [(d, i, idmap[i]["path"]) for i in range(len(idmap))]
    sel = random.Random(42).sample(range(len(pool)), 200)
    enc = BenchEncoder(a.code, low_mem=True)
    new = enc.encode_images([ROOT / pool[s][2] for s in sel], batch_size=16)
    old = np.stack([np.load(pool[s][0] / "image_embeddings.npy", mmap_mode="r")[pool[s][1]] for s in sel]).astype(np.float32)
    c = (new / np.linalg.norm(new, axis=1, keepdims=True) * (old / np.linalg.norm(old, axis=1, keepdims=True))).sum(1)
    r = {"code": a.code, "index": a.index, "n": 200, "seed": 42, "batch_size": 16,
         "min_cos": round(float(c.min()), 6), "mean_cos": round(float(c.mean()), 6),
         "n_below_0_999": int((c < 0.999).sum()), "pass": bool(c.min() >= 0.999),
         "loader": enc.info()["loader"], "python": sys.executable, "transformers": __import__("transformers").__version__}
    if enc.spec.checkpoint:
        r["checkpoint_sha256"] = compute_file_sha256(ROOT / enc.spec.checkpoint)
        r["checkpoint_sha256_match"] = r["checkpoint_sha256"] == enc.spec.checkpoint_hash
        r["n_checkpoint_tensors"] = getattr(enc.model, "_n_checkpoint_tensors", None)
    enc.close()
    allr = json.load(open(OUT, encoding="utf-8")) if OUT.exists() else {}
    allr[a.code] = r
    OUT.write_text(json.dumps(allr, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False))
    if not r["pass"] or r.get("checkpoint_sha256_match") is False:
        sys.exit(2)


if __name__ == "__main__":
    main()
