"""
Pha 4.2 — Dựng index benchmark cho một (bộ × cấu hình) trong thư mục mới index/bench_<bộ>_<mã>/.

- fashion200k: một index cho toàn bộ ảnh test tải được.
- fashioniq: mỗi loại (dress/shirt/toptee) một thư mục con, gallery = ảnh split val tải được của loại đó.
Mỗi index: image_embeddings.npy, id_map.json, faiss_hnsw.bin (IndexHNSWFlat theo config.yaml mục faiss),
manifest.json (checkpoint_hash, catalog_hash, n_vectors, hnsw_params, commit_hash, seed, encoder, môi trường)
và sanity check tự truy vấn (100 ảnh, seed 42: hạng 1 là chính nó, cosine >= 0,9999).

Dùng: python scripts/p4_build_bench_index.py --code B1 --dataset fashion200k
B0/B1 chạy bằng .venv_siglip2; B2/B3 chạy bằng Python hệ thống (transformers 4.46) — xem parity Pha 4.2.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import pathlib
import random
import subprocess
import sys
import time

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks import protocols as P  # noqa: E402
from src.eval.benchmarks.encoders import BenchEncoder  # noqa: E402
from src.index.faiss_index import FaissHNSWIndex  # noqa: E402

ENV_FOR_CODE = {"B0": "venv_siglip2", "B1": "venv_siglip2", "B2": "system", "B3": "system", "B4": "venv_siglip2"}


def commit_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def base_revision(model_name: str) -> str:
    from huggingface_hub import snapshot_download
    return pathlib.Path(snapshot_download(model_name, local_files_only=True)).name


SHARD = 2048  # bội của batch 16 -> chia batch y như chạy liền một mạch, vector không đổi


def encode_resumable(enc: BenchEncoder, items: list[dict], out_dir: pathlib.Path, list_hash: str) -> tuple[np.ndarray, float]:
    """Mã hóa theo shard, lưu out_dir/_partial/shard_XXXXX.npy; chạy lại thì nạp shard đã có và làm tiếp."""
    part = out_dir / "_partial"
    part.mkdir(parents=True, exist_ok=True)
    meta_p = part / "meta.json"
    meta = json.load(open(meta_p, encoding="utf-8")) if meta_p.exists() else {}
    if meta.get("list_hash") not in (None, list_hash) or meta.get("code") not in (None, enc.spec.code):
        raise SystemExit(f"{part}: shard cũ của danh sách ảnh/cấu hình khác — kiểm tra trước khi chạy tiếp")
    meta.update({"list_hash": list_hash, "code": enc.spec.code, "shard": SHARD, "n": len(items)})
    secs = float(meta.get("seconds", 0.0))
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    shards = []
    for s in range(0, len(items), SHARD):
        sp = part / f"shard_{s:06d}.npy"
        if sp.exists():
            shards.append(np.load(sp))
            continue
        t0 = time.time()
        e = enc.encode_images([ROOT / it["path"] for it in items[s:s + SHARD]], batch_size=16)
        np.save(sp, e)
        secs += time.time() - t0
        meta["seconds"] = secs
        meta_p.write_text(json.dumps(meta), encoding="utf-8")
        shards.append(e)
        gc.collect()
        print(f"    {out_dir.name}: {min(s + SHARD, len(items))}/{len(items)} ảnh, {secs:.0f}s", flush=True)
    return np.concatenate(shards).astype(np.float32), secs


def build_one(enc: BenchEncoder, items: list[dict], out_dir: pathlib.Path, extra: dict) -> dict:
    fcfg = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))["faiss"]
    if (out_dir / "manifest.json").exists():
        print(f"{out_dir} đã xong (có manifest) — bỏ qua", flush=True)
        return json.load(open(out_dir / "manifest.json", encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    idmap_bytes = json.dumps(items, ensure_ascii=False).encode("utf-8")
    emb, secs = encode_resumable(enc, items, out_dir, hashlib.sha256(idmap_bytes).hexdigest())
    assert emb.shape[0] == len(items)
    np.save(out_dir / "image_embeddings.npy", emb)
    (out_dir / "id_map.json").write_bytes(idmap_bytes)
    idx = FaissHNSWIndex(dim=fcfg["dim"], M=fcfg["M"], ef_construction=fcfg["ef_construction"], ef_search=fcfg["ef_search"])
    idx.add(emb)
    idx.save(out_dir / "faiss_hnsw.bin")
    # sanity check: tự truy vấn
    sel = random.Random(42).sample(range(len(items)), min(100, len(items)))
    D, I = idx.search(emb[sel], top_k=1)
    self_rank1 = int(sum(int(I[j][0]) == s for j, s in enumerate(sel)))
    norms = np.linalg.norm(emb, axis=1)
    info = enc.info()
    man = {
        "gallery_type": f"public_benchmark_{extra['dataset']}",
        "checkpoint_hash": info["checkpoint_hash"] or f"base:{info['model_name']}@{base_revision(info['model_name'])}",
        "encoder": info,
        "catalog_hash": hashlib.sha256(idmap_bytes).hexdigest(),
        "n_vectors": int(len(emb)), "embedding_dim": int(emb.shape[1]),
        "hnsw_params": {"type": fcfg["type"], "M": fcfg["M"], "ef_construction": fcfg["ef_construction"],
                        "ef_search": fcfg["ef_search"], "metric": fcfg["metric"]},
        "commit_hash": commit_hash(), "seed": 42,
        "python": sys.executable, "transformers": __import__("transformers").__version__,
        "env": ENV_FOR_CODE[info["code"]],
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
        "embed_seconds": round(secs, 1), "images_per_second": round(len(emb) / max(secs, 1e-6), 2),
        "sanity": {"self_query_rank1": f"{self_rank1}/{len(sel)}", "self_query_min_cos": round(float(D[:, 0].min()), 6),
                   "norm_min": round(float(norms.min()), 6), "norm_max": round(float(norms.max()), 6),
                   "pass": self_rank1 == len(sel) and float(D[:, 0].min()) >= 0.9999},
        "files": {"embeddings": "image_embeddings.npy", "id_map": "id_map.json", "index_bin": "faiss_hnsw.bin"},
        **{k: v for k, v in extra.items() if k != "dataset"},
    }
    (out_dir / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    import shutil
    shutil.rmtree(out_dir / "_partial", ignore_errors=True)  # vector trung gian của chính script này, đã gộp vào image_embeddings.npy
    print(out_dir.name, len(emb), f"{secs:.0f}s", man["sanity"], flush=True)
    return man


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, choices=["B0", "B1", "B2", "B3", "B4"])
    ap.add_argument("--dataset", required=True, choices=["fashion200k", "fashioniq"])
    ap.add_argument("--out-root", type=pathlib.Path, default=None,
                    help="Thư mục gốc chứa bench_<dataset>_<code> (mặc định: index/)")
    a = ap.parse_args()
    exp_env = ENV_FOR_CODE[a.code]
    is_venv = ".venv_siglip2" in sys.executable
    if (exp_env == "venv_siglip2") != is_venv:
        sys.exit(f"{a.code} phải chạy bằng môi trường {exp_env} (parity Pha 4.2); đang dùng {sys.executable}")
    out_base = (ROOT / a.out_root if (a.out_root and not a.out_root.is_absolute()) else a.out_root) or (ROOT / "index")
    root = out_base / f"bench_{a.dataset}_{a.code}"
    targets = [root] if a.dataset == "fashion200k" else [root / c for c in P.FIQ_CATS]
    if all((t / "manifest.json").exists() for t in targets):
        print(f"{root} đã xong — bỏ qua")
        return
    enc = BenchEncoder(a.code)
    if a.dataset == "fashion200k":
        build_one(enc, P.fashion200k_gallery(), root, {"dataset": a.dataset,
                  "source": "data/public_benchmarks/fashion200k (ảnh test tải được)"})
    else:
        for c, items in P.fashioniq_gallery().items():
            build_one(enc, items, root / c, {"dataset": a.dataset, "category": c,
                      "source": f"data/public_benchmarks/fashioniq split.{c}.val.json (ảnh tải được)"})
    enc.close()


if __name__ == "__main__":
    main()
