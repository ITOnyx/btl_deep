"""
Pha 4.A — Bước mã hóa truy vấn độc lập (một tiến trình tiền cảnh / một cấu hình B0–B3).

Nạp mô hình ĐÚNG MỘT LẦN (đường nạp ít RAM BenchEncoder), mã hóa toàn bộ truy vấn chữ cho:
  - Fashion200K T2I (EN gốc và VI dịch)
  - FashionIQ CIR val (dress / shirt / toptee, EN gốc và VI dịch đã ghép kiểu CLIP4Cir)
  - Với B1/B2 có checkpoint: tính thêm vector đầu ra của cir_combiner(iv, tv) (EN/VI),
    đọc iv trực tiếp từ index/bench_fashioniq_<code>/<loại>/image_embeddings.npy (không mã hóa lại ảnh).

Lưu .npy + manifest.json tại index/bench_query_cache/<code>/. Mục đã có và hợp lệ thì bỏ qua
(nếu toàn bộ đều hợp lệ thì không nạp mô hình). Đo RAM đỉnh (0,5 s) ghi vào
reports/hoan_thien/data/bench_ram_4a.json.

Dùng:
  .venv_siglip2/Scripts/python.exe scripts/p4_encode_queries.py --code B1
  python scripts/p4_encode_queries.py --code B2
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
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks import protocols as P  # noqa: E402
from src.eval.benchmarks.encoders import SPECS, BenchEncoder  # noqa: E402
from src.eval.benchmarks.query_cache import (  # noqa: E402
    CACHE_ROOT,
    RamMonitor,
    ensure_encoded_entries,
    get_git_head,
    sha256_file,
)

DATA = ROOT / "reports" / "hoan_thien" / "data"
RAM_OUT = DATA / "bench_ram_4a.json"
ENV_FOR_CODE = {"B0": "venv_siglip2", "B1": "venv_siglip2", "B2": "system", "B3": "system", "B4": "venv_siglip2"}


def _check_env(code: str) -> None:
    exp = ENV_FOR_CODE[code]
    is_venv = ".venv_siglip2" in sys.executable
    if (exp == "venv_siglip2") != is_venv:
        raise SystemExit(
            f"{code} phải chạy bằng môi trường {exp} (parity Pha 4.2); đang dùng {sys.executable}"
        )


def _load_translations(dataset: str) -> dict[str, str]:
    p = DATA / f"bench_translations_{dataset}.json"
    return json.load(open(p, encoding="utf-8"))["translations"] if p.exists() else {}


def _canonical_checkpoint_hash(code: str, index_root: pathlib.Path) -> str:
    """Đọc checkpoint_hash từ các index đã dựng và kiểm tra nhất quán (Hash Guard)."""
    paths = [index_root / f"bench_fashion200k_{code}" / "manifest.json"] + [
        index_root / f"bench_fashioniq_{code}" / c / "manifest.json" for c in P.FIQ_CATS
    ]
    hashes = set()
    for p in paths:
        if not p.exists():
            raise SystemExit(f"Thiếu manifest index: {p}")
        m = json.load(open(p, encoding="utf-8"))
        hashes.add(m["checkpoint_hash"])
    if len(hashes) != 1:
        raise SystemExit(f"Hash Guard: các index của {code} có checkpoint_hash không đồng nhất: {hashes}")
    ckpt_hash = next(iter(hashes))
    spec = SPECS[code]
    if spec.checkpoint_hash and ckpt_hash != spec.checkpoint_hash:
        raise SystemExit(f"Hash Guard: index hash {ckpt_hash} != SPECS[{code}] {spec.checkpoint_hash}")
    return ckpt_hash


@torch.no_grad()
def _combine_vectors(enc: BenchEncoder, img: np.ndarray, txt: np.ndarray, batch_size: int = 256) -> np.ndarray:
    dt_ = next(enc.model.cir_combiner.parameters()).dtype
    out = []
    for i in range(0, len(img), batch_size):
        a = torch.from_numpy(img[i:i + batch_size]).to(enc.device, dt_)
        b = torch.from_numpy(txt[i:i + batch_size]).to(enc.device, dt_)
        out.append(enc.model.cir_combiner(a, b).float().cpu().numpy())
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, 1152), np.float32)


def build_tasks(code: str, langs: list[str], datasets: list[str], index_root: pathlib.Path) -> list[dict]:
    tasks: list[dict] = []

    if "fashion200k" in datasets:
        idmap = json.load(open(index_root / f"bench_fashion200k_{code}" / "id_map.json", encoding="utf-8"))
        qs = P.fashion200k_t2i(idmap, drop_leak=False)
        tr = _load_translations("fashion200k")
        for lang in langs:
            texts = [q["text_en"] if lang == "en" else tr.get(q["text_en"]) for q in qs]
            keep = [j for j, t in enumerate(texts) if t]
            tasks.append({
                "key": f"f200k_t2i_{lang}",
                "dataset": "fashion200k",
                "kind": "text",
                "lang": lang,
                "qids": [qs[j]["qid"] for j in keep],
                "texts": [texts[j] for j in keep],
            })

    if "fashioniq" in datasets:
        gal = {}
        gal_man_sha = {}
        for c in P.FIQ_CATS:
            cdir = index_root / f"bench_fashioniq_{code}" / c
            gal[c] = json.load(open(cdir / "id_map.json", encoding="utf-8"))
            gal_man_sha[c] = sha256_file(cdir / "manifest.json")
        cir = P.fashioniq_cir(gal, drop_leak=False)
        tr = _load_translations("fashioniq")
        has_combiner = SPECS[code].checkpoint is not None
        for c in P.FIQ_CATS:
            qs = cir[c]["queries"]
            for lang in langs:
                texts = [q["text_en"] if lang == "en" else tr.get(q["text_en"]) for q in qs]
                keep = [j for j, t in enumerate(texts) if t]
                qids_k = [qs[j]["qid"] for j in keep]
                texts_k = [texts[j] for j in keep]
                ref_idxs_k = [qs[j]["ref_idx"] for j in keep]
                text_key = f"fiq_{c}_{lang}"
                tasks.append({
                    "key": text_key,
                    "dataset": "fashioniq",
                    "category": c,
                    "kind": "text",
                    "lang": lang,
                    "qids": qids_k,
                    "texts": texts_k,
                })
                if has_combiner:
                    tasks.append({
                        "key": f"fiq_{c}_combiner_{lang}",
                        "dataset": "fashioniq",
                        "category": c,
                        "kind": "combiner",
                        "lang": lang,
                        "qids": qids_k,
                        "texts": texts_k,
                        "ref_idxs": ref_idxs_k,
                        "text_source_key": text_key,
                        "gallery_manifest_sha256": gal_man_sha[c],
                    })
    return tasks


def _resolve(p: pathlib.Path | None, default: pathlib.Path) -> pathlib.Path:
    if p is None:
        return default
    return p if p.is_absolute() else ROOT / p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, choices=["B0", "B1", "B2", "B3", "B4"])
    ap.add_argument("--langs", nargs="+", default=["en", "vi"])
    ap.add_argument("--datasets", nargs="+", default=["fashion200k", "fashioniq"], choices=["fashion200k", "fashioniq"])
    ap.add_argument("--index-root", type=pathlib.Path, default=None)
    ap.add_argument("--cache-root", type=pathlib.Path, default=None)
    ap.add_argument("--ram-out", type=pathlib.Path, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    _check_env(a.code)
    index_root = _resolve(a.index_root, ROOT / "index")
    cache_root = _resolve(a.cache_root, CACHE_ROOT)
    ram_out = _resolve(a.ram_out, RAM_OUT)
    ckpt_hash = _canonical_checkpoint_hash(a.code, index_root)
    cache_dir = cache_root / a.code
    tasks = build_tasks(a.code, a.langs, a.datasets, index_root)

    ram = RamMonitor(interval_s=0.5).start()
    t0 = time.time()

    def encode_one(enc: BenchEncoder, task: dict) -> np.ndarray:
        ts = time.time()
        if task["kind"] == "text":
            vecs = enc.encode_texts(task["texts"], batch_size=64)
        elif task["kind"] == "combiner":
            c = task["category"]
            emb = np.load(index_root / f"bench_fashioniq_{a.code}" / c / "image_embeddings.npy")
            iv = np.ascontiguousarray(emb[task["ref_idxs"]], dtype=np.float32)
            tv = np.ascontiguousarray(np.load(cache_dir / f"{task['text_source_key']}.npy"), dtype=np.float32)
            vecs = _combine_vectors(enc, iv, tv, batch_size=256)
        else:
            raise ValueError(f"Unknown task kind: {task['kind']}")
        print(f"  [{a.code}] encoded {task['key']}: shape={vecs.shape} ({time.time() - ts:.1f}s)", flush=True)
        return vecs

    def meta_builder(enc: BenchEncoder) -> dict:
        return {
            "encoder": enc.info(),
            "commit": get_git_head(ROOT),
            "python": sys.executable,
            "transformers": __import__("transformers").__version__,
        }

    summary = ensure_encoded_entries(
        cache_dir,
        code=a.code,
        checkpoint_hash=ckpt_hash,
        encoder_factory=lambda: BenchEncoder(a.code, low_mem=True),
        tasks=tasks,
        encode_fn=encode_one,
        meta_builder=meta_builder,
        seed=42,
        dim=1152,
        force=a.force,
    )
    elapsed = round(time.time() - t0, 2)
    ram_stats = ram.stop()

    vram_peak_gb = round(torch.cuda.max_memory_allocated() / (2**30), 3) if torch.cuda.is_available() else 0.0
    record = {
        "step": "encode",
        "code": a.code,
        "loaded_model": summary["loaded_model"],
        "encoded_keys": summary["encoded"],
        "skipped_keys": summary["skipped"],
        "seconds": elapsed,
        "vram_peak_allocated_gb": vram_peak_gb,
        "python": sys.executable,
        "transformers": __import__("transformers").__version__,
        "ram": ram_stats,
        "measured_at": dt.datetime.now().isoformat(timespec="seconds"),
    }

    ram_out.parent.mkdir(parents=True, exist_ok=True)
    all_ram = json.load(open(ram_out, encoding="utf-8")) if ram_out.exists() else {}
    # Chỉ ghi đè số đo RAM mã hóa khi có nạp mô hình thật (hoặc chưa từng có số đo)
    rec_key = f"encode__{a.code}"
    if summary["loaded_model"] or rec_key not in all_ram:
        all_ram[rec_key] = record
        ram_out.write_text(json.dumps(all_ram, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"DONE encode {a.code}: loaded_model={summary['loaded_model']}, "
        f"encoded={len(summary['encoded'])}, skipped={len(summary['skipped'])}, "
        f"{elapsed}s, peak_ws={ram_stats['peak_sampled_gb']['working_set']} GB "
        f"(OS={ram_stats.get('peak_os_gb', {}).get('PeakWorkingSetSize')} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
