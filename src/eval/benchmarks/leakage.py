"""
Pha 4.2 — Kiểm rò rỉ giữa ảnh benchmark và nguồn dữ liệu huấn luyện.

Nguồn huấn luyện = toàn bộ merged_dataset (train + val + test: 98.186 Shopping100k + 40.953 Kaggle/Myntra),
D:/Download/Hoc_sau_ver4/data/merged_dataset (gói train Colab). Lấy cả val/test của merged vì cùng nguồn, coi
như "đã thấy" để bảo thủ.

Tiêu chí trùng như image_filter (config.yaml): SHA-1 giống hệt, hoặc pHash (imagehash.phash trên ảnh xám,
src.data.image_quality.compute_sha1_and_phash) cách nhau Hamming <= phash_hamming_threshold (1).
Tìm Hamming <= 1 bằng tra bảng: pHash gốc và 64 biến thể lật 1 bit.

Dùng:
  python -m src.eval.benchmarks.leakage train-hashes
  python -m src.eval.benchmarks.leakage check --dataset fashion200k|fashioniq
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.data.image_quality import compute_sha1_and_phash  # noqa: E402

MERGED = pathlib.Path("D:/Download/Hoc_sau_ver4/data/merged_dataset")
BENCH = ROOT / "data" / "public_benchmarks"
TRAIN_HASHES = BENCH / "_train_hashes" / "merged_dataset_hashes.parquet"


def _hash(path: str):
    return compute_sha1_and_phash(path)


def train_hashes(workers: int = 6) -> None:
    d = pd.read_parquet(MERGED / "annotations" / "all.parquet", columns=["uid", "source", "image_path", "split"])
    paths = [str(MERGED / p) for p in d.image_path]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_hash, paths, chunksize=256))
    d["sha1"] = [r[0] for r in res]
    d["phash"] = [r[1] for r in res]
    TRAIN_HASHES.parent.mkdir(parents=True, exist_ok=True)
    d.to_parquet(TRAIN_HASHES, index=False)
    print("train hashes", len(d), "empty phash", int((d.phash == "").sum()))


def _flips(h: str) -> list[str]:
    v = int(h, 16)
    return [h] + [format(v ^ (1 << i), "016x") for i in range(64)]


def check(dataset: str, workers: int = 6) -> dict:
    thr = yaml.safe_load(open(ROOT / "config.yaml", encoding="utf-8"))["image_filter"]["phash_hamming_threshold"]
    assert thr <= 1, "tra bảng lật 1 bit chỉ đúng cho ngưỡng <= 1"
    root = BENCH / dataset
    st = list(csv.DictReader(open(root / "download_status.csv", encoding="utf-8", newline="")))
    ok = [r["rel_path"] for r in st if r["status"] == "ok"]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_hash, [str(root / p) for p in ok], chunksize=128))
    tr = pd.read_parquet(TRAIN_HASHES)
    sha1_map: dict[str, list[str]] = {}
    ph_map: dict[str, list[str]] = {}
    for uid, s, p in zip(tr.uid, tr.sha1, tr.phash):
        if s:
            sha1_map.setdefault(s, []).append(uid)
        if p:
            ph_map.setdefault(p, []).append(uid)
    rows = []
    for rel, (s, p) in zip(ok, res):
        m_sha = sha1_map.get(s, []) if s else []
        m_ph = sorted({u for f in (_flips(p) if p else []) for u in ph_map.get(f, [])})
        rows.append({"rel_path": rel, "sha1": s, "phash": p, "sha1_match": "|".join(m_sha[:5]),
                     "phash_match": "|".join(m_ph[:5]), "n_phash_match": len(m_ph),
                     "leak": bool(m_sha or m_ph)})
    df = pd.DataFrame(rows)
    df.to_csv(root / "leakage.csv", index=False, encoding="utf-8")
    src = tr.set_index("uid").source.to_dict()
    leak = df[df.leak]
    by_src: dict[str, int] = {}
    for ms in leak.phash_match.tolist() + leak.sha1_match.tolist():
        for u in filter(None, ms.split("|")):
            by_src[src.get(u, "?")] = by_src.get(src.get(u, "?"), 0) + 1
    summ = {"dataset": dataset, "n_checked": len(df), "phash_hamming_threshold": thr,
            "n_sha1_match": int((df.sha1_match != "").sum()), "n_phash_match": int((df.n_phash_match > 0).sum()),
            "n_leak": int(df.leak.sum()), "leak_rate": round(float(df.leak.mean()), 6) if len(df) else 0.0,
            "matched_train_sources": by_src, "n_train_images": len(tr)}
    (root / "leakage_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))
    return summ


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train-hashes", "check"])
    ap.add_argument("--dataset")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.cmd == "train-hashes":
        train_hashes(a.workers)
    else:
        check(a.dataset, a.workers)


if __name__ == "__main__":
    main()
