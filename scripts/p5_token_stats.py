"""
Pha 5.1 — Thống kê độ dài token bằng đúng tokenizer (Gemma cho SigLIP2, SigLIP cho SigLIP cũ) trên:
  - Caption huấn luyện (D:\\Download\\Hoc_sau_ver4\\data\\merged_dataset\\annotations\\train_clean_v2.jsonl
    theo đúng định dạng `_build_rich_text` của train.py; kiểm đối chiếu thêm cột `captions.detail`,
    `captions.query` và `train.parquet`)
  - Caption val và test (`val_clean.jsonl`, `test_clean.jsonl`, đúng định dạng eval của train.py)
  - Truy vấn tập dev của bộ crawl đầu tiên (`eval/crawl_v2_dev_t2i_queries.json`)
  - Câu benchmark Fashion200K (EN & VI v2) và FashionIQ (EN & VI).

Ghi gộp vào reports/hoan_thien/data/p5_token_stats.json và vẽ reports/hoan_thien/figures/p5_token_length_dist.png.

Dùng:
  .venv_siglip2/Scripts/python.exe scripts/p5_token_stats.py --model siglip2
  python scripts/p5_token_stats.py --model siglip
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import random
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402
from src.eval.p5_utils import (  # noqa: E402
    build_train_text_exact,
    measure_untruncated_lengths,
    summarize_token_lengths,
)

DATA = ROOT / "reports" / "hoan_thien" / "data"
FIG = ROOT / "reports" / "hoan_thien" / "figures"
OUT = DATA / "p5_token_stats.json"
ANNOT_CANDIDATES = [
    ROOT / "data" / "merged_dataset" / "annotations",
    pathlib.Path("D:/Download/Hoc_sau_ver4/data/merged_dataset/annotations"),
]


def _find_annot_dir() -> pathlib.Path:
    for p in ANNOT_CANDIDATES:
        if (p / "train_clean_v2.jsonl").exists():
            return p
    raise SystemExit("Không tìm thấy thư mục merged_dataset/annotations")


def _load_jsonl(path: pathlib.Path) -> list[dict]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def _plot_if_ready(all_res: dict) -> None:
    if not ("siglip2" in all_res and "siglip" in all_res):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    keys = [
        ("train_rich_sampled", "Train (train.py)"),
        ("train_caption_detail", "Train detail"),
        ("val_eval_format", "Val"),
        ("test_eval_format", "Test"),
        ("crawl_v2_dev", "Dev crawl đầu"),
        ("f200k_vi_v2", "F200K VI (v2)"),
        ("fiq_vi", "FashionIQ VI"),
    ]
    for ax, (mkey, title, limit) in zip(
        axes,
        [("siglip2", "SigLIP2 (tokenizer Gemma, max_length=64)", 64), ("siglip", "SigLIP (tokenizer SigLIP, max_length=128)", 128)],
    ):
        stats = all_res[mkey]["splits"]
        labels = [lbl for k, lbl in keys if k in stats]
        p50 = [stats[k]["p50"] for k, _ in keys if k in stats]
        p95 = [stats[k]["p95"] for k, _ in keys if k in stats]
        p99 = [stats[k]["p99"] for k, _ in keys if k in stats]
        y = np.arange(len(labels))
        ax.barh(y - 0.25, p50, height=0.25, label="p50", color="#4C78A8")
        ax.barh(y, p95, height=0.25, label="p95", color="#F58518")
        ax.barh(y + 0.25, p99, height=0.25, label="p99", color="#E45756")
        ax.axvline(limit, color="black", linestyle="--", linewidth=1.2, label=f"max_length={limit}")
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Số token (không đệm)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Phân vị độ dài token (p50 / p95 / p99) theo tập dữ liệu và tokenizer", fontsize=12)
    fig.tight_layout()
    out_png = FIG / "p5_token_length_dist.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {out_png}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["siglip2", "siglip"])
    a = ap.parse_args()

    if a.model == "siglip2":
        model_name = "google/siglip2-so400m-patch16-256"
        lowercase = True
        cutoffs = (16, 32, 48, 64)
        train_max_len = 64
    else:
        model_name = "google/siglip-so400m-patch14-224"
        lowercase = False
        cutoffs = (16, 32, 48, 64, 96, 128)
        train_max_len = 128

    annot_dir = _find_annot_dir()
    tok = AutoTokenizer.from_pretrained(model_name)

    train_items = _load_jsonl(annot_dir / "train_clean_v2.jsonl")
    val_items = _load_jsonl(annot_dir / "val_clean.jsonl")
    test_items = _load_jsonl(annot_dir / "test_clean.jsonl")

    rng = random.Random(42)
    train_rich = [build_train_text_exact(it, rng, is_train=True) for it in train_items]
    train_detail = [
        (it.get("captions") or {}).get("detail", "").strip()
        for it in train_items
        if isinstance((it.get("captions") or {}).get("detail"), str) and (it.get("captions") or {}).get("detail").strip()
    ]
    train_query = [
        (it.get("captions") or {}).get("query", "").strip()
        for it in train_items
        if isinstance((it.get("captions") or {}).get("query"), str) and (it.get("captions") or {}).get("query").strip()
    ]
    val_texts = [build_train_text_exact(it, random.Random(42), is_train=False) for it in val_items]
    test_texts = [build_train_text_exact(it, random.Random(42), is_train=False) for it in test_items]

    dev_q = [q["query"] for q in json.load(open(ROOT / "eval" / "crawl_v2_dev_t2i_queries.json", encoding="utf-8"))["queries"]]
    tr_f200k = json.load(open(DATA / "bench_translations_fashion200k_v2.json", encoding="utf-8"))["translations"]
    tr_fiq = json.load(open(DATA / "bench_translations_fashioniq.json", encoding="utf-8"))["translations"]

    datasets = {
        "train_rich_sampled": train_rich,
        "train_caption_detail": train_detail,
        "train_caption_query": train_query,
        "val_eval_format": val_texts,
        "test_eval_format": test_texts,
        "crawl_v2_dev": dev_q,
        "f200k_en": list(tr_f200k.keys()),
        "f200k_vi_v2": list(tr_f200k.values()),
        "fiq_en": list(tr_fiq.keys()),
        "fiq_vi": list(tr_fiq.values()),
    }

    splits_out = {}
    for k, texts in datasets.items():
        lens = measure_untruncated_lengths(tok, texts, lowercase=lowercase)
        splits_out[k] = summarize_token_lengths(lens, cutoffs=cutoffs)
        s = splits_out[k]
        print(
            f"[{a.model}] {k:22s} n={s['n']:6d} mean={s['mean']:5.1f} "
            f"p50={s['p50']:4.1f} p90={s['p90']:4.1f} p95={s['p95']:4.1f} p99={s['p99']:4.1f} "
            f"max={s['max']:3d} trunc>{train_max_len}={s['truncated_rate_gt'][str(train_max_len)]*100:.2f}%",
            flush=True,
        )

    all_res = json.load(open(OUT, encoding="utf-8")) if OUT.exists() else {}
    all_res[a.model] = {
        "model_name": model_name,
        "tokenizer_class": type(tok).__name__,
        "lowercase": lowercase,
        "train_max_length": train_max_len,
        "annotations_dir": str(annot_dir),
        "python": sys.executable,
        "transformers": __import__("transformers").__version__,
        "commit": get_git_head(ROOT),
        "seed": 42,
        "measured_at": dt.datetime.now().isoformat(timespec="seconds"),
        "splits": splits_out,
    }
    OUT.write_text(json.dumps(all_res, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_if_ready(all_res)
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
