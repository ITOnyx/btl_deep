"""
Pha 5.2 — Phân tích lượng token đã dùng khi fine-tune SigLIP2 từ nguồn thật:
  - data/checkpoints_siglip2/train_history.json (43 epoch ghi nhận thực tế)
  - D:\\Download\\Hoc_sau_ver4\\train.py (tham số & lịch cosine)
  - D:\\Download\\Hoc_sau_ver4\\data\\merged_dataset\\annotations\\train_clean_v2.jsonl (111.311 mẫu)
  - reports/hoan_thien/data/p5_token_stats.json (độ dài token trung bình thực đo)
  - reports/hoan_thien/data/checkpoint_check_siglip2.json (243.832.064 tham số mở khóa backbone)

Không giả định trước tổng số epoch hay điểm bão hòa: suy trực tiếp từ dữ liệu `train_history.json`
và kiểm chứng chéo với công thức `get_cosine_schedule_with_warmup` trong `train.py`.
Ghi rõ tập val cùng nguồn với tập train nên chỉ dùng tham khảo (Mục C.2).

Đầu ra:
  - reports/hoan_thien/data/p5_train_tokens.json
  - reports/hoan_thien/figures/p5_train_curves_tokens.png
"""
from __future__ import annotations

import datetime as dt
import json
import math
import pathlib
import re
import sys
from collections import Counter

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402

DATA = ROOT / "reports" / "hoan_thien" / "data"
FIG = ROOT / "reports" / "hoan_thien" / "figures"
HIST_PATH = ROOT / "data" / "checkpoints_siglip2" / "train_history.json"
TRAIN_PY_CANDIDATES = [
    pathlib.Path("D:/Download/Hoc_sau_ver4/train.py"),
    ROOT / "train.py",
]
ANNOT_CANDIDATES = [
    pathlib.Path("D:/Download/Hoc_sau_ver4/data/merged_dataset/annotations/train_clean_v2.jsonl"),
    ROOT / "data" / "merged_dataset" / "annotations" / "train_clean_v2.jsonl",
]
OUT_JSON = DATA / "p5_train_tokens.json"
OUT_PNG = FIG / "p5_train_curves_tokens.png"


def _find_existing(candidates: list[pathlib.Path], label: str) -> pathlib.Path:
    for p in candidates:
        if p.exists():
            return p
    raise SystemExit(f"Không tìm thấy {label} trong {candidates}")


def _parse_train_py_defaults(train_py: pathlib.Path) -> dict:
    txt = train_py.read_text(encoding="utf-8")
    patterns = {
        "batch": r'add_argument\("--batch".*?default=(\d+)',
        "epochs": r'add_argument\("--epochs".*?default=(\d+)',
        "unfreeze": r'add_argument\("--unfreeze".*?default=(\d+)',
        "lr": r'add_argument\("--lr".*?default=([0-9eE.\-]+)',
        "backbone_lr_mult": r'add_argument\("--backbone-lr-mult".*?default=([0-9eE.\-]+)',
        "llrd": r'add_argument\("--llrd".*?default=([0-9eE.\-]+)',
        "warmup": r'add_argument\("--warmup".*?default=(\d+)',
        "patience": r'add_argument\("--patience".*?default=(\d+)',
        "select_by": r'add_argument\("--select-by".*?default="([^"]+)"',
        "max_per_group": r"max_per_group[:\s=]+(\d+)",
    }
    out = {}
    for k, pat in patterns.items():
        m = re.search(pat, txt)
        if m:
            v = m.group(1)
            if k in ("batch", "epochs", "unfreeze", "warmup", "patience", "max_per_group"):
                out[k] = int(v)
            elif k in ("lr", "backbone_lr_mult", "llrd"):
                out[k] = float(v)
            else:
                out[k] = v
    return out


def _count_train_jsonl(path: pathlib.Path, batch_size: int = 256) -> dict:
    n_rows = 0
    groups = Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            n_rows += 1
            obj = json.loads(line)
            g = obj.get("label_group") or obj.get("product_id") or str(n_rows)
            groups[g] += 1
    return {
        "n_train_rows": n_rows,
        "n_unique_label_groups": len(groups),
        "floor_batches_if_all_used": n_rows // batch_size,
    }


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float) -> float:
    if step < warmup_steps:
        return peak_lr * (step / max(1, warmup_steps))
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return peak_lr * max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def _infer_schedule_from_history(lrs: list[float], peak_lr: float, warmup_steps: int) -> dict:
    """Suy trực tiếp số bước/epoch và tổng số bước lịch cosine từ chuỗi lr thật trong train_history.json."""
    # Epoch 1 còn nằm trong warmup (lr[0] < peak_lr)
    steps_per_epoch = int(round(lrs[0] / peak_lr * warmup_steps))
    # Tìm total_epochs lịch cosine khớp tối ưu nhất với toàn bộ lrs[1:]
    best_e, best_err = None, float("inf")
    for cand_e in range(len(lrs), 201):
        tot_s = cand_e * steps_per_epoch
        errs = [
            abs(lrs[i] - _cosine_lr((i + 1) * steps_per_epoch, tot_s, warmup_steps, peak_lr))
            for i in range(len(lrs))
        ]
        m_err = max(errs)
        if m_err < best_err:
            best_err = m_err
            best_e = cand_e
    return {
        "inferred_steps_per_epoch": steps_per_epoch,
        "inferred_cosine_total_epochs": best_e,
        "inferred_cosine_total_steps": best_e * steps_per_epoch,
        "max_abs_lr_fit_error": float(best_err),
    }


def _plot_curves(data: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    rows = data["per_epoch"]
    toks_m = np.array([r["content_tokens_cum"] / 1e6 for r in rows])
    val_r10 = np.array([r["val_r10_pct"] for r in rows])
    val_map = np.array([r["val_map"] * 100.0 for r in rows])
    tr_loss = np.array([r["train_loss"] for r in rows])
    va_loss = np.array([r["val_loss"] for r in rows])

    sat95_ep = data["milestones"]["first_ge_95pct_max_val_r10"]["epoch"]
    sat95_tok = rows[sat95_ep - 1]["content_tokens_cum"] / 1e6
    best_ep = data["milestones"]["best_val_map"]["epoch"]
    best_tok = rows[best_ep - 1]["content_tokens_cum"] / 1e6

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.plot(toks_m, val_r10, "-o", markersize=3.5, color="#1f77b4", label="Val R@10 (%) — cùng nguồn train")
    ax.plot(toks_m, val_map, "-s", markersize=3.5, color="#2ca02c", label="Val mAP×100 — cùng nguồn train")
    ax.axvline(sat95_tok, color="#ff7f0e", linestyle="--", linewidth=1.3,
               label=f"≥95% đỉnh Val R@10 (ep {sat95_ep}, {sat95_tok:.1f}M tok)")
    ax.axvline(best_tok, color="#d62728", linestyle=":", linewidth=1.5,
               label=f"Checkpoint giữ lại (ep {best_ep}, {best_tok:.1f}M tok)")
    ax.set_xscale("log")
    ax.set_xlabel("Tổng token nội dung văn bản đã học (triệu token, trục log)")
    ax.set_ylabel("Chỉ số trên tập val cùng nguồn (%)")
    ax.set_title("Val R@10 & Val mAP theo lượng token đã fine-tune")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    ax.plot(toks_m, tr_loss, "-o", markersize=3.5, color="#9467bd", label="Train loss")
    ax.plot(toks_m, va_loss, "-s", markersize=3.5, color="#e377c2", label="Val loss (cùng nguồn)")
    ax.axvline(sat95_tok, color="#ff7f0e", linestyle="--", linewidth=1.3)
    ax.axvline(best_tok, color="#d62728", linestyle=":", linewidth=1.5)
    ax.set_xscale("log")
    ax.set_xlabel("Tổng token nội dung văn bản đã học (triệu token, trục log)")
    ax.set_ylabel("Loss")
    ax.set_title("Train loss vs Val loss theo lượng token đã fine-tune")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    fig.suptitle("SigLIP2 fine-tune: đường cong học theo lượng token (tập val cùng nguồn chỉ tham khảo)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {OUT_PNG}")


def main() -> None:
    hist = json.load(open(HIST_PATH, encoding="utf-8"))
    tok_stats = json.load(open(DATA / "p5_token_stats.json", encoding="utf-8"))
    ckpt_chk = json.load(open(DATA / "checkpoint_check_siglip2.json", encoding="utf-8"))
    train_py = _find_existing(TRAIN_PY_CANDIDATES, "train.py")
    annot_jsonl = _find_existing(ANNOT_CANDIDATES, "train_clean_v2.jsonl")

    defaults = _parse_train_py_defaults(train_py)
    ds_info = _count_train_jsonl(annot_jsonl, batch_size=defaults.get("batch", 256))
    sched = _infer_schedule_from_history(hist["lr"], peak_lr=defaults.get("lr", 1e-4), warmup_steps=defaults.get("warmup", 800))

    batch_size = defaults.get("batch", 256)
    steps_per_ep = sched["inferred_steps_per_epoch"]
    imgs_per_ep = steps_per_ep * batch_size
    mean_content_toks = float(tok_stats["siglip2"]["splits"]["train_rich_sampled"]["mean"])
    padded_len = int(tok_stats["siglip2"]["train_max_length"])
    unlocked_backbone_params = int(ckpt_chk["summary"]["n_params_in_changed_tensors"])

    n_epochs = len(hist["epoch"])
    per_epoch = []
    for i in range(n_epochs):
        ep = int(hist["epoch"][i])
        steps_cum = ep * steps_per_ep
        imgs_cum = ep * imgs_per_ep
        content_toks_cum = int(round(imgs_cum * mean_content_toks))
        padded_toks_cum = int(imgs_cum * padded_len)
        per_epoch.append({
            "epoch": ep,
            "steps_cum": steps_cum,
            "images_cum": imgs_cum,
            "content_tokens_cum": content_toks_cum,
            "padded_tokens_cum": padded_toks_cum,
            "content_tokens_per_unlocked_param": round(content_toks_cum / unlocked_backbone_params, 4),
            "padded_tokens_per_unlocked_param": round(padded_toks_cum / unlocked_backbone_params, 4),
            "train_loss": round(float(hist["train_loss"][i]), 4),
            "val_loss": round(float(hist["val_loss"][i]), 4),
            "val_r1_pct": round(float(hist["val_r1"][i]), 2),
            "val_r5_pct": round(float(hist["val_r5"][i]), 2),
            "val_r10_pct": round(float(hist["val_r10"][i]), 2),
            "val_map": round(float(hist["val_map"][i]), 4),
            "lr": float(hist["lr"][i]),
            "epoch_time_s": round(float(hist["epoch_time"][i]), 1),
        })

    def _row_brief(r: dict) -> dict:
        return {
            "epoch": r["epoch"],
            "steps_cum": r["steps_cum"],
            "images_cum": r["images_cum"],
            "content_tokens_cum": r["content_tokens_cum"],
            "padded_tokens_cum": r["padded_tokens_cum"],
            "content_tokens_per_unlocked_param": r["content_tokens_per_unlocked_param"],
            "padded_tokens_per_unlocked_param": r["padded_tokens_per_unlocked_param"],
            "val_r10_pct": r["val_r10_pct"],
            "val_map": r["val_map"],
            "val_loss": r["val_loss"],
            "train_loss": r["train_loss"],
        }

    best_map_row = max(per_epoch, key=lambda r: r["val_map"])
    best_r10_row = max(per_epoch, key=lambda r: r["val_r10_pct"])
    best_vloss_row = min(per_epoch, key=lambda r: r["val_loss"])
    max_r10 = best_r10_row["val_r10_pct"]
    max_map = best_map_row["val_map"]

    milestones = {
        "best_val_map": _row_brief(best_map_row),
        "best_val_r10": _row_brief(best_r10_row),
        "best_val_loss": _row_brief(best_vloss_row),
        "first_ge_90pct_max_val_r10": _row_brief(next(r for r in per_epoch if r["val_r10_pct"] >= 0.90 * max_r10)),
        "first_ge_95pct_max_val_r10": _row_brief(next(r for r in per_epoch if r["val_r10_pct"] >= 0.95 * max_r10)),
        "first_ge_98pct_max_val_r10": _row_brief(next(r for r in per_epoch if r["val_r10_pct"] >= 0.98 * max_r10)),
        "first_ge_95pct_max_val_map": _row_brief(next(r for r in per_epoch if r["val_map"] >= 0.95 * max_map)),
        "first_ge_98pct_max_val_map": _row_brief(next(r for r in per_epoch if r["val_map"] >= 0.98 * max_map)),
        "final_logged_epoch": _row_brief(per_epoch[-1]),
    }

    total_train_time_h = round(sum(hist["epoch_time"]) / 3600.0, 2)
    out = {
        "note": "Tập val nằm trong merged_dataset (cùng nguồn với tập train) nên mọi chỉ số val chỉ dùng tham khảo tiến trình huấn luyện, không thay đánh giá ngoài miền (Mục C.2). Checkpoint SigLIP cũ không có tệp lịch sử huấn luyện trong repo (không xác minh được).",
        "sources": {
            "train_history": str(HIST_PATH.relative_to(ROOT)),
            "train_script": str(train_py),
            "train_annotations": str(annot_jsonl),
            "token_stats": "reports/hoan_thien/data/p5_token_stats.json",
            "checkpoint_check": "reports/hoan_thien/data/checkpoint_check_siglip2.json",
        },
        "train_py_defaults": defaults,
        "dataset_info": ds_info,
        "schedule_verification": sched,
        "accounting": {
            "batch_size": batch_size,
            "steps_per_epoch": steps_per_ep,
            "images_per_epoch": imgs_per_ep,
            "epochs_executed": n_epochs,
            "mean_content_tokens_per_sample": mean_content_toks,
            "padded_tokens_per_sample": padded_len,
            "unlocked_backbone_params": unlocked_backbone_params,
            "total_train_time_hours_43ep": total_train_time_h,
        },
        "milestones": milestones,
        "per_epoch": per_epoch,
        "siglip_old_history": "không có tệp train_history.json trong data/checkpoints_siglip-vit-2/ (không xác minh được)",
        "commit": get_git_head(ROOT),
        "seed": 42,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_curves(out)

    print("=== Pha 5.2 Tóm tắt ===", flush=True)
    print(f"steps/epoch={steps_per_ep}, images/epoch={imgs_per_ep:,}, cosine_fit_err={sched['max_abs_lr_fit_error']:.2e}", flush=True)
    for k in ("first_ge_95pct_max_val_r10", "first_ge_95pct_max_val_map", "best_val_r10", "best_val_map", "final_logged_epoch"):
        m = milestones[k]
        print(
            f"  {k:28s}: ep={m['epoch']:2d} | imgs={m['images_cum']/1e6:5.2f}M | "
            f"content_tok={m['content_tokens_cum']/1e6:6.1f}M ({m['content_tokens_per_unlocked_param']:.3f} tok/param) | "
            f"pad_tok={m['padded_tokens_cum']/1e6:6.1f}M ({m['padded_tokens_per_unlocked_param']:.3f} tok/param) | "
            f"val_r10={m['val_r10_pct']:.2f}% val_map={m['val_map']:.4f}",
            flush=True,
        )
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
