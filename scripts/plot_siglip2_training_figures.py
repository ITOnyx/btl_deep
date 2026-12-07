"""Vẽ Hình 5.1 (đường cong huấn luyện) và Hình 5.2 (validation / test) cho checkpoint SigLIP2,
cùng kiểu với scripts/plot_all_figures.py (bản vit-2). Đọc data/checkpoints_siglip2/{train_history,test_metrics}.json.
Xuất PNG 300 dpi vào docs/figures/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "data" / "checkpoints_siglip2"
OUT = ROOT / "docs" / "figures"
sns.set_theme(style="whitegrid")
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.edgecolor"] = "#d0d0d0"
plt.rcParams["axes.linewidth"] = 0.8

h = json.load(open(CK / "train_history.json", encoding="utf-8"))
tm = json.load(open(CK / "test_metrics.json", encoding="utf-8"))
best = tm["best_epoch"]
ib = h["epoch"].index(best)
ep = h["epoch"]


def fig51():
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    ax = axes[0]
    ax.plot(ep, h["train_loss"], "o-", color="#1f77b4", lw=2.2, ms=5, label="Train Loss")
    ax.plot(ep, h["val_loss"], "s--", color="#d62728", lw=2.2, ms=5, label="Val Loss")
    ax.axvline(best, color="#555", ls=":", lw=1.2)
    ax.text(best + 0.4, 8, f"tốt nhất: epoch {best}", fontsize=11, color="#333")
    ax.set_ylim(0, 25)
    ax.annotate(f"epoch 1: train {h['train_loss'][0]:.1f}, val {h['val_loss'][0]:.1f}".replace(".", ","),
                xy=(1, 24.6), xytext=(4, 21.5), fontsize=10, color="#333",
                arrowprops=dict(arrowstyle="->", color="#777", lw=1))
    ax.set_title("Đường Cong Hàm Mất Mát (Loss Curves)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=12, labelpad=8)
    ax.set_ylabel("Loss", fontsize=12, labelpad=8)
    ax.legend(fontsize=12, loc="center right")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.set_xlim(0, 45)

    ax = axes[1]
    ax.plot(ep, h["val_r1"], "o-", color="#2ca02c", lw=2, ms=5, label="Recall@1 (%)")
    ax.plot(ep, h["val_r5"], "^-", color="#ff7f0e", lw=2, ms=5, label="Recall@5 (%)")
    ax.plot(ep, h["val_r10"], "d-", color="#9467bd", lw=2.2, ms=5, label="Recall@10 (%)")
    ax.plot(ep, [m * 100 for m in h["val_map"]], "x--", color="#8c564b", lw=2, ms=5, label="mAP x 100")
    ax.axvline(best, color="#555", ls=":", lw=1.2)
    ax.set_title("Chỉ Số Đánh Giá Tra Cứu (Validation Metrics)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", fontsize=12, labelpad=8)
    ax.set_ylabel("Điểm số (%)", fontsize=12, labelpad=8)
    ax.legend(fontsize=11, loc="center right")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.set_xlim(0, 45)
    plt.tight_layout()
    fig.savefig(OUT / "fig05_siglip2_training_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig52():
    fig, ax = plt.subplots(figsize=(12, 6.5))
    cats = ["Recall@1", "Recall@5", "Recall@10", "mAP (%)"]
    val = [h["val_r1"][ib], h["val_r5"][ib], h["val_r10"][ib], h["val_map"][ib] * 100]
    ta, tl = tm["test_all"], tm["test_legacy"]
    t_all = [ta["Recall@1"], ta["Recall@5"], ta["Recall@10"], ta["mAP"] * 100]
    t_leg = [tl["Recall@1"], tl["Recall@5"], tl["Recall@10"], tl["mAP"] * 100]
    x = np.arange(len(cats))
    w = 0.25
    r1 = ax.bar(x - w, val, w, label=f"Validation (Best Epoch {best})", color="#43a047")
    r2 = ax.bar(x, t_all, w, label=f"Test (Toàn bộ - {ta['n']:,} mẫu)".replace(",", "."), color="#3282b8")
    r3 = ax.bar(x + w, t_leg, w, label=f"Test Legacy (Tập con - {tl['n']:,} mẫu)".replace(",", "."), color="#ff851b")
    ax.set_title("So Sánh Chỉ Số Đánh Giá Tra Cứu của SigLIP2: Validation vs Test Sets", fontsize=15, fontweight="bold", pad=15)
    ax.set_ylabel("Điểm số (%)", fontsize=13, labelpad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=12, fontweight="bold")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=11, loc="upper left", frameon=True)
    for rects in (r1, r2, r3):
        for r in rects:
            ax.annotate(f"{r.get_height():.2f}%".replace(".", ","), xy=(r.get_x() + r.get_width() / 2, r.get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT / "fig05b_siglip2_val_vs_test.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig51()
    fig52()
    print("Xong ->", OUT)
