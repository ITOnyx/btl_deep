"""Hình 2.4 cho B4 (SigLIP2 10 epoch): cùng kiểu scripts/plot_siglip2_training_figures.py, đọc nhật ký huấn luyện B4."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
h = json.load(open(sys.argv[1], encoding="utf-8")); tm = json.load(open(sys.argv[2], encoding="utf-8"))
OUT = Path(__file__).resolve().parent / "figures"
sns.set_theme(style="whitegrid")
plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]; plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.edgecolor"] = "#d0d0d0"; plt.rcParams["axes.linewidth"] = 0.8
best = tm["best_epoch"]; ep = h["epoch"]
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
ax = axes[0]
ax.plot(ep, h["train_loss"], "o-", color="#1f77b4", lw=2.2, ms=5, label="Train Loss")
ax.plot(ep, h["val_loss"], "s--", color="#d62728", lw=2.2, ms=5, label="Val Loss")
ax.axvline(best, color="#555", ls=":", lw=1.2)
ax.text(best - 0.1, 20, f"tốt nhất: epoch {best}", fontsize=11, color="#333", ha="right")
ax.axvline(6, color="#aaa", ls="--", lw=1)
ax.text(6.1, 9, "bắt đầu\nhard negative", fontsize=10, color="#555")
ax.set_ylim(0, 25)
ax.set_title("Đường Cong Hàm Mất Mát (Loss Curves)", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Epoch", fontsize=12, labelpad=8); ax.set_ylabel("Loss", fontsize=12, labelpad=8)
ax.legend(fontsize=12, loc="upper right"); ax.grid(True, linestyle="--", alpha=0.6)
ax.set_xlim(0.5, 10.5); ax.set_xticks(ep)
ax = axes[1]
ax.plot(ep, h["val_r1"], "o-", color="#2ca02c", lw=2, ms=5, label="Recall@1 (%)")
ax.plot(ep, h["val_r5"], "^-", color="#ff7f0e", lw=2, ms=5, label="Recall@5 (%)")
ax.plot(ep, h["val_r10"], "d-", color="#9467bd", lw=2.2, ms=5, label="Recall@10 (%)")
ax.plot(ep, [m * 100 for m in h["val_map"]], "x--", color="#8c564b", lw=2, ms=5, label="mAP x 100")
ax.axvline(best, color="#555", ls=":", lw=1.2)
ax.set_title("Chỉ Số Đánh Giá Tra Cứu (Validation Metrics)", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Epoch", fontsize=12, labelpad=8); ax.set_ylabel("Điểm số (%)", fontsize=12, labelpad=8)
ax.legend(fontsize=11, loc="center right"); ax.grid(True, linestyle="--", alpha=0.6)
ax.set_xlim(0.5, 10.5); ax.set_xticks(ep)
plt.tight_layout(); fig.savefig(OUT / "hinh_2_4_b4_training_curves.png", dpi=300, bbox_inches="tight")
print("ok")
