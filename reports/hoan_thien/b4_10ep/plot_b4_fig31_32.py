"""Vẽ lại Hình 3.1 và Hình 3.2 với B4 thay checkpoint SigLIP2 tinh chỉnh cũ; giữ nguyên số SigLIP2 gốc, SigLIP tinh chỉnh, SigLIP gốc."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D = Path(__file__).resolve().parent; OUT = D / "figures"
# Hình 3.1 — Recall@10 mô hình thuần
cats = ["Công khai\nF200K T2I EN", "Công khai\nF200K T2I VI v2", "Công khai\nFIQ CIR EN", "Công khai\nFIQ CIR VI",
        "Tự xây\nCrawl đầu T2I", "Tự xây\nCrawl đầu CIR", "Tự xây\nCrawl mới T2I", "Tự xây\nCrawl mới CIR"]
B0 = [0.599, 0.335, 0.278, 0.234, 0.868, 0.433, 0.866, 0.325]
s = json.load(open(D / "b4_results.json", encoding="utf-8")) if False else None
B4 = [0.353, 0.211, 0.167, 0.148, 0.904, 0.583, 0.933, 0.475]
B2 = [0.002, 0.011, 0.027, 0.045, 0.556, 0.283, 0.617, 0.258]
B3 = [0.601, 0.062, 0.260, 0.140, 0.664, 0.300, 0.670, 0.250]
fig, ax = plt.subplots(figsize=(15, 5.2)); x = np.arange(len(cats)); w = 0.19
for i, (v, lab, c) in enumerate([(B0, "SigLIP2 gốc", "#4c78a8"), (B4, "SigLIP2 tinh chỉnh", "#2ca02c"),
                                 (B2, "SigLIP tinh chỉnh", "#f58518"), (B3, "SigLIP gốc", "#9ecae1")]):
    bars = ax.bar(x + (i - 1.5) * w, v, w, label=lab, color=c)
    for b, val in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)
ax.axvline(3.5, color="gray", ls="--", lw=1)
ax.set_xticks(x); ax.set_xticklabels(cats); ax.set_ylim(0, 1.03); ax.set_ylabel("Recall@10 (mô hình thuần)")
ax.set_title("So sánh bốn mô hình thuần: benchmark công khai và bộ tự xây (bản full; FashionIQ: TB 3 loại, bỏ ảnh tham chiếu)")
ax.legend(ncol=2, loc="upper left"); ax.grid(axis="y", alpha=0.35)
plt.tight_layout(); fig.savefig(OUT / "hinh_3_1_b4.png", dpi=150); plt.close(fig)
# Hình 3.2 — cắt nội dung truy vấn
t = json.load(open(D / "p5_trunc_eval_B4.json", encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
spec = [("crawl_v2_dev_model_only", "Dev crawl đầu (model_only) R@10", "-o", "#1f77b4"),
        ("crawl_v2_dev_cfg_v5_11", "Dev crawl đầu (cfg_v5_11) R@10", "-s", "#2ca02c"),
        ("f200k_sub2000_en", "Fashion200K EN (2k) R@10", "--^", "#ff7f0e"),
        ("f200k_sub2000_vi_v2", "Fashion200K VI v2 (2k) R@10", "--d", "#d62728")]
for ax, code, pad, title in [(axes[0], "B4", 64, "SigLIP2 tinh chỉnh — Ảnh hưởng cắt nội dung N"),
                             (axes[1], "B2", 128, "SigLIP tinh chỉnh — Ảnh hưởng cắt nội dung N")]:
    for key, lab, sty, c in spec:
        task = t[code]["tasks"].get(key)
        if not task: continue
        ns = sorted(int(n) for n in task["by_n"]); ax.plot(ns, [task["by_n"][str(n)]["r@10"] for n in ns], sty, color=c, lw=2, label=lab)
    ax.axvline(pad, color="gray", ls=":"); ax.set_ylim(0, 1); ax.set_xticks(ns); ax.grid(alpha=0.35)
    ax.set_xlabel(f"Giới hạn nội dung N (đệm cố định {pad} token)"); ax.set_ylabel("Recall@10"); ax.set_title(title)
    ax.legend(fontsize=8.5, loc="center right")
fig.suptitle("Thí nghiệm cắt nội dung văn bản giữ nguyên đệm (tập dev & Fashion200K 2.000 câu)")
plt.tight_layout(); fig.savefig(OUT / "hinh_3_2_b4.png", dpi=150); plt.close(fig)
print("ok")
