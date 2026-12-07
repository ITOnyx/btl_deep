"""Vẽ mức thay đổi trọng số theo khối encoder (đọc reports/hoan_thien/data/checkpoint_check_*.json).

Đầu ra: reports/hoan_thien/figures/checkpoint_check_blocks.png
Trục tung: ||W_ft - W_base|| / ||W_base|| của từng khối (%); khối bị đóng băng = 0.
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "reports/hoan_thien/data"
OUT = ROOT / "reports/hoan_thien/figures/checkpoint_check_blocks.png"

SERIES = [  # (tag, nhãn, màu theo thứ tự cố định của bảng màu tham chiếu)
    ("siglip2", "SigLIP2 (đang dùng)", "#257de0"),
    ("vit2", "SigLIP (vit-2)", "#f47230"),
    ("vit1", "vit-1 (tham khảo)", "#00b894"),
]
TOWERS = [("vision", "Nhánh ảnh (vision tower)"), ("text", "Nhánh văn bản (text tower)")]


def main():
    data = {}
    for tag, _, _ in SERIES:
        p = DATA / f"checkpoint_check_{tag}.json"
        if p.exists():
            data[tag] = json.loads(p.read_text(encoding="utf-8"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (tower, title) in zip(axes, TOWERS):
        for tag, label, color in SERIES:
            if tag not in data:
                continue
            g = data[tag]["groups"]
            ks = sorted(k for k in g if k.startswith(f"{tower}.block_"))
            xs = [int(k.split("_")[-1]) for k in ks]
            ys = [100 * g[k]["rel_l2_change"] for k in ks]
            ax.plot(xs, ys, color=color, lw=2, marker="o", ms=4, label=label)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Khối encoder (0 = đầu vào, 26 = cuối)")
        ax.set_xticks(range(0, 27, 2))
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#999999")
        ax.spines["bottom"].set_color("#999999")
    axes[0].set_ylabel("Thay đổi tương đối ‖ΔW‖/‖W₀‖ (%)")
    axes[1].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200)
    print(OUT)


if __name__ == "__main__":
    main()
