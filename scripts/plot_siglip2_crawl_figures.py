"""Vẽ Hình 6.1–6.4 trên dữ liệu NGOÀI dataset huấn luyện, checkpoint SigLIP2: Hình 6.1, 6.2 và nửa trên Hình 6.4 dùng crawl_v2
(reports/siglip2_report/crawl_v2.json); Hình 6.3 và nửa dưới Hình 6.4 dùng bộ crawl mới crawl_v3 (reports/crawl_v3_eval/siglip2).

Chỉ đọc số liệu đã có, không chạy lại đánh giá:
  - reports/best_config_eval/baselines_vit2.json, report_numbers_vit2.json (test_gallery, N = 1.290)
  - reports/crawl_v2_eval/vit2_sau_sua3/{summary.json, per_query.csv} (Crawl v2, N = 10.057) cho Text→Ảnh
  - CIR với cir_v1_08: baselines_vit2_v08.json (test) và crawl_v2_eval/vit2_sau_sua3_v08 (crawl; cir_v1_01 lấy cùng
    lượt chạy đó để độ trễ so được) — tạo bởi scripts/eval_cir_v1_08_addon.py

Baseline:
  - Text→Ảnh: model_only (cosine SigLIP thuần).
  - CIR: cir_i2i_baseline (chỉ dùng ảnh tham chiếu, bỏ câu sửa) và cir_v1_01 (combiner thuần, không parser).
    Crawl v2 không có cir_i2i_baseline nên chỉ so với cir_v1_01.

Xuất PNG 250 dpi vào docs/figures/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
BEST = ROOT / "reports" / "best_config_eval"
CRAWL = ROOT / "reports" / "crawl_v3_eval" / "siglip2"
CRAWL_CIR = CRAWL
CIR_CFG = "cir_v1_08"

BASE = "#a3a3a3"      # baseline: xám trung tính (ngữ cảnh)
BASE2 = "#f47230"     # baseline thứ hai của CIR (combiner thuần)
CFG = "#257de0"       # cấu hình đang dùng
TXT = "#191919"
TXT2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10.5,
    "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TXT,
    "xtick.color": TXT2,
    "ytick.color": TXT2,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 250,
    "savefig.facecolor": "white",
})


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def load_crawl(p: Path):
    """crawl_v2.json dùng ap10 (mAP@10); đổi tên thành ap để dùng chung các hàm vẽ."""
    def fix(x):
        if isinstance(x, dict):
            x = {k: fix(v) for k, v in x.items()}
            if "ap10" in x and "ap" not in x:
                x["ap"] = x["ap10"]
        return x
    return fix(load(p))


def m(d):
    return d["mean"], d["ci95"]


def bars(ax, groups, series, ylim=(0, 1.08)):
    """series: list of (label, colour, [(mean, (lo, hi)) | None per group])."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for i, (label, colour, vals) in enumerate(series):
        xs = x - 0.4 + width * (i + 0.5)
        for xi, v in zip(xs, vals):
            if v is None:
                continue
            mean, ci = v
            ax.bar(xi, mean, width * 0.9, color=colour, edgecolor="white", linewidth=1.5, zorder=2)
            if ci is not None:
                ax.errorbar(xi, mean, yerr=[[mean - ci[0]], [ci[1] - mean]], fmt="none",
                            ecolor=TXT, elinewidth=1, capsize=2.5, zorder=3)
            ax.text(xi, (ci[1] if ci else mean) + 0.015, f"{mean:.2f}", ha="center", va="bottom",
                    fontsize=8.5, color=TXT)
        ax.bar(0, 0, color=colour, label=label)
    ax.set_xticks(x, groups)
    ax.set_ylim(*ylim)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)


def threshold(ax, y, text, style):
    ax.axhline(y, color=TXT, linestyle=style, linewidth=1, zorder=1, label=text)


# ---------------------------------------------------------------- Hình 7
def fig_test(bl, rn):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [1, 1]})
    keys = [("r1", "Recall@1"), ("r5", "Recall@5"), ("r10", "Recall@10"), ("ap", "mAP@10")]

    t = bl["t2i"]
    ax = axes[0]
    bars(ax, [k[1] for k in keys], [
        ("Baseline: model_only (cosine thuần)", BASE, [m(t["model_only"][k]) for k, _ in keys]),
        ("Cấu hình đang dùng: cfg_v5_11", CFG, [m(t["cfg_v5_11"][k]) for k, _ in keys]),
    ])
    ax.set_title("Text → Ảnh · crawl_v2 (n = 250)", loc="left")
    threshold(ax, 0.85, "Chỉ tiêu Recall@10 ≥ 0,85", (0, (4, 3)))
    threshold(ax, 0.75, "Chỉ tiêu mAP ≥ 0,75", (0, (1, 2)))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=9)

    c = bl["cir"]
    ax = axes[1]
    bars(ax, [k[1] for k in keys], [
        ("Baseline: chỉ ảnh tham chiếu (I2I)", BASE, [m(c["cir_i2i_baseline"][k]) for k, _ in keys]),
        ("Baseline: combiner thuần cir_v1_01", BASE2, [m(c["cir_v1_01"][k]) for k, _ in keys]),
        (f"Cấu hình đang dùng: {CIR_CFG}", CFG, [m(c[CIR_CFG][k]) for k, _ in keys]),
    ])
    ax.set_title("CIR Catalog · crawl_v2 (n = 120)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=9)

    fig.suptitle("Baseline SigLIP2 và cấu hình đang dùng trên crawl_v2 (10.057 ảnh ngoài dataset), thanh lỗi = 95% bootstrap CI",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=TXT)
    fig.text(0.01, 0.005, "Nguồn: reports/siglip2_report/crawl_v2.json (checkpoint SigLIP2). Ước lượng lạc quan: cấu hình được chọn trên bộ crawl_v2.",
             fontsize=8.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(OUT / "fig07_siglip2_crawl_v2_baseline_vs_config.png")
    plt.close(fig)


# ---------------------------------------------------------------- dumbbell helper
def dumbbell(ax, rows, base_label, cfg_label, xlabel="Recall@10", base_colour=BASE):
    """rows: list of (label, base, cfg)."""
    y = np.arange(len(rows))[::-1]
    for yi, (lab, b, c) in zip(y, rows):
        ax.plot([b, c], [yi, yi], color="#cfcfcf", linewidth=2.5, zorder=1, solid_capstyle="round")
        ax.scatter([b], [yi], s=70, color=base_colour, edgecolor="white", linewidth=2, zorder=3)
        ax.scatter([c], [yi], s=70, color=CFG, edgecolor="white", linewidth=2, zorder=3)
        d = c - b
        lo, hi = (b, c) if c >= b else (c, b)
        ax.text(lo - 0.015, yi, f"{(b if c >= b else c):.2f}", ha="right", va="center", fontsize=8.5, color=TXT2)
        ax.text(hi + 0.015, yi, f"{(c if c >= b else b):.2f}  ({'+' if d >= 0 else '−'}{abs(d):.2f})",
                ha="left", va="center", fontsize=8.5, color=TXT)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(-0.08, 1.22)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(xlabel)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.scatter([], [], s=70, color=base_colour, label=base_label)
    ax.scatter([], [], s=70, color=CFG, label=cfg_label)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=9, handletextpad=0.3)


# ---------------------------------------------------------------- Hình 8
def fig_slices(bl, rn):
    s = rn["t2i_slices"]
    names = [("template", "Câu ghép từ nhãn"), ("title", "Tên SP thật"), ("co_dau", "Có dấu"), ("khong_dau", "Không dấu"),
             ("has_colour", "Có màu"), ("no_colour", "Không nêu màu"),
             ("men", "Nam"), ("women", "Nữ"), ("other_gender", "Giới khác/không nêu")]
    rows = []
    for k, lab in names:
        mo, cf = s["model_only"][k], s["cfg_v5_11"][k]
        rows.append((f"{lab} (n={mo['n']})", mo["r10"]["mean"], cf["r10"]["mean"]))

    c = bl["cir"]
    rows_c = [
        (f"Đổi màu (n={c['cir_i2i_baseline']['slice_baseColour']['n']})",
         c["cir_i2i_baseline"]["slice_baseColour"]["r10"]["mean"], c[CIR_CFG]["slice_baseColour"]["r10"]["mean"]),
        (f"Đổi giới tính (n={c['cir_i2i_baseline']['slice_gender']['n']})",
         c["cir_i2i_baseline"]["slice_gender"]["r10"]["mean"], c[CIR_CFG]["slice_gender"]["r10"]["mean"]),
    ]

    fig, axes = plt.subplots(2, 1, figsize=(10, 8.2), gridspec_kw={"height_ratios": [len(rows), len(rows_c) + 0.8]})
    dumbbell(axes[0], rows, "model_only", "cfg_v5_11")
    axes[0].set_title("Text → Ảnh theo nhóm truy vấn (crawl_v2)", loc="left")
    dumbbell(axes[1], rows_c, "chỉ ảnh tham chiếu (I2I)", CIR_CFG)
    axes[1].set_title("CIR theo loại chỉnh sửa (crawl_v2)", loc="left")
    fig.suptitle("Recall@10 theo nhóm trên crawl_v2: baseline SigLIP2 → cấu hình đang dùng (số trong ngoặc = chênh lệch)",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=TXT)
    fig.text(0.01, 0.005, "Nguồn: reports/siglip2_report/crawl_v2.json (crawl_v2, 10.057 ảnh ngoài dataset, checkpoint SigLIP2).",
             fontsize=8.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(OUT / "fig08_siglip2_crawl_v2_slices.png")
    plt.close(fig)


# ---------------------------------------------------------------- Crawl v2
def crawl_rows():
    rows = {}
    with open(CRAWL / "per_query.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["stream"] == "t2i":
                rows.setdefault(r["config"], {})[r["id"]] = r
    with open(CRAWL_CIR / "per_query.csv", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["config"], {})[r["id"]] = r
    return rows


def paired_ci(a, b, n_boot=1000, seed=42):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def fig_crawl(summ):
    cfg = summ["configs"]
    t_b, t_c = cfg["t2i:model_only"], cfg["t2i:cfg_v5_11"]
    c_b, c_c = cfg["cir:cir_v1_01"], cfg[f"cir:{CIR_CFG}"]
    rows_t = [
        (f"Recall@10 – toàn bộ (n={t_b['all']['n']})", t_b["all"]["r10"], t_c["all"]["r10"]),
        ("mAP@10 – toàn bộ", t_b["all"]["ap10"], t_c["all"]["ap10"]),
        (f"Recall@10 – tên SP thật (n={t_b['title']['n']})", t_b["title"]["r10"], t_c["title"]["r10"]),
        (f"Recall@10 – không dấu (n={t_b['unaccented']['n']})", t_b["unaccented"]["r10"], t_c["unaccented"]["r10"]),
        ("Tỷ lệ đúng loại @10", t_b["all"]["type_p10"], t_c["all"]["type_p10"]),
        ("Tỷ lệ đúng giới @10", t_b["all"]["gender_p10"], t_c["all"]["gender_p10"]),
        ("Tỷ lệ đúng màu @10", t_b["all"]["colour_p10"], t_c["all"]["colour_p10"]),
        ("1 − sai lĩnh vực @10", 1 - t_b["all"]["dom_err10"], 1 - t_c["all"]["dom_err10"]),
    ]
    rows_c = [
        (f"Recall@10 – toàn bộ (n={c_b['all']['n']})", c_b["all"]["r10"], c_c["all"]["r10"]),
        ("mAP@10 – toàn bộ", c_b["all"]["ap10"], c_c["all"]["ap10"]),
        (f"Recall@10 – đổi màu (n={c_b['baseColour']['n']})", c_b["baseColour"]["r10"], c_c["baseColour"]["r10"]),
        (f"Recall@10 – đổi giới (n={c_b['gender']['n']})", c_b["gender"]["r10"], c_c["gender"]["r10"]),
        ("Tỷ lệ đúng loại @10", c_b["all"]["type_p10"], c_c["all"]["type_p10"]),
        ("Tỷ lệ đúng màu @10", c_b["all"]["colour_p10"], c_c["all"]["colour_p10"]),
        ("1 − sai lĩnh vực @10", 1 - c_b["all"]["dom_err10"], 1 - c_c["all"]["dom_err10"]),
    ]
    fig = plt.figure(figsize=(14, 8.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.3, 1], height_ratios=[len(rows_t), len(rows_c)])
    ax1 = fig.add_subplot(gs[0, 0])
    dumbbell(ax1, rows_t, "model_only", "cfg_v5_11", xlabel="Giá trị")
    ax1.set_title("Text → Ảnh (209 câu)", loc="left")
    ax2 = fig.add_subplot(gs[1, 0])
    dumbbell(ax2, rows_c, "combiner thuần cir_v1_01", CIR_CFG, xlabel="Giá trị", base_colour=BASE2)
    ax2.set_title("CIR Catalog (120 cặp)", loc="left")

    # Độ trễ p95 – cùng một lượt chạy
    ax3 = fig.add_subplot(gs[:, 1])
    labels = ["T2I\nmodel_only", "T2I\ncfg_v5_11", "CIR\ncir_v1_01", "CIR\n" + CIR_CFG]
    vals = [t_b["latency_ms"]["p95"], t_c["latency_ms"]["p95"], c_b["latency_ms"]["p95"], c_c["latency_ms"]["p95"]]
    cols = [BASE, CFG, BASE2, CFG]
    ax3.bar(range(4), vals, 0.6, color=cols, edgecolor="white", linewidth=1.5, zorder=2)
    for i, v in enumerate(vals):
        ax3.text(i, v + 3, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=TXT)
    ax3.set_xticks(range(4), labels, fontsize=9)
    ax3.set_ylim(0, 215)
    ax3.axhline(200, color=TXT, linestyle=(0, (4, 3)), linewidth=1)
    ax3.text(3.4, 202, "SLA p95 < 200 ms", ha="right", va="bottom", fontsize=8.5, color=TXT2)
    ax3.set_ylabel("Độ trễ p95 (ms)")
    ax3.set_title("Độ trễ p95", loc="left")
    ax3.yaxis.grid(True, color=GRID, zorder=0)
    ax3.set_axisbelow(True)

    fig.suptitle("Bộ crawl mới crawl_v3 (3.587 ảnh, 14 thương hiệu Việt Nam): baseline SigLIP2 → cấu hình đang dùng",
                 x=0.01, ha="left", fontsize=12.5, fontweight="bold", color=TXT)
    fig.text(0.01, 0.005, "Nguồn: reports/crawl_v3_eval/siglip2 (checkpoint SigLIP2). Bộ này chạy lần thứ hai (lần đầu với vit-2); cấu hình không chỉnh sau khi xem kết quả.",
             fontsize=8.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(OUT / "fig09_siglip2_crawl_v3_baseline_vs_config.png")
    plt.close(fig)


# ---------------------------------------------------------------- Hình 10: forest Δ
def fig_forest(bl, rows):
    items = []
    d = bl["diff"]
    for key, lab in [("cfg_v5_11_minus_model_only", "T2I crawl_v2: cfg_v5_11 − model_only"),
                     (f"{CIR_CFG}_minus_i2i_baseline", f"CIR crawl_v2: {CIR_CFG} − I2I")]:
        items.append((lab, "R@10", d[key]["r10"]["diff_b_minus_a"], d[key]["r10"]["ci_low"], d[key]["r10"]["ci_high"]))
        items.append((lab, "mAP@10", d[key]["ap"]["diff_b_minus_a"], d[key]["ap"]["ci_low"], d[key]["ap"]["ci_high"]))
    for a, b, lab in [("model_only", "cfg_v5_11", "T2I crawl_v3: cfg_v5_11 − model_only"),
                      ("cir_v1_01", CIR_CFG, f"CIR crawl_v3: {CIR_CFG} − cir_v1_01")]:
        ids = sorted(rows[a])
        for col, mlab in [("R@10", "R@10"), ("AP@10", "mAP@10")]:
            md, lo, hi = paired_ci([rows[a][i][col] for i in ids], [rows[b][i][col] for i in ids])
            items.append((lab, mlab, md, lo, hi))

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    y = np.arange(len(items))[::-1]
    for yi, (lab, met, md, lo, hi) in zip(y, items):
        ax.plot([lo, hi], [yi, yi], color=CFG, linewidth=2, zorder=2)
        ax.scatter([md], [yi], s=60, color=CFG, edgecolor="white", linewidth=2, zorder=3,
                   marker="o" if met.startswith("R") else "D")
        ax.text(hi + 0.02, yi, f"{md:+.3f}  [{lo:+.3f}; {hi:+.3f}]".replace(".", ","), va="center", fontsize=8.8, color=TXT)
    ax.set_yticks(y, [f"{lab}  ·  {met}" for lab, met, *_ in items], fontsize=9)
    ax.axvline(0, color=TXT, linewidth=1)
    ax.text(0.01, -0.55, "0 = không khác baseline", fontsize=8.5, color=TXT2, va="center")
    ax.set_xlim(-0.05, 1.12)
    ax.set_ylim(-0.7, len(items) - 0.2)
    ax.set_xlabel("Chênh lệch (cấu hình đang dùng − baseline), 95% bootstrap CI ghép cặp theo truy vấn")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.set_title("Chênh lệch giữa cấu hình đang dùng và baseline SigLIP2, kèm khoảng tin cậy 95%",
                 loc="left", fontsize=12)
    fig.text(0.01, 0.005, "Nguồn: reports/siglip2_report/crawl_v2.json; crawl_v3 tính lại từ reports/crawl_v3_eval/siglip2/per_query.csv, 1.000 lần, seed 42.",
             fontsize=8.5, color=TXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "fig10_siglip2_crawl_delta.png")
    plt.close(fig)
    return items


def main():
    bl = load_crawl(ROOT / "reports" / "siglip2_report" / "crawl_v2.json")
    rn = bl
    summ = load(CRAWL / "summary.json")
    
    rows = crawl_rows()
    fig_test(bl, rn)
    fig_slices(bl, rn)
    fig_crawl(summ)
    for it in fig_forest(bl, rows):
        print(f"{it[0]:45s} {it[1]:7s} {it[2]:+.4f} [{it[3]:+.4f}; {it[4]:+.4f}]")


if __name__ == "__main__":
    main()
