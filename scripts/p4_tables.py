"""
Pha 4.C–4.D — Tổng hợp bảng từ reports/hoan_thien/data/bench_*.json (+ bootstrap, tách nhóm theo
số ảnh đúng & từ "top", bảng Đạt/Không đạt, bảng gộp Chương 3 lấy thêm số đã có của crawl_v2_test và crawl_v3).

Đầu ra:
  - reports/hoan_thien/data/bench_summary.csv
  - reports/hoan_thien/data/bench_breakdowns.json
  - reports/hoan_thien/data/bench_tables.md
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.benchmarks import protocols as P  # noqa: E402

DATA = ROOT / "reports" / "hoan_thien" / "data"
CODES = ["B0", "B1", "B2", "B3"]
LABEL = {
    "B0": "SigLIP2 gốc (zero-shot)",
    "B1": "SigLIP2 fine-tune",
    "B2": "SigLIP (vit-2) fine-tune",
    "B3": "SigLIP gốc (zero-shot)",
}
TGT_R10, TGT_MAP = 0.85, 0.75


def f(x, nd=4):
    return "—" if x is None else f"{x:.{nd}f}".replace(".", ",")


def load(ds: str, c: str) -> dict:
    p = DATA / f"bench_{ds}_{c}.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


def load_npz_dict(path: pathlib.Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def rel_bucket(n: int) -> str:
    if n == 1:
        return "1"
    if n == 2:
        return "2"
    if 3 <= n <= 5:
        return "3–5"
    if 6 <= n <= 10:
        return "6–10"
    return ">10"


def pass_str(r10: float | None, ap10: float | None) -> str:
    if r10 is None:
        return "—"
    r_ok = r10 >= TGT_R10
    if ap10 is None:
        return "Đạt R@10 (mAP: N/A)" if r_ok else "Không đạt (R@10)"
    m_ok = ap10 >= TGT_MAP
    if r_ok and m_ok:
        return "Đạt"
    if r_ok and not m_ok:
        return "Đạt R@10 / Không đạt mAP"
    if not r_ok and m_ok:
        return "Không đạt R@10 / Đạt mAP"
    return "Không đạt"


def main() -> None:
    md: list[str] = []
    rows: list[list] = []
    breakdowns: dict = {}

    F = {c: load("fashion200k", c) for c in CODES}
    Q = {c: load("fashioniq", c) for c in CODES}

    # 1. Fashion200K T2I
    md += [
        "### Fashion200K Text→Ảnh (giao thức của dự án, không so trực tiếp với bài báo; Model thuần)",
        "",
        "| Cấu hình | Ngôn ngữ | R@1 | R@5 | R@10 | R@50 | mAP@10 (dự án) | mAP@10 (không cắt) | Số truy vấn |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in CODES:
        for lang in ("en", "vi"):
            r = F[c].get(f"t2i__{lang}__full")
            if r:
                md.append(
                    f"| {c} {LABEL[c]} | {lang.upper()} | {f(r['r@1'])} | {f(r['r@5'])} | {f(r['r@10'])} | "
                    f"{f(r['r@50'])} | {f(r['ap@10'])} | {f(r.get('ap@10_full_rel'))} | {r['n_queries']} |"
                )
                rows.append(["fashion200k", "t2i", c, lang, "full", r["r@1"], r["r@10"], r["r@50"], r["ap@10"], r["n_queries"]])

    # 2. Fashion200K I2I
    md += [
        "",
        "### Fashion200K Ảnh→Ảnh cùng sản phẩm (dự phòng cho DeepFashion, giao thức dự án; Model thuần)",
        "",
        "| Cấu hình | R@1 | R@5 | R@10 | R@20 | R@50 | mAP@10 | Số truy vấn | Số sản phẩm |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in CODES:
        r = F[c].get("i2i__full")
        if r:
            md.append(
                f"| {c} {LABEL[c]} | {f(r['r@1'])} | {f(r['r@5'])} | {f(r['r@10'])} | {f(r['r@20'])} | "
                f"{f(r['r@50'])} | {f(r['ap@10'])} | {r['n_queries']} | {r['n_products']} |"
            )
            rows.append(["fashion200k", "i2i", c, "img", "full", r["r@1"], r["r@10"], r["r@50"], r["ap@10"], r["n_queries"]])

    # 3. Full vs Dedup (kiểm rò rỉ)
    md += [
        "",
        "### Fashion200K — so sánh bản đầy đủ (full) và bản đã loại 6 ảnh trùng pHash với train (dedup)",
        "",
        "| Cấu hình | Tác vụ | full R@10 | dedup R@10 | full mAP@10 | dedup mAP@10 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for c in ("B0", "B1", "B2", "B3"):
        for k in ("t2i__en", "t2i__vi", "i2i"):
            a, b = F[c].get(f"{k}__full"), F[c].get(f"{k}__dedup")
            if a and b:
                md.append(f"| {c} | {k} | {f(a['r@10'])} | {f(b['r@10'])} | {f(a['ap@10'])} | {f(b['ap@10'])} |")

    # 4. Fashion200K T2I — phân bố số ảnh đúng & tách kết quả theo nhóm số ảnh đúng
    tr = json.load(open(DATA / "bench_translations_fashion200k.json", encoding="utf-8"))["translations"]
    idmap = json.load(open(ROOT / "index/bench_fashion200k_B1/id_map.json", encoding="utf-8"))
    qs_list = P.fashion200k_t2i(idmap)
    qs = {q["qid"]: q for q in qs_list}
    rel_dist = P.distribution([len(q["relevant"]) for q in qs_list])
    breakdowns["fashion200k_t2i_relevant_dist"] = rel_dist

    buckets = ("1", "2", "3–5", "6–10", ">10")
    qids_by_bucket = {bk: [q["qid"] for q in qs_list if rel_bucket(len(q["relevant"])) == bk] for bk in buckets}
    md += [
        "",
        "### Fashion200K T2I — tách kết quả theo nhóm số ảnh đúng (Model thuần)",
        "",
        f"Phân bố số ảnh đúng trên {len(qs_list)} truy vấn duy nhất: "
        + ", ".join(f"{bk}: {len(qids_by_bucket[bk])}" for bk in buckets)
        + f" (TB {rel_dist['mean']}, max {rel_dist['max']}).",
        "",
        "| Cấu hình | Ngôn ngữ | Nhóm số ảnh đúng | n | R@1 | R@10 | R@50 | mAP@10 |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    breakdowns["fashion200k_t2i_by_rel_bucket"] = {}
    for c in CODES:
        for lang in ("en", "vi"):
            npz_p = DATA / f"bench_perquery/fashion200k__t2i__{c}__{lang}__full.npz"
            if not npz_p.exists():
                continue
            z = load_npz_dict(npz_p)
            qmap = {str(q): j for j, q in enumerate(z["qids"])}
            b_out = {}
            for bk in buckets:
                idxs = [qmap[q] for q in qids_by_bucket[bk] if q in qmap]
                if not idxs:
                    continue
                r1 = float(np.mean(z["r_at_1"][idxs]))
                r10 = float(np.mean(z["r_at_10"][idxs]))
                r50 = float(np.mean(z["r_at_50"][idxs]))
                ap10 = float(np.mean(z["ap_at_10"][idxs]))
                b_out[bk] = {"n": len(idxs), "r@1": round(r1, 4), "r@10": round(r10, 4), "r@50": round(r50, 4), "ap@10": round(ap10, 4)}
                md.append(f"| {c} | {lang.upper()} | {bk} | {len(idxs)} | {f(r1)} | {f(r10)} | {f(r50)} | {f(ap10)} |")
            breakdowns["fashion200k_t2i_by_rel_bucket"][f"{c}__{lang}"] = b_out

    # 5. Fashion200K T2I — tách theo câu có 'top' dịch thành 'đầu'
    md += [
        "",
        "### Fashion200K T2I — tách theo câu có từ \"top\" (80,4% bị vinai-translate dịch thành \"đầu\")",
        "",
        "| Cấu hình | Nhóm | n | R@10 EN | R@10 VI | mAP@10 EN | mAP@10 VI |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    breakdowns["fashion200k_t2i_top_error"] = {}
    for c in CODES:
        p_en = DATA / f"bench_perquery/fashion200k__t2i__{c}__en__full.npz"
        p_vi = DATA / f"bench_perquery/fashion200k__t2i__{c}__vi__full.npz"
        if not (p_en.exists() and p_vi.exists()):
            continue
        z = {"en": load_npz_dict(p_en), "vi": load_npz_dict(p_vi)}
        idx = {lang: {str(q): j for j, q in enumerate(z[lang]["qids"])} for lang in z}
        c_out = {}
        for grp, cond in (
            ("có 'top', VI chứa 'đầu'", lambda en: bool(re.search(r"\btop\b", en)) and "đầu" in tr.get(en, "").lower()),
            ("có 'top', VI không chứa 'đầu'", lambda en: bool(re.search(r"\btop\b", en)) and "đầu" not in tr.get(en, "").lower()),
            ("không có 'top'", lambda en: not re.search(r"\btop\b", en)),
        ):
            sel = [q for q, v in qs.items() if cond(v["text_en"]) and q in idx["en"] and q in idx["vi"]]
            if not sel:
                continue
            en_i = [idx["en"][q] for q in sel]
            vi_i = [idx["vi"][q] for q in sel]
            m = {
                "n": len(sel),
                "en_r@10": round(float(np.mean(z["en"]["r_at_10"][en_i])), 4),
                "vi_r@10": round(float(np.mean(z["vi"]["r_at_10"][vi_i])), 4),
                "en_ap@10": round(float(np.mean(z["en"]["ap_at_10"][en_i])), 4),
                "vi_ap@10": round(float(np.mean(z["vi"]["ap_at_10"][vi_i])), 4),
            }
            c_out[grp] = m
            md.append(
                f"| {c} | {grp} | {m['n']} | {f(m['en_r@10'])} | {f(m['vi_r@10'])} | "
                f"{f(m['en_ap@10'])} | {f(m['vi_ap@10'])} |"
            )
        breakdowns["fashion200k_t2i_top_error"][c] = c_out

    # 6. FashionIQ CIR val
    for gv in ("bo_tham_chieu", "clip4cir"):
        md += [
            "",
            f"### FashionIQ val CIR — gallery {'bỏ ảnh tham chiếu (chính)' if gv == 'bo_tham_chieu' else 'không bỏ ảnh tham chiếu (như CLIP4Cir)'}",
            "",
            "| Cấu hình | Cách ghép | Ngôn ngữ | Dress R@10 | Dress R@50 | Shirt R@10 | Shirt R@50 | Toptee R@10 | Toptee R@50 | TB R@10 | TB R@50 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for c in CODES:
            for meth in ("img", "text", "sum", "combiner"):
                for lang in (("na",) if meth == "img" else ("en", "vi")):
                    r = Q[c].get(f"cir__{meth}__{lang}__{gv}__full")
                    if not r:
                        continue
                    pc = r["per_category"]
                    md.append(
                        f"| {c} | {meth} | {lang.upper() if lang != 'na' else '—'} | "
                        + " | ".join(f"{f(pc[k]['r@10'])} | {f(pc[k]['r@50'])}" for k in P.FIQ_CATS)
                        + f" | {f(r['avg']['r@10'])} | {f(r['avg']['r@50'])} |"
                    )
                    rows.append([
                        "fashioniq", f"cir_{meth}_{gv}", c, lang, "full", None,
                        r["avg"]["r@10"], r["avg"]["r@50"], None,
                        sum(pc[k]["n_queries"] for k in P.FIQ_CATS),
                    ])
    pr = Q["B1"].get("pairs__full")
    if pr:
        md += [
            "",
            "Số cặp FashionIQ val còn lại: "
            + ", ".join(f"{k} {v['n_pairs_kept']}/{v['n_pairs_total']} (bỏ {v['dropped']})" for k, v in pr.items()),
        ]

    # 7. Bảng Đạt/Không đạt theo chỉ tiêu R@10 >= 0,85, mAP >= 0,75
    md += [
        "",
        "### Bảng Đạt / Không đạt theo chỉ tiêu đề cương (R@10 ≥ 0,85, mAP ≥ 0,75) — Model thuần",
        "",
        "| Bộ dữ liệu & tác vụ | Ngôn ngữ | Cấu hình | R@10 | mAP@10 | Kết luận |",
        "|---|---|---|---:|---:|---|",
    ]
    for c in CODES:
        for lang in ("en", "vi"):
            r = F[c].get(f"t2i__{lang}__full")
            if r:
                md.append(f"| Fashion200K Text→Ảnh | {lang.upper()} | {c} | {f(r['r@10'])} | {f(r['ap@10'])} | {pass_str(r['r@10'], r['ap@10'])} |")
        r = F[c].get("i2i__full")
        if r:
            md.append(f"| Fashion200K Ảnh→Ảnh | — | {c} | {f(r['r@10'])} | {f(r['ap@10'])} | {pass_str(r['r@10'], r['ap@10'])} |")
        for lang in ("en", "vi"):
            r = Q[c].get(f"cir__sum__{lang}__bo_tham_chieu__full")
            if r:
                md.append(f"| FashionIQ CIR (sum, bỏ tham chiếu) | {lang.upper()} | {c} | {f(r['avg']['r@10'])} | — | {pass_str(r['avg']['r@10'], None)} |")

    # 8. Bảng gộp Chương 3 (4.D) — crawl_v2_test, crawl_v3 (đã có trong reports/), Fashion200K, FashionIQ
    def _rd(rel: str) -> dict:
        p = ROOT / rel
        return json.load(open(p, encoding="utf-8")) if p.exists() else {}

    cv2_s2 = _rd("reports/crawl_v2_test_eval/siglip2_app/summary.json")
    cv2_v2 = _rd("reports/crawl_v2_test_eval/vit2_app/summary.json")
    cv3_s2 = _rd("reports/crawl_v3_eval/siglip2/summary.json")
    cv3_v2 = _rd("reports/crawl_v3_eval/summary.json")
    cv3_v2_08 = _rd("reports/crawl_v3_eval/bo_sung_v08/summary.json")

    md += [
        "",
        "### Bảng gộp Chương 3 (4.D) — Bộ crawl đầu tiên, Bộ crawl mới, Fashion200K, FashionIQ",
        "",
        "| Bộ dữ liệu | Tác vụ | Tầng | Mô hình / Cấu hình | Ngôn ngữ | n | R@1 | R@10 | mAP@10 | Nguồn & ngày đo |",
        "|---|---|---|---|---|---:|---:|---:|---:|---|",
    ]

    def _add_crawl(ds_label, task_label, layer, model_label, d, cfg_key, src, date_str):
        c_all = d.get("configs", {}).get(cfg_key, {}).get("all")
        if not c_all:
            return
        md.append(
            f"| {ds_label} | {task_label} | {layer} | {model_label} | VI | {c_all['n']} | "
            f"{f(c_all['r1'])} | {f(c_all['r10'])} | {f(c_all['ap10'])} | `{src}` ({date_str}) |"
        )

    # Bộ crawl đầu tiên (crawl_v2_test, 6.926 ảnh)
    _add_crawl("Bộ crawl đầu tiên (6.926 ảnh)", "Text→Ảnh", "Model thuần", "SigLIP2 (`model_only`)", cv2_s2, "t2i:model_only", "reports/crawl_v2_test_eval/siglip2_app/summary.json", "02/12/2026")
    _add_crawl("Bộ crawl đầu tiên (6.926 ảnh)", "Text→Ảnh", "Hệ thống", "SigLIP2 (`cfg_v5_11`)", cv2_s2, "t2i:cfg_v5_11", "reports/crawl_v2_test_eval/siglip2_app/summary.json", "02/12/2026")
    _add_crawl("Bộ crawl đầu tiên (6.926 ảnh)", "Text→Ảnh", "Model thuần", "SigLIP (`model_only`)", cv2_v2, "t2i:model_only", "reports/crawl_v2_test_eval/vit2_app/summary.json", "02/12/2026")
    _add_crawl("Bộ crawl đầu tiên (6.926 ảnh)", "Text→Ảnh", "Hệ thống", "SigLIP (`cfg_v5_11`)", cv2_v2, "t2i:cfg_v5_11", "reports/crawl_v2_test_eval/vit2_app/summary.json", "02/12/2026")
    _add_crawl("Bộ crawl đầu tiên (6.926 ảnh)", "CIR Catalog", "Hệ thống", "SigLIP2 (`cir_v1_07` / `cir_v1_08`)", cv2_s2, "cir:cir_v1_08", "reports/crawl_v2_test_eval/siglip2_app/summary.json", "02/12/2026")
    _add_crawl("Bộ crawl đầu tiên (6.926 ảnh)", "CIR Catalog", "Hệ thống", "SigLIP (`cir_v1_08`)", cv2_v2, "cir:cir_v1_08", "reports/crawl_v2_test_eval/vit2_app/summary.json", "02/12/2026")

    # Bộ crawl mới (crawl_v3, 3.587 ảnh — lần chạy thứ hai cho SigLIP2, đã được người dùng cho phép)
    _add_crawl("Bộ crawl mới (3.587 ảnh, lần 2 cho SigLIP2)", "Text→Ảnh", "Model thuần", "SigLIP2 (`model_only`)", cv3_s2, "t2i:model_only", "reports/crawl_v3_eval/siglip2/summary.json", "02/12/2026")
    _add_crawl("Bộ crawl mới (3.587 ảnh, lần 2 cho SigLIP2)", "Text→Ảnh", "Hệ thống", "SigLIP2 (`cfg_v5_11`)", cv3_s2, "t2i:cfg_v5_11", "reports/crawl_v3_eval/siglip2/summary.json", "02/12/2026")
    _add_crawl("Bộ crawl mới (3.587 ảnh)", "Text→Ảnh", "Model thuần", "SigLIP (`model_only`)", cv3_v2, "t2i:model_only", "reports/crawl_v3_eval/summary.json", "26/11/2026")
    _add_crawl("Bộ crawl mới (3.587 ảnh)", "Text→Ảnh", "Hệ thống", "SigLIP (`cfg_v5_11`)", cv3_v2, "t2i:cfg_v5_11", "reports/crawl_v3_eval/summary.json", "26/11/2026")
    _add_crawl("Bộ crawl mới (3.587 ảnh, lần 2 cho SigLIP2)", "CIR Catalog", "Hệ thống", "SigLIP2 (`cir_v1_08`)", cv3_s2, "cir:cir_v1_08", "reports/crawl_v3_eval/siglip2/summary.json", "02/12/2026")
    _add_crawl("Bộ crawl mới (3.587 ảnh)", "CIR Catalog", "Hệ thống", "SigLIP (`cir_v1_08`)", cv3_v2_08, "cir:cir_v1_08", "reports/crawl_v3_eval/bo_sung_v08/summary.json", "27/11/2026")

    # Fashion200K & FashionIQ
    for c in ("B0", "B1", "B2", "B3"):
        for lang in ("en", "vi"):
            r = F[c].get(f"t2i__{lang}__full")
            if r:
                md.append(
                    f"| Fashion200K test (29.786 ảnh, giao thức dự án) | Text→Ảnh | Model thuần | {c} {LABEL[c]} | {lang.upper()} | "
                    f"{r['n_queries']} | {f(r['r@1'])} | {f(r['r@10'])} | {f(r['ap@10'])} | `reports/hoan_thien/data/bench_fashion200k_{c}.json` (04/12/2026) |"
                )
        r = F[c].get("i2i__full")
        if r:
            md.append(
                f"| Fashion200K test (29.786 ảnh, thay DeepFashion) | Ảnh→Ảnh | Model thuần | {c} {LABEL[c]} | — | "
                f"{r['n_queries']} | {f(r['r@1'])} | {f(r['r@10'])} | {f(r['ap@10'])} | `reports/hoan_thien/data/bench_fashion200k_{c}.json` (04/12/2026) |"
            )
    md.append("| Fashion200K test | Text→Ảnh / CIR | Hệ thống (`cfg_v5_11`, `cir_v1_08`) | Không áp dụng: thiếu nhãn thuộc tính | — | — | — | — | — | Thiếu nhãn giới tính & màu cấu trúc |")

    for c in ("B0", "B1", "B2", "B3"):
        for lang in ("en", "vi"):
            r = Q[c].get(f"cir__sum__{lang}__bo_tham_chieu__full")
            if r:
                n_q = sum(r["per_category"][k]["n_queries"] for k in P.FIQ_CATS)
                md.append(
                    f"| FashionIQ val (14.975 ảnh tải được, bỏ tham chiếu) | CIR (tổng vector) | Model thuần | {c} {LABEL[c]} | {lang.upper()} | "
                    f"{n_q} | — | {f(r['avg']['r@10'])} | — | `reports/hoan_thien/data/bench_fashioniq_{c}.json` (04/12/2026) |"
                )
    md.append("| FashionIQ val | CIR | Hệ thống (`cir_v1_08`) | Không áp dụng: thiếu nhãn thuộc tính | — | — | — | — | — | Chỉ có 3 loại lớn, không có giới/màu/tiêu đề |")

    with open(DATA / "bench_summary.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "task", "code", "lang", "variant", "r@1", "r@10", "r@50", "map@10", "n_queries"])
        w.writerows(rows)
    (DATA / "bench_breakdowns.json").write_text(json.dumps(breakdowns, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATA / "bench_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote bench_summary.csv ({len(rows)} rows), bench_breakdowns.json, bench_tables.md ({len(md)} lines)")


if __name__ == "__main__":
    main()
