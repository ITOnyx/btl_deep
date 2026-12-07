"""
Pha 4 (Mục B) — Đánh giá bản dịch VI sau sửa (`f200k_t2i_vi_v2.npy`) cho B0–B3 thuần CPU (không nạp mô hình)
và so sánh trước/sau sửa trên toàn bộ 9.853 câu, nhóm 2.597 câu đã đổi, và nhóm 872 câu 'top' -> 'đầu'.

Đầu ra:
  - reports/hoan_thien/data/bench_perquery/fashion200k__t2i__<code>__vi_v2__{full,dedup}.npz
  - reports/hoan_thien/data/bench_f200k_vi_v2_comparison.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import p4_eval_from_cache as E  # noqa: E402
from src.eval.benchmarks import protocols as P  # noqa: E402
from src.eval.benchmarks.query_cache import CACHE_ROOT, get_git_head, load_validated_entry  # noqa: E402
from src.eval.metrics import bootstrap_ci_diff  # noqa: E402

DATA = ROOT / "reports" / "hoan_thien" / "data"
PERQ = DATA / "bench_perquery"
OUT = DATA / "bench_f200k_vi_v2_comparison.json"
CODES = ["B0", "B1", "B2", "B3"]


def _load_npz(path: pathlib.Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _resolve(p: pathlib.Path | None, default: pathlib.Path) -> pathlib.Path:
    if p is None:
        return default
    return p if p.is_absolute() else ROOT / p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", nargs="+", default=CODES, choices=["B0", "B1", "B2", "B3", "B4"])
    ap.add_argument("--index-root", type=pathlib.Path, default=None)
    ap.add_argument("--cache-root", type=pathlib.Path, default=None)
    ap.add_argument("--perq-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    a = ap.parse_args()

    index_root = _resolve(a.index_root, ROOT / "index")
    cache_root = _resolve(a.cache_root, CACHE_ROOT)
    perq_dir = _resolve(a.perq_dir, PERQ)
    out_path = _resolve(a.out, OUT)

    tr_v1 = json.load(open(DATA / "bench_translations_fashion200k.json", encoding="utf-8"))["translations"]
    tr_v2 = json.load(open(DATA / "bench_translations_fashion200k_v2.json", encoding="utf-8"))["translations"]

    idmap_ref = json.load(open(ROOT / "index" / "bench_fashion200k_B1" / "id_map.json", encoding="utf-8"))
    qs_ref = P.fashion200k_t2i(idmap_ref, drop_leak=False)
    changed_mask = np.array([tr_v1[q["text_en"]] != tr_v2[q["text_en"]] for q in qs_ref], dtype=bool)
    top_dau_mask = np.array(
        [bool(re.search(r"\btop\b", q["text_en"])) and "đầu" in tr_v1[q["text_en"]].lower() for q in qs_ref],
        dtype=bool,
    )
    top_nodau_mask = np.array(
        [bool(re.search(r"\btop\b", q["text_en"])) and "đầu" not in tr_v1[q["text_en"]].lower() for q in qs_ref],
        dtype=bool,
    )

    out: dict = {
        "note": "So sánh Fashion200K T2I VI trước sửa (v1: vinai-translate gốc) và sau sửa thuật ngữ thời trang (v2)",
        "n_total": len(qs_ref),
        "n_changed": int(changed_mask.sum()),
        "n_top_dau": int(top_dau_mask.sum()),
        "n_top_nodau": int(top_nodau_mask.sum()),
        "commit": get_git_head(ROOT),
        "seed": 42,
        "run_at": dt.datetime.now().isoformat(timespec="seconds"),
        "by_code": {},
        "bootstrap_v2_models": {},
    }

    per_code_v2_full: dict[str, dict[str, np.ndarray]] = {}
    for code in a.codes:
        man, idmap, _, hn = E.load_index(index_root / f"bench_fashion200k_{code}", "fashion200k", code)
        leaked = {it["idx"] for it in idmap if it.get("leak")}
        qs_full = P.fashion200k_t2i(idmap, drop_leak=False)
        qids_f = [q["qid"] for q in qs_full]
        txts_v2 = [tr_v2[q["text_en"]] for q in qs_full]
        vecs_v2 = load_validated_entry(
            cache_root / code,
            "f200k_t2i_vi_v2",
            expected_code=code,
            expected_checkpoint_hash=man["checkpoint_hash"],
            expected_qids=qids_f,
            expected_texts=txts_v2,
            expected_lang="vi_v2",
        )
        en_to_row = {q["text_en"]: idx for idx, q in enumerate(qs_full)}

        # full
        ranked_full = E.search(hn, vecs_v2, 50, None, set())
        m_v2 = E.metrics_for(ranked_full, [q["relevant"] for q in qs_full], ks=(1, 5, 10, 50))
        E.save_perq(f"fashion200k__t2i__{code}__vi_v2__full", qids_f, m_v2, ranked_full, perq_dir=perq_dir)
        per_code_v2_full[code] = m_v2

        # dedup
        qs_dd = P.fashion200k_t2i(idmap, drop_leak=True)
        rows_dd = [en_to_row[q["text_en"]] for q in qs_dd]
        ranked_dd = E.search(hn, vecs_v2[rows_dd], 50, None, leaked)
        m_dd = E.metrics_for(ranked_dd, [q["relevant"] for q in qs_dd], ks=(1, 5, 10, 50))
        E.save_perq(f"fashion200k__t2i__{code}__vi_v2__dedup", [q["qid"] for q in qs_dd], m_dd, ranked_dd, perq_dir=perq_dir)

        # So sánh với v1 đã lưu
        z_v1 = _load_npz(perq_dir / f"fashion200k__t2i__{code}__vi__full.npz")
        assert np.array_equal(z_v1["qids"], np.array(qids_f))

        def _sub_stats(mask: np.ndarray | None) -> dict:
            if mask is None:
                a_r10, b_r10 = z_v1["r_at_10"], m_v2["r@10"]
                a_ap, b_ap = z_v1["ap_at_10"], m_v2["ap@10"]
                a_r1, b_r1 = z_v1["r_at_1"], m_v2["r@1"]
                a_r5, b_r5 = z_v1["r_at_5"], m_v2["r@5"]
                a_r50, b_r50 = z_v1["r_at_50"], m_v2["r@50"]
            else:
                a_r10, b_r10 = z_v1["r_at_10"][mask], m_v2["r@10"][mask]
                a_ap, b_ap = z_v1["ap_at_10"][mask], m_v2["ap@10"][mask]
                a_r1, b_r1 = z_v1["r_at_1"][mask], m_v2["r@1"][mask]
                a_r5, b_r5 = z_v1["r_at_5"][mask], m_v2["r@5"][mask]
                a_r50, b_r50 = z_v1["r_at_50"][mask], m_v2["r@50"][mask]
            ci_r10 = bootstrap_ci_diff(a_r10, b_r10, n_resamples=1000, seed=42)
            ci_ap = bootstrap_ci_diff(a_ap, b_ap, n_resamples=1000, seed=42)
            return {
                "n": int(len(a_r10)),
                "v1": {"r@1": round(float(a_r1.mean()), 4), "r@5": round(float(a_r5.mean()), 4),
                       "r@10": round(float(a_r10.mean()), 4), "r@50": round(float(a_r50.mean()), 4),
                       "ap@10": round(float(a_ap.mean()), 4)},
                "v2": {"r@1": round(float(b_r1.mean()), 4), "r@5": round(float(b_r5.mean()), 4),
                       "r@10": round(float(b_r10.mean()), 4), "r@50": round(float(b_r50.mean()), 4),
                       "ap@10": round(float(b_ap.mean()), 4)},
                "delta_r@10": {k: round(v, 4) for k, v in ci_r10.items()} | {"significant": ci_r10["ci_low"] > 0 or ci_r10["ci_high"] < 0},
                "delta_ap@10": {k: round(v, 4) for k, v in ci_ap.items()} | {"significant": ci_ap["ci_low"] > 0 or ci_ap["ci_high"] < 0},
            }

        out["by_code"][code] = {
            "all_full": _sub_stats(None),
            "all_dedup_v2": E.summarize(m_dd),
            "changed_2597": _sub_stats(changed_mask),
            "top_dau_872": _sub_stats(top_dau_mask),
            "top_nodau_213": _sub_stats(top_nodau_mask),
        }
        s = out["by_code"][code]["all_full"]
        td = out["by_code"][code]["top_dau_872"]
        print(
            f"{code} ALL: R@10 {s['v1']['r@10']:.4f} -> {s['v2']['r@10']:.4f} "
            f"(Δ {s['delta_r@10']['diff_b_minus_a']:+.4f} [{s['delta_r@10']['ci_low']:+.4f}, {s['delta_r@10']['ci_high']:+.4f}]) | "
            f"mAP@10 {s['v1']['ap@10']:.4f} -> {s['v2']['ap@10']:.4f} | "
            f"top->dau(872): R@10 {td['v1']['r@10']:.4f} -> {td['v2']['r@10']:.4f}",
            flush=True,
        )

    if "B1" in per_code_v2_full:
        for a_code in ("B0", "B2"):
            if a_code not in per_code_v2_full:
                continue
            ci_r10 = bootstrap_ci_diff(per_code_v2_full[a_code]["r@10"], per_code_v2_full["B1"]["r@10"], n_resamples=1000, seed=42)
            ci_ap = bootstrap_ci_diff(per_code_v2_full[a_code]["ap@10"], per_code_v2_full["B1"]["ap@10"], n_resamples=1000, seed=42)
            out["bootstrap_v2_models"][f"f200k_t2i_vi_v2: B1 vs {a_code}"] = {
                "n_queries_paired": len(qs_ref),
                "r_at_10": {k: round(v, 4) for k, v in ci_r10.items()} | {"significant": ci_r10["ci_low"] > 0 or ci_r10["ci_high"] < 0},
                "ap_at_10": {k: round(v, 4) for k, v in ci_ap.items()} | {"significant": ci_ap["ci_low"] > 0 or ci_ap["ci_high"] < 0},
            }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
