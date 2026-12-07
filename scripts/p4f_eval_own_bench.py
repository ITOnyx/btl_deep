"""
Pha 4.F.2 — Đánh giá thuần CPU cho B0–B3 (Model thuần) trên tập TEST bộ crawl đầu tiên (6.926 ảnh):
  - Text→Ảnh: 250 truy vấn (eval/crawl_v2_test_t2i_queries.json) -> R@1, R@5, R@10, mAP@10 + phân tầng
  - CIR: 120 cặp (eval/crawl_v2_test_cir_pairs.json), Model thuần cách ghép `sum` (L2(v_img + v_txt),
    cùng định nghĩa đã dùng trên FashionIQ ở Pha 4), loại chính ảnh tham chiếu khỏi top-K
  - Ảnh→Ảnh: không áp dụng (không có bộ truy vấn I2I định nghĩa sẵn trong repo)
  - KHÔNG chạy bộ crawl mới cho B0/B3 (chỉ trích số đã có của B1/B2 ở bảng tổng hợp 4.F.3).

Hash Guard (Luật 6): đối chiếu checkpoint_hash giữa manifest gallery và manifest query cache.
Bootstrap 1.000 lần ghép cặp (seed=42): B1 vs B0, B2 vs B3, B1 vs B2.

Đầu ra:
  - reports/hoan_thien/data/own_bench_results.json
  - reports/hoan_thien/data/own_bench_bootstrap.json
  - reports/hoan_thien/figures/bench_own_vs_public.png
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    bootstrap_ci_diff,
    compute_average_precision,
    is_item_relevant,
    load_gender_gt_policy,
)
from src.eval.own_bench import compose_sum_l2, verify_eval_sha256_manifest  # noqa: E402
from src.index.faiss_index import FaissHNSWIndex  # noqa: E402

DATA = ROOT / "reports" / "hoan_thien" / "data"
FIG = ROOT / "reports" / "hoan_thien" / "figures"
OUT_PNG = FIG / "bench_own_vs_public.png"

DATASET_SPECS = {
    "crawl_v2_test": {
        "title": "crawl_v2_test (bộ crawl đầu tiên — tập test 6.926 ảnh)",
        "note": "Đánh giá Model thuần B0–B3 trên tập test bộ crawl đầu tiên (250 T2I + 120 CIR sum). Ảnh→Ảnh: không áp dụng.",
        "t2i_file": ROOT / "eval" / "crawl_v2_test_t2i_queries.json",
        "cir_file": ROOT / "eval" / "crawl_v2_test_cir_pairs.json",
        "sha_file": ROOT / "eval" / "crawl_v2_test_eval_set.sha256",
        "qcache": ROOT / "index" / "bench_own_query_cache",
        "t2i_npy": "t2i_250.npy",
        "cir_npy": "cir_mod_120.npy",
        "out_res": DATA / "own_bench_results.json",
        "out_boot": DATA / "own_bench_bootstrap.json",
        "galleries": {
            "B0": ROOT / "index" / "bench_own_crawl_v2_test_B0",
            "B1": ROOT / "index" / "crawl_v2_test_gallery",
            "B2": ROOT / "index" / "_backup_vit2" / "crawl_v2_test_gallery",
            "B3": ROOT / "index" / "bench_own_crawl_v2_test_B3",
        },
        "saved_summary": {
            "B1": ROOT / "reports" / "crawl_v2_test_eval" / "siglip2_app" / "summary.json",
            "B2": ROOT / "reports" / "crawl_v2_test_eval" / "vit2_app" / "summary.json",
        },
    },
    "crawl_v3": {
        "title": "crawl_v3 (bộ crawl mới — 3.587 ảnh, chạy một lần có duyệt ngày 05/12/2026)",
        "note": "Đánh giá Model thuần B0–B3 trên bộ crawl mới (209 T2I + 120 CIR sum) — chạy một lần, có duyệt ngày 05/12/2026. Ảnh→Ảnh: không áp dụng.",
        "t2i_file": ROOT / "eval" / "crawl_v3_t2i_queries.json",
        "cir_file": ROOT / "eval" / "crawl_v3_cir_pairs.json",
        "sha_file": ROOT / "eval" / "crawl_v3_eval_set.sha256",
        "qcache": ROOT / "index" / "bench_own_query_cache_crawl_v3",
        "t2i_npy": "t2i_209.npy",
        "cir_npy": "cir_mod_120.npy",
        "out_res": DATA / "own_bench_crawl_v3_results.json",
        "out_boot": DATA / "own_bench_crawl_v3_bootstrap.json",
        "galleries": {
            "B0": ROOT / "index" / "bench_own_crawl_v3_B0",
            "B1": ROOT / "index" / "crawl_v3_gallery",
            "B2": ROOT / "index" / "_backup_vit2" / "crawl_v3_gallery",
            "B3": ROOT / "index" / "bench_own_crawl_v3_B3",
        },
        "saved_summary": {
            "B1": ROOT / "reports" / "crawl_v3_eval" / "siglip2" / "summary.json",
            "B2": ROOT / "reports" / "crawl_v3_eval" / "summary.json",
        },
    },
}
EXPECTED_CKPT = {
    "B0": "base_zero_shot:google/siglip2-so400m-patch16-256",
    "B1": "2a67b15f4f0d8288de652247dbc5da731ef27a33e4d7c859fa584a772183bb5a",
    "B2": "5ceac0189763ea383f4abbb7d47aacdb4232dc61941b9e91f16439039cd22111",
    "B3": "base_zero_shot:google/siglip-so400m-patch14-224",
    "B4": "4d2dd9a8d66d438e424cce03db6a228710800dc1a4c79b67899d8f1d75cdc11e",
}
LABELS = {
    "B0": "SigLIP2 gốc (zero-shot)",
    "B1": "SigLIP2 fine-tune",
    "B2": "SigLIP fine-tune",
    "B3": "SigLIP gốc (zero-shot)",
    "B4": "SigLIP2 fine-tune (10 epoch)",
}
K = 10


def _hash_texts(texts: list[str]) -> str:
    return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()


def _agg_metrics(per_q: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict:
    if mask is None:
        r1, r5, r10, ap10 = per_q["r@1"], per_q["r@5"], per_q["r@10"], per_q["ap@10"]
    else:
        r1, r5, r10, ap10 = per_q["r@1"][mask], per_q["r@5"][mask], per_q["r@10"][mask], per_q["ap@10"][mask]
    return {
        "n": int(len(r10)),
        "r@1": round(float(r1.mean()), 4),
        "r@5": round(float(r5.mean()), 4),
        "r@10": round(float(r10.mean()), 4),
        "map@10": round(float(ap10.mean()), 4),
    }


def _score_t2i(
    vecs: np.ndarray,
    hnsw: FaissHNSWIndex,
    id_map: list[dict],
    queries: list[dict],
    strict_cats: set[str],
) -> dict[str, np.ndarray]:
    _, idxs = hnsw.search(vecs.astype(np.float32), top_k=K)
    n = len(queries)
    r1 = np.zeros(n, dtype=np.float32)
    r5 = np.zeros(n, dtype=np.float32)
    r10 = np.zeros(n, dtype=np.float32)
    ap10 = np.zeros(n, dtype=np.float32)
    for i, q in enumerate(queries):
        spec = q["spec"]
        top_items = [id_map[int(j)] for j in idxs[i] if 0 <= int(j) < len(id_map)][:K]
        rel = [int(is_item_relevant(spec, it, "hybrid", strict_cats)) for it in top_items]
        tot = sum(is_item_relevant(spec, m, "hybrid", strict_cats) for m in id_map)
        r1[i] = float(any(rel[:1]))
        r5[i] = float(any(rel[:5]))
        r10[i] = float(any(rel[:10]))
        ap10[i] = float(compute_average_precision(rel, total_relevant=min(tot, K))) if tot else 0.0
    return {"r@1": r1, "r@5": r5, "r@10": r10, "ap@10": ap10}


def _score_cir_sum(
    embs: np.ndarray,
    mod_vecs: np.ndarray,
    hnsw: FaissHNSWIndex,
    id_map: list[dict],
    pairs: list[dict],
    strict_cats: set[str],
) -> dict[str, np.ndarray]:
    id_to_idx = {str(it["item_id"]): idx for idx, it in enumerate(id_map)}
    ref_idxs = [id_to_idx[str(p["ref_product_id"])] for p in pairs]
    ref_vecs = embs[ref_idxs]
    comp_vecs = compose_sum_l2(ref_vecs, mod_vecs)
    _, idxs = hnsw.search(comp_vecs, top_k=K + 5)

    n = len(pairs)
    r1 = np.zeros(n, dtype=np.float32)
    r5 = np.zeros(n, dtype=np.float32)
    r10 = np.zeros(n, dtype=np.float32)
    ap10 = np.zeros(n, dtype=np.float32)
    for i, p in enumerate(pairs):
        ref_id = str(p["ref_product_id"])
        ta = p["target_attrs"]
        spec = {
            "articleType": [ta["articleType"]],
            "gender": ta.get("gender"),
            "baseColour": [ta["baseColour"]] if ta.get("baseColour") else [],
        }
        top_items = [
            id_map[int(j)]
            for j in idxs[i]
            if 0 <= int(j) < len(id_map) and str(id_map[int(j)]["item_id"]) != ref_id
        ][:K]
        rel = [int(is_item_relevant(spec, it, "hybrid", strict_cats)) for it in top_items]
        tot = sum(
            is_item_relevant(spec, m, "hybrid", strict_cats)
            for m in id_map
            if str(m["item_id"]) != ref_id
        )
        r1[i] = float(any(rel[:1]))
        r5[i] = float(any(rel[:5]))
        r10[i] = float(any(rel[:10]))
        ap10[i] = float(compute_average_precision(rel, total_relevant=min(tot, K))) if tot else 0.0
    return {"r@1": r1, "r@5": r5, "r@10": r10, "ap@10": ap10}


def _plot_public_vs_own() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    codes = ["B0", "B1", "B2", "B3"]
    labels = ["B0 (SigLIP2 gốc)", "B1 (SigLIP2 FT)", "B2 (SigLIP FT)", "B3 (SigLIP gốc)"]
    colors = ["#4C78A8", "#2CA02C", "#F58518", "#9ECAE1"]

    f200k = {c: json.load(open(DATA / f"bench_fashion200k_{c}.json", encoding="utf-8")) for c in codes}
    fiq = {c: json.load(open(DATA / f"bench_fashioniq_{c}.json", encoding="utf-8")) for c in codes}
    v2 = json.load(open(DATA / "bench_f200k_vi_v2_comparison.json", encoding="utf-8"))
    own_v2 = json.load(open(DATA / "own_bench_results.json", encoding="utf-8"))

    tasks = [
        ("Công khai\nF200K T2I EN", [f200k[c]["t2i__en__full"]["r@10"] for c in codes]),
        ("Công khai\nF200K T2I VI v2", [v2["by_code"][c]["all_full"]["v2"]["r@10"] for c in codes]),
        ("Công khai\nFIQ CIR EN", [fiq[c]["cir__sum__en__bo_tham_chieu__full"]["avg"]["r@10"] for c in codes]),
        ("Công khai\nFIQ CIR VI", [fiq[c]["cir__sum__vi__bo_tham_chieu__full"]["avg"]["r@10"] for c in codes]),
        ("Tự xây\nCrawl đầu T2I", [own_v2["by_code"][c]["t2i"]["all"]["r@10"] for c in codes]),
        ("Tự xây\nCrawl đầu CIR", [own_v2["by_code"][c]["cir_sum"]["all"]["r@10"] for c in codes]),
    ]
    v3_path = DATA / "own_bench_crawl_v3_results.json"
    if v3_path.exists():
        own_v3 = json.load(open(v3_path, encoding="utf-8"))
        tasks.append(("Tự xây\nCrawl mới T2I", [own_v3["by_code"][c]["t2i"]["all"]["r@10"] for c in codes]))
        tasks.append(("Tự xây\nCrawl mới CIR", [own_v3["by_code"][c]["cir_sum"]["all"]["r@10"] for c in codes]))

    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(15.0 if v3_path.exists() else 13.5, 5.5))
    x = np.arange(len(tasks))
    w = 0.19
    for idx, (lbl, col) in enumerate(zip(labels, colors)):
        ys = [t[1][idx] for t in tasks]
        bars = ax.bar(x + (idx - 1.5) * w, ys, w, label=lbl, color=col)
        for b, val in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.012, f"{val:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax.axvline(3.5, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in tasks], fontsize=8.8)
    ax.set_ylabel("Recall@10 (Model thuần)")
    ax.set_ylim(0, 1.04)
    ax.set_title("So sánh Model thuần B0–B3: Công khai vs Tự xây (bản full; FashionIQ: TB 3 loại, bỏ ảnh tham chiếu)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {OUT_PNG}")


def _resolve(p: pathlib.Path | None, default: pathlib.Path | None) -> pathlib.Path | None:
    if p is None:
        return default
    return p if p.is_absolute() else ROOT / p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="crawl_v2_test", choices=["crawl_v2_test", "crawl_v3"])
    ap.add_argument("--codes", nargs="+", default=["B0", "B1", "B2", "B3"], choices=["B0", "B1", "B2", "B3", "B4"])
    ap.add_argument("--gallery-root", type=pathlib.Path, default=None,
                    help="Thư mục gốc chứa bench_own_<dataset>_<code> (ghi đè cho mã ngoài DATASET_SPECS)")
    ap.add_argument("--qcache-root", type=pathlib.Path, default=None,
                    help="Thư mục gốc chứa query cache <code>/ (mặc định: theo DATASET_SPECS)")
    ap.add_argument("--out-res", type=pathlib.Path, default=None)
    ap.add_argument("--out-boot", type=pathlib.Path, default=None)
    ap.add_argument("--perq-dir", type=pathlib.Path, default=None,
                    help="Tùy chọn: lưu per-query .npz (t2i & cir_sum) vào thư mục này")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    spec = DATASET_SPECS[a.dataset]

    sha_res = verify_eval_sha256_manifest(spec["sha_file"], ROOT / "eval")
    if not all(r["matched"] for r in sha_res):
        raise SystemExit(f"LỆCH SHA-256 trong {spec['sha_file']}: {sha_res}")

    t2i_qs = json.load(open(spec["t2i_file"], encoding="utf-8"))["queries"]
    cir_ps = json.load(open(spec["cir_file"], encoding="utf-8"))["pairs"]
    policy = load_gender_gt_policy(ROOT / "eval" / "gender_gt_policy.json")
    strict_cats = set(policy["policies"]["hybrid"].get("strict_categories", []))

    t2i_hash = _hash_texts([q["query"] for q in t2i_qs])
    cir_hash = _hash_texts([p["modifier_vi"] for p in cir_ps])

    # Đối chiếu thứ tự id_map với gallery chuẩn của B1 nếu có
    ref_ids = None
    b1_idmap_path = spec["galleries"]["B1"] / "id_map.json"
    if b1_idmap_path.exists():
        ref_ids = [str(it["item_id"]) for it in json.load(open(b1_idmap_path, encoding="utf-8"))]

    per_t2i: dict[str, dict[str, np.ndarray]] = {}
    per_cir: dict[str, dict[str, np.ndarray]] = {}
    by_code: dict[str, dict] = {}
    qcache = _resolve(a.qcache_root, spec["qcache"])
    gallery_root = _resolve(a.gallery_root, None)
    perq_dir = _resolve(a.perq_dir, None)
    out_res = _resolve(a.out_res, spec["out_res"])
    out_boot = _resolve(a.out_boot, spec["out_boot"])

    for code in a.codes:
        if gallery_root is not None and code not in spec["galleries"]:
            gdir = gallery_root / f"bench_own_{a.dataset}_{code}"
        elif gallery_root is not None and len(a.codes) == 1:
            gdir = gallery_root / f"bench_own_{a.dataset}_{code}"
        else:
            gdir = spec["galleries"][code]
        man_g = json.load(open(gdir / "manifest.json", encoding="utf-8"))
        man_q = json.load(open(qcache / code / "manifest.json", encoding="utf-8"))

        # Hash Guard (Luật 6)
        exp_h = EXPECTED_CKPT[code].lower()
        got_g = str(man_g.get("checkpoint_hash", "")).lower()
        got_q = str(man_q.get("checkpoint_hash", "")).lower()
        if got_g != exp_h or got_q != exp_h:
            raise RuntimeError(f"HASH GUARD LỆCH [{code}]: expected={exp_h}, gallery={got_g}, qcache={got_q}")
        if man_q["t2i"]["texts_sha256"] != t2i_hash or man_q["cir_mod"]["texts_sha256"] != cir_hash:
            raise RuntimeError(f"Lệch texts_sha256 trong query cache [{code}]")

        id_map = json.load(open(gdir / "id_map.json", encoding="utf-8"))
        ids_seq = [str(it["item_id"]) for it in id_map]
        if ref_ids is None:
            ref_ids = ids_seq
        elif ids_seq != ref_ids:
            raise RuntimeError(f"Thứ tự item_id của gallery [{code}] lệch so với gallery chuẩn!")

        embs = np.load(gdir / "image_embeddings.npy").astype(np.float32)
        hnsw = FaissHNSWIndex.load(gdir / "faiss_hnsw.bin", ef_search=128)
        t2i_vecs = np.load(qcache / code / spec["t2i_npy"]).astype(np.float32)
        cir_vecs = np.load(qcache / code / spec["cir_npy"]).astype(np.float32)

        m_t2i = _score_t2i(t2i_vecs, hnsw, id_map, t2i_qs, strict_cats)
        m_cir = _score_cir_sum(embs, cir_vecs, hnsw, id_map, cir_ps, strict_cats)
        per_t2i[code] = m_t2i
        per_cir[code] = m_cir

        if perq_dir is not None:
            perq_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                perq_dir / f"own__{a.dataset}__t2i__{code}.npz",
                qids=np.array([q["id"] for q in t2i_qs]),
                r_at_1=m_t2i["r@1"], r_at_5=m_t2i["r@5"], r_at_10=m_t2i["r@10"], ap_at_10=m_t2i["ap@10"],
            )
            np.savez_compressed(
                perq_dir / f"own__{a.dataset}__cir_sum__{code}.npz",
                qids=np.array([p["id"] for p in cir_ps]),
                r_at_1=m_cir["r@1"], r_at_5=m_cir["r@5"], r_at_10=m_cir["r@10"], ap_at_10=m_cir["ap@10"],
            )

        # Phân tầng T2I & CIR
        t2i_slices = {"all": _agg_metrics(m_t2i)}
        for kind in sorted({q["kind"] for q in t2i_qs}):
            mask = np.array([q["kind"] == kind for q in t2i_qs], dtype=bool)
            t2i_slices[f"kind:{kind}"] = _agg_metrics(m_t2i, mask)
        mask_acc = np.array([bool(q["has_diacritics"]) for q in t2i_qs], dtype=bool)
        t2i_slices["accented"] = _agg_metrics(m_t2i, mask_acc)
        t2i_slices["unaccented"] = _agg_metrics(m_t2i, ~mask_acc)

        cir_slices = {"all": _agg_metrics(m_cir)}
        for attr in sorted({p["changed_attr"] for p in cir_ps}):
            mask = np.array([p["changed_attr"] == attr for p in cir_ps], dtype=bool)
            cir_slices[f"attr:{attr}"] = _agg_metrics(m_cir, mask)

        by_code[code] = {
            "label": LABELS[code],
            "gallery_dir": str(gdir.relative_to(ROOT)),
            "checkpoint_hash": exp_h,
            "n_gallery": len(id_map),
            "t2i": t2i_slices,
            "cir_sum": cir_slices,
        }
        print(
            f"[{a.dataset} | {code}] T2I R@1={t2i_slices['all']['r@1']:.4f} R@5={t2i_slices['all']['r@5']:.4f} "
            f"R@10={t2i_slices['all']['r@10']:.4f} mAP@10={t2i_slices['all']['map@10']:.4f} | "
            f"CIR(sum) R@1={cir_slices['all']['r@1']:.4f} R@5={cir_slices['all']['r@5']:.4f} "
            f"R@10={cir_slices['all']['r@10']:.4f} mAP@10={cir_slices['all']['map@10']:.4f}",
            flush=True,
        )

    # Đối chiếu chéo B1 & B2 với kết quả đã lưu trước đó trong reports/
    crosscheck = {}
    for code, rpath in spec["saved_summary"].items():
        if code not in by_code:
            continue
        if rpath.exists():
            saved = json.load(open(rpath, encoding="utf-8"))["configs"]["t2i:model_only"]["all"]
            got = by_code[code]["t2i"]["all"]
            crosscheck[code] = {
                "saved_file": str(rpath.relative_to(ROOT)),
                "saved_r10": saved["r10"],
                "got_r10": got["r@10"],
                "saved_map10": saved["ap10"],
                "got_map10": got["map@10"],
                "r10_exact_match": abs(got["r@10"] - saved["r10"]) < 1e-4,
            }
            print(
                f"  [CROSSCHECK {code}] saved R@10={saved['r10']:.4f} vs got={got['r@10']:.4f} | "
                f"saved mAP@10={saved['ap10']:.4f} vs got={got['map@10']:.4f}",
                flush=True,
            )

    # Bootstrap 1.000 lần ghép cặp (seed=42): chỉ chạy cho các cặp có đủ cả 2 mã trong a.codes
    pairs_cmp = [(x, y) for (x, y) in [("B1", "B0"), ("B2", "B3"), ("B1", "B2")] if x in by_code and y in by_code]
    boot_out = {
        "dataset": a.dataset,
        "n_resamples": 1000,
        "seed": 42,
        "note": "Bootstrap ghép cặp mean(A) - mean(B), ký hiệu 'A_vs_B' = A trừ B (dương nghĩa là A cao hơn B).",
        "comparisons": {},
        "commit": get_git_head(ROOT),
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    for task_name, store in (("t2i", per_t2i), ("cir_sum", per_cir)):
        boot_out["comparisons"][task_name] = {}
        for a_code, b_code in pairs_cmp:
            key = f"{a_code}_vs_{b_code}"
            ci_r10 = bootstrap_ci_diff(store[b_code]["r@10"], store[a_code]["r@10"], n_resamples=1000, seed=42)
            ci_ap = bootstrap_ci_diff(store[b_code]["ap@10"], store[a_code]["ap@10"], n_resamples=1000, seed=42)
            boot_out["comparisons"][task_name][key] = {
                "r@10": {k: round(float(v), 4) for k, v in ci_r10.items()},
                "map@10": {k: round(float(v), 4) for k, v in ci_ap.items()},
            }
            print(
                f"  [BOOT {task_name:7s}] {a_code} - {b_code}: "
                f"ΔR@10={ci_r10['diff_b_minus_a']:+.4f} [{ci_r10['ci_low']:+.4f}, {ci_r10['ci_high']:+.4f}] | "
                f"ΔmAP@10={ci_ap['diff_b_minus_a']:+.4f} [{ci_ap['ci_low']:+.4f}, {ci_ap['ci_high']:+.4f}]",
                flush=True,
            )

    res_out = {
        "dataset": spec["title"],
        "dataset_key": a.dataset,
        "note": spec["note"],
        "eval_sha256_verified": True,
        "i2i": "không áp dụng",
        "crosscheck_saved_model_only": crosscheck,
        "by_code": by_code,
        "commit": get_git_head(ROOT),
        "seed": 42,
        "evaluated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    out_res.parent.mkdir(parents=True, exist_ok=True)
    out_res.write_text(json.dumps(res_out, ensure_ascii=False, indent=2), encoding="utf-8")
    if pairs_cmp:
        out_boot.parent.mkdir(parents=True, exist_ok=True)
        out_boot.write_text(json.dumps(boot_out, ensure_ascii=False, indent=2), encoding="utf-8")
    if not a.no_plot:
        _plot_public_vs_own()
    print(f"Saved -> {out_res}" + (f" & {out_boot}" if pairs_cmp else ""), flush=True)


if __name__ == "__main__":
    main()
