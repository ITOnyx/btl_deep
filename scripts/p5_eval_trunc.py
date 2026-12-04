"""
Pha 5.1 — Đánh giá thuần CPU từ vector cache (`index/p5_trunc_cache/`) cho thí nghiệm cắt nội dung
giữ nguyên độ dài đệm (pad):
  - B1 (SigLIP2, pad=64): N ∈ {8, 16, 24, 32, 48, 64}
      * Dev bộ crawl đầu tiên: model_only + cfg_v5_11 (trên index/crawl_v2_dev_gallery_siglip2)
      * Fashion200K tập con 2.000 câu (seed=42): EN + VI (v2) (trên index/bench_fashion200k_B1)
  - B2 (SigLIP, pad=128): N ∈ {16, 32, 64, 96, 128}
      * Dev bộ crawl đầu tiên: model_only (trên index/crawl_v2_dev_gallery)
      * Fashion200K tập con 2.000 câu (seed=42): EN + VI (v2) (trên index/bench_fashion200k_B2)

KHÔNG nạp mô hình, KHÔNG chạm GPU.
Kiểm chứng chéo bổ sung: đối chiếu điểm Fashion200K tại N=64 (B1) / N=128 (B2) với tệp `.npz` Pha 4.

Đầu ra:
  - reports/hoan_thien/data/p5_trunc_eval.json
  - reports/hoan_thien/figures/p5_trunc_curves.png
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import app.engine_service as engine_mod  # noqa: E402
import p4_eval_from_cache as E  # noqa: E402
from src.eval.benchmarks import protocols as P  # noqa: E402
from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    bootstrap_ci_diff,
    compute_average_precision,
    is_item_relevant,
    load_gender_gt_policy,
)
from src.index.faiss_index import FaissHNSWIndex  # noqa: E402
from src.serve.taxonomy import match_query_taxonomy  # noqa: E402

DATA = ROOT / "reports" / "hoan_thien" / "data"
PERQ = DATA / "bench_perquery"
FIG = ROOT / "reports" / "hoan_thien" / "figures"
CACHE = ROOT / "index" / "p5_trunc_cache"
OUT_JSON = DATA / "p5_trunc_eval.json"
OUT_PNG = FIG / "p5_trunc_curves.png"


def _score_crawl_dev_results(
    results_list: list[list[dict]],
    queries: list[dict],
    id_map: list[dict],
    strict_cats: set[str],
    k: int = 10,
) -> dict[str, np.ndarray]:
    n = len(queries)
    r1 = np.zeros(n, dtype=np.float32)
    r5 = np.zeros(n, dtype=np.float32)
    r10 = np.zeros(n, dtype=np.float32)
    ap10 = np.zeros(n, dtype=np.float32)
    for i, (res, q) in enumerate(zip(results_list, queries)):
        spec = q["spec"]
        rel = [int(is_item_relevant(spec, r, "hybrid", strict_cats)) for r in res[:k]]
        tot = sum(is_item_relevant(spec, m, "hybrid", strict_cats) for m in id_map)
        r1[i] = float(any(rel[:1]))
        r5[i] = float(any(rel[:5]))
        r10[i] = float(any(rel[:10]))
        ap10[i] = float(compute_average_precision(rel, total_relevant=min(tot, k))) if tot else 0.0
    return {"r@1": r1, "r@5": r5, "r@10": r10, "ap@10": ap10}


def _eval_crawl_dev_model_only(
    vecs: np.ndarray,
    hnsw: FaissHNSWIndex,
    id_map: list[dict],
    queries: list[dict],
    strict_cats: set[str],
    k: int = 10,
) -> dict[str, np.ndarray]:
    _, idxs = hnsw.search(vecs.astype(np.float32), top_k=k)
    results_list = [[id_map[int(j)] for j in row if 0 <= int(j) < len(id_map)] for row in idxs]
    return _score_crawl_dev_results(results_list, queries, id_map, strict_cats, k=k)


def _eval_crawl_dev_v11(
    vecs: np.ndarray,
    svc: engine_mod.AppSearchService,
    queries: list[dict],
    strict_cats: set[str],
    k: int = 10,
) -> dict[str, np.ndarray]:
    results_list = []
    for i, q in enumerate(queries):
        qtext = q["query"]
        parsed = svc.parser_v3.parse(qtext)
        tax_match = match_query_taxonomy(qtext, parsed)
        q_vec = vecs[i : i + 1].astype(np.float32)
        res = svc._execute_ranking_3tier(
            query_vec=q_vec,
            top_k=k,
            target_domain=tax_match["domain"],
            target_group=tax_match["group"],
            target_type=tax_match["articleType"],
            target_gender=parsed.get("gender"),
            target_color=parsed.get("baseColour", [None])[0] if parsed.get("baseColour") else None,
            domain_hard_filter=(tax_match["domain"] is not None),
            unrecognized_domain_warning=False,
            inject_type=True,
            gender_scale=3.0,
            avoid_colours=parsed.get("neg_baseColour"),
            avoid_genders=parsed.get("neg_gender"),
            visual_colour=False,
        )
        results_list.append(res)
    return _score_crawl_dev_results(results_list, queries, svc.id_map, strict_cats, k=k)


def _summarize_task(
    ns: list[int],
    pad_len: int,
    per_n: dict[int, dict[str, np.ndarray]],
) -> dict:
    full = per_n[pad_len]
    rows = {}
    n_min = pad_len
    for n in ns:
        m = per_n[n]
        row = {
            "r@1": round(float(m["r@1"].mean()), 4),
            "r@5": round(float(m["r@5"].mean()), 4),
            "r@10": round(float(m["r@10"].mean()), 4),
            "map@10": round(float(m["ap@10"].mean()), 4),
        }
        if n < pad_len:
            ci_r10 = bootstrap_ci_diff(full["r@10"], m["r@10"], n_resamples=1000, seed=42)
            ci_ap = bootstrap_ci_diff(full["ap@10"], m["ap@10"], n_resamples=1000, seed=42)
            row["delta_vs_full_r@10"] = {k: round(float(v), 4) for k, v in ci_r10.items()}
            row["delta_vs_full_map@10"] = {k: round(float(v), 4) for k, v in ci_ap.items()}
        rows[str(n)] = row

    # N_min: nhỏ nhất sao cho cả R@10 và mAP@10 không tụt quá 0,005 so với N=pad_len
    for n in ns:
        if n == pad_len:
            n_min = pad_len
            break
        dr10 = rows[str(n)]["delta_vs_full_r@10"]["diff_b_minus_a"]
        dap = rows[str(n)]["delta_vs_full_map@10"]["diff_b_minus_a"]
        if dr10 >= -0.005 and dap >= -0.005:
            n_min = n
            break

    return {
        "n_queries": int(len(full["r@10"])),
        "pad_length": pad_len,
        "n_min_drop_le_0_005": int(n_min),
        "by_n": rows,
    }


def _plot_curves(results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Subplot 1: B1 (SigLIP2)
    ax = axes[0]
    b1 = results["B1"]["tasks"]
    ns1 = results["B1"]["ns"]
    series_b1 = [
        ("crawl_v2_dev_model_only", "Dev crawl đầu (model_only) R@10", "r@10", "-o", "#1f77b4"),
        ("crawl_v2_dev_cfg_v5_11", "Dev crawl đầu (cfg_v5_11) R@10", "r@10", "-s", "#2ca02c"),
        ("f200k_sub2000_en", "Fashion200K EN (2k) R@10", "r@10", "--^", "#ff7f0e"),
        ("f200k_sub2000_vi_v2", "Fashion200K VI v2 (2k) R@10", "r@10", "--d", "#d62728"),
    ]
    for key, lbl, metric, style, color in series_b1:
        ys = [b1[key]["by_n"][str(n)][metric] for n in ns1]
        ax.plot(ns1, ys, style, label=lbl, color=color, linewidth=1.8, markersize=5)
    ax.axvline(64, color="gray", linestyle=":", linewidth=1.2)
    ax.set_xticks(ns1)
    ax.set_xlabel("Giới hạn nội dung N (đệm cố định 64 token)")
    ax.set_ylabel("Recall@10")
    ax.set_title("SigLIP2 (B1) — Ảnh hưởng cắt nội dung N")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    # Subplot 2: B2 (SigLIP)
    ax = axes[1]
    b2 = results["B2"]["tasks"]
    ns2 = results["B2"]["ns"]
    series_b2 = [
        ("crawl_v2_dev_model_only", "Dev crawl đầu (model_only) R@10", "r@10", "-o", "#1f77b4"),
        ("f200k_sub2000_en", "Fashion200K EN (2k) R@10", "r@10", "--^", "#ff7f0e"),
        ("f200k_sub2000_vi_v2", "Fashion200K VI v2 (2k) R@10", "r@10", "--d", "#d62728"),
    ]
    for key, lbl, metric, style, color in series_b2:
        ys = [b2[key]["by_n"][str(n)][metric] for n in ns2]
        ax.plot(ns2, ys, style, label=lbl, color=color, linewidth=1.8, markersize=5)
    ax.axvline(128, color="gray", linestyle=":", linewidth=1.2)
    ax.set_xticks(ns2)
    ax.set_xlabel("Giới hạn nội dung N (đệm cố định 128 token)")
    ax.set_ylabel("Recall@10")
    ax.set_title("SigLIP (B2) — Ảnh hưởng cắt nội dung N")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="center right")

    fig.suptitle("Thí nghiệm cắt nội dung văn bản giữ nguyên đệm (tập dev & Fashion200K 2.000 câu)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {OUT_PNG}")


def main() -> None:
    dev_queries = json.load(open(ROOT / "eval" / "crawl_v2_dev_t2i_queries.json", encoding="utf-8"))["queries"]
    policy = load_gender_gt_policy(ROOT / "eval" / "gender_gt_policy.json")
    strict_cats = set(policy["policies"]["hybrid"].get("strict_categories", []))

    # Tắt nạp mô hình GPU trong AppSearchService cho đánh giá thuần CPU từ vector đã mã hóa
    engine_mod._shared_model = lambda *args, **kwargs: (None, None)

    out = {
        "note": "Đánh giá cắt nội dung giữ nguyên pad_length trên tập dev bộ crawl đầu tiên và tập con 2.000 câu Fashion200K (seed=42). Không dùng tập test bộ crawl đầu tiên hay bộ crawl mới.",
        "seed": 42,
        "commit": get_git_head(ROOT),
        "evaluated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }

    for code in ("B1", "B2"):
        cdir = CACHE / code
        man = json.load(open(cdir / "manifest.json", encoding="utf-8"))
        pad_len = int(man["pad_length"])
        ns = [int(x) for x in man["ns"]]
        sub_idxs = man["f200k_sub2000_indices"]

        tasks: dict[str, dict] = {}
        p4_crosscheck: dict[str, dict] = {}

        # 1) crawl_v2_dev
        if code == "B1":
            svc = engine_mod.AppSearchService(
                index_dir="index/crawl_v2_dev_gallery_siglip2",
                config_path="config.yaml",
                device="cpu",
                use_fast_ranking=True,
            )
            per_mo = {}
            per_v11 = {}
            for n in ns:
                v_raw = np.load(cdir / f"crawl_v2_dev_raw__n{n}.npy")
                v_v11 = np.load(cdir / f"crawl_v2_dev_v11__n{n}.npy")
                per_mo[n] = _eval_crawl_dev_model_only(v_raw, svc.hnsw, svc.id_map, dev_queries, strict_cats)
                per_v11[n] = _eval_crawl_dev_v11(v_v11, svc, dev_queries, strict_cats)
            tasks["crawl_v2_dev_model_only"] = _summarize_task(ns, pad_len, per_mo)
            tasks["crawl_v2_dev_cfg_v5_11"] = _summarize_task(ns, pad_len, per_v11)
        else:
            dev_dir = ROOT / "index" / "crawl_v2_dev_gallery"
            id_map_b2 = json.load(open(dev_dir / "id_map.json", encoding="utf-8"))
            hnsw_b2 = FaissHNSWIndex.load(dev_dir / "faiss_hnsw.bin", ef_search=128)
            per_mo = {}
            for n in ns:
                v_raw = np.load(cdir / f"crawl_v2_dev_raw__n{n}.npy")
                per_mo[n] = _eval_crawl_dev_model_only(v_raw, hnsw_b2, id_map_b2, dev_queries, strict_cats)
            tasks["crawl_v2_dev_model_only"] = _summarize_task(ns, pad_len, per_mo)

        # 2) Fashion200K sub2000 (EN & VI v2)
        _, idmap_f, _, hn_f = E.load_index(ROOT / "index" / f"bench_fashion200k_{code}", "fashion200k", code)
        qs_full = P.fashion200k_t2i(idmap_f, drop_leak=False)
        sub_qs = [qs_full[i] for i in sub_idxs]
        rels = [q["relevant"] for q in sub_qs]

        for lang_tag, p4_tag in (("en", "en"), ("vi_v2", "vi_v2")):
            sname = f"f200k_sub2000_{lang_tag}"
            per_n = {}
            for n in ns:
                vecs = np.load(cdir / f"{sname}__n{n}.npy")
                ranked = E.search(hn_f, vecs, 50, None, set())
                per_n[n] = E.metrics_for(ranked, rels, ks=(1, 5, 10, 50))
            tasks[sname] = _summarize_task(ns, pad_len, per_n)

            # Đối chiếu chéo với Pha 4 (.npz) tại N == pad_len
            npz_path = PERQ / f"fashion200k__t2i__{code}__{p4_tag}__full.npz"
            if npz_path.exists():
                with np.load(npz_path) as z:
                    p4_r10 = z["r_at_10"][sub_idxs]
                    p4_ap10 = z["ap_at_10"][sub_idxs]
                diff_r10 = float(np.max(np.abs(per_n[pad_len]["r@10"] - p4_r10)))
                diff_ap10 = float(np.max(np.abs(per_n[pad_len]["ap@10"] - p4_ap10)))
                p4_crosscheck[sname] = {
                    "n_checked": pad_len,
                    "max_abs_diff_r10_vs_p4": round(diff_r10, 6),
                    "max_abs_diff_ap10_vs_p4": round(diff_ap10, 6),
                    "mean_r10_p5": round(float(per_n[pad_len]["r@10"].mean()), 4),
                    "mean_r10_p4": round(float(p4_r10.mean()), 4),
                }

        n_min_overall = max(t["n_min_drop_le_0_005"] for t in tasks.values())
        out[code] = {
            "pad_length": pad_len,
            "ns": ns,
            "n_min_recommended_overall": int(n_min_overall),
            "verifications_at_full_n": man["verifications_at_full_n"],
            "p4_crosscheck_at_full_n": p4_crosscheck,
            "tasks": tasks,
        }
        print(f"[{code}] N_min_overall={n_min_overall}", flush=True)
        for tk, tv in tasks.items():
            full_s = tv["by_n"][str(pad_len)]
            print(f"  {tk:26s} full(N={pad_len}): R@10={full_s['r@10']:.4f} mAP@10={full_s['map@10']:.4f} | N_min={tv['n_min_drop_le_0_005']}", flush=True)

    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_curves(out)
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
