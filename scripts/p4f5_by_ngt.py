"""
Pha 4.F.5 — Báo cáo theo nhóm số ảnh đúng (g: 1-5, 6-20, 21-100, >100) thuần CPU,
KHÔNG nạp mô hình, KHÔNG mã hóa lại, dùng trực tiếp vector cache và tệp per_query đã có:
  1. Bộ tự xây (tập test bộ crawl đầu tiên & bộ crawl mới; T2I và CIR sum cho B0–B3 Model thuần
     + Hệ thống cfg_v5_11 / cir_v1_08 từ per_query.csv đã lưu).
  2. Benchmark công khai (Fashion200K T2I EN/VI v2, Fashion200K I2I, FashionIQ CIR sum EN/VI)
     từ bench_perquery/*.npz đã có.
  3. Mốc tham chiếu ngẫu nhiên E[R@10_rand] = 1 - C(N - g, 10) / C(N, 10).
  4. Bootstrap 1.000 lần ghép cặp B1 vs B0 trong từng nhóm (đặc biệt 1-5 và 6-20).
  5. Kiểm chứng gộp có trọng số các nhóm khớp tuyệt đối tổng đã báo ở 4.F.2 / 4.F.4 / Pha 4.

Đầu ra:
  - reports/hoan_thien/data/own_bench_by_ngt.json
  - reports/hoan_thien/figures/bench_by_ngt_difficulty.png
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import p4f_eval_own_bench as EV  # noqa: E402
from src.eval.benchmarks import protocols as P  # noqa: E402
from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    bootstrap_ci_diff,
    is_item_relevant,
    load_gender_gt_policy,
)
from src.eval.own_bench import (  # noqa: E402
    NGT_BUCKETS,
    assign_ngt_bucket,
    random_recall_at_k,
)
from src.index.faiss_index import FaissHNSWIndex  # noqa: E402

DATA = ROOT / "reports" / "hoan_thien" / "data"
PERQ = DATA / "bench_perquery"
FIG = ROOT / "reports" / "hoan_thien" / "figures"
OUT_JSON = DATA / "own_bench_by_ngt.json"
OUT_PNG = FIG / "bench_by_ngt_difficulty.png"
CODES = ("B0", "B1", "B2", "B3")


def _load_system_per_query(csv_path: pathlib.Path, stream: str, config: str, ordered_ids: list[str]) -> dict[str, np.ndarray] | None:
    if not csv_path.is_file():
        return None
    found: dict[str, tuple[float, float]] = {}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["stream"] == stream and row["config"] == config:
                found[row["id"]] = (float(row["R@10"]), float(row["AP@10"]))
    if len(found) != len(ordered_ids):
        return None
    r10 = np.array([found[qid][0] for qid in ordered_ids], dtype=np.float32)
    ap10 = np.array([found[qid][1] for qid in ordered_ids], dtype=np.float32)
    return {"r@10": r10, "ap@10": ap10}


def _summarize_by_buckets(
    g_arr: np.ndarray,
    n_gallery_eff: int,
    per_code: dict[str, dict[str, np.ndarray]],
    sys_perq: dict[str, np.ndarray] | None = None,
    sys_label: str = "",
) -> dict:
    buckets_arr = np.array([assign_ngt_bucket(int(g)) for g in g_arr])
    rand_arr = np.array([random_recall_at_k(n_gallery_eff, int(g), k=10) for g in g_arr], dtype=np.float64)

    by_bucket: dict[str, dict] = {}
    for bk in NGT_BUCKETS:
        mask = buckets_arr == bk
        n_b = int(mask.sum())
        if n_b == 0:
            by_bucket[bk] = {"n": 0}
            continue
        gs = g_arr[mask]
        entry: dict = {
            "n": n_b,
            "pct": round(100.0 * n_b / len(g_arr), 2),
            "g_min": int(gs.min()),
            "g_p50": round(float(np.percentile(gs, 50)), 1),
            "g_mean": round(float(gs.mean()), 2),
            "g_max": int(gs.max()),
            "random_r@10": round(float(rand_arr[mask].mean()), 4),
            "models": {},
        }
        for c in CODES:
            m = per_code[c]
            entry["models"][c] = {
                "r@1": round(float(m["r@1"][mask].mean()), 4),
                "r@5": round(float(m["r@5"][mask].mean()), 4),
                "r@10": round(float(m["r@10"][mask].mean()), 4),
                "map@10": round(float(m["ap@10"][mask].mean()), 4),
            }
        if sys_perq is not None:
            entry["system"] = {
                "config": sys_label,
                "r@10": round(float(sys_perq["r@10"][mask].mean()), 4),
                "map@10": round(float(sys_perq["ap@10"][mask].mean()), 4),
            }
        # Bootstrap 1.000 lần ghép cặp B1 vs B0 trong từng nhóm
        ci_r10 = bootstrap_ci_diff(per_code["B0"]["r@10"][mask], per_code["B1"]["r@10"][mask], n_resamples=1000, seed=42)
        ci_ap = bootstrap_ci_diff(per_code["B0"]["ap@10"][mask], per_code["B1"]["ap@10"][mask], n_resamples=1000, seed=42)
        entry["bootstrap_B1_vs_B0"] = {
            "r@10": {k: round(float(v), 4) for k, v in ci_r10.items()},
            "map@10": {k: round(float(v), 4) for k, v in ci_ap.items()},
        }
        by_bucket[bk] = entry

    # Tổng hợp kiểm chứng (gộp có trọng số từ các nhóm)
    overall = {
        "n": int(len(g_arr)),
        "n_gallery_eff": int(n_gallery_eff),
        "g_min": int(g_arr.min()),
        "g_p50": round(float(np.percentile(g_arr, 50)), 1),
        "g_mean": round(float(g_arr.mean()), 2),
        "g_p95": round(float(np.percentile(g_arr, 95)), 1),
        "g_max": int(g_arr.max()),
        "random_r@10": round(float(rand_arr.mean()), 4),
        "models": {},
    }
    for c in CODES:
        m = per_code[c]
        overall["models"][c] = {
            "r@1": round(float(m["r@1"].mean()), 4),
            "r@5": round(float(m["r@5"].mean()), 4),
            "r@10": round(float(m["r@10"].mean()), 4),
            "map@10": round(float(m["ap@10"].mean()), 4),
        }
        # Kiểm chứng gộp từ các nhóm == tổng toàn tập
        w_r10 = sum(by_bucket[bk]["n"] * float(m["r@10"][buckets_arr == bk].mean()) for bk in NGT_BUCKETS if by_bucket[bk]["n"] > 0) / len(g_arr)
        assert abs(w_r10 - float(m["r@10"].mean())) < 1e-6
    if sys_perq is not None:
        overall["system"] = {
            "config": sys_label,
            "r@10": round(float(sys_perq["r@10"].mean()), 4),
            "map@10": round(float(sys_perq["ap@10"].mean()), 4),
        }
    return {"overall": overall, "by_bucket": by_bucket}


def _eval_own_dataset(ds_key: str, strict_cats: set[str], sys_csv: pathlib.Path) -> dict:
    spec = EV.DATASET_SPECS[ds_key]
    t2i_qs = json.load(open(spec["t2i_file"], encoding="utf-8"))["queries"]
    cir_ps = json.load(open(spec["cir_file"], encoding="utf-8"))["pairs"]
    ref_results = json.load(open(spec["out_res"], encoding="utf-8"))

    per_t2i: dict[str, dict[str, np.ndarray]] = {}
    per_cir: dict[str, dict[str, np.ndarray]] = {}
    id_map_ref = None

    for code in CODES:
        gdir = spec["galleries"][code]
        id_map = json.load(open(gdir / "id_map.json", encoding="utf-8"))
        if id_map_ref is None:
            id_map_ref = id_map
        embs = np.load(gdir / "image_embeddings.npy").astype(np.float32)
        hnsw = FaissHNSWIndex.load(gdir / "faiss_hnsw.bin", ef_search=128)
        t2i_vecs = np.load(spec["qcache"] / code / spec["t2i_npy"]).astype(np.float32)
        cir_vecs = np.load(spec["qcache"] / code / spec["cir_npy"]).astype(np.float32)
        per_t2i[code] = EV._score_t2i(t2i_vecs, hnsw, id_map, t2i_qs, strict_cats)
        per_cir[code] = EV._score_cir_sum(embs, cir_vecs, hnsw, id_map, cir_ps, strict_cats)

    n_gal = len(id_map_ref)
    g_t2i = np.array(
        [sum(is_item_relevant(q["spec"], m, "hybrid", strict_cats) for m in id_map_ref) for q in t2i_qs],
        dtype=np.int64,
    )
    g_cir = np.array(
        [
            sum(
                is_item_relevant(
                    {
                        "articleType": [p["target_attrs"]["articleType"]],
                        "gender": p["target_attrs"].get("gender"),
                        "baseColour": [p["target_attrs"]["baseColour"]] if p["target_attrs"].get("baseColour") else [],
                    },
                    m,
                    "hybrid",
                    strict_cats,
                )
                for m in id_map_ref
                if str(m["item_id"]) != str(p["ref_product_id"])
            )
            for p in cir_ps
        ],
        dtype=np.int64,
    )

    sys_t2i = _load_system_per_query(sys_csv, "t2i", "cfg_v5_11", [q["id"] for q in t2i_qs])
    sys_cir = _load_system_per_query(sys_csv, "cir", "cir_v1_08", [p["id"] for p in cir_ps])

    t2i_out = _summarize_by_buckets(g_t2i, n_gallery_eff=n_gal, per_code=per_t2i, sys_perq=sys_t2i, sys_label="cfg_v5_11")
    cir_out = _summarize_by_buckets(g_cir, n_gallery_eff=n_gal - 1, per_code=per_cir, sys_perq=sys_cir, sys_label="cir_v1_08")

    # Đối chiếu khớp tuyệt đối với 4.F.2 / 4.F.4
    for c in CODES:
        assert abs(t2i_out["overall"]["models"][c]["r@10"] - ref_results["by_code"][c]["t2i"]["all"]["r@10"]) < 1e-4
        assert abs(t2i_out["overall"]["models"][c]["map@10"] - ref_results["by_code"][c]["t2i"]["all"]["map@10"]) < 1e-4
        assert abs(cir_out["overall"]["models"][c]["r@10"] - ref_results["by_code"][c]["cir_sum"]["all"]["r@10"]) < 1e-4
        assert abs(cir_out["overall"]["models"][c]["map@10"] - ref_results["by_code"][c]["cir_sum"]["all"]["map@10"]) < 1e-4

    print(f"[OWN {ds_key}] verified exact match with 4.F.2/4.F.4!", flush=True)
    for tname, tout in (("t2i", t2i_out), ("cir_sum", cir_out)):
        print(f"  {tname:8s} overall: n={tout['overall']['n']} randR@10={tout['overall']['random_r@10']:.4f}", flush=True)
        for bk in NGT_BUCKETS:
            b = tout["by_bucket"][bk]
            if b["n"] == 0:
                print(f"    {bk:6s}: n=0", flush=True)
            else:
                b0r, b1r = b["models"]["B0"]["r@10"], b["models"]["B1"]["r@10"]
                ci = b["bootstrap_B1_vs_B0"]["r@10"]
                sys_s = f" | sys={b['system']['r@10']:.4f}" if "system" in b else ""
                print(
                    f"    {bk:6s}: n={b['n']:3d} mean_g={b['g_mean']:5.1f} rand={b['random_r@10']:.4f} | "
                    f"B0={b0r:.4f} B1={b1r:.4f} B2={b['models']['B2']['r@10']:.4f} B3={b['models']['B3']['r@10']:.4f}{sys_s} | "
                    f"Δ(B1-B0)={ci['diff_b_minus_a']:+.4f} [{ci['ci_low']:+.4f},{ci['ci_high']:+.4f}]",
                    flush=True,
                )
    return {"t2i": t2i_out, "cir_sum": cir_out}


def _load_npz(path: pathlib.Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {
            "r@1": z["r_at_1"],
            "r@5": z["r_at_5"],
            "r@10": z["r_at_10"],
            "ap@10": z["ap_at_10"],
        }


def _eval_public_benchmarks() -> dict:
    idmap_f200k = json.load(open(ROOT / "index" / "bench_fashion200k_B1" / "id_map.json", encoding="utf-8"))
    n_f200k = len(idmap_f200k)
    qs_t2i = P.fashion200k_t2i(idmap_f200k, drop_leak=False)
    qs_i2i = P.fashion200k_i2i(idmap_f200k, drop_leak=False)

    g_f200k_t2i = np.array([len(q["relevant"]) for q in qs_t2i], dtype=np.int64)
    g_f200k_i2i = np.array([len(q["relevant"]) for q in qs_i2i], dtype=np.int64)

    per_t2i_en = {c: _load_npz(PERQ / f"fashion200k__t2i__{c}__en__full.npz") for c in CODES}
    per_t2i_vi = {c: _load_npz(PERQ / f"fashion200k__t2i__{c}__vi_v2__full.npz") for c in CODES}
    per_i2i = {c: _load_npz(PERQ / f"fashion200k__i2i__{c}__img__full.npz") for c in CODES}

    out_t2i_en = _summarize_by_buckets(g_f200k_t2i, n_gallery_eff=n_f200k, per_code=per_t2i_en)
    out_t2i_vi = _summarize_by_buckets(g_f200k_t2i, n_gallery_eff=n_f200k, per_code=per_t2i_vi)
    out_i2i = _summarize_by_buckets(g_f200k_i2i, n_gallery_eff=n_f200k - 1, per_code=per_i2i)

    # Đối chiếu khớp tuyệt đối với bench_fashion200k_*.json & bench_f200k_vi_v2_comparison.json
    v2 = json.load(open(DATA / "bench_f200k_vi_v2_comparison.json", encoding="utf-8"))
    for c in CODES:
        fj = json.load(open(DATA / f"bench_fashion200k_{c}.json", encoding="utf-8"))
        assert abs(out_t2i_en["overall"]["models"][c]["r@10"] - fj["t2i__en__full"]["r@10"]) < 1e-4
        assert abs(out_t2i_vi["overall"]["models"][c]["r@10"] - v2["by_code"][c]["all_full"]["v2"]["r@10"]) < 1e-4
        assert abs(out_i2i["overall"]["models"][c]["r@10"] - fj["i2i__full"]["r@10"]) < 1e-4

    # FashionIQ CIR sum (g = 1 cho mọi cặp; báo theo 3 loại và TB không trọng số 3 loại)
    fiq_cat_n_gal = {}
    for cat in ("dress", "shirt", "toptee"):
        im = json.load(open(ROOT / "index" / "bench_fashioniq_B1" / cat / "id_map.json", encoding="utf-8"))
        fiq_cat_n_gal[cat] = len(im)
    fiq_rand_per_cat = {cat: random_recall_at_k(n_g - 1, 1, k=10) for cat, n_g in fiq_cat_n_gal.items()}
    fiq_rand_macro = round(float(np.mean(list(fiq_rand_per_cat.values()))), 4)

    fiq_summary = {}
    for lang in ("en", "vi"):
        models_macro = {}
        for c in CODES:
            qj = json.load(open(DATA / f"bench_fashioniq_{c}.json", encoding="utf-8"))
            d = qj[f"cir__sum__{lang}__bo_tham_chieu__full"]
            models_macro[c] = {
                "r@10": d["avg"]["r@10"],
                "r@50": d["avg"]["r@50"],
            }
        fiq_summary[f"cir_sum_{lang}"] = {
            "note": "Mọi cặp FashionIQ đều có đúng g = 1 ảnh đích duy nhất (100% nằm trong nhóm 1-5); R@10 là trung bình không trọng số 3 loại (dress/shirt/toptee), bản full, bỏ ảnh tham chiếu.",
            "n_pairs_total": 5669,
            "g_all_equal": 1,
            "gallery_sizes_by_cat": fiq_cat_n_gal,
            "random_r@10_by_cat": {cat: round(v, 4) for cat, v in fiq_rand_per_cat.items()},
            "random_r@10_macro_3cat": fiq_rand_macro,
            "models_macro_3cat": models_macro,
        }

    print("[PUBLIC] verified exact match with Phase 4 JSONs!", flush=True)
    for name, obj in (("f200k_t2i_en", out_t2i_en), ("f200k_t2i_vi_v2", out_t2i_vi), ("f200k_i2i", out_i2i)):
        print(f"  {name:16s} overall: n={obj['overall']['n']} rand={obj['overall']['random_r@10']:.4f}", flush=True)
        for bk in NGT_BUCKETS:
            b = obj["by_bucket"][bk]
            if b["n"] > 0:
                print(
                    f"    {bk:6s}: n={b['n']:5d} mean_g={b['g_mean']:5.1f} rand={b['random_r@10']:.4f} | "
                    f"B0={b['models']['B0']['r@10']:.4f} B1={b['models']['B1']['r@10']:.4f}",
                    flush=True,
                )
    print(f"  fashioniq_cir   : n=5669 g=1 (100% in 1-5) rand_macro={fiq_rand_macro:.4f}", flush=True)

    return {
        "fashion200k_t2i_en": out_t2i_en,
        "fashion200k_t2i_vi_v2": out_t2i_vi,
        "fashion200k_i2i": out_i2i,
        "fashioniq": fiq_summary,
    }


def _plot_by_ngt(res: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

    # Panel 1: Bộ tự xây (T2I) theo 4 nhóm g — B0 vs B1 vs Mốc ngẫu nhiên
    ax = axes[0]
    x = np.arange(len(NGT_BUCKETS))
    v2_t = res["own"]["crawl_v2_test"]["t2i"]["by_bucket"]
    v3_t = res["own"]["crawl_v3"]["t2i"]["by_bucket"]

    ax.plot(x, [v2_t[b]["models"]["B0"]["r@10"] for b in NGT_BUCKETS], "--o", color="#4C78A8", label="Crawl đầu — B0 (SigLIP2 gốc)")
    ax.plot(x, [v2_t[b]["models"]["B1"]["r@10"] for b in NGT_BUCKETS], "-o", color="#1f77b4", linewidth=2.0, label="Crawl đầu — B1 (SigLIP2 FT)")
    ax.plot(x, [v3_t[b]["models"]["B0"]["r@10"] for b in NGT_BUCKETS], "--s", color="#98DF8A", label="Crawl mới — B0 (SigLIP2 gốc)")
    ax.plot(x, [v3_t[b]["models"]["B1"]["r@10"] for b in NGT_BUCKETS], "-s", color="#2CA02C", linewidth=2.0, label="Crawl mới — B1 (SigLIP2 FT)")
    ax.plot(x, [v2_t[b]["random_r@10"] for b in NGT_BUCKETS], ":^", color="#666666", label="Ngẫu nhiên E[R@10] (Crawl đầu)")
    ax.plot(x, [v3_t[b]["random_r@10"] for b in NGT_BUCKETS], ":v", color="#d62728", label="Ngẫu nhiên E[R@10] (Crawl mới)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(c1:{v2_t[b]['n']} / c2:{v3_t[b]['n']})" for b in NGT_BUCKETS], fontsize=8.8)
    ax.set_xlabel("Nhóm số ảnh đúng g mỗi truy vấn (n crawl đầu / crawl mới)")
    ax.set_ylabel("Recall@10")
    ax.set_ylim(0, 1.05)
    ax.set_title("Bộ tự xây T2I: R@10 (B0, B1) và mốc ngẫu nhiên theo nhóm g")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="lower right")

    # Panel 2: Đối chiếu cùng độ khó ở nhóm khó nhất g = 1-5 (Công khai vs Tự xây)
    ax = axes[1]
    pub = res["public"]
    groups = [
        ("F200K T2I\nEN (1-5)", pub["fashion200k_t2i_en"]["by_bucket"]["1-5"]["models"]["B0"]["r@10"],
         pub["fashion200k_t2i_en"]["by_bucket"]["1-5"]["models"]["B1"]["r@10"],
         pub["fashion200k_t2i_en"]["by_bucket"]["1-5"]["random_r@10"]),
        ("F200K T2I\nVI v2 (1-5)", pub["fashion200k_t2i_vi_v2"]["by_bucket"]["1-5"]["models"]["B0"]["r@10"],
         pub["fashion200k_t2i_vi_v2"]["by_bucket"]["1-5"]["models"]["B1"]["r@10"],
         pub["fashion200k_t2i_vi_v2"]["by_bucket"]["1-5"]["random_r@10"]),
        ("FIQ CIR\nVI (g=1)", pub["fashioniq"]["cir_sum_vi"]["models_macro_3cat"]["B0"]["r@10"],
         pub["fashioniq"]["cir_sum_vi"]["models_macro_3cat"]["B1"]["r@10"],
         pub["fashioniq"]["cir_sum_vi"]["random_r@10_macro_3cat"]),
        ("Crawl đầu\nT2I (1-5)", v2_t["1-5"]["models"]["B0"]["r@10"], v2_t["1-5"]["models"]["B1"]["r@10"], v2_t["1-5"]["random_r@10"]),
        ("Crawl mới\nT2I (1-5)", v3_t["1-5"]["models"]["B0"]["r@10"], v3_t["1-5"]["models"]["B1"]["r@10"], v3_t["1-5"]["random_r@10"]),
        ("Crawl đầu\nCIR (1-5)", res["own"]["crawl_v2_test"]["cir_sum"]["by_bucket"]["1-5"]["models"]["B0"]["r@10"],
         res["own"]["crawl_v2_test"]["cir_sum"]["by_bucket"]["1-5"]["models"]["B1"]["r@10"],
         res["own"]["crawl_v2_test"]["cir_sum"]["by_bucket"]["1-5"]["random_r@10"]),
        ("Crawl mới\nCIR (1-5)", res["own"]["crawl_v3"]["cir_sum"]["by_bucket"]["1-5"]["models"]["B0"]["r@10"],
         res["own"]["crawl_v3"]["cir_sum"]["by_bucket"]["1-5"]["models"]["B1"]["r@10"],
         res["own"]["crawl_v3"]["cir_sum"]["by_bucket"]["1-5"]["random_r@10"]),
    ]
    xg = np.arange(len(groups))
    w = 0.27
    b0s = [g[1] for g in groups]
    b1s = [g[2] for g in groups]
    rds = [g[3] for g in groups]
    r0 = ax.bar(xg - w, b0s, w, label="B0 (SigLIP2 gốc)", color="#4C78A8")
    r1 = ax.bar(xg, b1s, w, label="B1 (SigLIP2 FT)", color="#2CA02C")
    rr = ax.bar(xg + w, rds, w, label="Ngẫu nhiên E[R@10]", color="#BAB0AC")
    for bars in (r0, r1):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.axvline(2.5, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(xg)
    ax.set_xticklabels([g[0] for g in groups], fontsize=8.2)
    ax.set_ylabel("Recall@10 (Model thuần)")
    ax.set_ylim(0, 1.04)
    ax.set_title("Đối chiếu cùng độ khó tại nhóm g = 1–5 (Công khai vs Tự xây)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.2, loc="upper left")

    fig.suptitle("Pha 4.F.5 — Phân tích theo nhóm số ảnh đúng g và mốc tham chiếu ngẫu nhiên", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"Saved figure -> {OUT_PNG}")


def main() -> None:
    policy = load_gender_gt_policy(ROOT / "eval" / "gender_gt_policy.json")
    strict_cats = set(policy["policies"]["hybrid"].get("strict_categories", []))

    own_out = {
        "crawl_v2_test": _eval_own_dataset(
            "crawl_v2_test", strict_cats, ROOT / "reports" / "crawl_v2_test_eval" / "siglip2_app" / "per_query.csv"
        ),
        "crawl_v3": _eval_own_dataset(
            "crawl_v3", strict_cats, ROOT / "reports" / "crawl_v3_eval" / "siglip2" / "per_query.csv"
        ),
    }
    pub_out = _eval_public_benchmarks()

    out = {
        "note": "Pha 4.F.5 — Báo cáo theo nhóm cố định số ảnh đúng g ∈ {1-5, 6-20, 21-100, >100}, kèm mốc ngẫu nhiên E[R@10_rand] = 1 - C(N-g,10)/C(N,10) và bootstrap 1.000 lần ghép cặp B1 vs B0. Chạy thuần CPU từ vector/per_query sẵn có.",
        "buckets_fixed": list(NGT_BUCKETS),
        "random_formula": "E[R@10_rand | N, g] = 1 - C(N - g, 10) / C(N, 10)",
        "own": own_out,
        "public": pub_out,
        "commit": get_git_head(ROOT),
        "seed": 42,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    _plot_by_ngt(out)
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
