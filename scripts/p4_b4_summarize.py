"""
Tổng hợp kết quả đánh giá B4 (SigLIP2 fine-tune 10 epoch) so với B0 và B1 ở mức Mô hình thuần:
  - Đọc kết quả B0, B1 đã lưu sẵn từ reports/hoan_thien/data/ (không tính lại số công khai;
    với bộ tự xây crawl_v2_test & crawl_v3, nạp per-query thuần CPU từ index/cache đã có để bootstrap
    ghép cặp và khẳng định khớp tuyệt đối < 1e-4 với own_bench_results.json / own_bench_crawl_v3_results.json).
  - Đọc kết quả & per-query của B4 từ reports/hoan_thien/b4_10ep/.
  - Tính bootstrap ghép cặp 1.000 lần (seed=42) cho B4−B1 và B4−B0 (CI 95%).
  - Tính phân nhóm theo số ảnh đúng g ∈ {1-5, 6-20, 21-100, >100} cho crawl_v2_test và crawl_v3.
  - Ghi toàn bộ số thô vào reports/hoan_thien/b4_10ep/b4_results.json và báo cáo ngắn gọn vào
    reports/hoan_thien/b4_10ep/SUMMARY.md.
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
PERQ_BASE = DATA / "bench_perquery"
B4_DIR = ROOT / "reports" / "hoan_thien" / "b4_10ep"
B4_PERQ = B4_DIR / "perquery"
CATS = ("dress", "shirt", "toptee")


def _load_npz_map(paths: list[pathlib.Path]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for p in paths:
        with np.load(p) as z:
            qids = z["qids"]
            keys = [k for k in z.files if k not in ("qids", "top10")]
            cols = {k: z[k] for k in keys}
        for j, q in enumerate(qids):
            out[str(q)] = {k: float(cols[k][j]) for k in keys}
    return out


def _boot_npz(paths_ref: list[pathlib.Path], paths_b4: list[pathlib.Path], metrics: list[str]) -> dict:
    A = _load_npz_map(paths_ref)
    B = _load_npz_map(paths_b4)
    q = sorted(set(A) & set(B))
    assert len(q) == len(A) == len(B), f"Số truy vấn không khớp: {len(A)} vs {len(B)} (giao {len(q)})"
    out: dict = {"n_queries_paired": len(q)}
    for m in metrics:
        ci = bootstrap_ci_diff([A[x][m] for x in q], [B[x][m] for x in q], n_resamples=1000, seed=42)
        out[m] = {k: round(float(v), 4) for k, v in ci.items()}
        out[m]["significant"] = bool(ci["ci_low"] > 0 or ci["ci_high"] < 0)
    return out


def _boot_arrays(arr_ref: np.ndarray, arr_b4: np.ndarray) -> dict:
    ci = bootstrap_ci_diff(arr_ref, arr_b4, n_resamples=1000, seed=42)
    return {k: round(float(v), 4) for k, v in ci.items()} | {
        "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0)
    }


def _fmt_num(x: float | None) -> str:
    return "—" if x is None else f"{x:.4f}"


def _fmt_ci(d: dict | None) -> str:
    if d is None:
        return "—"
    sig = "*" if d.get("significant") else ""
    return f"{d['diff_b_minus_a']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]{sig}"


def _fiq_macro(entry: dict) -> dict:
    pc = entry["per_category"]
    return {
        "r@10": round(float(np.mean([pc[c]["r@10"] for c in CATS])), 4),
        "r@50": round(float(np.mean([pc[c]["r@50"] for c in CATS])), 4),
        "ap@10": round(float(np.mean([pc[c]["ap@10"] for c in CATS])), 4),
        "n_queries": int(sum(pc[c]["n_queries"] for c in CATS)),
        "per_category": {
            c: {k: pc[c][k] for k in ("r@1", "r@10", "r@50", "ap@10", "n_queries")} for c in CATS
        },
    }


def _load_own_perq_ref(ds_key: str, strict_cats: set[str]) -> tuple[dict, dict, list[dict], list[dict], np.ndarray, np.ndarray, int]:
    """Đọc per-query B0 & B1 thuần CPU từ index/cache đã có, kiểm khớp tuyệt đối với JSON đã lưu."""
    spec = EV.DATASET_SPECS[ds_key]
    ref_json = json.load(open(spec["out_res"], encoding="utf-8"))
    t2i_qs = json.load(open(spec["t2i_file"], encoding="utf-8"))["queries"]
    cir_ps = json.load(open(spec["cir_file"], encoding="utf-8"))["pairs"]

    per_t2i: dict[str, dict[str, np.ndarray]] = {}
    per_cir: dict[str, dict[str, np.ndarray]] = {}
    id_map_ref = None
    for code in ("B0", "B1"):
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

        # Khẳng định khớp tuyệt đối với kết quả B0/B1 đã lưu
        assert abs(float(per_t2i[code]["r@10"].mean()) - ref_json["by_code"][code]["t2i"]["all"]["r@10"]) < 1e-4
        assert abs(float(per_t2i[code]["ap@10"].mean()) - ref_json["by_code"][code]["t2i"]["all"]["map@10"]) < 1e-4
        assert abs(float(per_cir[code]["r@10"].mean()) - ref_json["by_code"][code]["cir_sum"]["all"]["r@10"]) < 1e-4
        assert abs(float(per_cir[code]["ap@10"].mean()) - ref_json["by_code"][code]["cir_sum"]["all"]["map@10"]) < 1e-4

    # Nạp per-query B4 từ file .npz đã lưu trong reports/hoan_thien/b4_10ep/perquery/
    with np.load(B4_PERQ / f"own__{ds_key}__t2i__B4.npz") as z:
        per_t2i["B4"] = {"r@1": z["r_at_1"], "r@5": z["r_at_5"], "r@10": z["r_at_10"], "ap@10": z["ap_at_10"]}
    with np.load(B4_PERQ / f"own__{ds_key}__cir_sum__B4.npz") as z:
        per_cir["B4"] = {"r@1": z["r_at_1"], "r@5": z["r_at_5"], "r@10": z["r_at_10"], "ap@10": z["ap_at_10"]}

    assert id_map_ref is not None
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
    return per_t2i, per_cir, t2i_qs, cir_ps, g_t2i, g_cir, n_gal


def _own_slices_and_boot(per: dict[str, dict[str, np.ndarray]], masks: dict[str, np.ndarray]) -> dict:
    out = {}
    for sname, mask in masks.items():
        n = int(mask.sum())
        entry: dict = {"n": n, "models": {}, "bootstrap": {}}
        for c in ("B0", "B1", "B4"):
            entry["models"][c] = {
                "r@1": round(float(per[c]["r@1"][mask].mean()), 4),
                "r@5": round(float(per[c]["r@5"][mask].mean()), 4),
                "r@10": round(float(per[c]["r@10"][mask].mean()), 4),
                "map@10": round(float(per[c]["ap@10"][mask].mean()), 4),
            }
        for ref in ("B1", "B0"):
            entry["bootstrap"][f"B4_minus_{ref}"] = {
                "r@10": _boot_arrays(per[ref]["r@10"][mask], per["B4"]["r@10"][mask]),
                "map@10": _boot_arrays(per[ref]["ap@10"][mask], per["B4"]["ap@10"][mask]),
            }
        out[sname] = entry
    return out


def _own_by_ngt(per: dict[str, dict[str, np.ndarray]], g_arr: np.ndarray, n_gal_eff: int) -> dict:
    buckets_arr = np.array([assign_ngt_bucket(int(g)) for g in g_arr])
    rand_arr = np.array([random_recall_at_k(n_gal_eff, int(g), k=10) for g in g_arr], dtype=np.float64)
    out = {}
    for bk in NGT_BUCKETS:
        mask = buckets_arr == bk
        n_b = int(mask.sum())
        if n_b == 0:
            out[bk] = {"n": 0}
            continue
        gs = g_arr[mask]
        entry: dict = {
            "n": n_b,
            "g_mean": round(float(gs.mean()), 2),
            "random_r@10": round(float(rand_arr[mask].mean()), 4),
            "models": {},
            "bootstrap": {},
        }
        for c in ("B0", "B1", "B4"):
            entry["models"][c] = {
                "r@1": round(float(per[c]["r@1"][mask].mean()), 4),
                "r@5": round(float(per[c]["r@5"][mask].mean()), 4),
                "r@10": round(float(per[c]["r@10"][mask].mean()), 4),
                "map@10": round(float(per[c]["ap@10"][mask].mean()), 4),
            }
        for ref in ("B1", "B0"):
            entry["bootstrap"][f"B4_minus_{ref}"] = {
                "r@10": _boot_arrays(per[ref]["r@10"][mask], per["B4"]["r@10"][mask]),
                "map@10": _boot_arrays(per[ref]["ap@10"][mask], per["B4"]["ap@10"][mask]),
            }
        out[bk] = entry
    return out


def main() -> None:
    # 1. Nạp kết quả đã có của B0 & B1 và kết quả mới của B4
    f200k = {
        "B0": json.load(open(DATA / "bench_fashion200k_B0.json", encoding="utf-8")),
        "B1": json.load(open(DATA / "bench_fashion200k_B1.json", encoding="utf-8")),
        "B4": json.load(open(B4_DIR / "bench_fashion200k_B4.json", encoding="utf-8")),
    }
    f200k_v2_base = json.load(open(DATA / "bench_f200k_vi_v2_comparison.json", encoding="utf-8"))
    f200k_v2_b4 = json.load(open(B4_DIR / "bench_f200k_vi_v2_B4.json", encoding="utf-8"))
    fiq = {
        "B0": json.load(open(DATA / "bench_fashioniq_B0.json", encoding="utf-8")),
        "B1": json.load(open(DATA / "bench_fashioniq_B1.json", encoding="utf-8")),
        "B4": json.load(open(B4_DIR / "bench_fashioniq_B4.json", encoding="utf-8")),
    }
    own_v2_base = json.load(open(DATA / "own_bench_results.json", encoding="utf-8"))
    own_v3_base = json.load(open(DATA / "own_bench_crawl_v3_results.json", encoding="utf-8"))
    own_v2_b4 = json.load(open(B4_DIR / "own_bench_crawl_v2_test_B4.json", encoding="utf-8"))
    own_v3_b4 = json.load(open(B4_DIR / "own_bench_crawl_v3_B4.json", encoding="utf-8"))

    # 2. Bootstrap ghép cặp cho Fashion200K & FashionIQ (dùng .npz đã có của B0/B1 vs .npz mới của B4)
    pub_boot: dict = {}
    pub_boot["f200k_t2i_en"] = {
        f"B4_minus_{ref}": _boot_npz(
            [PERQ_BASE / f"fashion200k__t2i__{ref}__en__full.npz"],
            [B4_PERQ / "fashion200k__t2i__B4__en__full.npz"],
            ["r_at_10", "ap_at_10"],
        )
        for ref in ("B1", "B0")
    }
    pub_boot["f200k_t2i_vi_v2"] = {
        f"B4_minus_{ref}": _boot_npz(
            [PERQ_BASE / f"fashion200k__t2i__{ref}__vi_v2__full.npz"],
            [B4_PERQ / "fashion200k__t2i__B4__vi_v2__full.npz"],
            ["r_at_10", "ap_at_10"],
        )
        for ref in ("B1", "B0")
    }
    pub_boot["f200k_i2i"] = {
        f"B4_minus_{ref}": _boot_npz(
            [PERQ_BASE / f"fashion200k__i2i__{ref}__img__full.npz"],
            [B4_PERQ / "fashion200k__i2i__B4__img__full.npz"],
            ["r_at_10", "ap_at_10"],
        )
        for ref in ("B1", "B0")
    }
    for lang in ("en", "vi"):
        for gv in ("bo_tham_chieu", "clip4cir"):
            k = f"fiq_cir_sum_{lang}_{gv}"
            pub_boot[k] = {
                f"B4_minus_{ref}": _boot_npz(
                    [PERQ_BASE / f"fashioniq__{c}__{ref}__{lang}__sum__{gv}__full.npz" for c in CATS],
                    [B4_PERQ / f"fashioniq__{c}__B4__{lang}__sum__{gv}__full.npz" for c in CATS],
                    ["r_at_10", "r_at_50", "ap_at_10"],
                )
                for ref in ("B1", "B0")
            }

    # 3. Bộ tự xây (crawl_v2_test & crawl_v3): slices, by_ngt, bootstrap
    policy = load_gender_gt_policy(ROOT / "eval" / "gender_gt_policy.json")
    strict_cats = set(policy["policies"]["hybrid"].get("strict_categories", []))
    own_summary: dict = {}
    for ds_key in ("crawl_v2_test", "crawl_v3"):
        per_t2i, per_cir, t2i_qs, cir_ps, g_t2i, g_cir, n_gal = _load_own_perq_ref(ds_key, strict_cats)
        t2i_masks = {"all": np.ones(len(t2i_qs), dtype=bool)}
        for kind in sorted({q["kind"] for q in t2i_qs}):
            t2i_masks[f"kind:{kind}"] = np.array([q["kind"] == kind for q in t2i_qs], dtype=bool)
        acc = np.array([bool(q["has_diacritics"]) for q in t2i_qs], dtype=bool)
        t2i_masks["accented"] = acc
        t2i_masks["unaccented"] = ~acc

        cir_masks = {"all": np.ones(len(cir_ps), dtype=bool)}
        for attr in sorted({p["changed_attr"] for p in cir_ps}):
            cir_masks[f"attr:{attr}"] = np.array([p["changed_attr"] == attr for p in cir_ps], dtype=bool)

        own_summary[ds_key] = {
            "n_gallery": n_gal,
            "t2i": {
                "slices": _own_slices_and_boot(per_t2i, t2i_masks),
                "by_ngt": _own_by_ngt(per_t2i, g_t2i, n_gal),
            },
            "cir_sum": {
                "slices": _own_slices_and_boot(per_cir, cir_masks),
                "by_ngt": _own_by_ngt(per_cir, g_cir, n_gal - 1),
            },
        }

    # 4. Đóng gói dữ liệu thô b4_results.json
    fiq_summary = {}
    for lang in ("en", "vi"):
        for gv in ("bo_tham_chieu", "clip4cir"):
            fkey = f"cir__sum__{lang}__{gv}__full"
            fiq_summary[f"sum_{lang}_{gv}"] = {
                c: _fiq_macro(fiq[c][fkey]) for c in ("B0", "B1", "B4")
            }

    b4_raw = {
        "meta": {
            "code": "B4",
            "label": "SigLIP2 fine-tune (10 epoch)",
            "checkpoint": "data/checkpoints_siglip2_10ep/best_model.pt",
            "checkpoint_hash": "4d2dd9a8d66d438e424cce03db6a228710800dc1a4c79b67899d8f1d75cdc11e",
            "model_name": "google/siglip2-so400m-patch16-256",
            "max_text_length": 64,
            "text_lowercase": True,
            "seed": 42,
            "bootstrap_resamples": 1000,
            "commit": get_git_head(ROOT),
            "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "crawl_v3_permission_note": "Người dùng đã xác nhận ngày 06/12/2026 cho phép chạy crawl_v3 cho B4.",
        },
        "fashion200k": {
            "t2i_en_full": {c: f200k[c]["t2i__en__full"] for c in ("B0", "B1", "B4")},
            "t2i_vi_v1_full": {c: f200k[c]["t2i__vi__full"] for c in ("B0", "B1", "B4")},
            "t2i_vi_v2_full": {
                "B0": f200k_v2_base["by_code"]["B0"]["all_full"]["v2"],
                "B1": f200k_v2_base["by_code"]["B1"]["all_full"]["v2"],
                "B4": f200k_v2_b4["by_code"]["B4"]["all_full"]["v2"],
            },
            "i2i_full": {c: f200k[c]["i2i__full"] for c in ("B0", "B1", "B4")},
            "b4_dedup": {
                "t2i_en": f200k["B4"].get("t2i__en__dedup"),
                "t2i_vi_v2": f200k_v2_b4["by_code"]["B4"].get("all_dedup_v2"),
                "i2i": f200k["B4"].get("i2i__dedup"),
            },
        },
        "fashioniq_cir": fiq_summary,
        "fashioniq_b4_all_methods": {
            k: v for k, v in fiq["B4"].items() if k.startswith("cir__") and k.endswith("__full")
        },
        "own_benchmarks": own_summary,
        "own_raw_b4": {
            "crawl_v2_test": own_v2_b4["by_code"]["B4"],
            "crawl_v3": own_v3_b4["by_code"]["B4"],
        },
        "bootstrap_public": pub_boot,
    }
    raw_path = B4_DIR / "b4_results.json"
    raw_path.write_text(json.dumps(b4_raw, ensure_ascii=False, indent=2), encoding="utf-8")

    # 5. Sinh SUMMARY.md theo đúng yêu cầu SPEC.md
    rows: list[tuple[str, str, float, float, float, dict, dict]] = []

    def add_pub(task: str, metric_lbl: str, b0: float, b1: float, b4: float, bkey: str, mkey: str):
        rows.append((task, metric_lbl, b0, b1, b4, pub_boot[bkey]["B4_minus_B1"][mkey], pub_boot[bkey]["B4_minus_B0"][mkey]))

    # Fashion200K
    add_pub("Fashion200K T2I EN (full, n=9.853)", "Recall@10",
            f200k["B0"]["t2i__en__full"]["r@10"], f200k["B1"]["t2i__en__full"]["r@10"], f200k["B4"]["t2i__en__full"]["r@10"],
            "f200k_t2i_en", "r_at_10")
    add_pub("Fashion200K T2I EN (full, n=9.853)", "mAP@10",
            f200k["B0"]["t2i__en__full"]["ap@10"], f200k["B1"]["t2i__en__full"]["ap@10"], f200k["B4"]["t2i__en__full"]["ap@10"],
            "f200k_t2i_en", "ap_at_10")
    add_pub("Fashion200K T2I VI v2 (full, n=9.853)", "Recall@10",
            f200k_v2_base["by_code"]["B0"]["all_full"]["v2"]["r@10"],
            f200k_v2_base["by_code"]["B1"]["all_full"]["v2"]["r@10"],
            f200k_v2_b4["by_code"]["B4"]["all_full"]["v2"]["r@10"],
            "f200k_t2i_vi_v2", "r_at_10")
    add_pub("Fashion200K T2I VI v2 (full, n=9.853)", "mAP@10",
            f200k_v2_base["by_code"]["B0"]["all_full"]["v2"]["ap@10"],
            f200k_v2_base["by_code"]["B1"]["all_full"]["v2"]["ap@10"],
            f200k_v2_b4["by_code"]["B4"]["all_full"]["v2"]["ap@10"],
            "f200k_t2i_vi_v2", "ap_at_10")
    add_pub("Fashion200K I2I (full, n=26.741)", "Recall@10",
            f200k["B0"]["i2i__full"]["r@10"], f200k["B1"]["i2i__full"]["r@10"], f200k["B4"]["i2i__full"]["r@10"],
            "f200k_i2i", "r_at_10")
    add_pub("Fashion200K I2I (full, n=26.741)", "mAP@10",
            f200k["B0"]["i2i__full"]["ap@10"], f200k["B1"]["i2i__full"]["ap@10"], f200k["B4"]["i2i__full"]["ap@10"],
            "f200k_i2i", "ap_at_10")

    # FashionIQ CIR sum
    fiq_specs = [
        ("en", "bo_tham_chieu", "FashionIQ CIR sum EN (bỏ tham chiếu, TB 3 loại)"),
        ("vi", "bo_tham_chieu", "FashionIQ CIR sum VI (bỏ tham chiếu, TB 3 loại)"),
        ("en", "clip4cir", "FashionIQ CIR sum EN (không bỏ tham chiếu / CLIP4Cir)"),
        ("vi", "clip4cir", "FashionIQ CIR sum VI (không bỏ tham chiếu / CLIP4Cir)"),
    ]
    for lang, gv, label in fiq_specs:
        s = fiq_summary[f"sum_{lang}_{gv}"]
        bk = f"fiq_cir_sum_{lang}_{gv}"
        add_pub(label, "Recall@10", s["B0"]["r@10"], s["B1"]["r@10"], s["B4"]["r@10"], bk, "r_at_10")
        add_pub(label, "Recall@50", s["B0"]["r@50"], s["B1"]["r@50"], s["B4"]["r@50"], bk, "r_at_50")
        add_pub(label, "mAP@10", s["B0"]["ap@10"], s["B1"]["ap@10"], s["B4"]["ap@10"], bk, "ap_at_10")

    # Bộ tự xây (lấy số B0/B1 trực tiếp từ own_bench_results.json & own_bench_crawl_v3_results.json)
    own_bases = {"crawl_v2_test": own_v2_base, "crawl_v3": own_v3_base}
    own_b4s = {"crawl_v2_test": own_v2_b4, "crawl_v3": own_v3_b4}
    own_titles = {
        ("crawl_v2_test", "t2i"): "Bộ tự xây crawl_v2_test T2I (n=250)",
        ("crawl_v2_test", "cir_sum"): "Bộ tự xây crawl_v2_test CIR sum (n=120)",
        ("crawl_v3", "t2i"): "Bộ tự xây crawl_v3 T2I (n=209)",
        ("crawl_v3", "cir_sum"): "Bộ tự xây crawl_v3 CIR sum (n=120)",
    }
    for ds_key in ("crawl_v2_test", "crawl_v3"):
        for tkey in ("t2i", "cir_sum"):
            b0_d = own_bases[ds_key]["by_code"]["B0"][tkey]["all"]
            b1_d = own_bases[ds_key]["by_code"]["B1"][tkey]["all"]
            b4_d = own_b4s[ds_key]["by_code"]["B4"][tkey]["all"]
            boot_d = own_summary[ds_key][tkey]["slices"]["all"]["bootstrap"]
            rows.append((own_titles[(ds_key, tkey)], "Recall@10",
                         b0_d["r@10"], b1_d["r@10"], b4_d["r@10"],
                         boot_d["B4_minus_B1"]["r@10"], boot_d["B4_minus_B0"]["r@10"]))
            rows.append((own_titles[(ds_key, tkey)], "mAP@10",
                         b0_d["map@10"], b1_d["map@10"], b4_d["map@10"],
                         boot_d["B4_minus_B1"]["map@10"], boot_d["B4_minus_B0"]["map@10"]))

    md: list[str] = [
        "# Đánh giá checkpoint SigLIP2 10 epoch (`B4`) so với `B0` và `B1` (Mô hình thuần)",
        "",
        f"- **Checkpoint B4**: `data/checkpoints_siglip2_10ep/best_model.pt` (SHA-256 `4d2dd9a8d66d438e424cce03db6a228710800dc1a4c79b67899d8f1d75cdc11e`).",
        f"- **B0**: `google/siglip2-so400m-patch16-256` (zero-shot); **B1**: `data/checkpoints_siglip2/best_model.pt` (epoch 33, SHA-256 `2a67b15f…`).",
        f"- **Tiền xử lý**: `SigLIPPreprocessor`, ảnh 256×256 BILINEAR, chữ thường, `max_length=64`, fp16 trên GPU (`.venv_siglip2`), `seed=42`.",
        f"- **Bootstrap**: ghép cặp 1.000 lần, `seed=42`, khoảng tin cậy 95%; dấu `*` chỉ khoảng tin cậy không chứa 0.",
        f"- **Lưu ý FashionIQ**: cột B0/B1/B4 là trung bình không trọng số 3 loại (`dress` 1.861, `shirt` 1.941, `toptee` 1.867); bootstrap ghép cặp tính trên toàn bộ 5.669 cặp gộp (giống `scripts/p4_bootstrap.py`).",
        f"- **Lưu ý `crawl_v3`**: người dùng đã xác nhận ngày 06/12/2026 cho phép chạy `crawl_v3` cho `B4`.",
        f"- **Commit**: `{b4_raw['meta']['commit']}` | **Thời điểm tổng hợp**: `{b4_raw['meta']['generated_at']}`.",
        "",
        "## 1. Bảng kết quả chính (Mô hình thuần)",
        "",
        "| Tác vụ | Độ đo | B0 | B1 | B4 | B4−B1 [CI 95%] | B4−B0 [CI 95%] |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for task, mlbl, v0, v1, v4, d1, d0 in rows:
        md.append(f"| {task} | {mlbl} | {_fmt_num(v0)} | {_fmt_num(v1)} | {_fmt_num(v4)} | {_fmt_ci(d1)} | {_fmt_ci(d0)} |")

    # Bảng 2: Chi tiết FashionIQ theo 3 loại
    md += [
        "",
        "## 2. Chi tiết FashionIQ CIR sum theo 3 loại (full)",
        "",
        "| Biến thể & Ngôn ngữ | Cấu hình | Dress R@10 / R@50 | Shirt R@10 / R@50 | Toptee R@10 / R@50 | TB R@10 | TB R@50 | TB mAP@10 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lang, gv, label in fiq_specs:
        s = fiq_summary[f"sum_{lang}_{gv}"]
        short_lbl = f"{lang.upper()} — {'bỏ tham chiếu' if gv == 'bo_tham_chieu' else 'CLIP4Cir'}"
        for c in ("B0", "B1", "B4"):
            pc = s[c]["per_category"]
            md.append(
                f"| {short_lbl} | {c} | "
                f"{pc['dress']['r@10']:.4f} / {pc['dress']['r@50']:.4f} | "
                f"{pc['shirt']['r@10']:.4f} / {pc['shirt']['r@50']:.4f} | "
                f"{pc['toptee']['r@10']:.4f} / {pc['toptee']['r@50']:.4f} | "
                f"{s[c]['r@10']:.4f} | {s[c]['r@50']:.4f} | {s[c]['ap@10']:.4f} |"
            )

    # Bảng 3: Lát cắt bộ tự xây (crawl_v2_test & crawl_v3)
    md += [
        "",
        "## 3. Lát cắt bộ tự xây (`crawl_v2_test` và `crawl_v3`, Mô hình thuần)",
        "",
        "| Tập & Tác vụ | Lát cắt | n | Độ đo | B0 | B1 | B4 | B4−B1 [CI 95%] | B4−B0 [CI 95%] |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    slice_names_vi = {
        "kind:template": "Câu ghép từ nhãn (`template`)",
        "kind:title": "Câu từ tiêu đề (`title`)",
        "accented": "Có dấu (`accented`)",
        "unaccented": "Không dấu (`unaccented`)",
        "attr:baseColour": "Đổi màu (`baseColour`)",
        "attr:gender": "Đổi giới tính (`gender`)",
    }
    for ds_key in ("crawl_v2_test", "crawl_v3"):
        for tkey, tlbl, skeys in (
            ("t2i", "T2I", ["kind:template", "kind:title", "accented", "unaccented"]),
            ("cir_sum", "CIR sum", ["attr:baseColour", "attr:gender"]),
        ):
            sl = own_summary[ds_key][tkey]["slices"]
            for sk in skeys:
                if sk not in sl:
                    continue
                d = sl[sk]
                for mkey, mlbl in (("r@10", "R@10"), ("map@10", "mAP@10")):
                    md.append(
                        f"| `{ds_key}` {tlbl} | {slice_names_vi.get(sk, sk)} | {d['n']} | {mlbl} | "
                        f"{d['models']['B0'][mkey]:.4f} | {d['models']['B1'][mkey]:.4f} | {d['models']['B4'][mkey]:.4f} | "
                        f"{_fmt_ci(d['bootstrap']['B4_minus_B1'][mkey])} | {_fmt_ci(d['bootstrap']['B4_minus_B0'][mkey])} |"
                    )

    # Bảng 4: Phân nhóm theo số ảnh đúng g
    md += [
        "",
        "## 4. Phân nhóm theo số ảnh đúng `g` trên bộ tự xây (`1-5`, `6-20`, `21-100`, `>100`)",
        "",
        "| Tập & Tác vụ | Nhóm `g` | n | TB `g` | E[R@10] ngẫu nhiên | B0 R@10 / mAP@10 | B1 R@10 / mAP@10 | B4 R@10 / mAP@10 | B4−B1 R@10 [CI 95%] | B4−B0 R@10 [CI 95%] |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds_key in ("crawl_v2_test", "crawl_v3"):
        for tkey, tlbl in (("t2i", "T2I"), ("cir_sum", "CIR sum")):
            bn = own_summary[ds_key][tkey]["by_ngt"]
            for bk in NGT_BUCKETS:
                d = bn[bk]
                if d["n"] == 0:
                    continue
                md.append(
                    f"| `{ds_key}` {tlbl} | `{bk}` | {d['n']} | {d['g_mean']:.1f} | {d['random_r@10']:.4f} | "
                    f"{d['models']['B0']['r@10']:.4f} / {d['models']['B0']['map@10']:.4f} | "
                    f"{d['models']['B1']['r@10']:.4f} / {d['models']['B1']['map@10']:.4f} | "
                    f"{d['models']['B4']['r@10']:.4f} / {d['models']['B4']['map@10']:.4f} | "
                    f"{_fmt_ci(d['bootstrap']['B4_minus_B1']['r@10'])} | "
                    f"{_fmt_ci(d['bootstrap']['B4_minus_B0']['r@10'])} |"
                )

    # Nhận xét ngắn dựa trên số liệu thật (không viết kết luận cho báo cáo)
    f200k_en_d1 = pub_boot["f200k_t2i_en"]["B4_minus_B1"]["r_at_10"]["diff_b_minus_a"]
    f200k_vi_d1 = pub_boot["f200k_t2i_vi_v2"]["B4_minus_B1"]["r_at_10"]["diff_b_minus_a"]
    f200k_i2i_d1 = pub_boot["f200k_i2i"]["B4_minus_B1"]["r_at_10"]["diff_b_minus_a"]
    fiq_en_d1 = pub_boot["fiq_cir_sum_en_bo_tham_chieu"]["B4_minus_B1"]["r_at_10"]["diff_b_minus_a"]
    fiq_vi_d1 = pub_boot["fiq_cir_sum_vi_bo_tham_chieu"]["B4_minus_B1"]["r_at_10"]["diff_b_minus_a"]
    v2_t2i_d1 = own_summary["crawl_v2_test"]["t2i"]["slices"]["all"]["bootstrap"]["B4_minus_B1"]["r@10"]["diff_b_minus_a"]
    v2_t2i_ap_d1 = own_summary["crawl_v2_test"]["t2i"]["slices"]["all"]["bootstrap"]["B4_minus_B1"]["map@10"]["diff_b_minus_a"]
    v3_t2i_d1 = own_summary["crawl_v3"]["t2i"]["slices"]["all"]["bootstrap"]["B4_minus_B1"]["r@10"]["diff_b_minus_a"]
    v3_t2i_ap_d1 = own_summary["crawl_v3"]["t2i"]["slices"]["all"]["bootstrap"]["B4_minus_B1"]["map@10"]["diff_b_minus_a"]
    v2_cir_d1 = own_summary["crawl_v2_test"]["cir_sum"]["slices"]["all"]["bootstrap"]["B4_minus_B1"]["r@10"]["diff_b_minus_a"]
    v3_cir_d1 = own_summary["crawl_v3"]["cir_sum"]["slices"]["all"]["bootstrap"]["B4_minus_B1"]["r@10"]["diff_b_minus_a"]

    md += [
        "",
        "## 5. Nhận xét ngắn từ số liệu",
        "",
        f"- **Trên bộ công khai (Fashion200K & FashionIQ)**: so với `B1`, `B4` thay đổi R@10 lần lượt là {f200k_en_d1:+.4f} (F200K T2I EN), {f200k_vi_d1:+.4f} (F200K T2I VI v2), {f200k_i2i_d1:+.4f} (F200K I2I), {fiq_en_d1:+.4f} (FashionIQ CIR sum EN, bỏ tham chiếu) và {fiq_vi_d1:+.4f} (FashionIQ CIR sum VI, bỏ tham chiếu); so với `B0` zero-shot, xem cột `B4−B0 [CI 95%]` ở Bảng 1.",
        f"- **Trên bộ tự xây (`crawl_v2_test` & `crawl_v3`)**: so với `B1`, `B4` thay đổi T2I R@10 là {v2_t2i_d1:+.4f} (`mAP@10` {v2_t2i_ap_d1:+.4f}) trên `crawl_v2_test` và {v3_t2i_d1:+.4f} (`mAP@10` {v3_t2i_ap_d1:+.4f}) trên `crawl_v3`; CIR sum R@10 thay đổi {v2_cir_d1:+.4f} trên `crawl_v2_test` và {v3_cir_d1:+.4f} trên `crawl_v3`.",
        "",
        "## 6. File code đã sửa / thêm mới và lệnh đã chạy",
        "",
        "### File code đã sửa (chỉ thêm `B4` và tham số đường dẫn đầu ra riêng, không đổi hành vi `B0`–`B3`)",
        "- `src/eval/benchmarks/encoders.py` (thêm `B4` vào `SPECS`)",
        "- `scripts/p4_build_bench_index.py` (thêm `B4` vào `ENV_FOR_CODE`/`choices`, thêm `--out-root`)",
        "- `scripts/p4_encode_queries.py` (thêm `B4`, thêm `--index-root`, `--cache-root`, `--ram-out`)",
        "- `scripts/p4_encode_f200k_vi_v2.py` (thêm `B4`, thêm `--index-root`, `--cache-root`)",
        "- `scripts/p4_eval_from_cache.py` (thêm `B4` vào `EXPECTED_CHECKPOINT_HASH`/`choices`, thêm `--index-root`, `--cache-root`, `--out-dir`, `--perq-dir`, `--ram-out`)",
        "- `scripts/p4_eval_f200k_vi_v2.py` (thêm CLI `--codes`, `--index-root`, `--cache-root`, `--perq-dir`, `--out`)",
        "- `scripts/p4f_build_own_gallery.py` (thêm `B4`, thêm `--out-root`, giữ `checkpoint_hash` thực cho checkpoint fine-tune)",
        "- `scripts/p4f_encode_own_queries.py` (thêm `B4`, thêm `--cache-root`)",
        "- `scripts/p4f_eval_own_bench.py` (thêm `B4` vào `EXPECTED_CKPT`/`LABELS`, thêm `--codes`, `--gallery-root`, `--qcache-root`, `--out-res`, `--out-boot`, `--perq-dir`, `--no-plot`)",
        "",
        "### File code thêm mới",
        "- `scripts/p4_b4_summarize.py` (tổng hợp số liệu, bootstrap ghép cặp `B4−B1` / `B4−B0`, phân nhóm `g`, xuất `b4_results.json` và `SUMMARY.md`)",
        "",
        "### Các lệnh đã chạy (tuần tự từng bước bằng `.venv_siglip2`, lưu tạm ở `data/bench_b4_tmp/`, xuất kết quả vào `reports/hoan_thien/b4_10ep/`)",
        "```powershell",
        "# 1. Bộ tự xây (crawl_v3 & crawl_v2_test)",
        ".venv_siglip2\\Scripts\\python.exe scripts/p4f_build_own_gallery.py --code B4 --dataset crawl_v3 --out-root data/bench_b4_tmp",
        ".venv_siglip2\\Scripts\\python.exe scripts/p4f_encode_own_queries.py --code B4 --dataset crawl_v3 --cache-root data/bench_b4_tmp/bench_own_query_cache_crawl_v3",
        ".venv_siglip2\\Scripts\\python.exe scripts/p4f_build_own_gallery.py --code B4 --dataset crawl_v2_test --out-root data/bench_b4_tmp",
        ".venv_siglip2\\Scripts\\python.exe scripts/p4f_encode_own_queries.py --code B4 --dataset crawl_v2_test --cache-root data/bench_b4_tmp/bench_own_query_cache",
        ".venv_siglip2\\Scripts\\python.exe scripts/p4f_eval_own_bench.py --dataset crawl_v3 --codes B4 --gallery-root data/bench_b4_tmp --qcache-root data/bench_b4_tmp/bench_own_query_cache_crawl_v3 --out-res reports/hoan_thien/b4_10ep/own_bench_crawl_v3_B4.json --perq-dir reports/hoan_thien/b4_10ep/perquery --no-plot",
        ".venv_siglip2\\Scripts\\python.exe scripts/p4f_eval_own_bench.py --dataset crawl_v2_test --codes B4 --gallery-root data/bench_b4_tmp --qcache-root data/bench_b4_tmp/bench_own_query_cache --out-res reports/hoan_thien/b4_10ep/own_bench_crawl_v2_test_B4.json --perq-dir reports/hoan_thien/b4_10ep/perquery --no-plot",
        "",
        "# 2. Bộ công khai (FashionIQ & Fashion200K)",
        ".venv_siglip2\\Scripts\\python.exe scripts/p4_build_bench_index.py --code B4 --dataset fashioniq --out-root data/bench_b4_tmp",
        ".venv_siglip2\\Scripts\\python.exe scripts/p4_build_bench_index.py --code B4 --dataset fashion200k --out-root data/bench_b4_tmp",
        ".venv_siglip2\\Scripts\\python.exe scripts/p4_encode_queries.py --code B4 --index-root data/bench_b4_tmp --cache-root data/bench_b4_tmp/bench_query_cache --ram-out reports/hoan_thien/b4_10ep/ram_4a.json",
        ".venv_siglip2\\Scripts\\python.exe scripts/p4_encode_f200k_vi_v2.py --code B4 --index-root data/bench_b4_tmp --cache-root data/bench_b4_tmp/bench_query_cache",
        ".venv_siglip2\\Scripts\\python.exe scripts/p4_eval_from_cache.py --codes B4 --index-root data/bench_b4_tmp --cache-root data/bench_b4_tmp/bench_query_cache --out-dir reports/hoan_thien/b4_10ep --perq-dir reports/hoan_thien/b4_10ep/perquery --ram-out reports/hoan_thien/b4_10ep/ram_4a.json",
        ".venv_siglip2\\Scripts\\python.exe scripts/p4_eval_f200k_vi_v2.py --codes B4 --index-root data/bench_b4_tmp --cache-root data/bench_b4_tmp/bench_query_cache --perq-dir reports/hoan_thien/b4_10ep/perquery --out reports/hoan_thien/b4_10ep/bench_f200k_vi_v2_B4.json",
        "",
        "# 3. Tổng hợp & bootstrap",
        ".venv_siglip2\\Scripts\\python.exe scripts/p4_b4_summarize.py",
        "```",
        "",
        "## 7. Bước lỗi / bỏ qua",
        "",
        "- Không có bước nào trong phạm vi yêu cầu bị lỗi hay bỏ qua.",
        "- Theo yêu cầu `SPEC.md`: không đo độ trễ, không chạy cấu hình hệ thống (`rerank`), không tính lại kết quả `B0`/`B1` trên bộ công khai, không ghi đè bất kỳ tệp nào ngoài `reports/hoan_thien/b4_10ep/` và `data/bench_b4_tmp/`.",
    ]

    summary_path = B4_DIR / "SUMMARY.md"
    summary_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved -> {raw_path} & {summary_path}", flush=True)


if __name__ == "__main__":
    main()
