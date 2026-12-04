"""
Pha 4.6 — Bootstrap CI (1.000 lần, seed 42, ghép cặp theo truy vấn) cho B1 vs B0, B1 vs B2 và EN vs VI (B1).
Đọc reports/hoan_thien/data/bench_perquery/*.npz do p4_eval_bench.py ghi. FashionIQ: gộp truy vấn 3 loại.
Đầu ra: reports/hoan_thien/data/bench_bootstrap.json
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.metrics import bootstrap_ci_diff  # noqa: E402

PERQ = ROOT / "reports" / "hoan_thien" / "data" / "bench_perquery"
CATS = ("dress", "shirt", "toptee")


def load(names: list[str]) -> dict[str, dict[str, float]] | None:
    out: dict[str, dict[str, float]] = {}
    for n in names:
        p = PERQ / f"{n}.npz"
        if not p.exists():
            return None
        with np.load(p) as z:
            qids = z["qids"]
            keys = [k for k in z.files if k not in ("qids", "top10")]
            cols = {k: z[k] for k in keys}
        for j, q in enumerate(qids):
            out[str(q)] = {k: float(cols[k][j]) for k in keys}
    return out


def compare(a_names, b_names, metrics) -> dict | None:
    A, B = load(a_names), load(b_names)
    if A is None or B is None:
        return None
    q = sorted(set(A) & set(B))
    r = {"n_queries_paired": len(q)}
    for m in metrics:
        r[m] = {k: round(v, 4) for k, v in bootstrap_ci_diff([A[x][m] for x in q], [B[x][m] for x in q],
                                                          n_resamples=1000, seed=42).items()}
        r[m]["significant"] = r[m]["ci_low"] > 0 or r[m]["ci_high"] < 0
    return r


def main() -> None:
    res = {"note": "diff = B − A (mean_b − mean_a); CI 95% paired bootstrap 1.000 lần, seed 42"}
    t2i_m, i2i_m, cir_m = ["r_at_10", "ap_at_10"], ["r_at_10", "ap_at_10"], ["r_at_10", "r_at_50"]
    for lang in ("en", "vi"):
        for a in ("B0", "B2"):
            res[f"f200k_t2i_{lang}: B1 vs {a}"] = compare([f"fashion200k__t2i__{a}__{lang}__full"],
                                                          [f"fashion200k__t2i__B1__{lang}__full"], t2i_m)
    res["f200k_t2i_B1: vi vs en"] = compare(["fashion200k__t2i__B1__en__full"], ["fashion200k__t2i__B1__vi__full"], t2i_m)
    for a in ("B0", "B2"):
        res[f"f200k_i2i: B1 vs {a}"] = compare([f"fashion200k__i2i__{a}__img__full"], ["fashion200k__i2i__B1__img__full"], i2i_m)
    for lang in ("en", "vi"):
        for meth in ("text", "sum"):
            for a in ("B0", "B2"):
                res[f"fiq_{meth}_{lang}: B1 vs {a}"] = compare(
                    [f"fashioniq__{c}__{a}__{lang}__{meth}__bo_tham_chieu__full" for c in CATS],
                    [f"fashioniq__{c}__B1__{lang}__{meth}__bo_tham_chieu__full" for c in CATS], cir_m)
        res[f"fiq_combiner_{lang}: B1 vs B2"] = compare(
            [f"fashioniq__{c}__B2__{lang}__combiner__bo_tham_chieu__full" for c in CATS],
            [f"fashioniq__{c}__B1__{lang}__combiner__bo_tham_chieu__full" for c in CATS], cir_m)
        res[f"fiq_B1_{lang}: sum vs img"] = compare(
            [f"fashioniq__{c}__B1__na__img__bo_tham_chieu__full" for c in CATS],
            [f"fashioniq__{c}__B1__{lang}__sum__bo_tham_chieu__full" for c in CATS], cir_m)
    for a in ("B0", "B2"):
        res[f"fiq_img: B1 vs {a}"] = compare([f"fashioniq__{c}__{a}__na__img__bo_tham_chieu__full" for c in CATS],
                                             [f"fashioniq__{c}__B1__na__img__bo_tham_chieu__full" for c in CATS], cir_m)
    res = {k: v for k, v in res.items() if v is not None}
    out = ROOT / "reports" / "hoan_thien" / "data" / "bench_bootstrap.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in res.items():
        if isinstance(v, dict):
            print(k, {m: (v[m]["diff_b_minus_a"], v[m]["ci_low"], v[m]["ci_high"]) for m in v if m.startswith(("r_", "ap_"))})


if __name__ == "__main__":
    main()
