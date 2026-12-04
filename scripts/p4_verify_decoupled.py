"""
Pha 4.A — Kiểm chứng đường tách mã hóa/đánh giá (mới) so với đường gốc trong p4_eval_bench.py (cũ).

Kiểm trên B1 FashionIQ (dress), 200 truy vấn đầu, cho cả 4 cách ghép (img, text, sum, combiner),
cả 2 ngôn ngữ (en, vi) và cả 2 biến thể gallery (bo_tham_chieu, clip4cir):
  - Top-50 trả về phải trùng khít 200/200 truy vấn.
  - Chỉ số (r@1, r@10, r@50, ap@10) phải giống hệt (chênh lệch = 0).

Lưu kết quả vào reports/hoan_thien/data/bench_4a_verify_b1_dress200.json.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import p4_eval_bench as OLD  # noqa: E402
import p4_eval_from_cache as NEW  # noqa: E402
from src.eval.benchmarks import protocols as P  # noqa: E402
from src.eval.benchmarks.encoders import BenchEncoder  # noqa: E402
from src.eval.benchmarks.query_cache import (  # noqa: E402
    CACHE_ROOT,
    get_git_head,
    load_validated_entry,
    sha256_file,
)

DATA = ROOT / "reports" / "hoan_thien" / "data"
OUT = DATA / "bench_4a_verify_b1_dress200.json"


def main() -> None:
    code = "B1"
    cat = "dress"
    n_check = 200
    cdir = ROOT / "index" / f"bench_fashioniq_{code}" / cat
    man, idmap, emb, hn = OLD.load_index(cdir, "fashioniq")
    gal = {c: (idmap if c == cat else []) for c in P.FIQ_CATS}
    cir = P.fashioniq_cir(gal, drop_leak=False)
    qs_all = cir[cat]["queries"]
    tr = OLD.load_translations("fashioniq")
    cache_dir = CACHE_ROOT / code
    gal_man_sha = sha256_file(cdir / "manifest.json")

    # 1) Nạp vector từ đường MỚI (cache .npy + kiểm manifest) — không dùng mô hình
    new_vecs: dict[tuple[str, str], np.ndarray] = {}
    q_lists: dict[str, tuple[list[dict], list[str]]] = {}
    for lang in ("en", "vi"):
        texts_all = [q["text_en"] if lang == "en" else tr.get(q["text_en"]) for q in qs_all]
        keep = [j for j, t in enumerate(texts_all) if t]
        qs_k = [qs_all[j] for j in keep]
        txts_k = [texts_all[j] for j in keep]
        qids_k = [q["qid"] for q in qs_k]
        q_lists[lang] = (qs_k, txts_k)
        new_vecs[("text", lang)] = load_validated_entry(
            cache_dir,
            f"fiq_{cat}_{lang}",
            expected_code=code,
            expected_checkpoint_hash=man["checkpoint_hash"],
            expected_qids=qids_k,
            expected_texts=txts_k,
            expected_lang=lang,
        )[:n_check]
        new_vecs[("combiner", lang)] = load_validated_entry(
            cache_dir,
            f"fiq_{cat}_combiner_{lang}",
            expected_code=code,
            expected_checkpoint_hash=man["checkpoint_hash"],
            expected_qids=qids_k,
            expected_texts=txts_k,
            expected_lang=lang,
            expected_gallery_manifest_sha256=gal_man_sha,
        )[:n_check]

    # 2) Chạy đường CŨ trong p4_eval_bench.py trên đúng bộ câu (để giữ nguyên batch 64 / 256 y hệt p4_eval_bench.py)
    enc = BenchEncoder(code, low_mem=True)
    old_vecs: dict[tuple[str, str], np.ndarray] = {}
    try:
        for lang in ("en", "vi"):
            qs_k, txts_k = q_lists[lang]
            iv_all = emb[[q["ref_idx"] for q in qs_k]]
            tv_all = enc.encode_texts(txts_k)
            cv_all = OLD.combine(enc, iv_all, tv_all)
            old_vecs[("text", lang)] = tv_all[:n_check]
            old_vecs[("combiner", lang)] = cv_all[:n_check]
    finally:
        enc.close()

    checks = []
    all_pass = True
    for lang in ("en", "vi"):
        qs_200 = q_lists[lang][0][:n_check]
        iv_200 = emb[[q["ref_idx"] for q in qs_200]]
        targets_200 = [[q["target_idx"]] for q in qs_200]
        for meth in ("img", "text", "sum", "combiner"):
            if meth == "img" and lang != "en":
                continue
            if meth == "img":
                qv_old = iv_200
                qv_new = iv_200
            elif meth == "text":
                qv_old = old_vecs[("text", lang)]
                qv_new = new_vecs[("text", lang)]
            elif meth == "sum":
                qv_old = OLD.l2n(iv_200 + old_vecs[("text", lang)])
                qv_new = NEW.l2n(iv_200 + new_vecs[("text", lang)])
            else:
                qv_old = old_vecs[("combiner", lang)]
                qv_new = new_vecs[("combiner", lang)]

            max_abs_diff = float(np.max(np.abs(qv_old - qv_new)))
            for gv in ("bo_tham_chieu", "clip4cir"):
                ex = [{q["ref_idx"]} for q in qs_200] if gv == "bo_tham_chieu" else None
                r_old = OLD.search(hn, qv_old, 50, ex, set())
                r_new = NEW.search(hn, qv_new, 50, ex, set())
                exact_top50 = sum(a == b for a, b in zip(r_old, r_new))
                m_old = OLD.metrics_for(r_old, targets_200, ks=(1, 10, 50))
                m_new = NEW.metrics_for(r_new, targets_200, ks=(1, 10, 50))
                metric_diffs = {
                    k: float(np.max(np.abs(m_old[k] - m_new[k])))
                    for k in ("r@1", "r@10", "r@50", "ap@10")
                }
                ok = (exact_top50 == n_check) and all(d == 0.0 for d in metric_diffs.values())
                if not ok:
                    all_pass = False
                checks.append({
                    "method": meth,
                    "lang": lang if meth != "img" else "na",
                    "gallery_variant": gv,
                    "n_queries": n_check,
                    "vector_max_abs_diff": max_abs_diff,
                    "top50_exact_matches": f"{exact_top50}/{n_check}",
                    "old_summary": OLD.summarize(m_old),
                    "new_summary": {k: round(float(m_new[k].mean()), 4) for k in ("r@1", "r@10", "r@50", "ap@10")},
                    "metric_max_abs_diff": metric_diffs,
                    "pass": ok,
                })
                print(
                    f"  verify {meth:8s} {lang:2s} {gv:13s}: top50={exact_top50}/{n_check} "
                    f"vec_diff={max_abs_diff:.2e} pass={ok}",
                    flush=True,
                )

    report = {
        "code": code,
        "dataset": "fashioniq",
        "category": cat,
        "n_queries": n_check,
        "all_pass": all_pass,
        "commit": get_git_head(ROOT),
        "seed": 42,
        "verified_at": dt.datetime.now().isoformat(timespec="seconds"),
        "checks": checks,
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not all_pass:
        raise SystemExit("KHÔNG KHỚP giữa đường mới và đường cũ — DỪNG!")
    print(f"ALL PASS ({len(checks)}/{len(checks)}) -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
