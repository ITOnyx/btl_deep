"""
Các phép đo bổ sung Phần 2 SPEC_switch.md cho checkpoint B4 (chỉ nạp mô hình 1 lần low-mem rồi giải phóng):
  1. Bảng 2.3: R@1/R@5/R@10/MRR mô tả -> ảnh trên 300 ảnh mẫu crawl_v3 (A, B, C, B_vis, A_short) + CI B - A.
     Lưu reports/hoan_thien/b4_10ep/caption_ab_B4.json (không ghi đè reports/crawl_v3/caption_ab/).
  2. Mục 3.6 / Hình 3.2: Thí nghiệm cắt nội dung văn bản giữ nguyên đệm (pad=64, N ∈ {8,16,24,32,48,64})
     trên crawl_v2_dev (model_only + cfg_v5_11) và 2.000 câu Fashion200K (EN + VI v2).
     Vector tạm lưu ở data/bench_b4_tmp/p5_trunc_cache/B4/. Kết quả lưu reports/hoan_thien/b4_10ep/p5_trunc_eval_B4.json.
  3. Mục 3.5: Đối chiếu FAISS HNSW (efSearch=128) với tìm kiếm chính xác (exact cosine) trên crawl_v2_gallery (10.057 ảnh)
     và đo thời gian tìm chỉ mục. Kết quả lưu reports/hoan_thien/b4_10ep/hnsw_vs_exact_B4.json.
  4. Mục 3.2.2 (kiểm tra bổ sung): Cosine đôi trung bình giữa câu EN và bản dịch VI (v1 & v2) của Fashion200K trên B4.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import os
import pathlib
import random
import re
import sys
import time
from collections import Counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import app.engine_service as engine_mod  # noqa: E402
import eval_crawl_v3_caption_ab as cap_ab  # noqa: E402
import p4_eval_from_cache as E  # noqa: E402
import p5_eval_trunc as T  # noqa: E402
from src.caption.generator import check_chinese_characters, check_english_contamination  # noqa: E402
from src.caption.merger import get_siglip_tokenizer, merge_caption_v1  # noqa: E402
from src.eval.benchmarks import protocols as P  # noqa: E402
from src.eval.benchmarks.encoders import BenchEncoder  # noqa: E402
from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402
from src.eval.metrics import bootstrap_ci_diff, load_gender_gt_policy  # noqa: E402
from src.eval.p5_utils import truncate_content_keep_pad  # noqa: E402
from src.index.faiss_index import FaissHNSWIndex  # noqa: E402
from src.serve.query_rewriter import restore_diacritics_for_query_v3  # noqa: E402

OUT_DIR = ROOT / "reports" / "hoan_thien" / "b4_10ep"
DATA = ROOT / "reports" / "hoan_thien" / "data"
TMP = ROOT / "data" / "bench_b4_tmp"
TRUNC_CACHE = TMP / "p5_trunc_cache" / "B4"
NS = [8, 16, 24, 32, 48, 64]
PAD_LEN = 64


def run_caption_ab_encode_and_eval(enc: BenchEncoder) -> dict:
    print("\n=== [1/4] Bảng 2.3: Caption A/B/C/B_vis trên 300 ảnh crawl_v3 (B4) ===", flush=True)
    df = pd.read_csv(cap_ab.SAMPLE, encoding="utf-8-sig")
    gt = cap_ab.build_gt(df).set_index("product_id")
    cap_a = json.loads((cap_ab.D / "captions_internvl2.json").read_text(encoding="utf-8"))
    cap_c = json.loads((cap_ab.D / "captions_vintern.json").read_text(encoding="utf-8"))
    short_p = cap_ab.D / "captions_internvl2_short.json"
    cap_as = json.loads(short_p.read_text(encoding="utf-8")) if short_p.exists() else {}
    configs = ["A", "B", "C", "B_vis"]
    if len(cap_as) >= len(df):
        configs.append("A_short")
    run_info = json.loads((cap_ab.D / "run_info.json").read_text(encoding="utf-8"))
    tok = get_siglip_tokenizer()

    items = []
    for _, r in df.iterrows():
        pid = r["Mã ảnh"]
        meta = {
            "articleType_vi": str(r["Loại"]).lower(),
            "gender_vi": str(r["Giới tính"]).lower(),
            "baseColour_vi": "" if pd.isna(r["Màu"]) else str(r["Màu"]).lower(),
        }
        a = cap_a.get(pid, {}).get("cleaned_caption", "")
        c = cap_c.get(pid, {}).get("cleaned_caption", "")
        m = merge_caption_v1(core_caption=a, metadata=meta, aux_caption=c, max_tokens=128)
        mv = merge_caption_v1(
            core_caption=a,
            metadata={"articleType_vi": "", "gender_vi": "", "baseColour_vi": ""},
            aux_caption=c,
            max_tokens=128,
        )
        bvis = re.sub(r"^[\s.]+", "", mv["caption"])
        caps = {"A": a, "B": m["caption"], "C": c, "B_vis": bvis}
        raws = {"A": cap_a.get(pid, {}).get("raw_caption", ""), "C": cap_c.get(pid, {}).get("raw_caption", "")}
        if "A_short" in configs:
            caps["A_short"] = cap_as.get(pid, {}).get("cleaned_caption", "")
            raws["A_short"] = cap_as.get(pid, {}).get("raw_caption", "")
        it = {
            "product_id": pid,
            "brand": r["Thương hiệu"],
            "type_en": gt.loc[pid, "gt_type"],
            "label_type_en": r["Mã loại (EN)"],
            "meta_type_ok": gt.loc[pid, "meta_type_ok"],
            "meta_gender_ok": gt.loc[pid, "meta_gender_ok"],
            "meta_colour_ok": gt.loc[pid, "meta_colour_ok"],
            "gt_colour": gt.loc[pid, "gt_colour"],
            "merge_conflicts": "|".join(m["conflicts"]),
        }
        for k, t in caps.items():
            it[f"cap_{k}"] = t
            it[f"tok_{k}"] = len(tok.encode(t, add_special_tokens=True)) if t else 0
            it[f"words_{k}"] = len(t.split())
            it[f"zh_{k}"] = int(check_chinese_characters(t))
            it[f"en_{k}"] = int(check_english_contamination(t))
            it[f"empty_{k}"] = int(not t.strip())
            src = raws.get(k, t)
            it[f"echo_{k}"] = int(bool(cap_ab.ECHO_RE.search(src))) if k in raws else int(bool(cap_ab.ECHO_RE.search(t)))
            for kk, v in cap_ab.attr_eval(t, gt.loc[pid].to_dict()).items():
                it[f"{kk}_{k}"] = v
        items.append(it)
    P_df = pd.DataFrame(items)

    # Truy xuất caption -> ảnh bằng B4 trên index/crawl_v3_gallery (đã dựng B4)
    gdir = ROOT / "index" / "crawl_v3_gallery"
    man = json.load(open(gdir / "manifest.json", encoding="utf-8"))
    assert man["checkpoint_hash"] == enc.spec.checkpoint_hash, f"Hash mismatch: {man['checkpoint_hash']}"
    Emb = np.load(gdir / "image_embeddings.npy")
    idmap = json.load(open(gdir / "id_map.json", encoding="utf-8"))
    gid = [m["product_id"] for m in idmap]
    missing = [pid for pid in P_df.product_id if pid not in set(gid)]
    if missing:
        path_of = dict(zip(df["Mã ảnh"], df["Đường dẫn ảnh"]))
        miss_paths = [ROOT / path_of[pid] for pid in missing]
        embs = enc.encode_images(miss_paths, batch_size=16)
        Emb = np.vstack([Emb, embs])
        gid = gid + missing
    pos = {p: i for i, p in enumerate(gid)}
    Et = torch.from_numpy(Emb).to(enc.device)

    for k in configs:
        texts = [t if t.strip() else "sản phẩm" for t in P_df[f"cap_{k}"]]
        q_all = enc.encode_texts(texts, batch_size=32)
        qt = torch.from_numpy(q_all).to(enc.device)
        S = qt @ Et.T
        tgt = torch.tensor([pos[p] for p in P_df.product_id], device=enc.device)
        ts = S.gather(1, tgt[:, None])
        ranks = ((S > ts).sum(1) + 1).cpu().tolist()
        P_df[f"rank_{k}"] = ranks
        for kk in (1, 5, 10):
            P_df[f"r{kk}_{k}"] = (P_df[f"rank_{k}"] <= kk).astype(int)
        P_df[f"rr_{k}"] = 1.0 / P_df[f"rank_{k}"]
    del Et
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def mean(col):
        return float(np.nanmean(P_df[col].astype(float)))

    summ = {
        "checkpoint": enc.info(),
        "commit": get_git_head(ROOT),
        "seed": 42,
        "evaluated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "n": len(P_df),
        "gallery_size": int(Emb.shape[0]),
        "n_sample_added_to_gallery": len(missing),
        "n_colour_eval": int(P_df["gt_colour"].notna().sum()),
        "n_type_eval": int(P_df["type_ok_A"].notna().sum()),
        "n_all3_eval": int(P_df["all3_ok_A"].notna().sum()),
        "run_info": run_info,
        "configs": {},
    }
    metric_cols = [
        "tok", "words", "zh", "en", "echo", "empty",
        "type_ok", "type_coarse_ok", "type_any", "type_conflict", "type_missing",
        "gender_ok", "gender_wrong", "gender_missing",
        "colour_ok", "colour_first_ok", "colour_missing",
        "all3_ok", "r1", "r5", "r10", "rr",
    ]
    for k in configs:
        s = {m: round(mean(f"{m}_{k}"), 4) for m in metric_cols}
        s["tok_median"] = float(P_df[f"tok_{k}"].median())
        s["tok_max"] = int(P_df[f"tok_{k}"].max())
        s["gt64_rate"] = round(float((P_df[f"tok_{k}"] > 64).mean()), 4)
        s["gt128_rate"] = round(float((P_df[f"tok_{k}"] > 128).mean()), 4)
        s["median_rank"] = float(P_df[f"rank_{k}"].median())
        s["duplicate_caption_rate"] = round(1 - P_df[f"cap_{k}"].nunique() / len(P_df), 4)
        vocab = Counter(w for t in P_df[f"cap_{k}"] for w in t.lower().split())
        s["vocab_size"] = len(vocab)
        summ["configs"][k] = s

    ci = {}
    pairs = [("A", "B"), ("A", "B_vis"), ("C", "B_vis"), ("A", "C")]
    if "A_short" in configs:
        pairs += [("A_short", "B"), ("A", "A_short")]
    for pair in pairs:
        for m in ["type_ok", "type_coarse_ok", "type_conflict", "gender_ok", "colour_ok", "all3_ok", "r1", "r5", "r10", "rr"]:
            a, b = P_df[f"{m}_{pair[0]}"], P_df[f"{m}_{pair[1]}"]
            ok = a.notna() & b.notna()
            r = bootstrap_ci_diff(a[ok].astype(float).values, b[ok].astype(float).values, n_resamples=1000, seed=42)
            ci[f"{pair[1]}_minus_{pair[0]}:{m}"] = {k2: round(float(v), 4) for k2, v in r.items()}
    summ["bootstrap_ci_95"] = ci

    out_p = OUT_DIR / "caption_ab_B4.json"
    out_p.write_text(json.dumps(summ, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    for k in configs:
        c = summ["configs"][k]
        print(f"  {k:7s}: tok={c['tok']:.1f} (max={c['tok_max']}, >64={c['gt64_rate']:.3f}), R@1={c['r1']:.4f}, R@5={c['r5']:.4f}, R@10={c['r10']:.4f}, MRR={c['rr']:.4f}", flush=True)
    print(f"  B - A R@10 CI: {ci['B_minus_A:r10']}", flush=True)
    return summ


def run_trunc_encode(enc: BenchEncoder) -> dict:
    print("\n=== [2/4] Mục 3.6: Mã hóa cắt nội dung N ∈ {8,16,24,32,48,64} (B4, pad=64) ===", flush=True)
    assert enc.max_length == PAD_LEN
    dev_data = json.load(open(ROOT / "eval" / "crawl_v2_dev_t2i_queries.json", encoding="utf-8"))
    dev_qs = dev_data["queries"]
    dev_qids = [q["id"] for q in dev_qs]
    dev_raw = [q["query"] for q in dev_qs]
    dev_v11 = [restore_diacritics_for_query_v3(q) for q in dev_raw]

    idmap_f200k = json.load(open(TMP / "bench_fashion200k_B4" / "id_map.json", encoding="utf-8"))
    qs_f200k = P.fashion200k_t2i(idmap_f200k, drop_leak=False)
    rng = random.Random(42)
    sub_idxs = sorted(rng.sample(range(len(qs_f200k)), 2000))
    sub_qs = [qs_f200k[i] for i in sub_idxs]
    sub_qids = [q["qid"] for q in sub_qs]
    tr_v2 = json.load(open(DATA / "bench_translations_fashion200k_v2.json", encoding="utf-8"))["translations"]

    splits = {
        "crawl_v2_dev_raw": (dev_qids, dev_raw),
        "crawl_v2_dev_v11": (dev_qids, dev_v11),
        "f200k_sub2000_en": (sub_qids, [q["text_en"] for q in sub_qs]),
        "f200k_sub2000_vi_v2": (sub_qids, [tr_v2[q["text_en"]] for q in sub_qs]),
    }

    TRUNC_CACHE.mkdir(parents=True, exist_ok=True)
    verifications = {}
    entries = {}
    for sname, (qids, texts) in splits.items():
        print(f"  Encoding split={sname} (n={len(texts)}) ...", flush=True)
        std_vecs = enc.encode_texts(texts, batch_size=64)
        ids_std_sample = enc.pre.preprocess_texts(texts[:64], device="cpu")["input_ids"]
        ids_full_sample = truncate_content_keep_pad(
            enc.pre.tokenizer, texts[:64], content_n=PAD_LEN, pad_length=PAD_LEN, lowercase=enc.lowercase
        )
        if not bool(torch.equal(ids_std_sample, ids_full_sample)):
            raise RuntimeError(f"input_ids mismatch at N={PAD_LEN} on {sname}")

        split_files = {}
        for n in NS:
            def _make_ids(chunk, _n=n):
                return truncate_content_keep_pad(
                    enc.pre.tokenizer, chunk, content_n=_n, pad_length=PAD_LEN, lowercase=enc.lowercase
                )
            vecs = enc.encode_texts(texts, batch_size=64, input_ids_fn=_make_ids)
            if n == PAD_LEN:
                diff = np.abs(vecs - std_vecs)
                max_abs = float(diff.max())
                n1 = np.maximum(np.linalg.norm(vecs, axis=1), 1e-12)
                n2 = np.maximum(np.linalg.norm(std_vecs, axis=1), 1e-12)
                cos_min = float((np.sum(vecs * std_vecs, axis=1) / (n1 * n2)).min())
                verifications[sname] = {
                    "ids_exact_match_64": True,
                    "max_abs_diff_at_full": max_abs,
                    "min_cosine_at_full": cos_min,
                }
                print(f"    Verify N=64: max_abs={max_abs:.2e}, min_cos={cos_min:.7f}", flush=True)
                if max_abs > 1e-4 or cos_min < 0.99999:
                    raise RuntimeError(f"Parity failed at N=64 on {sname}: max_abs={max_abs}, min_cos={cos_min}")
            fname = f"{sname}__n{n}.npy"
            np.save(TRUNC_CACHE / fname, vecs.astype(np.float32))
            split_files[str(n)] = fname
        entries[sname] = {"n_queries": len(texts), "qids": qids, "files": split_files}

    manifest = {
        "code": "B4",
        "pad_length": PAD_LEN,
        "ns": NS,
        "seed": 42,
        "f200k_sub2000_indices": sub_idxs,
        "encoder": enc.info(),
        "verifications": verifications,
        "splits": {k: {"n_queries": v["n_queries"], "files": v["files"]} for k, v in entries.items()},
        "commit": get_git_head(ROOT),
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    (TRUNC_CACHE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def run_trunc_eval() -> dict:
    print("\n=== [2b/4] Mục 3.6: Đánh giá CPU cắt nội dung B4 ===", flush=True)
    dev_queries = json.load(open(ROOT / "eval" / "crawl_v2_dev_t2i_queries.json", encoding="utf-8"))["queries"]
    policy = load_gender_gt_policy(ROOT / "eval" / "gender_gt_policy.json")
    strict_cats = set(policy["policies"]["hybrid"].get("strict_categories", []))

    orig_shared = engine_mod._shared_model
    engine_mod._shared_model = lambda *args, **kwargs: (None, None)
    try:
        man = json.load(open(TRUNC_CACHE / "manifest.json", encoding="utf-8"))
        sub_idxs = man["f200k_sub2000_indices"]
        tasks = {}
        p4_crosscheck = {}

        # 1) crawl_v2_dev (rebuilt B4 index/crawl_v2_dev_gallery_siglip2)
        svc = engine_mod.AppSearchService(
            index_dir="index/crawl_v2_dev_gallery_siglip2",
            config_path="config.yaml",
            device="cpu",
            use_fast_ranking=True,
        )
        per_mo = {}
        per_v11 = {}
        for n in NS:
            v_raw = np.load(TRUNC_CACHE / f"crawl_v2_dev_raw__n{n}.npy")
            v_v11 = np.load(TRUNC_CACHE / f"crawl_v2_dev_v11__n{n}.npy")
            per_mo[n] = T._eval_crawl_dev_model_only(v_raw, svc.hnsw, svc.id_map, dev_queries, strict_cats)
            per_v11[n] = T._eval_crawl_dev_v11(v_v11, svc, dev_queries, strict_cats)
        tasks["crawl_v2_dev_model_only"] = T._summarize_task(NS, PAD_LEN, per_mo)
        tasks["crawl_v2_dev_cfg_v5_11"] = T._summarize_task(NS, PAD_LEN, per_v11)

        # 2) Fashion200K sub2000 (EN & VI v2)
        f200k_dir = TMP / "bench_fashion200k_B4"
        idmap_f = json.load(open(f200k_dir / "id_map.json", encoding="utf-8"))
        hn_f = FaissHNSWIndex.load(f200k_dir / "faiss_hnsw.bin", ef_search=128)
        qs_full = P.fashion200k_t2i(idmap_f, drop_leak=False)
        sub_qs = [qs_full[i] for i in sub_idxs]
        rels = [q["relevant"] for q in sub_qs]

        for lang_tag, npz_name in (("en", "fashion200k__t2i__B4__en__full.npz"), ("vi_v2", "fashion200k__t2i__B4__vi_v2__full.npz")):
            sname = f"f200k_sub2000_{lang_tag}"
            per_n = {}
            for n in NS:
                vecs = np.load(TRUNC_CACHE / f"{sname}__n{n}.npy")
                ranked = E.search(hn_f, vecs, 50, None, set())
                per_n[n] = E.metrics_for(ranked, rels, ks=(1, 5, 10, 50))
            tasks[sname] = T._summarize_task(NS, PAD_LEN, per_n)

            npz_p = OUT_DIR / "perquery" / npz_name
            if npz_p.exists():
                with np.load(npz_p) as d_p4:
                    p4_r10 = d_p4["r_at_10"][sub_idxs]
                    p4_ap10 = d_p4["ap_at_10"][sub_idxs]
                p4_crosscheck[sname] = {
                    "r@10_trunc_full": round(float(per_n[PAD_LEN]["r@10"].mean()), 6),
                    "r@10_p4_slice": round(float(p4_r10.mean()), 6),
                    "max_abs_diff_r10": round(float(np.max(np.abs(per_n[PAD_LEN]["r@10"] - p4_r10))), 6),
                    "map@10_trunc_full": round(float(per_n[PAD_LEN]["ap@10"].mean()), 6),
                    "map@10_p4_slice": round(float(p4_ap10.mean()), 6),
                    "max_abs_diff_ap10": round(float(np.max(np.abs(per_n[PAD_LEN]["ap@10"] - p4_ap10))), 6),
                }

        # Load B2 from existing p5_trunc_eval.json for side-by-side reference
        prev_p5 = json.load(open(DATA / "p5_trunc_eval.json", encoding="utf-8"))
        out = {
            "note": "Đánh giá cắt nội dung giữ nguyên pad_length=64 cho B4 (SigLIP2 10 epoch) trên tập dev crawl đầu tiên và 2.000 câu Fashion200K (seed=42).",
            "seed": 42,
            "commit": get_git_head(ROOT),
            "evaluated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "B4": {
                "pad_length": PAD_LEN,
                "ns": NS,
                "verifications": man["verifications"],
                "p4_crosscheck": p4_crosscheck,
                "tasks": tasks,
            },
            "B2": prev_p5["B2"],
        }
        out_p = OUT_DIR / "p5_trunc_eval_B4.json"
        out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        for tk, tv in tasks.items():
            row64 = tv["by_n"]["64"]
            row16 = tv["by_n"]["16"]
            row8 = tv["by_n"]["8"]
            print(f"  {tk:26s}: N_min={tv['n_min_drop_le_0_005']:2d} | N=8 R@10={row8['r@10']:.4f} | N=16 R@10={row16['r@10']:.4f} | N=64 R@10={row64['r@10']:.4f}, mAP@10={row64['map@10']:.4f}", flush=True)
        print(f"  P4 crosscheck: {p4_crosscheck}", flush=True)
        return out
    finally:
        engine_mod._shared_model = orig_shared


def run_hnsw_vs_exact() -> dict:
    print("\n=== [3/4] Mục 3.5: Đối chiếu FAISS HNSW (efSearch=128) vs Exact search trên crawl_v2_gallery (B4) ===", flush=True)
    gdir = ROOT / "index" / "crawl_v2_gallery"
    man = json.load(open(gdir / "manifest.json", encoding="utf-8"))
    E_gal = np.load(gdir / "image_embeddings.npy").astype(np.float32)
    hnsw = FaissHNSWIndex.load(gdir / "faiss_hnsw.bin", ef_search=128)
    n_gal = E_gal.shape[0]

    # Set 1: 250 T2I queries from crawl_v2_test (B4 cache)
    q_t2i = np.load(TMP / "bench_own_query_cache" / "B4" / "t2i_250.npy").astype(np.float32)
    # Set 2: 200 random gallery vectors (seed 42)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(n_gal, size=200, replace=False)
    q_i2i = E_gal[sample_idx].copy()

    def eval_set(Q: np.ndarray, label: str) -> dict:
        # Exact top-10 via inner product (L2-normalized -> cosine)
        S = Q @ E_gal.T
        exact_top10 = np.argsort(-S, axis=1)[:, :10]
        _, hnsw_top10 = hnsw.search(Q, top_k=10)
        overlaps = [len(set(exact_top10[i].tolist()) & set(hnsw_top10[i].tolist())) / 10.0 for i in range(len(Q))]
        exact_r1 = [int(exact_top10[i, 0] == hnsw_top10[i, 0]) for i in range(len(Q))]

        # Single-query HNSW search latency (warmup 20, measure all queries x 5 repeats)
        for i in range(min(20, len(Q))):
            hnsw.search(Q[i : i + 1], top_k=10)
        times_ms = []
        for _ in range(5):
            for i in range(len(Q)):
                t0 = time.perf_counter()
                hnsw.search(Q[i : i + 1], top_k=10)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times_ms)
        res = {
            "label": label,
            "n_queries": int(len(Q)),
            "recall_at_10_vs_exact": round(float(np.mean(overlaps)), 6),
            "recall_at_10_min": round(float(np.min(overlaps)), 6),
            "top1_match_rate": round(float(np.mean(exact_r1)), 6),
            "hnsw_search_ms_mean": round(float(arr.mean()), 4),
            "hnsw_search_ms_p50": round(float(np.percentile(arr, 50)), 4),
            "hnsw_search_ms_p95": round(float(np.percentile(arr, 95)), 4),
            "hnsw_search_ms_p99": round(float(np.percentile(arr, 99)), 4),
        }
        print(f"  {label}: R@10_vs_exact={res['recall_at_10_vs_exact']:.6f}, top1={res['top1_match_rate']:.6f}, search p50={res['hnsw_search_ms_p50']:.3f}ms, p95={res['hnsw_search_ms_p95']:.3f}ms", flush=True)
        return res

    out = {
        "gallery": "index/crawl_v2_gallery",
        "n_gallery": int(n_gal),
        "checkpoint_hash": man["checkpoint_hash"],
        "hnsw_ef_search": 128,
        "seed": 42,
        "commit": get_git_head(ROOT),
        "evaluated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "t2i_queries_250": eval_set(q_t2i, "crawl_v2_test_t2i_250"),
        "i2i_sample_200": eval_set(q_i2i, "crawl_v2_gallery_i2i_200"),
    }
    out_p = OUT_DIR / "hnsw_vs_exact_B4.json"
    out_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def run_en_vi_cosine_check() -> dict:
    print("\n=== [4/4] Mục 3.2.2: Cosine đôi EN/VI trên Fashion200K (B4) ===", flush=True)
    qdir = TMP / "bench_query_cache" / "B4"
    en = np.load(qdir / "f200k_t2i_en.npy").astype(np.float32)
    vi1 = np.load(qdir / "f200k_t2i_vi.npy").astype(np.float32)
    vi2 = np.load(qdir / "f200k_t2i_vi_v2.npy").astype(np.float32)
    cos_v1 = np.sum(en * vi1, axis=1)
    cos_v2 = np.sum(en * vi2, axis=1)
    # Also check B0 and B2 if available
    res = {
        "B4": {
            "n": int(len(en)),
            "en_vs_vi_v1_mean": round(float(cos_v1.mean()), 4),
            "en_vs_vi_v1_std": round(float(cos_v1.std()), 4),
            "en_vs_vi_v2_mean": round(float(cos_v2.mean()), 4),
            "en_vs_vi_v2_std": round(float(cos_v2.std()), 4),
        }
    }
    for code in ("B0", "B1", "B2"):
        p_en = ROOT / "index" / "bench_query_cache" / code / "f200k_t2i_en.npy"
        p_v1 = ROOT / "index" / "bench_query_cache" / code / "f200k_t2i_vi.npy"
        p_v2 = ROOT / "index" / "bench_query_cache" / code / "f200k_t2i_vi_v2.npy"
        if p_en.exists() and p_v1.exists():
            e0 = np.load(p_en).astype(np.float32)
            v1 = np.load(p_v1).astype(np.float32)
            c1 = np.sum(e0 * v1, axis=1)
            entry = {"n": int(len(e0)), "en_vs_vi_v1_mean": round(float(c1.mean()), 4), "en_vs_vi_v1_std": round(float(c1.std()), 4)}
            if p_v2.exists():
                v2 = np.load(p_v2).astype(np.float32)
                c2 = np.sum(e0 * v2, axis=1)
                entry["en_vs_vi_v2_mean"] = round(float(c2.mean()), 4)
                entry["en_vs_vi_v2_std"] = round(float(c2.std()), 4)
            res[code] = entry
    out_p = OUT_DIR / "en_vi_cosine_check.json"
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  EN/VI cosine: {res}", flush=True)
    return res


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    need_cap = not (OUT_DIR / "caption_ab_B4.json").exists()
    need_trunc = not (TRUNC_CACHE / "manifest.json").exists()
    if need_cap or need_trunc:
        enc = BenchEncoder("B4", device="cuda" if torch.cuda.is_available() else "cpu", verify_hash=True, low_mem=True)
        try:
            if need_cap:
                run_caption_ab_encode_and_eval(enc)
            if need_trunc:
                run_trunc_encode(enc)
        finally:
            enc.close()
            gc.collect()
    else:
        print("=== [1/4] & [2/4 encode] đã có sẵn — chạy thẳng phần CPU ===", flush=True)
    if not (OUT_DIR / "p5_trunc_eval_B4.json").exists():
        run_trunc_eval()
    run_hnsw_vs_exact()
    run_en_vi_cosine_check()
    print("\nALL PART 2 SUPPLEMENTAL MEASURES DONE.", flush=True)


if __name__ == "__main__":
    main()
