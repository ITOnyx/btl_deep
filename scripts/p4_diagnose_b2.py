"""
Pha 4 — Kiểm tra chẩn đoán bất thường B2 (SigLIP vit-2) trên nhánh văn bản (Text->Image).

Kiểm tra:
  1) Thông số vector đã cache ở index/bench_query_cache/B2/*.npy (norm, NaN/inf, độ tương đồng chéo,
     phân bố cosine với ảnh gallery Fashion200K B2).
  2) Tokenizer của SigLIP (AutoTokenizer vs AutoProcessor.tokenizer): pad_token_id, eos_token_id,
     input_ids cho câu EN và VI, max_length=128, padding='max_length'.
  3) So sánh vector text từ BenchEncoder('B2', low_mem=True) vs load_siglip_model (low_mem=False)
     và kiểm tra trọng số text_model / projection / position_embedding.
  4) Đối chứng trên toàn bộ 250 truy vấn của bộ crawl đầu tiên (eval/crawl_v2_test_t2i_queries.json)
     với index/_backup_vit2/crawl_v2_test_gallery bằng ĐÚNG đường p4_encode_queries.py, đối chiếu với
     reports/crawl_v2_test_eval/vit2_app/summary.json (model_only: R@1=0.2400, R@5=0.4360, R@10=0.5560, mAP@10=0.1725).

Lưu báo cáo JSON vào reports/hoan_thien/data/bench_b2_diagnosis.json.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import torch
from transformers import AutoProcessor, AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.benchmarks.encoders import BenchEncoder  # noqa: E402
from src.eval.metrics import compute_average_precision, is_item_relevant, load_gender_gt_policy  # noqa: E402
from src.index.faiss_index import FaissHNSWIndex  # noqa: E402

DATA = ROOT / "reports" / "hoan_thien" / "data"
OUT = DATA / "bench_b2_diagnosis.json"


def inspect_cached_arrays() -> dict:
    cache_dir = ROOT / "index" / "bench_query_cache" / "B2"
    img_emb = np.load(ROOT / "index" / "bench_fashion200k_B2" / "image_embeddings.npy")
    out = {}
    for name in ("f200k_t2i_en.npy", "f200k_t2i_vi.npy"):
        arr = np.load(cache_dir / name)
        norms = np.linalg.norm(arr, axis=1)
        # độ tương đồng giữa 500 cặp text ngẫu nhiên (kiểm collapse)
        sub = arr[:500]
        sim_tt = sub @ sub.T
        off = sim_tt[~np.eye(len(sub), dtype=bool)]
        # cosine giữa 200 text đầu và 500 ảnh đầu
        sim_ti = arr[:200] @ img_emb[:500].T
        out[name] = {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "has_nan_or_inf": bool(not np.all(np.isfinite(arr))),
            "norm_min": round(float(norms.min()), 6),
            "norm_max": round(float(norms.max()), 6),
            "text_text_cos_mean": round(float(off.mean()), 4),
            "text_text_cos_std": round(float(off.std()), 4),
            "text_img_cos_mean": round(float(sim_ti.mean()), 4),
            "text_img_cos_max": round(float(sim_ti.max()), 4),
            "text_img_cos_min": round(float(sim_ti.min()), 4),
        }
    return out


def inspect_tokenizer() -> dict:
    model_name = "google/siglip-so400m-patch14-224"
    tok_auto = AutoTokenizer.from_pretrained(model_name)
    proc = AutoProcessor.from_pretrained(model_name)
    tok_proc = proc.tokenizer
    samples = ["black knit midi dress", "red lace top", "áo thun nam màu đen", "váy đầm nữ màu đỏ"]
    a = tok_auto(samples, padding="max_length", truncation=True, max_length=128, return_tensors="pt")["input_ids"]
    b = tok_proc(samples, padding="max_length", truncation=True, max_length=128, return_tensors="pt")["input_ids"]
    p = proc(text=samples, padding="max_length", truncation=True, max_length=128, return_tensors="pt")["input_ids"]
    return {
        "auto_tokenizer_class": type(tok_auto).__name__,
        "proc_tokenizer_class": type(tok_proc).__name__,
        "pad_token_id": tok_auto.pad_token_id,
        "eos_token_id": tok_auto.eos_token_id,
        "auto_eq_proc_tokenizer": bool(torch.equal(a, b)),
        "auto_eq_proc_call": bool(torch.equal(a, p)),
        "sample_ids_first12": {s: a[i, :12].tolist() for i, s in enumerate(samples)},
        "sample_ids_last4": {s: a[i, -4:].tolist() for i, s in enumerate(samples)},
    }


def eval_crawl_v2_test_with_b2(enc: BenchEncoder) -> dict:
    gal_dir = ROOT / "index" / "_backup_vit2" / "crawl_v2_test_gallery"
    man = json.load(open(gal_dir / "manifest.json", encoding="utf-8"))
    id_map = json.load(open(gal_dir / "id_map.json", encoding="utf-8"))
    hn = FaissHNSWIndex.load(gal_dir / "faiss_hnsw.bin", ef_search=man["hnsw_params"]["ef_search"])

    t2i_queries = json.load(open(ROOT / "eval" / "crawl_v2_test_t2i_queries.json", encoding="utf-8"))["queries"]
    policy = load_gender_gt_policy(ROOT / "eval" / "gender_gt_policy.json")
    strict = set(policy["policies"]["hybrid"].get("strict_categories", []))

    texts = [q["query"] for q in t2i_queries]
    qvecs = enc.encode_texts(texts, batch_size=64)
    _, I = hn.search(np.ascontiguousarray(qvecs, dtype=np.float32), top_k=10)

    r1s, r5s, r10s, ap10s = [], [], [], []
    by_kind: dict[str, list[dict]] = {}
    for j, q in enumerate(t2i_queries):
        spec = q["spec"]
        top_items = [id_map[int(idx)] for idx in I[j] if idx >= 0]
        rel = [int(is_item_relevant(spec, r, "hybrid", strict)) for r in top_items[:10]]
        tot = sum(is_item_relevant(spec, m, "hybrid", strict) for m in id_map)
        r1 = float(any(rel[:1]))
        r5 = float(any(rel[:5]))
        r10 = float(any(rel[:10]))
        ap10 = compute_average_precision(rel, total_relevant=min(tot, 10)) if tot else 0.0
        r1s.append(r1)
        r5s.append(r5)
        r10s.append(r10)
        ap10s.append(ap10)
        by_kind.setdefault(q["kind"], []).append({"r1": r1, "r5": r5, "r10": r10, "ap10": ap10})

    ref = json.load(open(ROOT / "reports" / "crawl_v2_test_eval" / "vit2_app" / "summary.json", encoding="utf-8"))
    ref_all = ref["configs"]["t2i:model_only"]["all"]

    # So sánh thêm encode batch_size=1 vs batch_size=64 trên 250 câu crawl
    qvecs_b1 = enc.encode_texts(texts, batch_size=1)
    cos_b1_b64 = np.sum(qvecs * qvecs_b1, axis=1)

    return {
        "gallery_manifest_ckpt_hash": man["checkpoint_hash"],
        "n_gallery": len(id_map),
        "n_queries": len(t2i_queries),
        "b2_p4_path": {
            "r1": round(float(np.mean(r1s)), 4),
            "r5": round(float(np.mean(r5s)), 4),
            "r10": round(float(np.mean(r10s)), 4),
            "ap10": round(float(np.mean(ap10s)), 4),
        },
        "b2_p4_path_by_kind": {
            k: {m: round(float(np.mean([x[m] for x in v])), 4) for m in ("r1", "r5", "r10", "ap10")} | {"n": len(v)}
            for k, v in by_kind.items()
        },
        "reference_vit2_app_model_only": {
            "r1": ref_all["r1"],
            "r5": ref_all["r5"],
            "r10": ref_all["r10"],
            "ap10": ref_all["ap10"],
            "n": ref_all["n"],
        },
        "batch1_vs_batch64_cos_min": round(float(cos_b1_b64.min()), 6),
        "batch1_vs_batch64_cos_mean": round(float(cos_b1_b64.mean()), 6),
    }


def main() -> None:
    report: dict = {
        "python": sys.executable,
        "transformers": __import__("transformers").__version__,
        "measured_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    report["cached_arrays"] = inspect_cached_arrays()
    report["tokenizer_check"] = inspect_tokenizer()

    enc_new = BenchEncoder("B2", low_mem=True)
    try:
        report["encoder_info"] = enc_new.info()
        report["pos_embedding_shape"] = list(enc_new.model.siglip.text_model.embeddings.position_embedding.weight.shape)
        report["pos_ids_shape"] = list(enc_new.model.siglip.text_model.embeddings.position_ids.shape)
        report["crawl_v2_test_crosscheck"] = eval_crawl_v2_test_with_b2(enc_new)
        # Kiểm tra nhanh các câu ngắn EN / VI và câu mô tả kiểu train (dense caption)
        probe_texts = [
            "black knit midi dress",
            "váy đầm nữ màu đen",
            "áo sơ mi nam màu trắng",
            "một chiếc váy đầm nữ màu đen kiểu dáng thanh lịch",
            "red dress",
        ]
        pv_new = enc_new.encode_texts(probe_texts, batch_size=len(probe_texts))
    finally:
        enc_new.close()

    # Đối chiếu với đường nạp cũ (load_siglip_model) trên 5 câu probe
    enc_old = BenchEncoder("B2", low_mem=False)
    try:
        pv_old = enc_old.encode_texts(probe_texts, batch_size=len(probe_texts))
    finally:
        enc_old.close()

    cos_old_new = np.sum(pv_new * pv_old, axis=1)
    report["lowmem_vs_old_text_cos"] = {
        "min": round(float(cos_old_new.min()), 6),
        "mean": round(float(cos_old_new.mean()), 6),
        "max_abs_diff": float(np.max(np.abs(pv_new - pv_old))),
    }

    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
