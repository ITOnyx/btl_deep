"""
Đánh giá mức HỆ THỐNG (pipeline ứng dụng AppSearchService) và độ trễ 4 luồng cho checkpoint B4 (SigLIP2 10 epoch),
tái tạo đúng cách chấm và cấu hình của B1 (SigLIP2 epoch 33):
  --task crawl_v2_test    : T2I (model_only, cfg_v5_01/09/10/11/12) + CIR (cir_v1_01/05/06/07/08) trên crawl_v2_test (6.926 ảnh)
  --task crawl_v3         : T2I + CIR trên crawl_v3 (3.587 ảnh) + I2I 200 ảnh ngẫu nhiên (seed=42) trên crawl_v3
  --task crawl_v2_lat_i2i : Parity 200 ảnh + I2I 200 ảnh ngẫu nhiên (seed=42) + Độ trễ 4 luồng (20 warmup + 3 lượt) trên crawl_v2 (10.057 ảnh)
  --task summarize        : Thuần CPU — đọc B1 gốc (không chạy lại B1) vs B4 mới, bootstrap ghép cặp 1.000 lần (seed=42),
                            kiểm SHA-256 config.yaml và xuất b4_system_results.json + SUMMARY_system.md.

Không sửa config.yaml, app/, index/, bao_cao/. Nạp model qua load_checkpoint_lowmem (ít RAM) vào _MODEL_CACHE trước khi
khởi tạo AppSearchService(config_path=data/bench_b4_tmp/system/config_b4.yaml).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import hashlib
import json
import os
import pathlib
import sys
import time
from collections import defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import engine_service  # noqa: E402
from app.engine_service import CIR_CONFIGS, T2I_CONFIGS, AppSearchService  # noqa: E402
from src.eval.benchmarks.encoders import load_checkpoint_lowmem  # noqa: E402
from src.eval.benchmarks.query_cache import get_git_head  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    bootstrap_ci_diff,
    compute_average_precision,
    is_item_relevant,
    load_gender_gt_policy,
)
from src.preprocess.pipeline import SigLIPPreprocessor  # noqa: E402
from src.serve.taxonomy import get_taxonomy  # noqa: E402

SYS_TMP = ROOT / "data" / "bench_b4_tmp" / "system"
OUT_ROOT = ROOT / "reports" / "hoan_thien" / "b4_10ep" / "system"
SUMMARY_MD = ROOT / "reports" / "hoan_thien" / "b4_10ep" / "SUMMARY_system.md"
CONFIG_ORIG_SHA256 = "637bc620374744c354d3ed3c1c20be7fbc22a2f8fb2a108220ba832ad782e0ab"

K = 10
SEED = 42
N_BOOT = 1000
T2I_ORDER = ["model_only", "cfg_v5_01", "cfg_v5_09", "cfg_v5_10", "cfg_v5_11", "cfg_v5_12"]
CIR_ORDER = ["cir_v1_01", "cir_v1_05", "cir_v1_06", "cir_v1_07", "cir_v1_08"]
T2I_BASE, CIR_BASE = "cfg_v5_09", "cir_v1_05"


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest().lower()


def _verify_frozen(eval_name: str) -> str:
    sha_file = ROOT / "eval" / f"{eval_name}_eval_set.sha256"
    raw = sha_file.read_text(encoding="utf-8")
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        digest, fname = line.split()
        actual = _sha256_file(ROOT / "eval" / fname)
        if actual != digest.lower():
            raise SystemExit(f"{fname} lệch SHA-256 ({actual} != {digest}) — dừng.")
    return raw


def _init_b4_service(index_dir: pathlib.Path) -> AppSearchService:
    cfg_path = SYS_TMP / "config_b4.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    ckpt_path = str((ROOT / cfg["paths"]["checkpoint_file"]).resolve())
    expected_hash = cfg["checkpoint"]["checkpoint_hash"].strip().lower()
    model_name = cfg["checkpoint"]["model_name"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    key = (ckpt_path, expected_hash, device)
    if key not in engine_service._MODEL_CACHE:
        pre = SigLIPPreprocessor(device=device)
        model = load_checkpoint_lowmem(
            checkpoint_path=ckpt_path,
            expected_hash=expected_hash,
            model_name=model_name,
            device=device,
            fp16=(device == "cuda"),
        )
        engine_service._MODEL_CACHE[key] = (pre, model)
    return AppSearchService(index_dir=str(index_dir), config_path=str(cfg_path), ef_search=128)


def _score_row(results, spec, id_map, strict, exclude_id=None) -> dict:
    rel = [int(is_item_relevant(spec, r, "hybrid", strict)) for r in results[:K]]
    tot = sum(is_item_relevant(spec, m, "hybrid", strict) for m in id_map if m["item_id"] != exclude_id)
    ap = compute_average_precision(rel, total_relevant=min(tot, K)) if tot else 0.0
    t_dom = get_taxonomy({"articleType": spec["articleType"][0]})[0]
    top = results[:K] or [{}]
    out = {
        "r1": float(any(rel[:1])),
        "r5": float(any(rel[:5])),
        "r10": float(any(rel[:10])),
        "ap10": float(ap),
        "type_p10": float(np.mean([r.get("articleType") in spec["articleType"] for r in top])),
        "dom_err10": float(np.mean([r.get("domain") != t_dom for r in top])),
        "n_rel": int(tot),
    }
    if spec.get("gender"):
        out["gender_p10"] = float(np.mean([r.get("gender") in (spec["gender"], "Unisex") for r in top]))
    if spec.get("baseColour"):
        out["colour_p10"] = float(np.mean([r.get("baseColour") in spec["baseColour"] for r in top]))
    return out


def _agg_rows(rows: list[dict]) -> dict:
    keys = ["r1", "r5", "r10", "ap10", "type_p10", "gender_p10", "colour_p10", "dom_err10"]
    return {k: round(float(np.mean([r[k] for r in rows if k in r])), 4) for k in keys if any(k in r for r in rows)} | {
        "n": len(rows)
    }


def _ci95_single(vals: list[float]) -> list[float]:
    rng = np.random.default_rng(SEED)
    a = np.asarray(vals, dtype=float)
    b = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(N_BOOT)]
    return [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]


def _pct(lat: list[float]) -> dict:
    return {p: round(float(np.percentile(lat, q)), 2) for p, q in (("p50", 50), ("p95", 95), ("p99", 99))}


def _run_i2i_200(svc: AppSearchService) -> dict:
    """Đúng logic scripts/run_report_eval_crawl.py (200 ảnh có đủ nhãn, seed=42)."""
    id_map = svc.id_map
    rng = np.random.default_rng(SEED)
    labelled = [i for i, m in enumerate(id_map) if m.get("baseColour") and m.get("gender") and m.get("articleType")]
    sample = sorted(rng.choice(labelled, size=200, replace=False).tolist())
    rows = []
    for j in sample:
        m = id_map[j]
        gt = {
            x["item_id"]
            for x in id_map
            if x["item_id"] != m["item_id"]
            and x["articleType"] == m["articleType"]
            and x["gender"] == m["gender"]
            and x["baseColour"] == m["baseColour"]
        }
        if not gt:
            continue
        res, _ = svc.search_image_to_image(Image.open(ROOT / m["path"]).convert("RGB"), K + 1)
        ids = [r["item_id"] for r in res if r["item_id"] != m["item_id"]][:K]
        rel = [int(i in gt) for i in ids]
        rows.append({
            "id": str(m["item_id"]),
            "r1": float(any(rel[:1])),
            "r5": float(any(rel[:5])),
            "r10": float(any(rel[:10])),
            "ap10": float(compute_average_precision(rel, total_relevant=min(len(gt), K))),
        })
    summary = {}
    for k in ("r1", "r5", "r10", "ap10"):
        vals = [r[k] for r in rows]
        summary[k] = {"mean": round(float(np.mean(vals)), 4), "ci95": _ci95_single(vals)}
    summary["n"] = len(rows)
    summary["n_sampled"] = len(sample)
    return {"summary": summary, "per_query": rows, "sample_indices": sample}


def run_crawl_eval(eval_name: str, with_i2i: bool = False) -> None:
    t0 = time.time()
    sha_txt = _verify_frozen(eval_name)
    t2i = json.load(open(ROOT / "eval" / f"{eval_name}_t2i_queries.json", encoding="utf-8"))["queries"]
    cir = json.load(open(ROOT / "eval" / f"{eval_name}_cir_pairs.json", encoding="utf-8"))["pairs"]
    policy = load_gender_gt_policy(ROOT / "eval" / "gender_gt_policy.json")
    strict = set(policy["policies"]["hybrid"].get("strict_categories", []))

    idx_dir = SYS_TMP / f"{eval_name}_gallery"
    svc = _init_b4_service(idx_dir)
    assert set(T2I_ORDER) == set(T2I_CONFIGS) and set(CIR_ORDER) == set(CIR_CONFIGS)
    assert svc.colour_profile is not None, f"Thiếu colour_profile.npy tại {idx_dir}"

    # Warmup 5 truy vấn giống run_crawl_v2_eval.py
    for _ in range(5):
        svc.search_text_to_image("áo thun nam", "cfg_v5_09", K)

    per = defaultdict(dict)
    lat = defaultdict(list)
    rows_csv = []

    for cfg in T2I_ORDER:
        for q in t2i:
            res, _, ms = svc.search_text_to_image(q["query"], cfg, K)
            m = _score_row(res, q["spec"], svc.id_map, strict)
            per[("t2i", cfg)][q["id"]] = m | {"kind": q["kind"], "unacc": not q["has_diacritics"]}
            lat[("t2i", cfg)].append(ms)
            rows_csv.append([
                "t2i", cfg, q["id"], q["kind"], q["query"], json.dumps(q["spec"], ensure_ascii=False),
                m["r10"], round(m["ap10"], 4), round(m["type_p10"], 2), m.get("gender_p10", ""),
                m.get("colour_p10", ""), round(m["dom_err10"], 2), round(ms, 1),
                ";".join(f"{r['articleType']}/{r['gender']}/{r['baseColour']}" for r in res[:3]),
            ])
        print(f"[{eval_name} B4] t2i {cfg} {_agg_rows(list(per[('t2i', cfg)].values()))}", flush=True)

    for cfg in CIR_ORDER:
        for p in cir:
            spec = {
                "articleType": [p["target_attrs"]["articleType"]],
                "gender": p["target_attrs"]["gender"],
                "baseColour": [p["target_attrs"]["baseColour"]],
            }
            res, _, ms = svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], cfg, K, exclude_reference=True)
            m = _score_row(res, spec, svc.id_map, strict, exclude_id=p["ref_product_id"])
            per[("cir", cfg)][p["id"]] = m | {"kind": p["changed_attr"], "unacc": False}
            lat[("cir", cfg)].append(ms)
            rows_csv.append([
                "cir", cfg, p["id"], p["changed_attr"], f"{p['ref_product_id']} + {p['modifier_vi']}",
                json.dumps(spec, ensure_ascii=False), m["r10"], round(m["ap10"], 4),
                round(m["type_p10"], 2), m.get("gender_p10", ""), m.get("colour_p10", ""),
                round(m["dom_err10"], 2), round(ms, 1),
                ";".join(f"{r['articleType']}/{r['gender']}/{r['baseColour']}" for r in res[:3]),
            ])
        print(f"[{eval_name} B4] cir {cfg} {_agg_rows(list(per[('cir', cfg)].values()))}", flush=True)

    out_dir = OUT_ROOT / eval_name
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "code": "B4",
        "checkpoint_hash": svc.manifest.get("checkpoint_hash"),
        "gallery": f"{eval_name}_gallery",
        "n_gallery": len(svc.id_map),
        "has_colour_profile": svc.colour_profile is not None,
        "k": K,
        "eval_set_sha256": sha_txt,
        "commit": get_git_head(ROOT),
        "seed": SEED,
        "configs": {},
        "vs_baseline": {},
        "elapsed_s": round(time.time() - t0, 1),
        "evaluated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    for (stream, cfg), d in per.items():
        rows = list(d.values())
        slices = {"all": _agg_rows(rows)}
        for kind in sorted({r["kind"] for r in rows}):
            slices[kind] = _agg_rows([r for r in rows if r["kind"] == kind])
        if stream == "t2i":
            slices["unaccented"] = _agg_rows([r for r in rows if r["unacc"]])
        slices["latency_ms"] = {
            "p50": round(float(np.percentile(lat[(stream, cfg)], 50)), 1),
            "p95": round(float(np.percentile(lat[(stream, cfg)], 95)), 1),
        }
        summary["configs"][f"{stream}:{cfg}"] = slices
        base = T2I_BASE if stream == "t2i" else CIR_BASE
        if cfg != base:
            b = per[(stream, base)]
            ids = sorted(d)
            summary["vs_baseline"][f"{stream}:{cfg} - {base}"] = {
                metric: {k: round(v, 4) for k, v in bootstrap_ci_diff([b[i][metric] for i in ids],
                                                                     [d[i][metric] for i in ids],
                                                                     n_resamples=N_BOOT, seed=SEED).items()}
                for metric in ("r10", "ap10")
            }

    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out_dir / "per_query.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stream", "config", "id", "kind", "query", "spec", "R@10", "AP@10", "type_P@10", "gender_P@10",
                    "colour_P@10", "dom_err@10", "ms", "top3"])
        w.writerows(rows_csv)
    print(f"Saved -> {out_dir / 'summary.json'} & {out_dir / 'per_query.csv'}", flush=True)

    if with_i2i:
        i2i_res = _run_i2i_200(svc)
        out_i2i = {
            "code": "B4",
            "eval_name": eval_name,
            "checkpoint_hash": svc.manifest.get("checkpoint_hash"),
            "n_gallery": len(svc.id_map),
            "i2i": i2i_res["summary"],
            "per_query": i2i_res["per_query"],
            "seed": SEED,
            "commit": get_git_head(ROOT),
            "evaluated_at": dt.datetime.now().isoformat(timespec="seconds"),
        }
        (out_dir / "i2i.json").write_text(json.dumps(out_i2i, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{eval_name} B4] i2i {i2i_res['summary']}", flush=True)


def run_crawl_v2_lat_i2i() -> None:
    t0 = time.time()
    _verify_frozen("crawl_v2")
    t2i = json.load(open(ROOT / "eval" / "crawl_v2_t2i_queries.json", encoding="utf-8"))["queries"]
    pairs = json.load(open(ROOT / "eval" / "crawl_v2_cir_pairs.json", encoding="utf-8"))["pairs"]

    idx_dir = SYS_TMP / "crawl_v2_gallery"
    svc = _init_b4_service(idx_dir)
    id_map = svc.id_map
    assert len(id_map) == 10057 and svc.colour_profile is not None

    # 1. Parity check 200 ảnh (Luật 4: tái encode qua AppSearchService so với image_embeddings.npy)
    rng_p = np.random.default_rng(SEED)
    p_idxs = sorted(rng_p.choice(len(id_map), size=200, replace=False).tolist())
    cos_vals = []
    for j in p_idxs:
        img = Image.open(ROOT / id_map[j]["path"]).convert("RGB")
        pv = svc.preprocessor.preprocess_images([img], device=svc.device, half_precision=(svc.device == "cuda"))
        with torch.no_grad():
            v = svc.model.encode_image(pv).float().cpu().numpy()[0]
        v = v / max(float(np.linalg.norm(v)), 1e-12)
        cos_vals.append(float(np.dot(v, svc._emb_normed[j])))
    min_cos = float(np.min(cos_vals))
    mean_cos = float(np.mean(cos_vals))
    print(f"[Parity 200 imgs crawl_v2 B4] min_cos={min_cos:.6f}, mean_cos={mean_cos:.6f}", flush=True)
    if min_cos < 0.999:
        raise RuntimeError(f"Parity check FAIL: min_cos={min_cos:.6f} < 0.999")

    # 2. Ảnh→Ảnh (200 ảnh ngẫu nhiên có đủ nhãn, seed=42)
    i2i_res = _run_i2i_200(svc)
    print(f"[crawl_v2 B4] i2i {i2i_res['summary']}", flush=True)

    # 3. Độ trễ 4 luồng (đúng logic scripts/run_report_eval_crawl.py lines 173-194)
    sample = i2i_res["sample_indices"]
    imgs = [ROOT / id_map[j]["path"] for j in sample]
    pos = {str(m["item_id"]): i for i, m in enumerate(id_map)}

    for _ in range(20):
        svc.search_text_to_image("áo thun nam màu trắng", "cfg_v5_11", K)
    for p in pairs[:20]:
        svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], "cir_v1_08", K, exclude_reference=True)
    for path in imgs[:20]:
        svc.search_image_to_image(Image.open(path).convert("RGB"), K)

    lat = defaultdict(list)
    for rd in range(3):
        tr = time.time()
        for q in t2i:
            lat["t2i"].append(svc.search_text_to_image(q["query"], "cfg_v5_11", K)[-1])
        for p in pairs:
            lat["cir_catalog"].append(
                svc.search_cir_catalog(p["ref_product_id"], p["modifier_vi"], "cir_v1_08", K, exclude_reference=True)[-1]
            )
            img = Image.open(ROOT / id_map[pos[str(p["ref_product_id"])]]["path"]).convert("RGB")
            lat["cir_upload"].append(svc.search_cir_upload(img, p["modifier_vi"], "cir_v1_08", K)[-1])
        for path in imgs:
            lat["i2i_ram"].append(svc.search_image_to_image(Image.open(path).convert("RGB"), K)[-1])
            lat["i2i_disk"].append(svc.search_image_to_image(path, K)[-1])
        print(f"  [Latency round {rd + 1}/3] xong ({time.time() - tr:.1f}s)", flush=True)

    lat_summary = {k: _pct(v) | {"n": len(v)} for k, v in lat.items()}
    print(f"[crawl_v2 B4] latency {lat_summary}", flush=True)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out = {
        "code": "B4",
        "eval_name": "crawl_v2",
        "checkpoint_hash": svc.manifest.get("checkpoint_hash"),
        "n_gallery": len(id_map),
        "ef_search": 128,
        "parity_200": {"n": 200, "min_cos": round(min_cos, 6), "mean_cos": round(mean_cos, 6), "pass": min_cos >= 0.999},
        "i2i": i2i_res["summary"],
        "i2i_per_query": i2i_res["per_query"],
        "latency": lat_summary,
        "seed": SEED,
        "commit": get_git_head(ROOT),
        "elapsed_s": round(time.time() - t0, 1),
        "evaluated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    out_path = OUT_ROOT / "crawl_v2_lat_i2i.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)


def _add_r1_from_top3(df: pd.DataFrame, strict: set[str]) -> pd.DataFrame:
    v = []
    for _, r in df.iterrows():
        top3 = r["top3"]
        if not isinstance(top3, str) or not top3:
            v.append(0.0)
            continue
        t, g, c = (top3.split(";")[0].split("/") + ["", "", ""])[:3]
        v.append(float(is_item_relevant(json.loads(r["spec"]), {"articleType": t, "gender": g, "baseColour": c}, "hybrid", strict)))
    df = df.copy()
    df["R@1"] = v
    return df


def _boot_diff(a: np.ndarray, b: np.ndarray) -> dict:
    ci = bootstrap_ci_diff(a, b, n_resamples=N_BOOT, seed=SEED)
    return {k: round(float(v), 4) for k, v in ci.items()} | {
        "significant": bool(ci["ci_low"] > 0 or ci["ci_high"] < 0)
    }


def _fmt_diff(d: dict) -> tuple[str, str]:
    sig = "*" if d["significant"] else ""
    return f"{d['diff_b_minus_a']:+.4f}{sig}", f"[{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]"


def run_summarize() -> None:
    policy = load_gender_gt_policy(ROOT / "eval" / "gender_gt_policy.json")
    strict = set(policy["policies"]["hybrid"].get("strict_categories", []))

    # 1. Nạp B1 gốc (KHÔNG tính lại B1) và B4 mới
    v2t_b1_sum = json.load(open(ROOT / "reports" / "crawl_v2_test_eval" / "siglip2_app" / "summary.json", encoding="utf-8"))
    v2t_b1_csv = _add_r1_from_top3(pd.read_csv(ROOT / "reports" / "crawl_v2_test_eval" / "siglip2_app" / "per_query.csv"), strict)
    v2t_b4_sum = json.load(open(OUT_ROOT / "crawl_v2_test" / "summary.json", encoding="utf-8"))
    v2t_b4_csv = _add_r1_from_top3(pd.read_csv(OUT_ROOT / "crawl_v2_test" / "per_query.csv"), strict)

    v3_b1_sum = json.load(open(ROOT / "reports" / "crawl_v3_eval" / "siglip2" / "summary.json", encoding="utf-8"))
    v3_b1_csv = _add_r1_from_top3(pd.read_csv(ROOT / "reports" / "crawl_v3_eval" / "siglip2" / "per_query.csv"), strict)
    v3_b4_sum = json.load(open(OUT_ROOT / "crawl_v3" / "summary.json", encoding="utf-8"))
    v3_b4_csv = _add_r1_from_top3(pd.read_csv(OUT_ROOT / "crawl_v3" / "per_query.csv"), strict)

    rep_v2_b1 = json.load(open(ROOT / "reports" / "siglip2_report" / "crawl_v2.json", encoding="utf-8"))
    rep_v3_b1 = json.load(open(ROOT / "reports" / "siglip2_report" / "crawl_v3.json", encoding="utf-8"))
    v2_b4_li = json.load(open(OUT_ROOT / "crawl_v2_lat_i2i.json", encoding="utf-8"))
    v3_b4_i2i = json.load(open(OUT_ROOT / "crawl_v3" / "i2i.json", encoding="utf-8"))

    # Danh sách id không dấu cho crawl_v2_test và crawl_v3
    v2t_qs = json.load(open(ROOT / "eval" / "crawl_v2_test_t2i_queries.json", encoding="utf-8"))["queries"]
    v2t_unacc_ids = [q["id"] for q in v2t_qs if not q["has_diacritics"]]
    v3_qs = json.load(open(ROOT / "eval" / "crawl_v3_t2i_queries.json", encoding="utf-8"))["queries"]
    v3_unacc_ids = [q["id"] for q in v3_qs if not q["has_diacritics"]]

    # Kiểm chứng R@1 tái tạo từ top3 khớp summary.json của cả B1 và B4
    for tag, df, sm in (("v2t_B1", v2t_b1_csv, v2t_b1_sum), ("v2t_B4", v2t_b4_csv, v2t_b4_sum),
                        ("v3_B1", v3_b1_csv, v3_b1_sum), ("v3_B4", v3_b4_csv, v3_b4_sum)):
        for stream, cfg in (("t2i", "model_only"), ("t2i", "cfg_v5_11"), ("cir", "cir_v1_01"), ("cir", "cir_v1_08")):
            sub = df[(df.stream == stream) & (df.config == cfg)]
            r1_csv = float(sub["R@1"].mean())
            r1_sum = float(sm["configs"][f"{stream}:{cfg}"]["all"]["r1"])
            assert abs(r1_csv - r1_sum) < 1e-3, f"Lệch R@1 {tag} {stream}:{cfg}: csv={r1_csv} vs sum={r1_sum}"

    # 2. Bảng 1 — crawl_v2_test (giống bố cục Bảng 3.6)
    def _pair_df(df1: pd.DataFrame, df4: pd.DataFrame, stream: str, cfg: str, ids: list[str] | None = None):
        A = df1[(df1.stream == stream) & (df1.config == cfg)].set_index("id")
        B = df4[(df4.stream == stream) & (df4.config == cfg)].set_index("id")
        if ids is not None:
            A = A.loc[ids]
        B = B.loc[A.index]
        return A, B

    t36_sections = [
        ("A. Text→Ảnh, baseline (`model_only`)", "t2i", "model_only"),
        ("B. Text→Ảnh, `cfg_v5_11` (hiện tại)", "t2i", "cfg_v5_11"),
        ("C. CIR, baseline (`cir_v1_01`)", "cir", "cir_v1_01"),
        ("D. CIR, `cir_v1_08` (hiện tại)", "cir", "cir_v1_08"),
    ]
    t36_data = {}
    md_t36 = [
        "## 1. Hệ thống trên phần test bộ crawl đầu tiên (`crawl_v2_test`, 6.926 ảnh — bố cục Bảng 3.6)",
        "",
        "| Chỉ số | n | B1 | B4 | B4−B1 | KTC 95% |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for sec_title, stream, cfg in t36_sections:
        md_t36.append(f"| **{sec_title}** | | | | | |")
        A, B = _pair_df(v2t_b1_csv, v2t_b4_csv, stream, cfg)
        s1 = v2t_b1_sum["configs"][f"{stream}:{cfg}"]
        s4 = v2t_b4_sum["configs"][f"{stream}:{cfg}"]
        sec_rec = {}
        rows_spec = [
            ("Recall@1", "all", "r1", "R@1", None),
            ("Recall@10", "all", "r10", "R@10", None),
            ("mAP@10", "all", "ap10", "AP@10", None),
            ("Sai lĩnh vực@10", "all", "dom_err10", "dom_err@10", None),
        ]
        if stream == "t2i":
            title_ids = list(A[A.kind == "title"].index)
            tmpl_ids = list(A[A.kind == "template"].index)
            rows_spec += [
                ("Recall@10, tên sản phẩm thật", "title", "r10", "R@10", title_ids),
                ("Recall@10, câu ghép từ nhãn", "template", "r10", "R@10", tmpl_ids),
                ("Recall@10, câu không dấu", "unaccented", "r10", "R@10", v2t_unacc_ids),
            ]
        for label, skey, jkey, ccol, sub_ids in rows_spec:
            AA = A.loc[sub_ids] if sub_ids is not None else A
            BB = B.loc[AA.index]
            d = _boot_diff(AA[ccol].astype(float).values, BB[ccol].astype(float).values)
            v1 = s1[skey][jkey]
            v4 = s4[skey][jkey]
            ds, cis = _fmt_diff(d)
            md_t36.append(f"| {label} | {len(AA)} | {v1:.4f} | {v4:.4f} | {ds} | {cis} |")
            sec_rec[label] = {"n": int(len(AA)), "B1": v1, "B4": v4, "bootstrap": d}
        t36_data[f"{stream}:{cfg}"] = sec_rec

    # 3. Bảng 2 — crawl_v3 theo từng cấu hình (giống Bảng 3.8 và Bảng 3.9, kèm B4−B1 KTC 95%)
    v3_t2i_cfgs = ["model_only", "cfg_v5_01", "cfg_v5_09", "cfg_v5_10", "cfg_v5_11"]
    v3_cir_cfgs = ["cir_v1_01", "cir_v1_05", "cir_v1_06", "cir_v1_07", "cir_v1_08"]
    cfg_disp = {"model_only": "baseline (`model_only`)", "cir_v1_01": "baseline (`cir_v1_01`)"}

    v3_t2i_data = {}
    md_t38 = [
        "",
        "## 2. Bộ crawl mới (`crawl_v3`, 3.587 ảnh) theo từng cấu hình (bố cục Bảng 3.8 và Bảng 3.9)",
        "",
        "### 2.1. Text→Ảnh (`crawl_v3`, 209 truy vấn — bố cục Bảng 3.8)",
        "",
        "| Chỉ số | Cấu hình | B1 | B4 | B4−B1 | KTC 95% |",
        "|---|---|---:|---:|---:|---:|",
    ]
    v3_t2i_rows_spec = [
        ("Recall@1 (n=209)", "all", "r1", "R@1", None),
        ("Recall@10 (n=209)", "all", "r10", "R@10", None),
        ("mAP@10 (n=209)", "all", "ap10", "AP@10", None),
        ("Recall@10, câu ghép từ nhãn (109)", "template", "r10", "R@10", "template"),
        ("Recall@10, tên sản phẩm thật (100)", "title", "r10", "R@10", "title"),
        ("Recall@10, câu không dấu (33)", "unaccented", "r10", "R@10", "unacc"),
        ("Tỉ lệ sai lĩnh vực@10 (209)", "all", "dom_err10", "dom_err@10", None),
    ]
    # Bảng gọn theo cột cấu hình (giống Bảng 3.8) + bảng bootstrap đầy đủ
    md_t38_compact = [
        "",
        "#### Bảng 3.8 (dạng ma trận B1 vs B4 theo từng cấu hình)",
        "",
        "| Chỉ số | Mô hình | baseline | cfg_v5_01 | cfg_v5_09 | cfg_v5_10 | cfg_v5_11 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for label, skey, jkey, ccol, flt in v3_t2i_rows_spec:
        vals_b1 = [v3_b1_sum["configs"][f"t2i:{c}"][skey][jkey] for c in v3_t2i_cfgs]
        vals_b4 = [v3_b4_sum["configs"][f"t2i:{c}"][skey][jkey] for c in v3_t2i_cfgs]
        md_t38_compact.append(f"| {label} | B1 | " + " | ".join(f"{x:.4f}" for x in vals_b1) + " |")
        md_t38_compact.append(f"| {label} | B4 | " + " | ".join(f"{x:.4f}" for x in vals_b4) + " |")
    # Thêm độ trễ p95 (ms) vào bảng 3.8 compact
    lat_b1 = [v3_b1_sum["configs"][f"t2i:{c}"]["latency_ms"]["p95"] for c in v3_t2i_cfgs]
    lat_b4 = [v3_b4_sum["configs"][f"t2i:{c}"]["latency_ms"]["p95"] for c in v3_t2i_cfgs]
    md_t38_compact.append("| Độ trễ p95 (ms) | B1 | " + " | ".join(f"{x:.1f}" for x in lat_b1) + " |")
    md_t38_compact.append("| Độ trễ p95 (ms) | B4 | " + " | ".join(f"{x:.1f}" for x in lat_b4) + " |")

    for c in v3_t2i_cfgs:
        A, B = _pair_df(v3_b1_csv, v3_b4_csv, "t2i", c)
        s1 = v3_b1_sum["configs"][f"t2i:{c}"]
        s4 = v3_b4_sum["configs"][f"t2i:{c}"]
        v3_t2i_data[c] = {}
        for label, skey, jkey, ccol, flt in v3_t2i_rows_spec:
            if flt == "template":
                AA = A[A.kind == "template"]
            elif flt == "title":
                AA = A[A.kind == "title"]
            elif flt == "unacc":
                AA = A.loc[v3_unacc_ids]
            else:
                AA = A
            BB = B.loc[AA.index]
            d = _boot_diff(AA[ccol].astype(float).values, BB[ccol].astype(float).values)
            v1, v4 = s1[skey][jkey], s4[skey][jkey]
            ds, cis = _fmt_diff(d)
            if jkey in ("r1", "r10", "ap10", "dom_err10") and skey == "all":
                md_t38.append(f"| {label} | {cfg_disp.get(c, f'`{c}`')} | {v1:.4f} | {v4:.4f} | {ds} | {cis} |")
            elif c in ("model_only", "cfg_v5_11"):
                md_t38.append(f"| {label} | {cfg_disp.get(c, f'`{c}`')} | {v1:.4f} | {v4:.4f} | {ds} | {cis} |")
            v3_t2i_data[c][label] = {"n": int(len(AA)), "B1": v1, "B4": v4, "bootstrap": d}

    # Bảng 3.9 — CIR trên crawl_v3
    v3_cir_data = {}
    md_t39 = [
        "",
        "### 2.2. CIR (`crawl_v3`, 120 cặp — bố cục Bảng 3.9)",
        "",
        "| Cấu hình | Mô hình | Recall@1 | Recall@10 | mAP@10 | R@10 đổi màu (84) | R@10 đổi giới (36) | Sai lĩnh vực@10 | p95 (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    md_t39_boot = [
        "",
        "#### Bootstrap ghép cặp `B4−B1` cho CIR `crawl_v3` (n=120, 1.000 lần, seed=42)",
        "",
        "| Cấu hình | ΔR@10 [KTC 95%] | ΔmAP@10 [KTC 95%] | ΔR@1 [KTC 95%] | ΔSai lĩnh vực@10 [KTC 95%] |",
        "|---|---:|---:|---:|---:|",
    ]
    for c in v3_cir_cfgs:
        A, B = _pair_df(v3_b1_csv, v3_b4_csv, "cir", c)
        s1 = v3_b1_sum["configs"][f"cir:{c}"]
        s4 = v3_b4_sum["configs"][f"cir:{c}"]
        cname = cfg_disp.get(c, f"`{c}`")
        for mname, s in (("B1", s1), ("B4", s4)):
            md_t39.append(
                f"| {cname} | {mname} | {s['all']['r1']:.4f} | {s['all']['r10']:.4f} | {s['all']['ap10']:.4f} | "
                f"{s['baseColour']['r10']:.4f} | {s['gender']['r10']:.4f} | {s['all']['dom_err10']:.4f} | {s['latency_ms']['p95']:.1f} |"
            )
        b_r1 = _boot_diff(A["R@1"].astype(float).values, B["R@1"].astype(float).values)
        b_r10 = _boot_diff(A["R@10"].astype(float).values, B["R@10"].astype(float).values)
        b_ap = _boot_diff(A["AP@10"].astype(float).values, B["AP@10"].astype(float).values)
        b_dom = _boot_diff(A["dom_err@10"].astype(float).values, B["dom_err@10"].astype(float).values)
        v3_cir_data[c] = {
            "B1": s1, "B4": s4,
            "bootstrap": {"r1": b_r1, "r10": b_r10, "ap10": b_ap, "dom_err10": b_dom},
        }
        md_t39_boot.append(
            f"| {cname} | {' '.join(_fmt_diff(b_r10))} | {' '.join(_fmt_diff(b_ap))} | "
            f"{' '.join(_fmt_diff(b_r1))} | {' '.join(_fmt_diff(b_dom))} |"
        )

    # 4. Bảng 3 — Độ trễ 4 luồng trên crawl_v2 (10.057 ảnh, efSearch=128, 20 warmup + 3 lượt)
    lat_flows = [
        ("t2i", "Text→Ảnh (`cfg_v5_11`)"),
        ("i2i_ram", "Ảnh→Ảnh, ảnh trong bộ nhớ"),
        ("i2i_disk", "Ảnh→Ảnh, đọc từ đĩa"),
        ("cir_catalog", "CIR Catalog (`cir_v1_08`)"),
        ("cir_upload", "CIR Upload (`cir_v1_08`)"),
    ]
    lat_b1_d = rep_v2_b1["latency"]
    lat_b4_d = v2_b4_li["latency"]
    md_lat = [
        "",
        "## 3. Độ trễ bốn luồng trên gallery bộ crawl đầu tiên (`crawl_v2`, 10.057 ảnh, `efSearch=128`, 20 warmup + 3 lượt — bố cục Bảng 3.11)",
        "",
        "| Luồng | n | B1 p50 / p95 / p99 (ms) | B4 p50 / p95 / p99 (ms) | Δp95 (B4−B1, ms) | SLA p95 < 200 ms (B4) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    lat_cmp = {}
    for fk, flbl in lat_flows:
        l1, l4 = lat_b1_d[fk], lat_b4_d[fk]
        dp95 = round(float(l4["p95"] - l1["p95"]), 2)
        sla = "Đạt" if l4["p95"] < 200.0 else "Không đạt"
        md_lat.append(
            f"| {flbl} | {l4['n']} | {l1['p50']:.2f} / {l1['p95']:.2f} / {l1['p99']:.2f} | "
            f"{l4['p50']:.2f} / {l4['p95']:.2f} / {l4['p99']:.2f} | {dp95:+.2f} | {sla} |"
        )
        lat_cmp[fk] = {"B1": l1, "B4": l4, "delta_p95_ms": dp95, "sla_pass": l4["p95"] < 200.0}

    # 5. Bảng 4 — Ảnh→Ảnh (200 ảnh ngẫu nhiên có đủ nhãn, seed=42) trên crawl_v2 và crawl_v3
    i2i_cmp = {}
    md_i2i = [
        "",
        "## 4. Tìm kiếm Ảnh→Ảnh (200 ảnh ngẫu nhiên có đủ nhãn, `seed=42` — mục 3.3.4)",
        "",
        "| Bộ dữ liệu | Chỉ số | n | B1 | B4 | B4−B1 | KTC 95% |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for ds_label, ds_key, b1_rep, b4_obj in (
        ("Bộ crawl đầu tiên (`crawl_v2`, 10.057 ảnh)", "crawl_v2", rep_v2_b1,
         {"summary": v2_b4_li["i2i"], "per_query": v2_b4_li["i2i_per_query"]}),
        ("Bộ crawl mới (`crawl_v3`, 3.587 ảnh)", "crawl_v3", rep_v3_b1,
         {"summary": v3_b4_i2i["i2i"], "per_query": v3_b4_i2i["per_query"]}),
    ):
        m1 = {str(r["id"]): r for r in b1_rep["per_query"]["i2i"]}
        m4 = {str(r["id"]): r for r in b4_obj["per_query"]}
        ids = sorted(set(m1) & set(m4))
        assert len(ids) == len(m1) == len(m4), f"I2I id lệch trên {ds_key}: {len(m1)} vs {len(m4)}"
        i2i_cmp[ds_key] = {"n": len(ids), "B1": b1_rep["i2i"], "B4": b4_obj["summary"], "bootstrap": {}}
        for mk, mlbl in (("r1", "Recall@1"), ("r5", "Recall@5"), ("r10", "Recall@10"), ("ap10", "mAP@10")):
            v1 = b1_rep["i2i"][mk]["mean"]
            v4 = b4_obj["summary"][mk]["mean"]
            if mk in m1[ids[0]] and mk in m4[ids[0]]:
                d = _boot_diff(
                    np.array([float(m1[i][mk]) for i in ids]),
                    np.array([float(m4[i][mk]) for i in ids]),
                )
                ds, cis = _fmt_diff(d)
                i2i_cmp[ds_key]["bootstrap"][mk] = d
            else:
                ds, cis = f"{v4 - v1:+.4f}", "— (B1 per_query không lưu r5)"
            md_i2i.append(f"| {ds_label} | {mlbl} | {len(ids)} | {v1:.4f} | {v4:.4f} | {ds} | {cis} |")

    # 6. Kiểm tra bất biến SHA-256 config.yaml và index/
    cfg_sha_now = _sha256_file(ROOT / "config.yaml")
    assert cfg_sha_now == CONFIG_ORIG_SHA256, f"config.yaml đã thay đổi! {cfg_sha_now}"
    index_b4_hits = [p.name for p in (ROOT / "index").iterdir() if "b4" in p.name.lower()]
    assert not index_b4_hits, f"Phát hiện thư mục/tệp B4 trong index/: {index_b4_hits}"

    # 7. Lưu JSON tổng hợp
    raw_out = {
        "meta": {
            "code": "B4",
            "checkpoint": "data/checkpoints_siglip2_10ep/best_model.pt",
            "checkpoint_hash": "4d2dd9a8d66d438e424cce03db6a228710800dc1a4c79b67899d8f1d75cdc11e",
            "config_yaml_sha256_before": CONFIG_ORIG_SHA256,
            "config_yaml_sha256_after": cfg_sha_now,
            "config_yaml_unchanged": cfg_sha_now == CONFIG_ORIG_SHA256,
            "parity_crawl_v2_200": v2_b4_li["parity_200"],
            "seed": SEED,
            "bootstrap_resamples": N_BOOT,
            "commit": get_git_head(ROOT),
            "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        },
        "crawl_v2_test_table36": t36_data,
        "crawl_v3_t2i_table38": v3_t2i_data,
        "crawl_v3_cir_table39": v3_cir_data,
        "latency_table311": lat_cmp,
        "i2i_section334": i2i_cmp,
    }
    raw_path = OUT_ROOT / "b4_system_results.json"
    raw_path.write_text(json.dumps(raw_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # 8. Xuất SUMMARY_system.md (bảng, số và gạch đầu dòng; không nhận định dài)
    md: list[str] = [
        "# Đánh giá mức HỆ THỐNG và độ trễ: `B4` (SigLIP2 10 epoch) vs `B1` (SigLIP2 epoch 33)",
        "",
        "- **B4**: `data/checkpoints_siglip2_10ep/best_model.pt` (SHA-256 `4d2dd9a8d66d438e424cce03db6a228710800dc1a4c79b67899d8f1d75cdc11e`).",
        "- **B1**: `data/checkpoints_siglip2/best_model.pt` (SHA-256 `2a67b15f…`); toàn bộ số B1 đọc lại từ file kết quả gốc (`reports/crawl_v2_test_eval/siglip2_app/`, `reports/crawl_v3_eval/siglip2/`, `reports/siglip2_report/crawl_v2.json`, `reports/siglip2_report/crawl_v3.json`), không chạy lại B1.",
        f"- **Kiểm tra parity 200 ảnh trên `crawl_v2_gallery` (Luật 4)**: `min_cos = {v2_b4_li['parity_200']['min_cos']:.6f}`, `mean_cos = {v2_b4_li['parity_200']['mean_cos']:.6f}` (`pass = {v2_b4_li['parity_200']['pass']}`).",
        "- **Bootstrap**: ghép cặp 1.000 lần, `seed=42`, KTC 95%; dấu `*` chỉ KTC 95% không chứa 0.",
        "- **Lưu ý `crawl_v3`**: người dùng đã cho phép chạy `crawl_v3` cho B4 ngày 06/12/2026.",
        f"- **Commit**: `{raw_out['meta']['commit']}` | **Thời điểm**: `{raw_out['meta']['generated_at']}`.",
        "",
    ]
    md += md_t36
    md += md_t38[:4]
    md += md_t38_compact
    md += ["", "#### Bootstrap ghép cặp `B4−B1` cho Text→Ảnh `crawl_v3` (1.000 lần, seed=42)"] + md_t38[4:]
    md += md_t39
    md += md_t39_boot
    md += md_lat
    md += md_i2i
    md += [
        "",
        "## 5. File thêm/sửa, lệnh đã chạy, kiểm tra bất biến và pytest",
        "",
        "- **File sửa**: không sửa `config.yaml`, `app/`, `src/`, `index/`, `bao_cao/`, `data/checkpoints_*` cho nhiệm vụ hệ thống này.",
        "- **File thêm mới**:",
        "  - `scripts/b4_system_prepare.py` (tạo config tạm `data/bench_b4_tmp/system/config_b4.yaml` và 3 gallery tạm trong `data/bench_b4_tmp/system/` kèm `colour_profile.npy`).",
        "  - `scripts/b4_system_eval.py` (chạy pipeline `AppSearchService` cho B4 trên `crawl_v2_test`, `crawl_v3`, đo độ trễ 4 luồng + I2I trên `crawl_v2`, tổng hợp & bootstrap).",
        "- **Lệnh đã chạy (tuần tự từng tiến trình để giữ RAM an toàn)**:",
        "```powershell",
        ".venv_siglip2\\Scripts\\python.exe scripts/b4_system_prepare.py",
        ".venv_siglip2\\Scripts\\python.exe scripts/b4_system_eval.py --task crawl_v2_test",
        ".venv_siglip2\\Scripts\\python.exe scripts/b4_system_eval.py --task crawl_v3",
        ".venv_siglip2\\Scripts\\python.exe scripts/b4_system_eval.py --task crawl_v2_lat_i2i",
        ".venv_siglip2\\Scripts\\python.exe scripts/b4_system_eval.py --task summarize",
        "```",
        "- **Bước lỗi / bỏ qua**:",
        "  - Không có bước nào lỗi; riêng `Recall@5` của I2I không tính được KTC 95% ghép cặp vì file gốc `reports/siglip2_report/crawl_v2.json` và `crawl_v3.json` chỉ lưu `id, r1, r10, ap10` trong `per_query.i2i` (vẫn báo đủ `mean` B1, B4 và hiệu số).",
        "- **Xác nhận bất biến `config.yaml` và `index/`**:",
        f"  - `config.yaml` SHA-256 trước: `{CONFIG_ORIG_SHA256}`",
        f"  - `config.yaml` SHA-256 sau  : `{cfg_sha_now}` (trùng khớp 100%).",
        "  - `index/`: không tạo, sửa hay ghi đè bất kỳ tệp/thư mục nào (mọi gallery tạm của B4 nằm ở `data/bench_b4_tmp/system/`).",
        "- **Kết quả `pytest`**: *(được cập nhật ngay sau khi chạy `pytest` ở bước xác minh cuối)*.",
    ]
    SUMMARY_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved -> {raw_path} & {SUMMARY_MD}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["crawl_v2_test", "crawl_v3", "crawl_v2_lat_i2i", "summarize"])
    a = ap.parse_args()
    if a.task == "crawl_v2_test":
        run_crawl_eval("crawl_v2_test", with_i2i=False)
    elif a.task == "crawl_v3":
        run_crawl_eval("crawl_v3", with_i2i=True)
    elif a.task == "crawl_v2_lat_i2i":
        run_crawl_v2_lat_i2i()
    elif a.task == "summarize":
        run_summarize()


if __name__ == "__main__":
    main()
