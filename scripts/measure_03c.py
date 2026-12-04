"""Pha 3b, đợt sửa trước buổi thử 03c: các phép đo A4, A5, D2, D3. Chỉ đo, không đổi engine hay config_id.

  v5  (A4) Tên phân biệt trong top-10 / top-20 của 204 câu T2I crawl_v2_dev trên kho mặc định, qua router (K_UI),
           với display_meta TRƯỚC đợt này (--before, bản Pha 3b) và SAU (index/display_meta hiện tại).
           Cùng một danh sách kết quả cho cả hai (tên không ảnh hưởng thứ hạng). Kèm tỷ lệ có >= 1 đặc điểm theo nguồn.
  a5  (A5) Sản phẩm crawl trong kho mặc định: nhãn màu (baseColour) khác màu ghi trong tên trang bán.
           Màu trong tên đọc bằng parser v3 (cùng parser của engine). Không sửa nhãn.
  d2  (D2) Thời gian từng bước của T2I, CIR tải lên, CIR catalog trên kho mặc định, 50 truy vấn crawl_v2_dev (seed 42),
           warmup 20, cuda.synchronize sau mỗi bước GPU. Bọc (wrap) phương thức của đối tượng dịch vụ trong tiến trình đo,
           KHÔNG sửa mã engine. Báo p50/p95 từng bước (thời gian riêng, đã trừ bước con).
  d3  (D3) T2I trên index/crawl_v2_dev_gallery_siglip2 (vector SigLIP2 của đúng 3.131 ảnh dev), cfg_v5_11: top_k = 10 so với top_k = 100 rồi cắt 10. Recall@1/5/10,
           AP@10 theo đúng hàm chấm của scripts/run_crawl_v2_eval.py; bootstrap ghép cặp 1.000 lần, seed 42. Chỉ bộ dev.

Đầu ra: reports/hoan_thien/data/03c_<phép đo>.json
Chạy: .venv_siglip2\\Scripts\\python scripts/measure_03c.py v5 --before <display_meta Pha 3b>
      .venv_siglip2\\Scripts\\python scripts/measure_03c.py a5|d2|d3
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import functools
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GALLERY = "reference_plus_crawl_v4_s100k_gallery"
OUT = ROOT / "reports" / "hoan_thien" / "data"
SEED = 42


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _save(name: str, obj: dict) -> None:
    obj = {"created": dt.datetime.now().isoformat(timespec="seconds"), "commit": _commit(), "seed": SEED,
           "script": "scripts/measure_03c.py", **obj}
    p = OUT / f"03c_{name}.json"
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", p)


def _dev_t2i() -> list:
    return json.loads((ROOT / "eval" / "crawl_v2_dev_t2i_queries.json").read_text(encoding="utf-8"))["queries"]


def _source(item_id: str, id_row: dict) -> str:
    if id_row.get("source_gallery") == "shopping100k_demo_gallery":
        return "shopping100k"
    return "crawl" if str(item_id).startswith("cr") else "myntra"


# ----------------------------------------------------------------------------- A4
def run_v5(before_path: Path) -> None:
    from app.display_names import load_display_meta
    from app.engine_service import AppSearchService
    from app.search_router import K_UI, route, run_search

    svc = AppSearchService(index_dir=f"index/{GALLERY}", config_path="config.yaml")
    after = load_display_meta(ROOT, GALLERY)
    assert after, "display_meta hiện tại không khớp id_map"
    before = json.loads(Path(before_path).read_text(encoding="utf-8"))["items"]
    log = Path(tempfile.gettempdir()) / "measure_03c_v5.jsonl"
    qs = _dev_t2i()
    lists = []
    for q in qs:
        out = run_search(svc, route(text=q["query"]), gallery=GALLERY, log_path=log)
        lists.append([str(r["item_id"]) for r in out.results[:20]])

    def ratio(meta: dict, n: int) -> dict:
        vals = [len({meta.get(i, {}).get("name", "") for i in ids[:n]}) / max(1, len(ids[:n])) for ids in lists]
        full = sum(1 for ids in lists if len({meta.get(i, {}).get("name", "") for i in ids[:n]}) == len(ids[:n]))
        return {"mean_distinct_ratio": round(float(np.mean(vals)), 4), "n_queries_all_distinct": full}

    id_map = {str(r["item_id"]): r for r in svc.id_map}

    res = {"gallery": GALLERY, "k_ui": K_UI, "n_queries": len(qs),
           "before_display_meta": str(before_path), "after_display_meta": f"index/display_meta/{GALLERY}.json",
           "top10": {"before": ratio(before, 10), "after": ratio(after, 10)},
           "top20": {"before": ratio(before, 20), "after": ratio(after, 20)}}
    # tên khác nhau trên toàn kho, theo nguồn
    per_src = collections.defaultdict(lambda: {"before": set(), "after": set(), "n": 0})
    for iid, row in id_map.items():
        s = _source(iid, row)
        per_src[s]["n"] += 1
        per_src[s]["before"].add(before.get(iid, {}).get("name", ""))
        per_src[s]["after"].add(after.get(iid, {}).get("name", ""))
    res["distinct_names_by_source"] = {s: {"n_items": d["n"], "before": len(d["before"]), "after": len(d["after"])}
                                       for s, d in per_src.items()}
    _save("v5_names", res)


# ----------------------------------------------------------------------------- A5
# nhóm màu thô: hai nhãn cùng nhóm coi là "sắc gần kề" (vd. Brown ~ Coffee Brown, Grey ~ Charcoal)
COLOUR_FAMILY = {
    "Black": "black", "Charcoal": "grey", "Grey": "grey", "Grey Melange": "grey", "Steel": "grey", "Silver": "grey",
    "White": "white", "Off White": "white", "Cream": "white", "Beige": "beige", "Khaki": "beige", "Nude": "beige",
    "Skin": "beige", "Tan": "brown", "Brown": "brown", "Coffee Brown": "brown", "Mushroom Brown": "brown",
    "Taupe": "brown", "Bronze": "brown", "Copper": "brown", "Blue": "blue", "Navy Blue": "blue", "Teal": "blue",
    "Turquoise Blue": "blue", "Green": "green", "Olive": "green", "Lime Green": "green", "Sea Green": "green",
    "Fluorescent Green": "green", "Red": "red", "Maroon": "red", "Burgundy": "red", "Rust": "red", "Pink": "pink",
    "Peach": "pink", "Rose": "pink", "Magenta": "pink", "Purple": "purple", "Lavender": "purple", "Mauve": "purple",
    "Yellow": "yellow", "Mustard": "yellow", "Gold": "yellow", "Orange": "orange", "Coral": "orange",
    "Multi": "multi", "Metallic": "metallic",
}


def run_a5() -> None:
    from src.serve.parser_v3 import VietnameseQueryParserV3

    id_map = json.loads((ROOT / "index" / GALLERY / "id_map.json").read_text(encoding="utf-8"))
    crawl = {}
    for v in ("v2", "v4"):
        p = ROOT / "data" / f"crawl_{v}" / "raw_crawled.jsonl"
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            crawl[r["crawl_id"]] = r
    parser = VietnameseQueryParserV3()
    n = n_named = n_mis = n_mis_family = 0
    by_brand = collections.defaultdict(lambda: [0, 0])
    examples = []
    for r in id_map:
        iid = str(r["item_id"])
        if iid not in crawl:
            continue
        n += 1
        name = str(crawl[iid].get("product_name", ""))
        cols = parser.parse(name).get("baseColour") or []
        if not cols:
            continue
        n_named += 1
        b = crawl[iid].get("brand") or "?"
        by_brand[b][0] += 1
        if r.get("baseColour") not in cols:
            n_mis += 1
            fam = COLOUR_FAMILY.get(r.get("baseColour"), r.get("baseColour"))
            n_mis_family += fam not in {COLOUR_FAMILY.get(c, c) for c in cols}
            by_brand[b][1] += 1
            if len(examples) < 15:
                examples.append({"item_id": iid, "name": name, "label": r.get("baseColour"), "name_colours": cols})
    _save("a5_crawl_colour", {
        "gallery": GALLERY, "n_crawl": n, "n_name_has_colour": n_named, "n_label_differs": n_mis,
        "pct_label_differs_of_named": round(100 * n_mis / max(1, n_named), 2),
        "pct_label_differs_of_all": round(100 * n_mis / max(1, n), 2),
        "n_label_differs_family": n_mis_family,
        "pct_label_differs_family_of_named": round(100 * n_mis_family / max(1, n_named), 2),
        "pct_label_differs_family_of_all": round(100 * n_mis_family / max(1, n), 2),
        "by_brand": {b: {"n_named": a, "n_differs": m, "pct": round(100 * m / max(1, a), 1)}
                     for b, (a, m) in sorted(by_brand.items(), key=lambda kv: -kv[1][0])},
        "examples": examples,
        "note": ("màu trong tên đọc bằng parser v3; tên có nhiều màu (vd. 'Kẻ Xanh Trắng') tính khớp nếu nhãn là một "
                 "trong các màu đó. *_family: chỉ tính lệch khi khác nhóm màu (COLOUR_FAMILY). Parser có thể đọc nhầm "
                 "chữ thường thành màu (vd. 'Tự Do' -> đỏ), nên đây là ước lượng, chưa soát tay"),
    })


# ----------------------------------------------------------------------------- D2
class StepTimer:
    """Thời gian riêng (exclusive) từng bước: bọc hàm, trừ thời gian của bước con lồng bên trong."""

    def __init__(self, sync):
        self.sync = sync
        self.stack: list = []
        self.acc: dict = collections.defaultdict(float)

    def wrap(self, name: str, fn, gpu: bool = False):
        @functools.wraps(fn)
        def inner(*a, **kw):
            self.stack.append(0.0)
            t0 = time.perf_counter()
            try:
                out = fn(*a, **kw)
                if gpu:
                    self.sync()
                return out
            finally:
                dt_ = time.perf_counter() - t0
                child = self.stack.pop()
                self.acc[name] += dt_ - child
                if self.stack:
                    self.stack[-1] += dt_
        return inner

    def reset(self) -> None:
        self.acc = collections.defaultdict(float)


def run_d2(n: int = 50, warmup: int = 20) -> None:
    import torch
    from PIL import Image

    import app.engine_service as es
    from app.search_router import CIR_UPLOAD, K_UI, route, run_search

    svc = es.AppSearchService(index_dir=f"index/{GALLERY}", config_path="config.yaml")
    sync = (lambda: torch.cuda.synchronize()) if torch.cuda.is_available() else (lambda: None)
    T = StepTimer(sync)
    # bọc phương thức của ĐỐI TƯỢNG trong tiến trình đo (mã engine không đổi)
    svc.preprocessor.preprocess_single_text = T.wrap("tiền xử lý chữ", svc.preprocessor.preprocess_single_text, gpu=True)
    svc.preprocessor.preprocess_single_image = T.wrap("tiền xử lý ảnh", svc.preprocessor.preprocess_single_image, gpu=True)
    svc.model.encode_text = T.wrap("mã hóa chữ (GPU)", svc.model.encode_text, gpu=True)
    svc.model.encode_image = T.wrap("mã hóa ảnh (GPU)", svc.model.encode_image, gpu=True)
    svc.parser_v3.parse = T.wrap("parser v3", svc.parser_v3.parse)
    es.match_query_taxonomy = T.wrap("parser v3", es.match_query_taxonomy)  # tra taxonomy của câu: tính chung với parser
    es.restore_diacritics_for_query_v3 = T.wrap("khôi phục dấu", es.restore_diacritics_for_query_v3)
    svc.hnsw.search = T.wrap("tìm HNSW", svc.hnsw.search)
    svc._exact_search = T.wrap("nới ứng viên: cosine toàn kho (_exact_search)", svc._exact_search)
    svc._predict_image_taxonomy = T.wrap("dự đoán thuộc tính ảnh", svc._predict_image_taxonomy)
    svc._infer_upload = T.wrap("dự đoán thuộc tính ảnh", svc._infer_upload)
    svc._colour_supply = T.wrap("đếm hàng theo màu", svc._colour_supply)
    svc._normed_embeddings = T.wrap("CIR tải lên: lọc ảnh gần trùng (cosine toàn kho)", svc._normed_embeddings)
    svc._execute_ranking_3tier = T.wrap("xếp hạng lại 3 tầng (phần còn lại)", svc._execute_ranking_3tier)
    svc._execute_ranking = T.wrap("xếp hạng (model_only)", svc._execute_ranking)

    rnd = random.Random(SEED)
    t2i = rnd.sample(_dev_t2i(), n)
    pairs = [p for p in json.loads((ROOT / "eval" / "crawl_v2_dev_cir_pairs.json").read_text(encoding="utf-8"))["pairs"]
             if svc.item_details(p["ref_product_id"]) is not None]
    cir = rnd.sample(pairs, n)
    log = Path(tempfile.gettempdir()) / "measure_03c_d2.jsonl"

    def img(pid):
        with Image.open(svc.item_image_path(pid)) as im:
            return im.convert("RGB")

    jobs = {
        "text_to_image": [(route(text=q["query"]), None) for q in t2i],
        "cir_upload": [(route(text=p["modifier_vi"], has_image=True), p["ref_product_id"]) for p in cir],
        "cir_catalog": [(route(text=p["modifier_vi"], action="modify", item_id=p["ref_product_id"]), None) for p in cir],
    }
    res = {"gallery": GALLERY, "n_gallery": len(svc.id_map), "k_ui": K_UI, "n_queries": n, "warmup": warmup,
           "device": str(svc.device), "streams": {}}
    # "CIR tải lên: lọc ảnh gần trùng" gồm cả phép nhân ma trận ngay sau _normed_embeddings (cùng dòng lệnh trong engine);
    # wrapper chỉ đo được lời gọi _normed_embeddings, phần nhân ma trận đo riêng bằng cách tái hiện đúng phép tính.
    emb_n = svc._normed_embeddings()
    for stream, items in jobs.items():
        images = {pid: img(pid) for _, pid in items if pid} if stream == CIR_UPLOAD else {}
        for plan, pid in items[:warmup] if len(items) >= warmup else items:
            run_search(svc, plan, images.get(pid), gallery=GALLERY, log_path=log)
        per_step = collections.defaultdict(list)
        totals, engine = [], []
        for plan, pid in items:
            T.reset()
            sync()
            t0 = time.perf_counter()
            out = run_search(svc, plan, images.get(pid), gallery=GALLERY, log_path=log)
            sync()
            tot = (time.perf_counter() - t0) * 1000
            totals.append(tot)
            engine.append(out.elapsed_ms)
            steps = {k: v * 1000 for k, v in T.acc.items()}
            steps["hậu xử lý router + ghi log"] = tot - out.elapsed_ms
            steps["phần khác trong engine (kiểm tra đầu vào, dựng kết quả…)"] = out.elapsed_ms - sum(
                v for k, v in steps.items() if not k.startswith("hậu xử lý"))
            for k, v in steps.items():
                per_step[k].append(v)
        if stream == CIR_UPLOAD:
            mm = []
            for _ in range(n):
                qv = emb_n[rnd.randrange(len(emb_n))]
                t0 = time.perf_counter()
                _ = emb_n @ qv
                mm.append((time.perf_counter() - t0) * 1000)
            res["cir_upload_near_dup_matmul_ms_reproduced"] = {
                "p50": round(float(np.percentile(mm, 50)), 2), "p95": round(float(np.percentile(mm, 95)), 2),
                "note": "tái hiện phép nhân emb_normed @ vector ảnh (110.677 x 1152, CPU); nằm trong 'phần khác trong engine'"}
        steps_sum = {k: {"p50": round(float(np.percentile(v, 50)), 2), "p95": round(float(np.percentile(v, 95)), 2),
                         "mean": round(float(np.mean(v)), 2)} for k, v in per_step.items()}
        top = max(steps_sum.items(), key=lambda kv: kv[1]["mean"])
        res["streams"][stream] = {
            "total_ms": {"p50": round(float(np.percentile(totals, 50)), 1), "p95": round(float(np.percentile(totals, 95)), 1)},
            "engine_ms": {"p50": round(float(np.percentile(engine, 50)), 1), "p95": round(float(np.percentile(engine, 95)), 1)},
            "steps_ms": dict(sorted(steps_sum.items(), key=lambda kv: -kv[1]["mean"])),
            "largest_step": top[0],
        }
        print(stream, res["streams"][stream]["total_ms"], top, flush=True)
    _save("d2_latency_steps", res)


# ----------------------------------------------------------------------------- D3
def run_d3() -> None:
    from app.engine_service import AppSearchService
    from src.eval.metrics import bootstrap_ci_diff, compute_average_precision, is_item_relevant, load_gender_gt_policy

    cfg, K = "cfg_v5_11", 10
    svc = AppSearchService(index_dir="index/crawl_v2_dev_gallery_siglip2", config_path="config.yaml")  # SigLIP2, scripts/build_subset_gallery.py
    policy = load_gender_gt_policy(ROOT / "eval" / "gender_gt_policy.json")
    strict = set(policy["policies"]["hybrid"].get("strict_categories", []))
    qs = _dev_t2i()

    def score(results, spec):  # đúng định nghĩa scripts/run_crawl_v2_eval.py: score()
        rel = [int(is_item_relevant(spec, r, "hybrid", strict)) for r in results[:K]]
        tot = sum(is_item_relevant(spec, m, "hybrid", strict) for m in svc.id_map)
        ap = compute_average_precision(rel, total_relevant=min(tot, K)) if tot else 0.0
        return {"r1": float(any(rel[:1])), "r5": float(any(rel[:5])), "r10": float(any(rel[:10])), "ap10": ap}

    for _ in range(5):
        svc.search_text_to_image("áo thun nam", cfg, K)
    a, b, same = [], [], 0
    for q in qs:
        r10, _, _ = svc.search_text_to_image(q["query"], cfg, 10)
        r100, _, _ = svc.search_text_to_image(q["query"], cfg, 100)
        a.append(score(r10, q["spec"]))
        b.append(score(r100[:K], q["spec"]))
        same += [x["item_id"] for x in r10[:K]] == [x["item_id"] for x in r100[:K]]
    res = {"gallery": "crawl_v2_dev_gallery_siglip2", "n_gallery": len(svc.id_map), "config_id": cfg, "n_queries": len(qs),
           "n_identical_top10": same, "metrics": {}}
    for m in ("r1", "r5", "r10", "ap10"):
        xa, xb = [x[m] for x in a], [x[m] for x in b]
        ci = bootstrap_ci_diff(xa, xb, n_resamples=1000, seed=SEED)
        res["metrics"][m] = {"top_k_10": round(float(np.mean(xa)), 4), "top_k_100_cut_10": round(float(np.mean(xb)), 4),
                             "diff_100_minus_10": ci}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    _save("d3_topk100", res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("v5", "a5", "d2", "d3"))
    ap.add_argument("--before", default=None, help="display_meta của Pha 3b (cho v5)")
    a = ap.parse_args()
    if a.what == "v5":
        run_v5(Path(a.before))
    elif a.what == "a5":
        run_a5()
    elif a.what == "d2":
        run_d2()
    else:
        run_d3()


if __name__ == "__main__":
    main()
