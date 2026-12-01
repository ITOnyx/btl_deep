"""
Crawl v3 — tập test ngoài miền MỚI (sản phẩm chưa có trong crawl_v2 / external_test).
Tái sử dụng PoliteHttpClient (robots.txt, <= 1 req/s/domain), bộ lọc chất lượng ảnh và TaxonomyMapper của crawl_v2.

Cách chạy:
  python -m src.crawl.run_crawl_v3 --mode pilot
  python -m src.crawl.run_crawl_v3 --mode full
Hỗ trợ resume từ data/crawl_v3/raw_crawled.jsonl.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set

if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from .common import (
    PoliteHttpClient,
    QuarantineLogger,
    append_jsonl,
    download_and_inspect_raw_image,
    git_head,
    load_config,
    now_iso,
    read_jsonl,
)
from .scrapers_v3 import SCRAPERS_V3
from .taxonomy_mapper_v3 import TaxonomyMapperV3

ID_PREFIX = "cr3_"


def load_excluded_urls(sources: List[str]) -> Set[str]:
    urls: Set[str] = set()
    for p in sources:
        for r in read_jsonl(p):
            u = r.get("product_url")
            if u:
                urls.add(u.split("?")[0].rstrip("/"))
                urls.add(u)
    return urls


def crawl_one_source(source_name, target_pass, c3, client, quarantine, mapper, existing, excluded, state_lock, id_counter):
    paths = c3["paths"]
    q_cfg = c3["quality_filter"]
    raw_state_file = Path(paths["raw_state_file"])
    images_root = Path(paths["images_dir"])
    seed = int(c3.get("seed", 42))

    seen_urls: Set[str] = set(excluded)
    seen_urls |= {r["product_url"] for r in existing if r.get("product_url")}
    already_pass = sum(1 for r in existing if r.get("source") == source_name and r.get("filter_flag") == "pass")
    st: Dict[str, Any] = {"source": source_name, "target_pass": target_pass, "already_pass": already_pass, "new_pass": 0,
                          "drop": Counter(), "started": time.time(), "halted": ""}
    remaining = max(0, target_pass - already_pass)
    if remaining == 0:
        return st

    budget = int(remaining * 1.5) + 30
    print(f"[{source_name}] bắt đầu: cần thêm {remaining} (đã có {already_pass})", flush=True)
    attempts = 0
    for cand in SCRAPERS_V3[source_name](client=client, limit=budget, seen_urls=seen_urls, seed=seed):
        if st["new_pass"] >= remaining:
            break
        purl = cand["product_url"]
        if purl.split("?")[0].rstrip("/") in excluded:
            st["drop"]["seen_in_crawl_v2"] += 1
            continue
        if shutil.disk_usage("D:/").free / 1e9 < 5.0:
            st["halted"] = "low_disk"
            break
        with state_lock:
            id_counter[0] += 1
            cid = f"{ID_PREFIX}{id_counter[0]:06d}"
        cat_raw, pname, brand = cand.get("category_raw", ""), cand.get("product_name", ""), cand.get("brand", source_name)
        base = {"crawl_id": cid, "source": source_name, "brand": brand, "product_url": purl, "image_url": cand["image_url"],
                "product_name": pname, "category_raw": cat_raw, "price": cand.get("price", ""), "crawled_at": now_iso(),
                "color_raw": cand.get("color_raw", ""), "tags_raw": cand.get("tags_raw", ""), "gender_hint": cand.get("gender_hint", "")}

        if mapper.is_out_of_scope(cat_raw, pname):
            st["drop"]["out_of_scope"] += 1
            append_jsonl(raw_state_file, {**base, "local_path": "", "articleType": "out_of_scope", "gender": "", "baseColour": "",
                                          "label_source": "", "label_status": "needs_review", "http_status": 200, "sha1": "",
                                          "phash": "", "width": 0, "height": 0, "blur_score": 0.0, "filter_flag": "out_of_scope"},
                         lock=state_lock)
            continue

        ok, flag, m = download_and_inspect_raw_image(
            client=client, quarantine=quarantine, image_url=cand["image_url"], source_name=source_name, brand=brand,
            crawl_id=cid, images_root=images_root, min_short_side=int(q_cfg.get("min_short_side", 224)),
            blur_threshold=float(q_cfg.get("blur_laplacian_threshold", 12.0)))
        attempts += 1
        if not ok:
            st["drop"][flag] += 1
            append_jsonl(raw_state_file, {**base, "local_path": m.get("local_path", ""), "articleType": "", "gender": "",
                                          "baseColour": "", "label_source": "", "label_status": "needs_review",
                                          "http_status": m.get("http_status", 0), "sha1": m.get("sha1", ""),
                                          "phash": m.get("phash", ""), "width": m.get("width", 0), "height": m.get("height", 0),
                                          "blur_score": m.get("blur_score", 0.0), "filter_flag": flag}, lock=state_lock)
            if attempts >= 30 and st["drop"]["download_failed"] / attempts > 0.10:
                st["halted"] = f"error_rate_{st['drop']['download_failed']}/{attempts}"
                break
            continue

        article_type, label_source = mapper.map_category(cat_raw, pname)
        gender = mapper.map_gender(category_raw=cat_raw, title_raw=pname, tags_str=cand.get("tags_raw", ""),
                                   site_default_gender=cand.get("gender_hint", ""))
        colour = mapper.map_color(cand.get("color_raw", ""), pname)
        if label_source not in ("breadcrumb", "title"):
            label_source = "breadcrumb" if cat_raw else "title"
        append_jsonl(raw_state_file, {**base, "local_path": m["local_path"], "articleType": article_type or "needs_review",
                                      "gender": gender or "needs_review", "baseColour": colour, "label_source": label_source,
                                      "label_status": "ok" if (article_type and gender) else "needs_review",
                                      "http_status": m["http_status"], "sha1": m["sha1"], "phash": m["phash"],
                                      "width": m["width"], "height": m["height"], "blur_score": m["blur_score"],
                                      "filter_flag": "pass"}, lock=state_lock)
        st["new_pass"] += 1
        if st["new_pass"] % 25 == 0:
            print(f"  [{source_name}] {already_pass + st['new_pass']}/{target_pass} drop={dict(st['drop'])}", flush=True)
    st["elapsed"] = round(time.time() - st["started"], 1)
    return st


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--sources", nargs="*", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    c3 = cfg["crawl_v3"]
    paths = c3["paths"]
    for k in ("data_dir", "images_dir", "quarantine_dir", "reports_dir"):
        Path(paths[k]).mkdir(parents=True, exist_ok=True)

    excluded = load_excluded_urls(c3.get("exclude_url_sources", []))
    client = PoliteHttpClient(c3)
    quarantine = QuarantineLogger(paths["quarantine_dir"], paths["quarantine_log_csv"])
    mapper = TaxonomyMapperV3()
    existing = read_jsonl(paths["raw_state_file"])
    max_num = max([int(r["crawl_id"][len(ID_PREFIX):]) for r in existing
                   if str(r.get("crawl_id", "")).startswith(ID_PREFIX)] or [0])
    id_counter, lock = [max_num], threading.Lock()

    quotas = c3["quotas"]["per_source"]
    if args.mode == "pilot":
        quotas = {k: int(c3["quotas"]["pilot_per_source"]) for k in quotas}
    sources = [s for s in (args.sources or quotas.keys()) if s in quotas and s in SCRAPERS_V3]
    print(f"=== CRAWL V3 [{args.mode}] nguồn={sources} | loại trừ {len(excluded)} URL đã có ===", flush=True)

    t0 = time.time()
    stats = []
    with ThreadPoolExecutor(max_workers=min(len(sources), int(c3.get("max_domain_workers", 16)))) as ex:
        futs = {ex.submit(crawl_one_source, s, int(quotas[s]), c3, client, quarantine, mapper, existing, excluded, lock, id_counter): s
                for s in sources}
        for f in as_completed(futs):
            try:
                stats.append(f.result())
            except Exception as e:
                print(f"[{futs[f]}] LỖI: {type(e).__name__}: {e}", flush=True)

    recs = read_jsonl(paths["raw_state_file"])
    passed = [r for r in recs if r.get("filter_flag") == "pass"]
    summary = {
        "timestamp_utc": now_iso(), "git_head": git_head(), "mode": args.mode, "elapsed_sec": round(time.time() - t0, 1),
        "user_agent": c3["user_agent"], "n_records": len(recs), "n_pass": len(passed),
        "pass_by_source": dict(Counter(r["source"] for r in passed)),
        "label_status": dict(Counter(r["label_status"] for r in passed)),
        "per_source_stats": [{**{k: v for k, v in s.items() if k != "drop"}, "drop": dict(s["drop"])} for s in stats],
        "config": c3,
    }
    Path(paths["run_manifest_json"]).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== TỔNG KẾT ===")
    for s in sorted(stats, key=lambda x: x["source"]):
        print(f"- {s['source']:12s} pass={s['already_pass'] + s['new_pass']}/{s['target_pass']} drop={dict(s['drop'])} {s['halted']}")
    print(f"Tổng pass: {len(passed)} | nhãn: {summary['label_status']}")


if __name__ == "__main__":
    main()
