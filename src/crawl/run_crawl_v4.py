"""
Crawl v4 — biến thể màu để bổ sung kho DEMO (không phải tập đánh giá).
Dùng lại vòng crawl của run_crawl_v3 (robots.txt, <= 1 req/s/domain, lọc chất lượng ảnh, TaxonomyMapperV3),
chỉ thay scraper bằng SCRAPERS_V4 (mỗi màu của sản phẩm = một bản ghi), tiền tố id "cr4_" và cấu hình crawl_v4.

Chạy:
  python -m src.crawl.run_crawl_v4 --mode pilot
  python -m src.crawl.run_crawl_v4 --mode full
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import run_crawl_v3 as r3
from .common import PoliteHttpClient, QuarantineLogger, git_head, load_config, now_iso, read_jsonl
from .scrapers_v4 import SCRAPERS_V4
from .taxonomy_mapper_v3 import TaxonomyMapperV3

ID_PREFIX = "cr4_"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--sources", nargs="*", default=None)
    args = ap.parse_args()

    # crawl_one_source của v3 đọc hai biến toàn cục này
    r3.SCRAPERS_V3 = SCRAPERS_V4
    r3.ID_PREFIX = ID_PREFIX

    c4 = load_config(args.config)["crawl_v4"]
    paths = c4["paths"]
    for k in ("data_dir", "images_dir", "quarantine_dir", "reports_dir"):
        Path(paths[k]).mkdir(parents=True, exist_ok=True)
    excluded = r3.load_excluded_urls(c4.get("exclude_url_sources", []))
    client = PoliteHttpClient(c4)
    quarantine = QuarantineLogger(paths["quarantine_dir"], paths["quarantine_log_csv"])
    mapper = TaxonomyMapperV3()
    existing = read_jsonl(paths["raw_state_file"])
    max_num = max([int(r["crawl_id"][len(ID_PREFIX):]) for r in existing
                   if str(r.get("crawl_id", "")).startswith(ID_PREFIX)] or [0])
    id_counter, lock = [max_num], threading.Lock()

    quotas = c4["quotas"]["per_source"]
    if args.mode == "pilot":
        quotas = {k: int(c4["quotas"]["pilot_per_source"]) for k in quotas}
    sources = [s for s in (args.sources or quotas.keys()) if s in quotas and s in SCRAPERS_V4]
    print(f"=== CRAWL V4 (biến thể màu) [{args.mode}] nguồn={sources} | loại trừ {len(excluded)} URL ===", flush=True)
    t0 = time.time()
    stats = []
    with ThreadPoolExecutor(max_workers=min(len(sources), int(c4.get("max_domain_workers", 6)))) as ex:
        futs = {ex.submit(r3.crawl_one_source, s, int(quotas[s]), c4, client, quarantine, mapper, existing, excluded,
                          lock, id_counter): s for s in sources}
        for f in as_completed(futs):
            try:
                stats.append(f.result())
            except Exception as e:
                print(f"[{futs[f]}] LỖI: {type(e).__name__}: {e}", flush=True)

    recs = read_jsonl(paths["raw_state_file"])
    passed = [r for r in recs if r.get("filter_flag") == "pass"]
    summary = {
        "timestamp_utc": now_iso(), "git_head": git_head(), "mode": args.mode, "elapsed_sec": round(time.time() - t0, 1),
        "user_agent": c4["user_agent"], "n_records": len(recs), "n_pass": len(passed),
        "pass_by_source": dict(Counter(r["source"] for r in passed)),
        "label_status": dict(Counter(r["label_status"] for r in passed)),
        "colour_coverage": dict(Counter(r.get("baseColour") or "(trống)" for r in passed).most_common()),
        "per_source_stats": [{**{k: v for k, v in s.items() if k != "drop"}, "drop": dict(s["drop"])} for s in stats],
        "config": c4,
    }
    Path(paths["run_manifest_json"]).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== TỔNG KẾT ===")
    for s in sorted(stats, key=lambda x: x["source"]):
        print(f"- {s['source']:12s} pass={s['already_pass'] + s['new_pass']}/{s['target_pass']} drop={dict(s['drop'])} {s['halted']}")
    print(f"Tổng pass: {len(passed)} | nhãn: {summary['label_status']}")


if __name__ == "__main__":
    main()
