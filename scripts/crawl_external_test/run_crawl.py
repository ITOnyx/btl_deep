"""
Script chạy crawl dữ liệu kiểm thử ngoài phân phối (hỗ trợ resume, pilot 20 sp/nguồn hoặc full).
Cách chạy:
  python -m scripts.crawl_external_test.run_crawl --mode pilot
  python -m scripts.crawl_external_test.run_crawl --mode full
"""
from __future__ import annotations

import argparse
import sys
if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr is not None and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Set

from .common import (
    PoliteHttpClient,
    append_jsonl,
    download_and_save_image,
    load_config,
    now_iso,
    read_jsonl,
)
from .scrapers import SCRAPERS
from .taxonomy_mapper import TaxonomyMapper


def crawl_single_source(
    source_name: str,
    cfg: Dict[str, Any],
    client: PoliteHttpClient,
    mapper: TaxonomyMapper,
    target_limit: int,
    existing_records: List[Dict[str, Any]],
    state_lock: threading.Lock,
    id_counter: List[int],
) -> Dict[str, Any]:
    src_cfg = cfg["sources"][source_name]
    img_cfg = cfg["image_filter"]
    paths = cfg["paths"]
    raw_state_file = Path(paths["raw_state_file"])
    images_root = Path(paths["images_dir"]) / source_name
    images_root.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 42))

    # Resume: bỏ qua các product_url đã crawl trước đó (dù hợp lệ hay bị loại)
    seen_urls: Set[str] = {
        r["product_url"]
        for r in existing_records
        if r.get("source") == source_name and r.get("product_url")
    }
    already_ok = sum(
        1
        for r in existing_records
        if r.get("source") == source_name and r.get("crawl_status") == "ok"
    )

    stats = {
        "source": source_name,
        "already_ok": already_ok,
        "new_ok": 0,
        "dropped_out_of_scope": 0,
        "dropped_image_filter": 0,
        "drop_reasons": {},
    }

    remaining = max(0, target_limit - already_ok)
    if remaining == 0:
        print(f"[{source_name}] Đã đủ {already_ok}/{target_limit} sản phẩm (resume skip).")
        return stats

    scraper_fn = SCRAPERS[source_name]
    # Lấy dư ứng viên để bù tỷ lệ loại ảnh / ngoài phạm vi
    candidate_budget = int(remaining * 2.2) + 15
    scraper_kwargs: Dict[str, Any] = {
        "client": client,
        "src_cfg": src_cfg,
        "limit": candidate_budget,
        "seen_urls": seen_urls,
    }
    if source_name in ("juno", "ivymoda", "coolmate", "watchstore", "leonardo", "aristino", "rabity", "matkinhshady", "mia"):
        scraper_kwargs["seed"] = seed

    print(f"[{source_name}] Bắt đầu crawl (cần thêm {remaining}, đã có {already_ok})...")

    for cand in scraper_fn(**scraper_kwargs):
        if stats["new_ok"] >= remaining:
            break

        crawl_time = now_iso()
        cat_raw = cand.get("category_raw", "")
        title_raw = cand.get("title_raw", "")

        # Kiểm tra phạm vi Apparel / Accessories / Footwear
        if mapper.is_out_of_scope(cat_raw, title_raw):
            stats["dropped_out_of_scope"] += 1
            rec = {
                **cand,
                "crawl_status": "dropped_out_of_scope",
                "drop_reason": "out_of_scope",
                "crawl_time": crawl_time,
            }
            append_jsonl(raw_state_file, rec, lock=state_lock)
            continue

        with state_lock:
            id_counter[0] += 1
            item_id = f"ext_{id_counter[0]:06d}"

        main_img_rel = f"data/external_test/images/{source_name}/{item_id}.jpg"
        ok, reason, img_metrics = download_and_save_image(
            client=client,
            image_url=cand["image_url"],
            save_path=main_img_rel,
            img_cfg=img_cfg,
        )
        if not ok:
            stats["dropped_image_filter"] += 1
            stats["drop_reasons"][reason] = stats["drop_reasons"].get(reason, 0) + 1
            rec = {
                **cand,
                "item_id": item_id,
                "crawl_status": "dropped_image_filter",
                "drop_reason": reason,
                "crawl_time": crawl_time,
            }
            append_jsonl(raw_state_file, rec, lock=state_lock)
            continue

        # Tải thêm ảnh góc thứ 2 nếu có (phục vụ truy vấn ảnh->ảnh)
        alt_img_rel = ""
        if img_cfg.get("save_alt_image", True) and cand.get("alt_image_url"):
            candidate_alt_rel = f"data/external_test/images/{source_name}/{item_id}_alt.jpg"
            alt_ok, _, _ = download_and_save_image(
                client=client,
                image_url=cand["alt_image_url"],
                save_path=candidate_alt_rel,
                img_cfg=img_cfg,
            )
            if alt_ok:
                alt_img_rel = candidate_alt_rel

        cat_mapped, match_src = mapper.map_category(cat_raw, title_raw)
        gender = mapper.map_gender(
            category_raw=cat_raw,
            title_raw=title_raw,
            tags_str=cand.get("tags_raw", ""),
            site_default_gender=cand.get("gender_hint", ""),
        )
        base_colour = mapper.map_color(cand.get("color", ""))
        review_status = "ok" if (cat_mapped and gender) else "needs_review"
        review_note = ""
        if review_status == "needs_review":
            miss = []
            if not cat_mapped:
                miss.append("category_mapped")
            if not gender:
                miss.append("gender")
            review_note = f"Thiếu {', '.join(miss)} từ metadata trang nguồn"

        rec = {
            "item_id": item_id,
            "source": source_name,
            "product_url": cand["product_url"],
            "image_url": cand["image_url"],
            "image_path": main_img_rel,
            "alt_image_url": cand.get("alt_image_url", ""),
            "alt_image_path": alt_img_rel,
            "title_raw": title_raw,
            "title_vi": cand.get("title_vi", title_raw),
            "category_raw": cat_raw,
            "category_mapped": cat_mapped if cat_mapped else "needs_review",
            "category_match_source": match_src,
            "gender": gender if gender else "needs_review",
            "color": cand.get("color", ""),
            "baseColour_mapped": base_colour,
            "material": cand.get("material", ""),
            "brand": cand.get("brand", ""),
            "width": img_metrics["width"],
            "height": img_metrics["height"],
            "short_side": min(img_metrics["width"], img_metrics["height"]),
            "blur_score": img_metrics["blur_score"],
            "phash": img_metrics["phash"],
            "md5": img_metrics["md5"],
            "crawl_time": crawl_time,
            "review_status": review_status,
            "review_note": review_note,
            "crawl_status": "ok",
            "drop_reason": "",
        }
        append_jsonl(raw_state_file, rec, lock=state_lock)
        stats["new_ok"] += 1

        if stats["new_ok"] % 10 == 0 or stats["new_ok"] == remaining:
            print(
                f"  [{source_name}] Tiến độ: {already_ok + stats['new_ok']}/{target_limit} "
                f"(loại ảnh={stats['dropped_image_filter']}, ngoài phạm vi={stats['dropped_out_of_scope']})"
            )

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl external test set for fashion visual search")
    parser.add_argument(
        "--config",
        default="scripts/crawl_external_test/config.yaml",
        help="Đường dẫn tới config.yaml",
    )
    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        default="pilot",
        help="pilot (20 sp/nguồn) hoặc full (theo per_source_target)",
    )
    parser.add_argument(
        "--sources",
        nargs="*",
        default=None,
        help="Danh sách nguồn cụ thể muốn chạy (mặc định: tất cả nguồn enabled)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    Path(paths["output_dir"]).mkdir(parents=True, exist_ok=True)
    Path(paths["reports_dir"]).mkdir(parents=True, exist_ok=True)
    Path(paths["suspect_dir"]).mkdir(parents=True, exist_ok=True)

    client = PoliteHttpClient(cfg["http"], log_path=paths["crawl_log"])
    mapper = TaxonomyMapper(paths["vi_map_path"], paths["taxonomy_path"])

    existing_records = read_jsonl(paths["raw_state_file"])
    max_num = 0
    for r in existing_records:
        iid = str(r.get("item_id", ""))
        if iid.startswith("ext_") and iid[4:].isdigit():
            max_num = max(max_num, int(iid[4:]))
    id_counter = [max_num]
    state_lock = threading.Lock()

    enabled_sources = [
        name for name, sc in cfg["sources"].items() if sc.get("enabled", True)
    ]
    if args.sources:
        enabled_sources = [s for s in args.sources if s in enabled_sources]

    max_workers = min(2, int(cfg["http"].get("max_workers", 2)))
    print(f"=== CHẾ ĐỘ: {args.mode.upper()} | Nguồn: {enabled_sources} | max_workers={max_workers} ===")

    all_stats: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {}
        for sname in enabled_sources:
            if args.mode == "pilot":
                limit = int(cfg["pilot"]["per_source_limit"])
            else:
                limit = int(cfg["full"]["per_source_target"].get(sname, 400))
            fut = pool.submit(
                crawl_single_source,
                sname,
                cfg,
                client,
                mapper,
                limit,
                existing_records,
                state_lock,
                id_counter,
            )
            futures[fut] = sname

        for fut in as_completed(futures):
            sname = futures[fut]
            try:
                st = fut.result()
                all_stats.append(st)
            except Exception as exc:
                print(f"[{sname}] LỖI: {type(exc).__name__}: {exc}")

    print("\n=== TỔNG KẾT CRAWL ===")
    for st in sorted(all_stats, key=lambda x: x["source"]):
        total_ok = st["already_ok"] + st["new_ok"]
        print(
            f"- {st['source']:10s}: ok={total_ok} (mới={st['new_ok']}), "
            f"loại_ảnh={st['dropped_image_filter']}, ngoài_phạm_vi={st['dropped_out_of_scope']}, "
            f"chi_tiết_loại={st['drop_reasons']}"
        )


if __name__ == "__main__":
    main()
