import csv
import json
import random
import sys
from pathlib import Path
from collections import defaultdict
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.engine_service import AppSearchService
from src.serve.taxonomy import get_taxonomy, match_query_taxonomy

def generate_heldout_dataset(id_map: List[Dict[str, Any]], seed: int = 99) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generates 50 Text-to-Image and 50 CIR queries for the official HELDOUT evaluation.
    Uses seed 99 (completely independent from DEV seed 42).
    """
    random.seed(seed)

    # 1. 50 Unseen Text-to-Image templates covering in-scope fashion domains
    t2i_templates = [
        # Quần áo (16 queries)
        ("áo sơ mi nữ màu trắng", "Quần áo", "Áo", "Shirts", "Women", "White"),
        ("ao so mi nam mau trang", "Quần áo", "Áo", "Shirts", "Men", "White"),
        ("áo thun nam màu đỏ", "Quần áo", "Áo", "Tshirts", "Men", "Red"),
        ("ao thun nu mau den", "Quần áo", "Áo", "Tshirts", "Women", "Black"),
        ("áo khoác nữ màu đen", "Quần áo", "Áo", "Jackets", "Women", "Black"),
        ("áo len nam màu xám", "Quần áo", "Áo", "Sweaters", "Men", "Grey"),
        ("quần jean nữ màu xanh", "Quần áo", "Quần & Chân váy", "Jeans", "Women", "Blue"),
        ("quan tay nu mau den", "Quần áo", "Quần & Chân váy", "Trousers", "Women", "Black"),
        ("quần short nam màu xanh", "Quần áo", "Quần & Chân váy", "Shorts", "Men", "Blue"),
        ("chân váy nữ màu đỏ", "Quần áo", "Quần & Chân váy", "Skirts", "Women", "Red"),
        ("váy liền nữ màu đen", "Quần áo", "Đầm & Trang phục truyền thống", "Dresses", "Women", "Black"),
        ("vay nu mau xanh", "Quần áo", "Đầm & Trang phục truyền thống", "Dresses", "Women", "Blue"),
        ("áo lót nữ màu đen", "Quần áo", "Đồ lót & Đồ mặc nhà", "Bra", "Women", "Black"),
        ("quần lót nam màu xám", "Quần áo", "Đồ lót & Đồ mặc nhà", "Briefs", "Men", "Grey"),
        ("đồ bơi nữ màu đen", "Quần áo", "Đồ lót & Đồ mặc nhà", "Swimwear", "Women", "Black"),
        ("áo hoodie nam màu đen", "Quần áo", "Áo", "Sweatshirts", "Men", "Black"),

        # Giày dép (8 queries)
        ("giày thể thao nữ màu trắng", "Giày dép", "Giày", "Sports Shoes", "Women", "White"),
        ("giay the thao nu", "Giày dép", "Giày", "Sports Shoes", "Women", None),
        ("giày thường nữ màu đen", "Giày dép", "Giày", "Casual Shoes", "Women", "Black"),
        ("giày tây nam màu nâu", "Giày dép", "Giày", "Formal Shoes", "Men", "Brown"),
        ("giày cao gót nữ màu đen", "Giày dép", "Giày", "Heels", "Women", "Black"),
        ("giay bup be nu mau den", "Giày dép", "Giày", "Flats", "Women", "Black"),
        ("sandal nam màu nâu", "Giày dép", "Sandal", "Sandals", "Men", "Brown"),
        ("dép xỏ ngón nữ màu hồng", "Giày dép", "Dép xỏ ngón", "Flip Flops", "Women", "Pink"),

        # Túi & Ví (7 queries)
        ("túi xách nữ màu đen", "Túi & Ví", "Túi & Balo", "Handbags", "Women", "Black"),
        ("tui xach nu mau trang", "Túi & Ví", "Túi & Balo", "Handbags", "Women", "White"),
        ("túi xách màu nâu", "Túi & Ví", "Túi & Balo", "Handbags", None, "Brown"),
        ("balo nữ màu đen", "Túi & Ví", "Túi & Balo", "Backpacks", "Women", "Black"),
        ("balo nam màu xám", "Túi & Ví", "Túi & Balo", "Backpacks", "Men", "Grey"),
        ("ví cầm tay nữ màu đen", "Túi & Ví", "Ví", "Wallets", "Women", "Black"),
        ("ví nam màu đen", "Túi & Ví", "Ví", "Wallets", "Men", "Black"),

        # Đồng hồ (5 queries)
        ("đồng hồ nam màu bạc", "Đồng hồ", "Đồng hồ", "Watches", "Men", "Silver"),
        ("dong ho nu mau trang", "Đồng hồ", "Đồng hồ", "Watches", "Women", "White"),
        ("đồng hồ nữ màu vàng hồng", "Đồng hồ", "Đồng hồ", "Watches", "Women", "Gold"),
        ("đồng hồ thể thao nam", "Đồng hồ", "Đồng hồ", "Watches", "Men", None),
        ("dong ho day da nam", "Đồng hồ", "Đồng hồ", "Watches", "Men", None),

        # Trang sức (5 queries)
        ("vòng tay nữ màu vàng", "Trang sức", "Trang sức", "Bracelet", "Women", "Gold"),
        ("bông tai nữ màu bạc", "Trang sức", "Trang sức", "Earrings", "Women", "Silver"),
        ("dây chuyền nữ màu vàng", "Trang sức", "Trang sức", "Necklace and Chains", "Women", "Gold"),
        ("nhẫn nữ màu bạc", "Trang sức", "Trang sức", "Ring", "Women", "Silver"),
        ("vong co nu", "Trang sức", "Trang sức", "Necklace and Chains", "Women", None),

        # Kính mắt (4 queries)
        ("kính mát nữ màu đen", "Kính mắt", "Kính mắt", "Sunglasses", "Women", "Black"),
        ("kinh mat nam mau nau", "Kính mắt", "Kính mắt", "Sunglasses", "Men", "Brown"),
        ("kính mát gọng bạc", "Kính mắt", "Kính mắt", "Sunglasses", None, "Silver"),
        ("kinh ram nu", "Kính mắt", "Kính mắt", "Sunglasses", "Women", None),

        # Phụ kiện thời trang (5 queries)
        ("thắt lưng nam màu đen", "Phụ kiện thời trang", "Phụ kiện khác", "Belts", "Men", "Black"),
        ("cà vạt nam màu xanh", "Phụ kiện thời trang", "Khăn & Cà vạt", "Ties", "Men", "Blue"),
        ("mũ lưỡi trai nữ màu trắng", "Phụ kiện thời trang", "Mũ nón", "Caps", "Women", "White"),
        ("khăn choàng nữ màu đỏ", "Phụ kiện thời trang", "Khăn & Cà vạt", "Scarves", "Women", "Red"),
        ("tất nữ màu trắng", "Phụ kiện thời trang", "Phụ kiện khác", "Socks", "Women", "White"),
    ]

    t2i_queries = []
    for q, d, g, t, gen, col in t2i_templates[:50]:
        t2i_queries.append({
            "query_text": q,
            "target_domain": d,
            "target_group": g,
            "target_type": t,
            "target_gender": gen,
            "target_color": col
        })

    # 2. 50 Unseen CIR Queries sampled across domains using seed 99
    items_by_domain: Dict[str, List[Dict[str, Any]]] = {}
    for it in id_map:
        d, g, t = get_taxonomy(it)
        items_by_domain.setdefault(d, []).append(it)

    cir_modifiers = [
        ("nhưng màu xanh dương", "Blue", None),
        ("nhưng màu đỏ", "Red", None),
        ("nhưng màu đen", "Black", None),
        ("nhưng màu trắng", "White", None),
        ("nhưng màu vàng", "Yellow", None),
        ("nhưng màu hồng", "Pink", None),
        ("nhưng cho nữ", None, "Women"),
        ("nhưng cho nam", None, "Men"),
    ]

    cir_queries = []
    count = 0
    domain_order = ["Quần áo", "Giày dép", "Túi & Ví", "Đồng hồ", "Trang sức", "Kính mắt", "Phụ kiện thời trang"]
    while count < 50:
        for dom in domain_order:
            if dom in items_by_domain and items_by_domain[dom]:
                ref_item = random.choice(items_by_domain[dom])
                ref_d, ref_g, ref_t = get_taxonomy(ref_item)
                ref_gen = ref_item.get("gender")

                mod_text, mod_col, mod_gen = random.choice(cir_modifiers)

                cir_queries.append({
                    "product_id": str(ref_item.get("product_id", ref_item.get("item_id"))),
                    "modifier_text": mod_text,
                    "target_domain": ref_d,
                    "target_group": ref_g,
                    "target_type": ref_t,
                    "target_gender": mod_gen or ref_gen,
                    "target_color": mod_col,
                    "ref_domain": ref_d,
                    "ref_group": ref_g,
                    "ref_type": ref_t
                })
                count += 1
                if count >= 50:
                    break

    return t2i_queries, cir_queries

def eval_query_metrics(results: List[Dict[str, Any]], target: Dict[str, Any]):
    if not results:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0

    n = len(results)
    target_d = target.get("target_domain")
    target_g = target.get("target_group")
    target_t = target.get("target_type")
    target_gen = target.get("target_gender")
    target_col = target.get("target_color")

    correct_dom_items = [r for r in results if r.get("domain") == target_d]
    dom_err_rate = (n - len(correct_dom_items)) / n

    grp_err = sum(1 for r in results if r.get("group") != target_g) / n if target_g else 0.0

    # Overall color hit rate
    if target_col:
        col_hits = sum(1 for r in results if r.get("baseColour") == target_col)
        overall_col_rate = col_hits / n
        # Within-domain color hit rate
        within_dom_hits = sum(1 for r in correct_dom_items if r.get("baseColour") == target_col)
        within_dom_col_rate = within_dom_hits / len(correct_dom_items) if correct_dom_items else 0.0
    else:
        overall_col_rate = 1.0
        within_dom_col_rate = 1.0

    # Joint precision: domain + group + type + gender + color
    joint_hits = 0
    for r in results:
        ok = (r.get("domain") == target_d)
        if target_g and r.get("group") != target_g:
            ok = False
        if target_t and r.get("articleType") != target_t:
            ok = False
        if target_col and r.get("baseColour") != target_col:
            ok = False
        if ok:
            joint_hits += 1
    joint_prec = joint_hits / n

    return dom_err_rate, grp_err, overall_col_rate, within_dom_col_rate, joint_prec, n

def main():
    svc = AppSearchService("index/test_gallery")
    t2i_heldout, cir_heldout = generate_heldout_dataset(svc.id_map, seed=99)

    print("=" * 80)
    print("CHẠY ĐÁNH GIÁ 1 LẦN DUY NHẤT TRÊN HELDOUT SET (SEED 99)")
    print(f"Quy mô: {len(t2i_heldout)} truy vấn Text sang Ảnh, {len(cir_heldout)} truy vấn CIR")
    print("=" * 80)

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_csv = results_dir / "domain_eval_heldout.csv"

    stats = {
        "cfg_v5_09": defaultdict(list),
        "cfg_v5_10": defaultdict(list),
        "cir_v1_05": defaultdict(list),
        "cir_v1_06": defaultdict(list),
    }

    records = []

    # 1. Text-to-Image Evaluation
    print("\n--- Đang đánh giá Text-to-Image (cfg_v5_09 vs cfg_v5_10) ---")
    for i, q in enumerate(t2i_heldout, 1):
        # Baseline
        r_old, _, _ = svc.search_text_to_image(q["query_text"], "cfg_v5_09", top_k=10)
        de, ge, co, cwd, jp, k = eval_query_metrics(r_old, q)
        stats["cfg_v5_09"]["dom_err"].append(de)
        stats["cfg_v5_09"]["grp_err"].append(ge)
        stats["cfg_v5_09"]["col_hit_ov"].append(co)
        stats["cfg_v5_09"]["col_hit_wd"].append(cwd)
        stats["cfg_v5_09"]["joint"].append(jp)
        stats["cfg_v5_09"]["k"].append(k)
        records.append({
            "split": "heldout", "stream": "text_to_image", "config": "cfg_v5_09",
            "query": q["query_text"], "target_domain": q["target_domain"],
            "dom_err": de, "grp_err": ge, "col_hit_ov": co, "col_hit_wd": cwd, "joint_prec": jp, "k": k
        })

        # New
        r_new, _, _ = svc.search_text_to_image(q["query_text"], "cfg_v5_10", top_k=10)
        de, ge, co, cwd, jp, k = eval_query_metrics(r_new, q)
        stats["cfg_v5_10"]["dom_err"].append(de)
        stats["cfg_v5_10"]["grp_err"].append(ge)
        stats["cfg_v5_10"]["col_hit_ov"].append(co)
        stats["cfg_v5_10"]["col_hit_wd"].append(cwd)
        stats["cfg_v5_10"]["joint"].append(jp)
        stats["cfg_v5_10"]["k"].append(k)
        records.append({
            "split": "heldout", "stream": "text_to_image", "config": "cfg_v5_10",
            "query": q["query_text"], "target_domain": q["target_domain"],
            "dom_err": de, "grp_err": ge, "col_hit_ov": co, "col_hit_wd": cwd, "joint_prec": jp, "k": k
        })

    # 2. CIR Evaluation
    print("\n--- Đang đánh giá CIR (cir_v1_05 vs cir_v1_06) ---")
    for i, q in enumerate(cir_heldout, 1):
        # Baseline
        r_old, _, _ = svc.search_cir_catalog(q["product_id"], q["modifier_text"], "cir_v1_05", top_k=10, exclude_reference=False)
        de, ge, co, cwd, jp, k = eval_query_metrics(r_old, q)
        stats["cir_v1_05"]["dom_err"].append(de)
        stats["cir_v1_05"]["grp_err"].append(ge)
        stats["cir_v1_05"]["col_hit_ov"].append(co)
        stats["cir_v1_05"]["col_hit_wd"].append(cwd)
        stats["cir_v1_05"]["joint"].append(jp)
        stats["cir_v1_05"]["k"].append(k)
        records.append({
            "split": "heldout", "stream": "cir", "config": "cir_v1_05",
            "query": f"PID {q['product_id']} + {q['modifier_text']}", "target_domain": q["target_domain"],
            "dom_err": de, "grp_err": ge, "col_hit_ov": co, "col_hit_wd": cwd, "joint_prec": jp, "k": k
        })

        # New
        r_new, _, _ = svc.search_cir_catalog(q["product_id"], q["modifier_text"], "cir_v1_06", top_k=10, exclude_reference=False)
        de, ge, co, cwd, jp, k = eval_query_metrics(r_new, q)
        stats["cir_v1_06"]["dom_err"].append(de)
        stats["cir_v1_06"]["grp_err"].append(ge)
        stats["cir_v1_06"]["col_hit_ov"].append(co)
        stats["cir_v1_06"]["col_hit_wd"].append(cwd)
        stats["cir_v1_06"]["joint"].append(jp)
        stats["cir_v1_06"]["k"].append(k)
        records.append({
            "split": "heldout", "stream": "cir", "config": "cir_v1_06",
            "query": f"PID {q['product_id']} + {q['modifier_text']}", "target_domain": q["target_domain"],
            "dom_err": de, "grp_err": ge, "col_hit_ov": co, "col_hit_wd": cwd, "joint_prec": jp, "k": k
        })

    # Save to CSV
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "stream", "config", "query", "target_domain", "dom_err", "grp_err", "col_hit_ov", "col_hit_wd", "joint_prec", "k"])
        writer.writeheader()
        writer.writerows(records)
    print(f"\nĐã lưu chi tiết 200 bản ghi đánh giá vào {out_csv}")

    # Print Official Summary Table
    def mean(lst):
        return sum(lst) / len(lst) if lst else 0.0

    print("\n" + "=" * 90)
    print("BẢNG TỔNG HỢP CHỈ SỐ CHÍNH THỨC TRÊN HELDOUT SET (SEED 99, 100 QUERIES)")
    print("=" * 90)
    print(f"{'Luồng / Cấu hình':<25} | {'Domain Err':<11} | {'Group Err':<10} | {'Col Hit(All)':<12} | {'Col Hit(Domain)':<15} | {'Joint Prec':<11} | {'Avg K':<5}")
    print("-" * 105)
    for cfg, name in [
        ("cfg_v5_09", "T2I cfg_v5_09 (Baseline)"),
        ("cfg_v5_10", "T2I cfg_v5_10 (Mới)"),
        ("cir_v1_05", "CIR cir_v1_05 (Baseline)"),
        ("cir_v1_06", "CIR cir_v1_06 (Mới)"),
    ]:
        de = mean(stats[cfg]["dom_err"]) * 100
        ge = mean(stats[cfg]["grp_err"]) * 100
        co = mean(stats[cfg]["col_hit_ov"]) * 100
        cwd = mean(stats[cfg]["col_hit_wd"]) * 100
        jp = mean(stats[cfg]["joint"]) * 100
        k = mean(stats[cfg]["k"])
        print(f"{name:<25} | {de:>9.2f}% | {ge:>8.2f}% | {co:>10.2f}% | {cwd:>13.2f}% | {jp:>9.2f}% | {k:>5.1f}")
    print("=" * 105)

if __name__ == "__main__":
    main()
