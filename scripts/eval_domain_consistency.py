"""
Evaluation script: Domain and Category Consistency (Pha 6+).
Compares baseline (cfg_v5_09, cir_v1_05) vs 3-tier taxonomy guard (cfg_v5_10, cir_v1_06).
Measures:
- Domain error rate @ 10 (target: 0.0%)
- Group error rate @ 10
- Color / attribute hit rate @ 10
- Joint precision @ 10
- Average returned results count
Saves results to results/domain_eval.csv.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.engine_service import AppSearchService
from src.serve.taxonomy import get_taxonomy, match_query_taxonomy


def generate_evaluation_dataset(id_map: List[Dict[str, Any]], seed: int = 42) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Generates 50 Text-to-Image and 50 CIR queries covering all catalog domains."""
    random.seed(seed)

    # 1. Text-to-Image Query templates across all domains
    t2i_templates = [
        # Quần áo
        ("áo sơ mi nam màu xanh", "Quần áo", "Áo", "Shirts", "Men", "Blue"),
        ("ao so mi nam mau xanh", "Quần áo", "Áo", "Shirts", "Men", "Blue"),
        ("áo thun nam màu vàng", "Quần áo", "Áo", "Tshirts", "Men", "Yellow"),
        ("ao thun nu mau do", "Quần áo", "Áo", "Tshirts", "Women", "Red"),
        ("áo khoác nam màu đen", "Quần áo", "Áo", "Jackets", "Men", "Black"),
        ("áo len nữ màu trắng", "Quần áo", "Áo", "Sweaters", "Women", "White"),
        ("quần jean nam màu xanh", "Quần áo", "Quần & Chân váy", "Jeans", "Men", "Blue"),
        ("quan tay nam mau xam", "Quần áo", "Quần & Chân váy", "Trousers", "Men", "Grey"),
        ("quần short nữ màu đen", "Quần áo", "Quần & Chân váy", "Shorts", "Women", "Black"),
        ("chân váy nữ màu đen", "Quần áo", "Quần & Chân váy", "Skirts", "Women", "Black"),
        ("váy liền nữ màu hồng", "Quần áo", "Đầm & Trang phục truyền thống", "Dresses", "Women", "Pink"),
        ("vay hoa nu", "Quần áo", "Đầm & Trang phục truyền thống", "Dresses", "Women", None),
        ("áo lót nữ màu đỏ", "Quần áo", "Đồ lót & Đồ mặc nhà", "Bra", "Women", "Red"),
        ("quần lót nam màu đen", "Quần áo", "Đồ lót & Đồ mặc nhà", "Briefs", "Men", "Black"),
        ("đồ bơi nữ màu xanh", "Quần áo", "Đồ lót & Đồ mặc nhà", "Swimwear", "Women", "Blue"),

        # Giày dép
        ("giày thể thao nam màu trắng", "Giày dép", "Giày", "Sports Shoes", "Men", "White"),
        ("giay the thao nam", "Giày dép", "Giày", "Sports Shoes", "Men", None),
        ("giày thường nam màu nâu", "Giày dép", "Giày", "Casual Shoes", "Men", "Brown"),
        ("giày tây nam màu đen", "Giày dép", "Giày", "Formal Shoes", "Men", "Black"),
        ("giày cao gót nữ màu đỏ", "Giày dép", "Giày", "Heels", "Women", "Red"),
        ("giay bup be nu mau be", "Giày dép", "Giày", "Flats", "Women", "Beige"),
        ("sandal nữ màu đen", "Giày dép", "Sandal", "Sandals", "Women", "Black"),
        ("dép xỏ ngón nam màu xanh", "Giày dép", "Dép xỏ ngón", "Flip Flops", "Men", "Blue"),

        # Túi & Ví
        ("túi xách nữ màu đỏ", "Túi & Ví", "Túi & Balo", "Handbags", "Women", "Red"),
        ("tui xach nu mau vang", "Túi & Ví", "Túi & Balo", "Handbags", "Women", "Yellow"),
        ("túi xách màu đen", "Túi & Ví", "Túi & Balo", "Handbags", None, "Black"),
        ("balo nam màu đen", "Túi & Ví", "Túi & Balo", "Backpacks", "Men", "Black"),
        ("balo nữ màu hồng", "Túi & Ví", "Túi & Balo", "Backpacks", "Women", "Pink"),
        ("ví cầm tay nữ màu đỏ", "Túi & Ví", "Ví", "Wallets", "Women", "Red"),
        ("ví nam màu nâu", "Túi & Ví", "Ví", "Wallets", "Men", "Brown"),

        # Đồng hồ
        ("đồng hồ nam màu đen", "Đồng hồ", "Đồng hồ", "Watches", "Men", "Black"),
        ("dong ho nu mau den", "Đồng hồ", "Đồng hồ", "Watches", "Women", "Black"),
        ("đồng hồ nữ màu vàng", "Đồng hồ", "Đồng hồ", "Watches", "Women", "Gold"),
        ("đồng hồ màu bạc", "Đồng hồ", "Đồng hồ", "Watches", None, "Silver"),

        # Trang sức
        ("vòng tay nữ màu bạc", "Trang sức", "Trang sức", "Bracelet", "Women", "Silver"),
        ("bông tai nữ màu vàng", "Trang sức", "Trang sức", "Earrings", "Women", "Gold"),
        ("dây chuyền nữ màu bạc", "Trang sức", "Trang sức", "Necklace and Chains", "Women", "Silver"),
        ("nhẫn nữ màu vàng", "Trang sức", "Trang sức", "Ring", "Women", "Gold"),

        # Kính mắt
        ("kính mát nam màu đen", "Kính mắt", "Kính mắt", "Sunglasses", "Men", "Black"),
        ("kinh mat nu mau nau", "Kính mắt", "Kính mắt", "Sunglasses", "Women", "Brown"),
        ("kính mát unisex màu đen", "Kính mắt", "Kính mắt", "Sunglasses", "Unisex", "Black"),

        # Phụ kiện thời trang
        ("thắt lưng nam màu nâu", "Phụ kiện thời trang", "Phụ kiện khác", "Belts", "Men", "Brown"),
        ("cà vạt nam màu đỏ", "Phụ kiện thời trang", "Khăn & Cà vạt", "Ties", "Men", "Red"),
        ("mũ lưỡi trai nam màu đen", "Phụ kiện thời trang", "Mũ nón", "Caps", "Men", "Black"),
        ("khăn choàng nữ màu hồng", "Phụ kiện thời trang", "Khăn & Cà vạt", "Scarves", "Women", "Pink"),
        ("tất nam màu xám", "Phụ kiện thời trang", "Phụ kiện khác", "Socks", "Men", "Grey"),

        # Chăm sóc cá nhân
        ("nước hoa nam", "Chăm sóc cá nhân", "Nước hoa & Khử mùi", "Perfumes", "Men", None),
        ("nuoc hoa nu", "Chăm sóc cá nhân", "Nước hoa & Khử mùi", "Perfumes", "Women", None),
        ("son môi nữ màu đỏ", "Chăm sóc cá nhân", "Trang điểm & Móng", "Lipstick", "Women", "Red"),
        ("sơn móng tay nữ màu hồng", "Chăm sóc cá nhân", "Trang điểm & Móng", "Nail Polish", "Women", "Pink"),
        ("sữa dưỡng thể", "Chăm sóc cá nhân", "Chăm sóc da & Cơ thể", "Body Lotion", None, None),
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

    # 2. CIR Queries: Choose representative items from id_map across different domains
    items_by_domain: Dict[str, List[Dict[str, Any]]] = {}
    for it in id_map:
        d, g, t = get_taxonomy(it)
        items_by_domain.setdefault(d, []).append(it)

    cir_modifiers = [
        ("nhưng màu vàng", "Yellow", None, None, None, None),
        ("nhưng màu đen", "Black", None, None, None, None),
        ("nhưng màu đỏ", "Red", None, None, None, None),
        ("nhưng màu xanh dương", "Blue", None, None, None, None),
        ("nhưng cho nữ", None, "Women", None, None, None),
        ("nhưng cho nam", None, "Men", None, None, None),
        ("nhưng màu trắng", "White", None, None, None, None),
        ("nhưng màu hồng", "Pink", None, None, None, None),
    ]

    cir_queries = []
    count = 0
    # Sample items evenly across domains
    domain_order = ["Quần áo", "Giày dép", "Túi & Ví", "Đồng hồ", "Trang sức", "Kính mắt", "Phụ kiện thời trang"]
    while count < 50:
        for dom in domain_order:
            if dom in items_by_domain and items_by_domain[dom]:
                ref_item = random.choice(items_by_domain[dom])
                ref_d, ref_g, ref_t = get_taxonomy(ref_item)
                ref_gen = ref_item.get("gender")

                mod_text, mod_col, mod_gen, new_d, new_g, new_t = random.choice(cir_modifiers)

                target_d = new_d or ref_d
                target_g = new_g or ref_g
                target_t = new_t or ref_t
                target_col = mod_col
                target_gen = mod_gen or ref_gen

                cir_queries.append({
                    "product_id": str(ref_item.get("product_id", ref_item.get("item_id"))),
                    "modifier_text": mod_text,
                    "target_domain": target_d,
                    "target_group": target_g,
                    "target_type": target_t,
                    "target_gender": target_gen,
                    "target_color": target_col,
                    "ref_domain": ref_d,
                    "ref_group": ref_g,
                    "ref_type": ref_t
                })
                count += 1
                if count >= 50:
                    break

    return t2i_queries, cir_queries


def evaluate_stream(results: List[Dict[str, Any]], target: Dict[str, Any]) -> Dict[str, float]:
    """Calculates domain error rate, group error rate, color hit rate, joint precision."""
    if not results:
        return {
            "returned_count": 0,
            "domain_error_rate": 0.0,
            "group_error_rate": 0.0,
            "color_hit_rate": 0.0,
            "joint_precision": 0.0
        }

    n = len(results)
    target_d = target.get("target_domain")
    target_g = target.get("target_group")
    target_col = target.get("target_color")

    dom_errors = 0
    grp_errors = 0
    col_hits = 0
    joint_hits = 0

    for r in results:
        d_r = r.get("domain")
        g_r = r.get("group")
        col_r = r.get("baseColour")

        is_dom_ok = (d_r == target_d) if target_d else True
        is_grp_ok = (g_r == target_g) if (target_g and is_dom_ok) else False
        is_col_ok = (col_r == target_col) if target_col else True

        if target_d and not is_dom_ok:
            dom_errors += 1
        if target_d and target_g and is_dom_ok and not is_grp_ok:
            grp_errors += 1
        if target_col and is_col_ok:
            col_hits += 1

        if target_d and target_col:
            if is_dom_ok and is_col_ok:
                joint_hits += 1
        elif target_d:
            if is_dom_ok:
                joint_hits += 1

    return {
        "returned_count": n,
        "domain_error_rate": dom_errors / n if n > 0 else 0.0,
        "group_error_rate": grp_errors / n if n > 0 else 0.0,
        "color_hit_rate": col_hits / n if (n > 0 and target_col) else (1.0 if not target_col else 0.0),
        "joint_precision": joint_hits / n if n > 0 else 0.0
    }


def main():
    print("=" * 70)
    print("PHASE 6: DOMAIN & CATEGORY CONSISTENCY EVALUATION")
    print("=" * 70)

    svc = AppSearchService("index/test_gallery")
    t2i_queries, cir_queries = generate_evaluation_dataset(svc.id_map, seed=42)

    print(f"Generated {len(t2i_queries)} Text->Image queries and {len(cir_queries)} CIR queries.")

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_file = results_dir / "domain_eval.csv"

    # Evaluation accumulators
    eval_rows = []

    # 1. Run Text-to-Image comparison: cfg_v5_09 vs cfg_v5_10
    print("\n[1/2] Evaluating Text-to-Image queries (cfg_v5_09 vs cfg_v5_10)...")
    t2i_stats = {
        "cfg_v5_09": {"dom_err": [], "grp_err": [], "col_hit": [], "joint": [], "k": []},
        "cfg_v5_10": {"dom_err": [], "grp_err": [], "col_hit": [], "joint": [], "k": []},
    }
    domain_breakdown = {}

    for q in t2i_queries:
        q_text = q["query_text"]
        target_dom = q["target_domain"]

        # Run cfg_v5_09
        res_09, _, _ = svc.search_text_to_image(q_text, "cfg_v5_09", top_k=10)
        m_09 = evaluate_stream(res_09, q)
        t2i_stats["cfg_v5_09"]["dom_err"].append(m_09["domain_error_rate"])
        t2i_stats["cfg_v5_09"]["grp_err"].append(m_09["group_error_rate"])
        t2i_stats["cfg_v5_09"]["col_hit"].append(m_09["color_hit_rate"])
        t2i_stats["cfg_v5_09"]["joint"].append(m_09["joint_precision"])
        t2i_stats["cfg_v5_09"]["k"].append(m_09["returned_count"])

        # Run cfg_v5_10
        res_10, _, _ = svc.search_text_to_image(q_text, "cfg_v5_10", top_k=10)
        m_10 = evaluate_stream(res_10, q)
        t2i_stats["cfg_v5_10"]["dom_err"].append(m_10["domain_error_rate"])
        t2i_stats["cfg_v5_10"]["grp_err"].append(m_10["group_error_rate"])
        t2i_stats["cfg_v5_10"]["col_hit"].append(m_10["color_hit_rate"])
        t2i_stats["cfg_v5_10"]["joint"].append(m_10["joint_precision"])
        t2i_stats["cfg_v5_10"]["k"].append(m_10["returned_count"])

        domain_breakdown.setdefault(target_dom, {"cfg_v5_09": [], "cfg_v5_10": []})
        domain_breakdown[target_dom]["cfg_v5_09"].append(m_09["domain_error_rate"])
        domain_breakdown[target_dom]["cfg_v5_10"].append(m_10["domain_error_rate"])

        eval_rows.append({
            "stream": "Text->Image",
            "query": q_text,
            "target_domain": target_dom,
            "cfg_09_dom_err": m_09["domain_error_rate"],
            "cfg_10_dom_err": m_10["domain_error_rate"],
            "cfg_09_col_hit": m_09["color_hit_rate"],
            "cfg_10_col_hit": m_10["color_hit_rate"],
            "cfg_09_joint": m_09["joint_precision"],
            "cfg_10_joint": m_10["joint_precision"],
            "cfg_10_k": m_10["returned_count"]
        })

    # 2. Run CIR comparison: cir_v1_05 vs cir_v1_06
    print("\n[2/2] Evaluating CIR queries (cir_v1_05 vs cir_v1_06)...")
    cir_stats = {
        "cir_v1_05": {"dom_err": [], "grp_err": [], "col_hit": [], "joint": [], "k": []},
        "cir_v1_06": {"dom_err": [], "grp_err": [], "col_hit": [], "joint": [], "k": []},
    }

    for q in cir_queries:
        pid = q["product_id"]
        mod_text = q["modifier_text"]
        target_dom = q["target_domain"]

        # Run cir_v1_05
        res_05, _, _ = svc.search_cir_catalog(pid, mod_text, "cir_v1_05", top_k=10, exclude_reference=False)
        m_05 = evaluate_stream(res_05, q)
        cir_stats["cir_v1_05"]["dom_err"].append(m_05["domain_error_rate"])
        cir_stats["cir_v1_05"]["grp_err"].append(m_05["group_error_rate"])
        cir_stats["cir_v1_05"]["col_hit"].append(m_05["color_hit_rate"])
        cir_stats["cir_v1_05"]["joint"].append(m_05["joint_precision"])
        cir_stats["cir_v1_05"]["k"].append(m_05["returned_count"])

        # Run cir_v1_06
        res_06, _, _ = svc.search_cir_catalog(pid, mod_text, "cir_v1_06", top_k=10, exclude_reference=False)
        m_06 = evaluate_stream(res_06, q)
        cir_stats["cir_v1_06"]["dom_err"].append(m_06["domain_error_rate"])
        cir_stats["cir_v1_06"]["grp_err"].append(m_06["group_error_rate"])
        cir_stats["cir_v1_06"]["col_hit"].append(m_06["color_hit_rate"])
        cir_stats["cir_v1_06"]["joint"].append(m_06["joint_precision"])
        cir_stats["cir_v1_06"]["k"].append(m_06["returned_count"])

        domain_breakdown.setdefault(target_dom, {"cir_v1_05": [], "cir_v1_06": []})
        domain_breakdown[target_dom].setdefault("cir_v1_05", []).append(m_05["domain_error_rate"])
        domain_breakdown[target_dom].setdefault("cir_v1_06", []).append(m_06["domain_error_rate"])

        eval_rows.append({
            "stream": "CIR Catalog",
            "query": f"#{pid} + {mod_text}",
            "target_domain": target_dom,
            "cfg_09_dom_err": m_05["domain_error_rate"],
            "cfg_10_dom_err": m_06["domain_error_rate"],
            "cfg_09_col_hit": m_05["color_hit_rate"],
            "cfg_10_col_hit": m_06["color_hit_rate"],
            "cfg_09_joint": m_05["joint_precision"],
            "cfg_10_joint": m_06["joint_precision"],
            "cfg_10_k": m_06["returned_count"]
        })

    # Save to CSV
    with open(csv_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=eval_rows[0].keys())
        writer.writeheader()
        writer.writerows(eval_rows)
    print(f"\nSaved detailed evaluation to {csv_file}")

    # Print Summary Tables
    def mean(lst):
        return sum(lst) / len(lst) if lst else 0.0

    print("\n" + "=" * 70)
    print("TỔNG HỢP SO SÁNH CHỈ SỐ TOÀN DIỆN (OVERALL SUMMARY)")
    print("=" * 70)
    print(f"{'Luồng / Cấu hình':<25} | {'Domain Err@10':<14} | {'Group Err@10':<13} | {'Color Hit@10':<13} | {'Joint Prec@10':<14} | {'Avg K':<6}")
    print("-" * 95)
    print(f"{'T2I cfg_v5_09 (Baseline)':<25} | {mean(t2i_stats['cfg_v5_09']['dom_err'])*100:>12.2f}% | {mean(t2i_stats['cfg_v5_09']['grp_err'])*100:>11.2f}% | {mean(t2i_stats['cfg_v5_09']['col_hit'])*100:>11.2f}% | {mean(t2i_stats['cfg_v5_09']['joint'])*100:>12.2f}% | {mean(t2i_stats['cfg_v5_09']['k']):>6.1f}")
    print(f"{'T2I cfg_v5_10 (Mới)':<25} | {mean(t2i_stats['cfg_v5_10']['dom_err'])*100:>12.2f}% | {mean(t2i_stats['cfg_v5_10']['grp_err'])*100:>11.2f}% | {mean(t2i_stats['cfg_v5_10']['col_hit'])*100:>11.2f}% | {mean(t2i_stats['cfg_v5_10']['joint'])*100:>12.2f}% | {mean(t2i_stats['cfg_v5_10']['k']):>6.1f}")
    print("-" * 95)
    print(f"{'CIR cir_v1_05 (Baseline)':<25} | {mean(cir_stats['cir_v1_05']['dom_err'])*100:>12.2f}% | {mean(cir_stats['cir_v1_05']['grp_err'])*100:>11.2f}% | {mean(cir_stats['cir_v1_05']['col_hit'])*100:>11.2f}% | {mean(cir_stats['cir_v1_05']['joint'])*100:>12.2f}% | {mean(cir_stats['cir_v1_05']['k']):>6.1f}")
    print(f"{'CIR cir_v1_06 (Mới)':<25} | {mean(cir_stats['cir_v1_06']['dom_err'])*100:>12.2f}% | {mean(cir_stats['cir_v1_06']['grp_err'])*100:>11.2f}% | {mean(cir_stats['cir_v1_06']['col_hit'])*100:>11.2f}% | {mean(cir_stats['cir_v1_06']['joint'])*100:>12.2f}% | {mean(cir_stats['cir_v1_06']['k']):>6.1f}")
    print("=" * 95)

    print("\n" + "=" * 70)
    print("CHI TIẾT DOMAIN ERROR RATE THEO TỪNG LĨNH VỰC")
    print("=" * 70)
    print(f"{'Lĩnh vực (Domain)':<25} | {'Baseline (cfg_09 / cir_05)':<28} | {'Mới (cfg_10 / cir_06)':<24}")
    print("-" * 80)
    for dom in sorted(domain_breakdown.keys()):
        base_errs = domain_breakdown[dom].get("cfg_v5_09", []) + domain_breakdown[dom].get("cir_v1_05", [])
        new_errs = domain_breakdown[dom].get("cfg_v5_10", []) + domain_breakdown[dom].get("cir_v1_06", [])
        b_mean = mean(base_errs) * 100
        n_mean = mean(new_errs) * 100
        print(f"{dom:<25} | {b_mean:>26.2f}% | {n_mean:>22.2f}%")
    print("=" * 80)

    # 3. Challenging Pairs Analysis
    print("\n" + "=" * 70)
    print("PHÂN TÍCH CÁC CẶP DỄ NHẦM LẪN (CHALLENGING PAIRS)")
    print("=" * 70)
    challenging_pairs = [
        ("Túi vs Ví", "túi màu nâu", "Túi & Ví"),
        ("Đồng hồ vs Trang sức", "đồng hồ màu bạc", "Đồng hồ"),
        ("Kính mắt vs Mũ nón", "kính mát màu đen", "Kính mắt"),
        ("Giày vs Dép", "giày màu trắng", "Giày dép"),
        ("Áo vs Đồ lót", "áo thun màu trắng", "Quần áo"),
        ("Mỹ phẩm vs Thể thao", "nước hoa nam", "Chăm sóc cá nhân"),
    ]
    for pair_name, q, dom in challenging_pairs:
        r_old, _, _ = svc.search_text_to_image(q, "cfg_v5_09", top_k=5)
        r_new, _, _ = svc.search_text_to_image(q, "cfg_v5_10", top_k=5)
        old_doms = [x.get("domain") for x in r_old]
        new_doms = [x.get("domain") for x in r_new]
        old_match = sum(1 for d in old_doms if d == dom) / len(old_doms) if old_doms else 0
        new_match = sum(1 for d in new_doms if d == dom) / len(new_doms) if new_doms else 0
        print(f"{pair_name:<25}: Query '{q}' -> Baseline: {old_match*100:.0f}% đúng | Mới: {new_match*100:.0f}% đúng")
    print("=" * 70)


if __name__ == "__main__":
    main()
