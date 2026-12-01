import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.engine_service import AppSearchService
from scripts.eval_domain_consistency import generate_evaluation_dataset, evaluate_stream
from src.serve.taxonomy import get_taxonomy

svc = AppSearchService("index/test_gallery")
t2i_dev, cir_dev = generate_evaluation_dataset(svc.id_map, seed=42)

# Filter for in-scope fashion domains in test_gallery
in_scope_domains = {"Quần áo", "Giày dép", "Túi & Ví", "Phụ kiện thời trang", "Đồng hồ", "Trang sức", "Kính mắt"}
t2i_dev = [q for q in t2i_dev if q["target_domain"] in in_scope_domains]
cir_dev = [q for q in cir_dev if q["target_domain"] in in_scope_domains]

print(f"DEV set (in-scope): {len(t2i_dev)} T2I queries, {len(cir_dev)} CIR queries.")

# Helper to calculate within-domain color hit
def eval_within_domain_metrics(results, target):
    if not results:
        return 0.0, 0.0, 0.0, 0
    n = len(results)
    target_d = target.get("target_domain")
    target_col = target.get("target_color")

    correct_dom_items = [r for r in results if r.get("domain") == target_d]
    dom_err_rate = (n - len(correct_dom_items)) / n

    if not target_col:
        return dom_err_rate, 1.0, 1.0, len(results)

    overall_col_hits = sum(1 for r in results if r.get("baseColour") == target_col)
    overall_col_rate = overall_col_hits / n

    within_dom_col_hits = sum(1 for r in correct_dom_items if r.get("baseColour") == target_col)
    within_dom_col_rate = within_dom_col_hits / len(correct_dom_items) if len(correct_dom_items) > 0 else 0.0

    return dom_err_rate, overall_col_rate, within_dom_col_rate, len(results)

# 1. Baseline measurements on DEV
print("\n--- Measuring Baseline (cfg_v5_09 and cir_v1_05) ---")
base_t2i_dom_err, base_t2i_col_ov, base_t2i_col_wd = [], [], []
for q in t2i_dev:
    res, _, _ = svc.search_text_to_image(q["query_text"], "cfg_v5_09", top_k=10)
    d_err, c_ov, c_wd, _ = eval_within_domain_metrics(res, q)
    base_t2i_dom_err.append(d_err)
    base_t2i_col_ov.append(c_ov)
    base_t2i_col_wd.append(c_wd)

base_cir_dom_err, base_cir_col_ov, base_cir_col_wd = [], [], []
for q in cir_dev:
    res, _, _ = svc.search_cir_catalog(q["product_id"], q["modifier_text"], "cir_v1_05", top_k=10, exclude_reference=False)
    d_err, c_ov, c_wd, _ = eval_within_domain_metrics(res, q)
    base_cir_dom_err.append(d_err)
    base_cir_col_ov.append(c_ov)
    base_cir_col_wd.append(c_wd)

print(f"Baseline T2I cfg_v5_09 : DomErr={sum(base_t2i_dom_err)/len(base_t2i_dom_err)*100:.2f}%, ColHit(Overall)={sum(base_t2i_col_ov)/len(base_t2i_col_ov)*100:.2f}%, ColHit(Within-Domain)={sum(base_t2i_col_wd)/len(base_t2i_col_wd)*100:.2f}%")
print(f"Baseline CIR cir_v1_05 : DomErr={sum(base_cir_dom_err)/len(base_cir_dom_err)*100:.2f}%, ColHit(Overall)={sum(base_cir_col_ov)/len(base_cir_col_ov)*100:.2f}%, ColHit(Within-Domain)={sum(base_cir_col_wd)/len(base_cir_col_wd)*100:.2f}%")

# 2. Grid Search candidate weight configurations
grid = [
    # (name, w_typ_match, w_col_match, w_grp_mis, w_typ_mis)
    ("Set_A (Default)", 0.50, 0.40, 0.80, 0.10),
    ("Set_B (High Color)", 0.70, 0.60, 1.00, 0.10),
    ("Set_C (Strong Color)", 0.85, 0.75, 1.20, 0.15),
    ("Set_D (Max Color)", 0.90, 0.80, 1.40, 0.15),
    ("Set_E (Balanced High)", 0.80, 0.70, 1.20, 0.10),
]

print("\n--- Running Grid Search on DEV Set ---")
print(f"{'Config Set':<20} | {'CIR DomErr':<11} | {'CIR Col(Within)':<16} | {'T2I DomErr':<11} | {'T2I Col(Within)':<16}")
print("-" * 85)

for name, w_typ, w_col, w_grp, w_mis in grid:
    # Temporarily set weights in service config
    svc.cfg["domain_ranking"]["weights"]["type_match_bonus"] = w_typ
    svc.cfg["domain_ranking"]["weights"]["color_match_bonus"] = w_col
    svc.cfg["domain_ranking"]["weights"]["group_mismatch_penalty"] = w_grp
    svc.cfg["domain_ranking"]["weights"]["type_mismatch_penalty"] = w_mis

    cir_de, cir_cwd = [], []
    for q in cir_dev:
        res, _, _ = svc.search_cir_catalog(q["product_id"], q["modifier_text"], "cir_v1_06", top_k=10, exclude_reference=False)
        d_err, _, c_wd, _ = eval_within_domain_metrics(res, q)
        cir_de.append(d_err)
        cir_cwd.append(c_wd)

    t2i_de, t2i_cwd = [], []
    for q in t2i_dev:
        res, _, _ = svc.search_text_to_image(q["query_text"], "cfg_v5_10", top_k=10)
        d_err, _, c_wd, _ = eval_within_domain_metrics(res, q)
        t2i_de.append(d_err)
        t2i_cwd.append(c_wd)

    m_cir_de = sum(cir_de) / len(cir_de) * 100
    m_cir_cwd = sum(cir_cwd) / len(cir_cwd) * 100
    m_t2i_de = sum(t2i_de) / len(t2i_de) * 100
    m_t2i_cwd = sum(t2i_cwd) / len(t2i_cwd) * 100

    print(f"{name:<20} | {m_cir_de:>9.2f}% | {m_cir_cwd:>14.2f}% | {m_t2i_de:>9.2f}% | {m_t2i_cwd:>14.2f}%")
