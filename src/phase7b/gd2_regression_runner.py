import sys
import json
import time
from pathlib import Path
from copy import deepcopy
from typing import Dict, List, Any, Set, Tuple

import pandas as pd
import numpy as np

# Ensure repository root is on sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.engine import SearchService
from src.query_parser_v2 import QueryParserV2
from src.path_utils import resolve_input_path

def evaluate_relevance(item: Dict[str, Any], spec: Dict[str, Any], catalog_df_indexed: Dict[str, Dict[str, Any]]) -> bool:
    """
    Checks if retrieved item matches expected spec.
    """
    item_id = str(item.get("item_id", item.get("id", "")))
    cat_row = catalog_df_indexed.get(item_id, item)

    # 1. articleType
    at_spec = spec.get("articleType")
    if at_spec:
        if isinstance(at_spec, str):
            at_spec = [at_spec]
        if cat_row.get("articleType") not in at_spec:
            return False

    # 2. gender
    g_spec = spec.get("gender")
    if g_spec:
        if isinstance(g_spec, list) and len(g_spec) > 0:
            g_spec = g_spec[0]
        cat_g = cat_row.get("gender")
        # Match if exact or unisex
        if g_spec != "Unisex" and cat_g != "Unisex" and cat_g != g_spec:
            return False

    # 3. baseColour / colour
    col_spec = spec.get("baseColour") or spec.get("colour")
    if col_spec:
        if isinstance(col_spec, str):
            col_spec = [col_spec]
        cat_c = cat_row.get("baseColour")
        if cat_c not in col_spec:
            return False

    # 4. brand
    b_spec = spec.get("brand")
    if b_spec:
        if cat_row.get("brand") != b_spec:
            return False

    return True

def count_relevant_vectorized(df: pd.DataFrame, spec: Dict[str, Any], cache: Dict[str, int]) -> int:
    if not spec:
        return 10
    key = json.dumps(spec, sort_keys=True)
    if key in cache:
        return cache[key]

    mask = np.ones(len(df), dtype=bool)
    at_spec = spec.get("articleType")
    if at_spec:
        if isinstance(at_spec, str):
            at_spec = [at_spec]
        mask &= df["articleType"].isin(at_spec).values

    g_spec = spec.get("gender")
    if g_spec:
        if isinstance(g_spec, list) and len(g_spec) > 0:
            g_spec = g_spec[0]
        if g_spec != "Unisex":
            mask &= ((df["gender"] == g_spec) | (df["gender"] == "Unisex")).values

    col_spec = spec.get("baseColour") or spec.get("colour")
    if col_spec:
        if isinstance(col_spec, str):
            col_spec = [col_spec]
        mask &= df["baseColour"].isin(col_spec).values

    b_spec = spec.get("brand")
    if b_spec:
        mask &= (df["brand"] == b_spec).values

    total = int(np.sum(mask))
    cache[key] = total
    return total

def compute_ap(is_rel: List[bool], total_relevant: int, k: int = 10) -> float:
    if total_relevant <= 0:
        return 0.0
    hits = 0
    sum_p = 0.0
    for i, r in enumerate(is_rel[:k]):
        if r:
            hits += 1
            sum_p += hits / (i + 1)
    norm = min(total_relevant, k)
    return sum_p / norm if norm > 0 else 0.0

def run_gd2_regression():
    print("=== GĐ2: LEXICON REGRESSION RUNNER ===")
    
    # 1. Prepare Lexicons
    with open("src/lexicon_vi.json", "r", encoding="utf-8") as f:
        lex_orig = json.load(f)

    lex_new = deepcopy(lex_orig)
    at_dict = lex_new.setdefault("article_types", {})

    new_swimwear = [
        "do boi", "bikini", "ao tam", "do tam", "ao boi", "quan boi",
        "do boi mot manh", "do boi hai manh", "do boi lien than",
        "monokini", "swimwear", "swimsuit", "swimsuits",
        "bo do boi", "set do boi", "swimming trunks", "swim trunks", "speedo"
    ]
    new_jumpsuit = [
        "jumpsuit", "jump suit", "jumpsuits", "ao lien quan",
        "bo ao lien quan", "bo jumpsuit", "do bay", "bo do bay",
        "set jumpsuit", "set jump", "playsuit", "romper",
        "quan lien ao", "bo lien than", "ao lien quan jumpsuit", "bo lien quan"
    ]
    new_bath_robe = [
        "ao choang tam", "ao choang ngu", "ao choang tam khach san",
        "ao choang bong", "bath robe", "bathrobe", "bathrobes",
        "ao choang bath robe", "ao choang mac o nha"
    ]
    new_tracksuits = [
        "bo do the thao", "bo the thao", "bo ni the thao",
        "set do the thao", "set the thao", "bo quan ao the thao",
        "tracksuit", "tracksuits", "bo do the duc", "bo the duc",
        "bo quan ao the duc", "bo ni", "set ni", "set do ni",
        "bo tap gym", "set do tap the thao"
    ]
    existing_track_pants = at_dict.get("Track Pants", [])
    additional_track_pants = [
        "tracksuit bottoms", "tracksuit bottom", "quan track pants",
        "quan bo gau", "quan ni bo gau",
        "sweatpants", "sweat pants", "quan ong bo"
    ]
    updated_track_pants = list(dict.fromkeys(existing_track_pants + additional_track_pants))

    at_dict["Swimwear"] = new_swimwear
    at_dict["Jumpsuit"] = new_jumpsuit
    at_dict["Bath Robe"] = new_bath_robe
    at_dict["Tracksuits"] = new_tracksuits
    at_dict["Track Pants"] = updated_track_pants

    cand_lex_path = "eval/phase7/lexicon_vi_candidate.json"
    Path(cand_lex_path).parent.mkdir(parents=True, exist_ok=True)
    with open(cand_lex_path, "w", encoding="utf-8") as f:
        json.dump(lex_new, f, ensure_ascii=False, indent=2)
    print(f"Candidate lexicon saved to {cand_lex_path}")

    # 2. Init Parsers & Engine
    parser_old = QueryParserV2(lexicon_path="src/lexicon_vi.json")
    parser_new = QueryParserV2(lexicon_path=cand_lex_path)

    print("Initializing SearchService...")
    service = SearchService(config_path="config.yaml")
    engine = service.engine

    # Index catalog by item_id
    catalog_indexed = {str(r["item_id"]): dict(r) for _, r in engine.df.iterrows()}

    # 3. Load Datasets
    suites = []

    # Suite A: 708 queries.csv
    df_708 = pd.read_csv("eval/text2img_test/queries.csv")
    q_col = "truy_vấn" if "truy_vấn" in df_708.columns else "query"
    items_708 = []
    for _, r in df_708.iterrows():
        exp = json.loads(r["kỳ_vọng"]) if isinstance(r["kỳ_vọng"], str) else (r["kỳ_vọng"] or {})
        items_708.append({
            "id": str(r["id"]),
            "query": str(r[q_col]),
            "spec": exp,
            "note": str(r.get("ghi_chú", ""))
        })
    suites.append(("708_queries", items_708))

    # Suite B: 100 handwritten_queries.json
    with open("eval/handwritten_queries.json", "r", encoding="utf-8") as f:
        hw_data = json.load(f)
    items_hw = []
    for item in hw_data:
        items_hw.append({
            "id": str(item.get("id")),
            "query": str(item.get("query")),
            "spec": item.get("spec") or {},
            "note": str(item.get("note", ""))
        })
    suites.append(("handwritten_100", items_hw))

    # Suite C: 32 unseen_testset_v2.json
    with open("eval/unseen_testset_v2.json", "r", encoding="utf-8") as f:
        unseen_data = json.load(f)
    items_unseen = []
    for item in unseen_data:
        items_unseen.append({
            "id": str(item.get("id")),
            "query": str(item.get("query")),
            "spec": item.get("spec") or {},
            "note": str(item.get("note", ""))
        })
    suites.append(("unseen_32", items_unseen))

    # Suite D: 30 heldout_queries.json
    with open("eval/heldout_queries.json", "r", encoding="utf-8") as f:
        heldout_data = json.load(f)
    items_heldout = []
    for item in heldout_data:
        items_heldout.append({
            "id": str(item.get("id")),
            "query": str(item.get("query")),
            "spec": item.get("spec") or {},
            "note": str(item.get("note", ""))
        })
    suites.append(("heldout_30", items_heldout))

    total_queries = sum(len(items) for _, items in suites)
    print(f"Total query suites: {len(suites)}, Total queries to run: {total_queries} (x2 old/new)")

    # 4. Run Evaluation
    overall_report = {
        "candidate_lexicon_summary": {
            "Swimwear_count": len(new_swimwear),
            "Jumpsuit_count": len(new_jumpsuit),
            "Bath_Robe_count": len(new_bath_robe),
            "Tracksuits_count": len(new_tracksuits),
            "Track_Pants_count": len(updated_track_pants),
        },
        "suites": {}
    }

    all_changed_top1 = []
    all_changed_top10 = []
    rel_cache = {}

    for sname, items in suites:
        print(f"\n--- Running Suite: {sname} ({len(items)} queries) ---")
        old_hits = []
        old_precs = []
        old_aps = []

        new_hits = []
        new_precs = []
        new_aps = []

        suite_changes_top1 = []
        suite_changes_top10 = []

        for idx, it in enumerate(items):
            qid = it["id"]
            qtext = it["query"]
            spec = it["spec"]

            # Compute total relevant in catalog for AP normalization
            total_rel = count_relevant_vectorized(engine.df, spec, rel_cache)
            if total_rel == 0:
                total_rel = 10 # Default fallback if spec open

            # 1. Run OLD
            engine.parser = parser_old
            res_old = engine.search_text(qtext, top_k=10)
            ids_old = [str(r["item_id"]) for r in res_old]
            rel_old = [evaluate_relevance(r, spec, catalog_indexed) if spec else True for r in res_old]

            hit_old = 1.0 if any(rel_old) else 0.0
            prec_old = sum(rel_old) / len(rel_old) if rel_old else 0.0
            ap_old = compute_ap(rel_old, total_rel, k=10)

            old_hits.append(hit_old)
            old_precs.append(prec_old)
            old_aps.append(ap_old)

            # 2. Run NEW
            engine.parser = parser_new
            res_new = engine.search_text(qtext, top_k=10)
            ids_new = [str(r["item_id"]) for r in res_new]
            rel_new = [evaluate_relevance(r, spec, catalog_indexed) if spec else True for r in res_new]

            hit_new = 1.0 if any(rel_new) else 0.0
            prec_new = sum(rel_new) / len(rel_new) if rel_new else 0.0
            ap_new = compute_ap(rel_new, total_rel, k=10)

            new_hits.append(hit_new)
            new_precs.append(prec_new)
            new_aps.append(ap_new)

            # Compare Top-1
            top1_old = ids_old[0] if ids_old else None
            top1_new = ids_new[0] if ids_new else None
            if top1_old != top1_new:
                change_item = {
                    "suite": sname,
                    "id": qid,
                    "query": qtext,
                    "spec": spec,
                    "top1_old": top1_old,
                    "top1_new": top1_new,
                    "p_old": parser_old.parse(qtext).get("articleType"),
                    "p_new": parser_new.parse(qtext).get("articleType"),
                    "hit10_old": hit_old,
                    "hit10_new": hit_new,
                    "ap10_old": ap_old,
                    "ap10_new": ap_new,
                    "reason": f"articleType changed from {parser_old.parse(qtext).get('articleType')} to {parser_new.parse(qtext).get('articleType')}"
                }
                suite_changes_top1.append(change_item)
                all_changed_top1.append(change_item)

            # Compare Top-10 set
            if ids_old != ids_new:
                diff_ids_new = [x for x in ids_new if x not in ids_old]
                diff_ids_dropped = [x for x in ids_old if x not in ids_new]
                change_10 = {
                    "suite": sname,
                    "id": qid,
                    "query": qtext,
                    "spec": spec,
                    "parser_old": parser_old.parse(qtext),
                    "parser_new": parser_new.parse(qtext),
                    "dropped_ids": diff_ids_dropped,
                    "added_ids": diff_ids_new,
                    "metrics_old": {"hit10": hit_old, "p10": prec_old, "ap10": ap_old},
                    "metrics_new": {"hit10": hit_new, "p10": prec_new, "ap10": ap_new},
                    "delta_ap10": ap_new - ap_old
                }
                suite_changes_top10.append(change_10)
                all_changed_top10.append(change_10)

        # Suite summary
        m_hit_old = float(np.mean(old_hits))
        m_prec_old = float(np.mean(old_precs))
        m_ap_old = float(np.mean(old_aps))

        m_hit_new = float(np.mean(new_hits))
        m_prec_new = float(np.mean(new_precs))
        m_ap_new = float(np.mean(new_aps))

        delta_hit = m_hit_new - m_hit_old
        delta_prec = m_prec_new - m_prec_old
        delta_ap = m_ap_new - m_ap_old

        print(f"Results for {sname}:")
        print(f"  Hit@10: {m_hit_old:.4f} -> {m_hit_new:.4f} (delta: {delta_hit:+.4f})")
        print(f"  P@10:   {m_prec_old:.4f} -> {m_prec_new:.4f} (delta: {delta_prec:+.4f})")
        print(f"  AP@10:  {m_ap_old:.4f} -> {m_ap_new:.4f} (delta: {delta_ap:+.4f})")
        print(f"  Top-1 changes: {len(suite_changes_top1)} / {len(items)}")
        print(f"  Top-10 changes: {len(suite_changes_top10)} / {len(items)}")

        overall_report["suites"][sname] = {
            "count": len(items),
            "old_metrics": {"Hit@10": m_hit_old, "P@10": m_prec_old, "AP@10": m_ap_old},
            "new_metrics": {"Hit@10": m_hit_new, "P@10": m_prec_new, "AP@10": m_ap_new},
            "delta": {"Hit@10": delta_hit, "P@10": delta_prec, "AP@10": delta_ap},
            "top1_changes_count": len(suite_changes_top1),
            "top10_changes_count": len(suite_changes_top10),
            "top1_changes": suite_changes_top1,
            "top10_changes": suite_changes_top10
        }

    overall_report["total_queries"] = total_queries
    overall_report["total_changed_top1"] = len(all_changed_top1)
    overall_report["total_changed_top10"] = len(all_changed_top10)

    # Save to reports/phase7/gd2_regression_report.json
    out_rep_path = Path("reports/phase7/gd2_regression_report.json")
    out_rep_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_rep_path, "w", encoding="utf-8") as f:
        json.dump(overall_report, f, ensure_ascii=False, indent=2)
    print(f"\nReport saved to {out_rep_path}")

    # Check degradation threshold (< 0.2 points)
    for sname, sdata in overall_report["suites"].items():
        for metric in ["Hit@10", "P@10", "AP@10"]:
            delta = sdata["delta"][metric]
            assert delta >= -0.002, f"❌ VI PHẠM YÊU CẦU: Metric {metric} của {sname} giảm {delta:.4f} > 0.002 (0.2 điểm)!"

    print("✅ TẤT CẢ CHỈ SỐ KHÔNG GIẢM QUÁ 0.2 ĐIỂM (PASS REQUIREMENT)")

if __name__ == "__main__":
    run_gd2_regression()
