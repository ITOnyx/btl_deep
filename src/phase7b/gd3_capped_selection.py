import sys
import json
import random
from pathlib import Path
from typing import Dict, List, Any, Tuple, Set
from collections import defaultdict, Counter

import pandas as pd
import numpy as np

# Set seed 42
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.path_utils import resolve_input_path

UNLOCKED_5_CATEGORIES = {"Swimwear", "Jumpsuit", "Bath Robe", "Tracksuits", "Track Pants"}

def classify_candidate_tier(row: pd.Series) -> str:
    """
    Classifies candidate into T1, T2, T3 or Excluded.
    - T1: attr_confidence == 'high' OR (articleType in unlocked_5 and color_conf == 'high' and cat_conf in ['high', 'medium'])
    - T2: cat & gender reliable, but color_conf is low/missing:
          (cat_conf == 'high' and color_conf == 'low') OR
          (articleType in unlocked_5 and color_conf == 'low' and cat_conf in ['high', 'medium'])
    - T3: ambiguous / out of schema (Tops/Shirts-ambiguous, Coats, cat_conf == 'low')
    - Excluded: not serving_eligible, or invalid
    """
    if not row.get("serving_eligible", False):
        return "Excluded"
    
    at = row.get("articleType")
    cat_conf = row.get("cat_conf")
    color_conf = row.get("color_conf")
    attr_conf = row.get("attr_confidence")
    gender_conf = row.get("gender_conf", "high")
    
    # T3: ambiguous or out of schema
    if at in ["Tops/Shirts-ambiguous", "Coats"] or cat_conf == "low":
        return "T3"
    
    # Check if category & gender are reliable
    is_cat_gender_reliable = (
        (cat_conf == "high" or (cat_conf == "medium" and at in UNLOCKED_5_CATEGORIES))
        and gender_conf in ["high", "medium"]
    )
    if not is_cat_gender_reliable:
        return "Excluded"
    
    # T1: loại + giới + màu đáng tin
    if attr_conf == "high" or (at in UNLOCKED_5_CATEGORIES and color_conf == "high"):
        return "T1"
    
    # T2: loại và giới đáng tin, nhưng màu KHÔNG đáng tin
    if color_conf == "low" or pd.isna(color_conf):
        return "T2"
        
    return "T2"

def rank_candidates_in_slot(
    candidates_slot: pd.DataFrame,
    seed: int = 42
) -> Tuple[List[str], List[str], List[str]]:
    """
    Ranks candidates in a slot into ordered lists for T1, T2, T3.
    Within T1: uses round-robin by baseColour.
    Returns: (ordered_t1_ids, ordered_t2_ids, ordered_t3_ids)
    """
    # 1. T1 candidates with color round-robin
    df_t1 = candidates_slot[candidates_slot["tier"] == "T1"].copy()
    
    # Group by color
    color_groups = defaultdict(list)
    for _, r in df_t1.sample(frac=1.0, random_state=seed).iterrows():
        col = r["baseColour"] if pd.notna(r["baseColour"]) else "Unknown"
        color_groups[col].append(str(r["item_id"]))
        
    ordered_t1 = []
    active_colors = sorted(list(color_groups.keys()))
    
    # Round-robin across colors
    while active_colors:
        next_active = []
        for col in active_colors:
            if color_groups[col]:
                item_id = color_groups[col].pop(0)
                ordered_t1.append(item_id)
                if color_groups[col]:
                    next_active.append(col)
        active_colors = next_active
        
    # 2. T2 candidates (shuffle deterministically)
    df_t2 = candidates_slot[candidates_slot["tier"] == "T2"].copy()
    ordered_t2 = [str(x) for x in df_t2.sample(frac=1.0, random_state=seed)["item_id"].tolist()]
    
    # 3. T3 candidates
    df_t3 = candidates_slot[candidates_slot["tier"] == "T3"].copy()
    ordered_t3 = [str(x) for x in df_t3.sample(frac=1.0, random_state=seed)["item_id"].tolist()]
    
    return ordered_t1, ordered_t2, ordered_t3

def select_for_slot(
    ordered_t1: List[str],
    ordered_t2: List[str],
    ordered_t3: List[str],
    id_to_color: Dict[str, str],
    target_cap: int,
    v2_count: int,
    allow_t3: bool = False,
    draw_multiplier: float = 1.5,
    max_color_pct: float = 0.30,
    max_white_pct: float = 0.15,
    max_t2_pct: float = 0.40
) -> List[str]:
    """
    Selects items for a slot satisfying color caps and T2 caps.
    Draws up to draw_multiplier * slot_quota items.
    """
    if v2_count >= target_cap:
        return []
    
    slot_quota = target_cap - v2_count
    max_draw = int(np.ceil(slot_quota * draw_multiplier))
    
    max_t2_count = int(np.floor(slot_quota * max_t2_pct * draw_multiplier))
    max_color_count = max(1, int(np.floor(slot_quota * max_color_pct * draw_multiplier)))
    max_white_count = max(1, int(np.floor(slot_quota * max_white_pct * draw_multiplier)))
    
    selected = []
    color_counts = Counter()
    
    # 1. Select from T1 first
    for item_id in ordered_t1:
        if len(selected) >= max_draw:
            break
        col = id_to_color.get(item_id, "Unknown")
        cap = max_white_count if col == "White" else max_color_count
        if color_counts[col] < cap:
            selected.append(item_id)
            color_counts[col] += 1
            
    # 2. Select from T2 if still needed and under max_t2_count
    t2_selected = 0
    for item_id in ordered_t2:
        if len(selected) >= max_draw or t2_selected >= max_t2_count:
            break
        selected.append(item_id)
        t2_selected += 1
        
    # 3. Select from T3 (only if allow_t3 == True, e.g. for Option L)
    if allow_t3:
        for item_id in ordered_t3:
            if len(selected) >= max_draw:
                break
            selected.append(item_id)
            
    return selected

def build_selections():
    print("=== GĐ3: CAPPED SELECTION BUILDER (S, M, L) ===")
    
    # 1. Load candidates and catalog
    cand_path = resolve_input_path("data/catalog/candidates_v3.parquet")
    cat_path = resolve_input_path("data/catalog/catalog.parquet")
    
    cand_df = pd.read_parquet(cand_path)
    cat_df = pd.read_parquet(cat_path)
    cat_in = cat_df[cat_df["in_scope"] == True]
    
    v2_slot_counts = cat_in.groupby(["articleType", "gender"]).size().to_dict()
    
    # 2. Assign tiers
    cand_df["tier"] = cand_df.apply(classify_candidate_tier, axis=1)
    
    print("\n--- Candidate Tier Distribution ---")
    print(cand_df["tier"].value_counts())
    
    # Filter to eligible tiers (T1, T2, T3)
    eligible_df = cand_df[cand_df["tier"].isin(["T1", "T2", "T3"])].copy()
    
    # Build id to metadata lookup
    id_to_color = dict(zip(eligible_df["item_id"].astype(str), eligible_df["baseColour"]))
    
    # Group candidates by slot (articleType, gender)
    slots = eligible_df.groupby(["articleType", "gender"])
    
    # Pre-rank every slot deterministically
    slot_ranked = {}
    for (at, g), group in slots:
        o_t1, o_t2, o_t3 = rank_candidates_in_slot(group, seed=RANDOM_SEED)
        slot_ranked[(at, g)] = (o_t1, o_t2, o_t3)
        
    # 3. Run Selection for S (cap=300), M (cap=500), L (cap=1000)
    opts = [
        ("S", 300, False),
        ("M", 500, False),
        ("L", 1000, True)
    ]
    
    selected_by_opt = {}
    
    for opt_name, cap_val, allow_t3 in opts:
        opt_selected_ids = []
        for (at, g), (o_t1, o_t2, o_t3) in slot_ranked.items():
            v2_n = v2_slot_counts.get((at, g), 0)
            sel_slot = select_for_slot(
                ordered_t1=o_t1,
                ordered_t2=o_t2,
                ordered_t3=o_t3,
                id_to_color=id_to_color,
                target_cap=cap_val,
                v2_count=v2_n,
                allow_t3=allow_t3,
                draw_multiplier=1.5,
                max_color_pct=0.30,
                max_white_pct=0.15,
                max_t2_pct=0.40
            )
            opt_selected_ids.extend(sel_slot)
            
        selected_by_opt[opt_name] = opt_selected_ids
        print(f"\nOption {opt_name} (cap={cap_val}): Drawn {len(opt_selected_ids)} candidates across {len(slot_ranked)} slots")

    # 4. Verify Nesting: S subset M subset L
    set_s = set(selected_by_opt["S"])
    set_m = set(selected_by_opt["M"])
    set_l = set(selected_by_opt["L"])
    
    s_sub_m = set_s.issubset(set_m)
    m_sub_l = set_m.issubset(set_l)
    print(f"\n--- Nesting Verification ---")
    print(f"S subset M: {s_sub_m} (S diff M count: {len(set_s - set_m)})")
    print(f"M subset L: {m_sub_l} (M diff L count: {len(set_m - set_l)})")
    
    # 5. Export parquet files
    out_dir = Path("eval/phase7")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    summary_data = []
    
    for opt_name in ["S", "M", "L"]:
        sel_ids = selected_by_opt[opt_name]
        df_opt = eligible_df[eligible_df["item_id"].astype(str).isin(sel_ids)].copy()
        
        # In T2, update baseColour to 'Unknown' and title_vi_display to remove color
        is_t2 = (df_opt["tier"] == "T2")
        df_opt.loc[is_t2, "baseColour"] = "Unknown"
        df_opt.loc[is_t2, "color_conf"] = "low"
        
        # Save parquet
        parquet_p = out_dir / f"selection_{opt_name}.parquet"
        df_opt.to_parquet(parquet_p, index=False)
        print(f"Saved {parquet_p} ({len(df_opt)} rows)")
        
        # Compute tier breakdown
        tier_counts = df_opt["tier"].value_counts().to_dict()
        color_counts = df_opt["baseColour"].value_counts().head(10).to_dict()
        top_slots = df_opt.groupby(["articleType", "gender"]).size().sort_values(ascending=False).head(10).to_dict()
        
        summary_data.append({
            "option": opt_name,
            "target_cap": 300 if opt_name == "S" else (500 if opt_name == "M" else 1000),
            "drawn_candidates": len(df_opt),
            "tier_breakdown": tier_counts,
            "top_colors": color_counts,
            "slots_expanded_count": len(df_opt.groupby(["articleType", "gender"])),
        })
        
    # Write summary json
    with open("reports/phase7/gd3_selection_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)
    print("Summary written to reports/phase7/gd3_selection_summary.json")

if __name__ == "__main__":
    build_selections()
