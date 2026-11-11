import pandas as pd
import numpy as np
from src.path_utils import resolve_input_path

def survey():
    cand_path = resolve_input_path("data/catalog/candidates_v3.parquet")
    cat_path = resolve_input_path("data/catalog/catalog.parquet")
    
    cand_df = pd.read_parquet(cand_path)
    cat_df = pd.read_parquet(cat_path)
    cat_in = cat_df[cat_df["in_scope"] == True]
    
    # v2 slot counts
    v2_slots = cat_in.groupby(["articleType", "gender"]).size().to_dict()
    
    # Filter candidates serving_eligible == True
    eligible = cand_df[cand_df["serving_eligible"] == True].copy()
    print(f"Total serving_eligible candidates: {len(eligible)}")
    
    unlocked_5 = {"Swimwear", "Jumpsuit", "Bath Robe", "Tracksuits", "Track Pants"}
    
    # Define T1, T2, T3
    # T1: attr_confidence == 'high'
    # T2: (cat_conf == 'high' or (cat_conf == 'medium' and articleType in unlocked_5)) and (color_conf != 'high' or attr_confidence != 'high')
    # T3: ambiguous or out of schema
    
    is_t1 = (eligible["attr_confidence"] == "high")
    
    is_cat_reliable = (eligible["cat_conf"] == "high") | (
        (eligible["cat_conf"] == "medium") & (eligible["articleType"].isin(unlocked_5))
    )
    is_gender_reliable = eligible["gender_conf"].isin(["high", "medium"]) if "gender_conf" in eligible.columns else True
    
    # T2: cat & gender reliable, but color NOT reliable (low or missing)
    is_t2 = (~is_t1) & is_cat_reliable & is_gender_reliable & (~eligible["articleType"].isin(["Tops/Shirts-ambiguous", "Coats"]))
    
    # T3: ambiguous / out of schema
    is_t3 = eligible["articleType"].isin(["Tops/Shirts-ambiguous", "Coats"]) | (eligible["cat_conf"] == "low")
    
    eligible["tier"] = "Excluded"
    eligible.loc[is_t1, "tier"] = "T1"
    eligible.loc[is_t2, "tier"] = "T2"
    eligible.loc[is_t3, "tier"] = "T3"
    
    print("\nTier distribution in serving_eligible:")
    print(eligible["tier"].value_counts(dropna=False))
    
    print("\nTier by Source:")
    print(pd.crosstab(eligible["source"], eligible["tier"]))
    
    # Check 5 unlocked groups in candidates
    print("\nUnlocked 5 groups in candidates:")
    u5_df = eligible[eligible["articleType"].isin(unlocked_5)]
    print(pd.crosstab(u5_df["articleType"], u5_df["tier"]))
    
    return eligible, v2_slots

if __name__ == "__main__":
    survey()
