import pandas as pd
from pathlib import Path
from src.path_utils import resolve_input_path

def inspect():
    cat_in = pd.read_parquet(resolve_input_path("data/catalog/catalog.parquet"))
    cat_in = cat_in[cat_in["in_scope"] == True]
    v2_c = cat_in.groupby(["articleType", "gender"]).size().to_dict()

    df_s = pd.read_parquet("eval/phase7/selection_S.parquet")
    df_m = pd.read_parquet("eval/phase7/selection_M.parquet")
    df_l = pd.read_parquet("eval/phase7/selection_L.parquet")

    s_c = df_s.groupby(["articleType", "gender"]).size().to_dict()
    m_c = df_m.groupby(["articleType", "gender"]).size().to_dict()
    l_c = df_l.groupby(["articleType", "gender"]).size().to_dict()

    key_slots = [
        ("Swimwear", "Women"), ("Swimwear", "Men"),
        ("Jumpsuit", "Women"), ("Jumpsuit", "Men"),
        ("Bath Robe", "Women"), ("Bath Robe", "Men"),
        ("Tracksuits", "Men"), ("Tracksuits", "Women"),
        ("Track Pants", "Women"), ("Track Pants", "Men"),
        ("Sweaters", "Women"), ("Sweaters", "Men"),
        ("Jackets", "Women"), ("Jackets", "Men"),
        ("Jeans", "Women"), ("Jeans", "Men"),
        ("Skirts", "Women"), ("Shorts", "Women"),
        ("Night suits", "Women"), ("Night suits", "Men"),
        ("Suits", "Men")
    ]

    header_slot = "Slot (articleType x gender)"
    print(f"| {header_slot:<28} | {'v2':<6} | {'+S (1.5x)':<11} | {'+M (1.5x)':<11} | {'+L (1.5x)':<11} |")
    print("|" + "-"*30 + "|" + "-"*8 + "|" + "-"*13 + "|" + "-"*13 + "|" + "-"*13 + "|")
    for s in key_slots:
        slot_label = f"{s[0]} ({s[1]})"
        v2_n = v2_c.get(s, 0)
        sn = s_c.get(s, 0)
        mn = m_c.get(s, 0)
        ln = l_c.get(s, 0)
        print(f"| {slot_label:<28} | {v2_n:<6} | {sn:<11} | {mn:<11} | {ln:<11} |")

if __name__ == "__main__":
    inspect()
