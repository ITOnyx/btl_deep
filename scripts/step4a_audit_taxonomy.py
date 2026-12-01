import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import pandas as pd
from src.serve.taxonomy import ARTICLE_TO_TAXONOMY

df = pd.read_csv("data/fashion-dataset/styles.csv", on_bad_lines="skip")

ambiguous_types = {}
for art in sorted(ARTICLE_TO_TAXONOMY.keys()):
    sub_df = df[df["articleType"] == art]
    if len(sub_df) == 0:
        continue
    masters = sub_df["masterCategory"].value_counts().to_dict()
    subs = sub_df["subCategory"].value_counts().to_dict()
    tax_dom, tax_grp, _ = ARTICLE_TO_TAXONOMY[art]

    if len(masters) > 1 or len(subs) > 1:
        ambiguous_types[art] = {
            "taxonomy": (tax_dom, tax_grp),
            "masterCategories": masters,
            "subCategories": subs,
            "total_items": len(sub_df)
        }

print(f"Total articleTypes in taxonomy: {len(ARTICLE_TO_TAXONOMY)}")
print(f"ArticleTypes with multiple master/sub categories in styles.csv: {len(ambiguous_types)}")
for art, info in sorted(ambiguous_types.items()):
    print(f"\n{art} (Total {info['total_items']}) -> Gán Taxonomy: {info['taxonomy']}")
    print(f"   masterCategory gốc: {info['masterCategories']}")
    print(f"   subCategory gốc: {info['subCategories']}")
