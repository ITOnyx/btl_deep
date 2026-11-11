import json
import pandas as pd
from pathlib import Path
from copy import deepcopy

from src.query_parser_v2 import QueryParserV2

def verify_lexicon_diff():
    # 1. Load current lexicon
    with open('src/lexicon_vi.json', 'r', encoding='utf-8') as f:
        lex_orig = json.load(f)

    lex_new = deepcopy(lex_orig)
    at_dict = lex_new.get("article_types", {})

    # Propose new entries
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

    # Write temporary lexicon to test
    temp_lex_path = "eval/phase7/temp_lexicon_vi.json"
    Path(temp_lex_path).parent.mkdir(parents=True, exist_ok=True)
    with open(temp_lex_path, "w", encoding="utf-8") as f:
        json.dump(lex_new, f, ensure_ascii=False, indent=2)

    parser_old = QueryParserV2(lexicon_path="src/lexicon_vi.json")
    parser_new = QueryParserV2(lexicon_path=temp_lex_path)

    # Compare on datasets
    datasets = [
        ("708 queries.csv", "eval/text2img_test/queries.csv", "truy_vấn"),
        ("handwritten_queries.json", "eval/handwritten_queries.json", "query"),
        ("unseen_testset_v2.json", "eval/unseen_testset_v2.json", "query"),
        ("heldout_queries.json", "eval/heldout_queries.json", "query"),
    ]

    for dname, dpath, qkey in datasets:
        print(f"\n=================== Checking {dname} ===================")
        p = Path(dpath)
        if not p.exists():
            print(f"File {dpath} does not exist!")
            continue
        
        if dpath.endswith(".csv"):
            df = pd.read_csv(dpath)
            queries = [str(r[qkey]) for _, r in df.iterrows()]
            ids = [str(r.get("id", i)) for i, r in df.iterrows()]
        else:
            with open(dpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            queries = [str(item.get(qkey, "")) for item in data]
            ids = [str(item.get("id", i)) for i, item in enumerate(data)]

        diffs = []
        for q_id, q_text in zip(ids, queries):
            res_old = parser_old.parse(q_text)
            res_new = parser_new.parse(q_text)
            
            # Compare key parsed fields
            keys = ["articleType", "gender", "baseColour", "usage", "season", "brand"]
            changed = {k: (res_old.get(k), res_new.get(k)) for k in keys if res_old.get(k) != res_new.get(k)}
            if changed:
                diffs.append((q_id, q_text, changed))

        print(f"Total queries: {len(queries)}, Changed queries: {len(diffs)}")
        for q_id, q_text, changed in diffs:
            print(f"  [{q_id}] '{q_text}':")
            for k, (v_old, v_new) in changed.items():
                print(f"      {k}: {v_old} -> {v_new}")

if __name__ == "__main__":
    verify_lexicon_diff()
