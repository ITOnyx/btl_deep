import json
import pandas as pd
from pathlib import Path
from src.query_parser_v2 import QueryParserV2

def inspect_queries():
    parser = QueryParserV2()
    
    # 1. 708
    df_708 = pd.read_csv('eval/text2img_test/queries.csv')
    print("=== 708 queries.csv ===")
    print("Columns:", df_708.columns.tolist())
    query_col = 'truy_vấn' if 'truy_vấn' in df_708.columns else 'query'
    hits_708 = []
    for idx, row in df_708.iterrows():
        q = str(row[query_col])
        parsed = parser.parse(q)
        if any(term in q.lower() for term in ['boi', 'tam', 'jump', 'choang', 'the thao', 'jogger', 'bikini', 'bo do', 'lien quan']):
            hits_708.append((idx, q, parsed.get('articleType'), parsed.get('usage')))
    print(f"Keywords matched in 708 queries: {len(hits_708)}")
    for h in hits_708:
        print(f"  Row {h[0]}: '{h[1]}' -> AT={h[2]}, Usage={h[3]}")

    # 2. handwritten_queries.json
    print("\n=== handwritten_queries.json ===")
    with open('eval/handwritten_queries.json', 'r', encoding='utf-8') as f:
        hw = json.load(f)
    print(f"Total hw queries: {len(hw)}")
    for idx, item in enumerate(hw):
        q = item.get('query', '')
        parsed = parser.parse(q)
        if any(term in q.lower() for term in ['boi', 'tam', 'jump', 'choang', 'the thao', 'jogger', 'bikini', 'bo do', 'lien quan']):
            print(f"  HW {idx}: '{q}' -> AT={parsed.get('articleType')}, Usage={parsed.get('usage')}")

    # 3. unseen_testset_v2.json
    print("\n=== unseen_testset_v2.json ===")
    with open('eval/unseen_testset_v2.json', 'r', encoding='utf-8') as f:
        unseen = json.load(f)
    print(f"Total unseen queries: {len(unseen)}")
    for idx, item in enumerate(unseen):
        q = item.get('query', '')
        parsed = parser.parse(q)
        if any(term in q.lower() for term in ['boi', 'tam', 'jump', 'choang', 'the thao', 'jogger', 'bikini', 'bo do', 'lien quan']):
            print(f"  Unseen {idx}: '{q}' -> AT={parsed.get('articleType')}, Usage={parsed.get('usage')}")

    # 4. heldout_queries.json
    print("\n=== heldout_queries.json ===")
    with open('eval/heldout_queries.json', 'r', encoding='utf-8') as f:
        heldout = json.load(f)
    print(f"Total heldout queries: {len(heldout)}")
    for idx, item in enumerate(heldout):
        q = item.get('query', '')
        parsed = parser.parse(q)
        if any(term in q.lower() for term in ['boi', 'tam', 'jump', 'choang', 'the thao', 'jogger', 'bikini', 'bo do', 'lien quan']):
            print(f"  Heldout {idx}: '{q}' -> AT={parsed.get('articleType')}, Usage={parsed.get('usage')}")

if __name__ == '__main__':
    inspect_queries()
