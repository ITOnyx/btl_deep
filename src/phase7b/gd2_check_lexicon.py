import json
from pathlib import Path
import pandas as pd

def check_existing():
    with open('src/lexicon_vi.json', 'r', encoding='utf-8') as f:
        lex = json.load(f)

    print("--- Check 'the thao' in lexicon ---")
    for sec, entries in lex.items():
        for can, words in entries.items():
            for w in words:
                if 'the thao' in w.lower():
                    print(f"  [{sec}] {can}: '{w}'")

    print("\n--- Check existing query datasets ---")
    # 1. 708 queries
    df_708 = pd.read_csv('eval/text2img_test/queries.csv')
    print(f"queries.csv: {len(df_708)} rows")
    
    # 2. handwritten_queries.json
    p_hw = Path('eval/handwritten_queries.json')
    if p_hw.exists():
        with open(p_hw, 'r', encoding='utf-8') as f:
            hw = json.load(f)
        print(f"handwritten_queries.json: {len(hw)} queries")
    else:
        print("handwritten_queries.json not found directly in eval/, searching...")
        for p in Path('.').glob('**/handwritten_queries*.json'):
            print("  Found:", p)

    # 3. unseen_testset_v2.json
    p_unseen = Path('eval/unseen_testset_v2.json')
    if p_unseen.exists():
        with open(p_unseen, 'r', encoding='utf-8') as f:
            unseen = json.load(f)
        print(f"unseen_testset_v2.json: {len(unseen)} queries")
    else:
        for p in Path('.').glob('**/unseen*.json'):
            print("  Found unseen:", p)

    # 4. heldout_queries.json
    p_heldout = Path('eval/heldout_queries.json')
    if p_heldout.exists():
        with open(p_heldout, 'r', encoding='utf-8') as f:
            heldout = json.load(f)
        print(f"heldout_queries.json: {len(heldout)} queries")
    else:
        for p in Path('.').glob('**/heldout*.json'):
            print("  Found heldout:", p)

if __name__ == '__main__':
    check_existing()
