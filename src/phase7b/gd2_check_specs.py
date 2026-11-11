import json
from pathlib import Path

def check_specs():
    for fname in ['eval/handwritten_queries.json', 'eval/unseen_testset_v2.json', 'eval/heldout_queries.json']:
        p = Path(fname)
        if not p.exists():
            continue
        with open(p, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"=== {fname} ({len(data)} items) ===")
        found = 0
        for idx, item in enumerate(data):
            spec = item.get('spec') or {}
            ats = spec.get('articleType', [])
            if isinstance(ats, str):
                ats = [ats]
            for at in ats:
                if at in ['Swimwear', 'Jumpsuit', 'Bath Robe', 'Tracksuits', 'Track Pants']:
                    print(f"  [{idx}] q='{item.get('query')}', spec_AT={ats}")
                    found += 1
                    break
        if found == 0:
            print("  No queries targeting these 5 articleTypes.")

if __name__ == '__main__':
    check_specs()
