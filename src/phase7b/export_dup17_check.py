import json
import pandas as pd
from pathlib import Path
from src.path_utils import resolve_input_path, get_project_root, load_config
from src.phase7b.gd1_dense_caption_align import build_uid_to_dense_caption_keys

def export_dup17():
    cfg = load_config('config.yaml')
    proj_root = get_project_root(cfg)
    ckpt_dir = resolve_input_path(cfg['paths']['checkpoint_dir'], cfg=cfg)
    candidates_path = resolve_input_path('data/catalog/candidates_v3.parquet', cfg=cfg)
    merged_dir = proj_root / '_build/Hoc_sau_ver4/data/merged_dataset'

    df_v3 = pd.read_parquet(candidates_path)
    df_all = pd.read_parquet(merged_dir / 'annotations/all.parquet')
    dc = json.loads((ckpt_dir / 'dense_captions_catalog.json').read_text(encoding='utf-8'))
    pm_old_path = ckpt_dir / 'product_metadata_old.json'
    pm_old = json.loads(pm_old_path.read_text(encoding='utf-8')) if pm_old_path.exists() else []

    uid_to_matches, _ = build_uid_to_dense_caption_keys(dc, pm_old, df_all)
    ext_df = df_v3[df_v3['eval_ext_eligible'] == True]

    rows = []
    for r in ext_df.itertuples(index=False):
        uid = str(r.item_id)
        matches = uid_to_matches.get(uid, [])
        if len(matches) > 1:
            full_slug_key = matches[0][0]
            stem_key = matches[1][0]
            
            cap_selected = dc.get(full_slug_key, "")
            cap_alternate = dc.get(stem_key, "")
            
            rows.append({
                "item_id": uid,
                "orig_id": r.orig_id,
                "key_short": stem_key,
                "full_slug_da_chon": full_slug_key,
                "caption_duoc_gan": cap_selected,
                "caption_thay_the": cap_alternate,
                "duong_dan_anh": r.image_path,
                "do_dai_caption_gan": len(cap_selected),
                "do_dai_caption_thay_the": len(cap_alternate),
                "phuong_phap_chon": matches[0][1],
                "phuong_phap_thay_the": matches[1][1]
            })

    out_df = pd.DataFrame(rows)
    out_path = Path("eval/phase7/eval_ext_dup17_check.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Exported {len(out_df)} rows to {out_path}")
    
    # Also sync to project_root if distinct
    if proj_root != Path.cwd():
        p_root_out = proj_root / "eval/phase7/eval_ext_dup17_check.csv"
        p_root_out.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(p_root_out, index=False, encoding="utf-8")
        print(f"Synced to {p_root_out}")

if __name__ == "__main__":
    export_dup17()
