import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.engine_service import AppSearchService
from scripts.eval_domain_consistency import generate_evaluation_dataset
from src.serve.taxonomy import get_taxonomy

svc = AppSearchService("index/test_gallery")
t2i_dev, cir_dev = generate_evaluation_dataset(svc.id_map, seed=42)

in_scope_domains = {"Quần áo", "Giày dép", "Túi & Ví", "Phụ kiện thời trang", "Đồng hồ", "Trang sức", "Kính mắt"}
cir_dev = [q for q in cir_dev if q["target_domain"] in in_scope_domains]

print(f"=== ABLATION STUDY: ISOLATING THE EFFECT OF CANDIDATE POOL K ===")
print(f"DEV CIR Queries (in-scope): {len(cir_dev)}")

# 1. cir_v1_05 with K=100
de_100 = []
for q in cir_dev:
    # cir_v1_05 default candidate pool is 100
    res, _, _ = svc.search_cir_catalog(q["product_id"], q["modifier_text"], "cir_v1_05", top_k=10, exclude_reference=False)
    dom_err = sum(1 for r in res if r.get("domain") != q["target_domain"]) / len(res) if res else 0.0
    de_100.append(dom_err)

# 2. cir_v1_05 with K=200 (hack candidate_pool via custom call or temporarily setting pool)
# In AppSearchService, candidate_pool for cir_v1_05 is read from candidate_pool in _execute_ranking
# Let's run a search where candidate_pool is set to 200
de_200_no_filter = []
for q in cir_dev:
    cat_idx = svc.item_id_to_idx[str(q["product_id"]).strip()]
    mod_inputs = svc.preprocessor.preprocess_single_text(q["modifier_text"], device=svc.device)
    with torch.no_grad():
        mod_txt_emb = svc.model.encode_text(input_ids=mod_inputs["input_ids"], attention_mask=mod_inputs.get("attention_mask"))
        ref_vec = svc.embeddings[cat_idx : cat_idx + 1]
        ref_img_emb = torch.from_numpy(ref_vec).to(svc.device)
        if svc.device == "cuda":
            ref_img_emb = ref_img_emb.half()
        cir_emb = svc.model.cir_combiner(ref_img_emb, mod_txt_emb)
        q_vec = cir_emb.float().cpu().numpy()
    parsed = svc.parser.parse(q["modifier_text"])

    # Search with candidate_pool = 200 without domain filtering
    res = svc._execute_ranking(query_vec=q_vec, top_k=10, parsed_query=parsed, config_id="cir_v1_05", candidate_pool=200)
    dom_err = sum(1 for r in res if r.get("domain") != q["target_domain"]) / len(res) if res else 0.0
    de_200_no_filter.append(dom_err)

# 3. cir_v1_06 with K=200 + 3-tier domain filter
de_v1_06 = []
for q in cir_dev:
    res, _, _ = svc.search_cir_catalog(q["product_id"], q["modifier_text"], "cir_v1_06", top_k=10, exclude_reference=False)
    dom_err = sum(1 for r in res if r.get("domain") != q["target_domain"]) / len(res) if res else 0.0
    de_v1_06.append(dom_err)

avg_de_100 = sum(de_100) / len(de_100) * 100
avg_de_200_nofilter = sum(de_200_no_filter) / len(de_200_no_filter) * 100
avg_de_v1_06 = sum(de_v1_06) / len(de_v1_06) * 100

print(f"\nResults on DEV Set (50 CIR queries):")
print(f"1. cir_v1_05 (K=100, no filter)       : Domain Error = {avg_de_100:.2f}%")
print(f"2. cir_v1_05 (K=200, no filter)       : Domain Error = {avg_de_200_nofilter:.2f}%")
print(f"3. cir_v1_06 (K=200 + Domain Filter)  : Domain Error = {avg_de_v1_06:.2f}%")
