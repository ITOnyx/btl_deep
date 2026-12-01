import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.engine_service import AppSearchService
from scripts.eval_domain_consistency import generate_evaluation_dataset

svc = AppSearchService("index/test_gallery")
t2i_dev, cir_dev = generate_evaluation_dataset(svc.id_map, seed=42)
in_scope_domains = {"Quần áo", "Giày dép", "Túi & Ví", "Phụ kiện thời trang", "Đồng hồ", "Trang sức", "Kính mắt"}
cir_dev = [q for q in cir_dev if q["target_domain"] in in_scope_domains]

print(f"Total in-scope CIR queries: {len(cir_dev)}")
no_color_count = sum(1 for q in cir_dev if not q.get("target_color"))
print(f"Queries with NO target color (e.g. 'nhưng cho nữ'): {no_color_count}")

# Check CIR queries with target_color
col_queries = [q for q in cir_dev if q.get("target_color")]
print(f"Queries WITH target color: {len(col_queries)}")

for i, q in enumerate(col_queries[:10]):
    print(f"Q{i+1}: PID={q['product_id']} mod='{q['modifier_text']}' ref_typ={q.get('ref_type')} target_col={q.get('target_color')}")
