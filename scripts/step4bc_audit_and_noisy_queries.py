import sys
import random
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.engine_service import AppSearchService
from scripts.eval_domain_consistency import generate_evaluation_dataset
from src.serve.taxonomy import match_query_taxonomy

svc = AppSearchService("index/test_gallery")
t2i_dev, cir_dev = generate_evaluation_dataset(svc.id_map, seed=42)

in_scope_domains = {"Quần áo", "Giày dép", "Túi & Ví", "Phụ kiện thời trang", "Đồng hồ", "Trang sức", "Kính mắt"}
t2i_dev = [q for q in t2i_dev if q["target_domain"] in in_scope_domains]
cir_dev = [q for q in cir_dev if q["target_domain"] in in_scope_domains]

print("=" * 80)
print("PHẦN 4.b: MẪU 50 KẾT QUẢ TOP-10 TỪ cir_v1_06 VÀ cfg_v5_10 ĐỂ DUYỆT TAY")
print("=" * 80)

# Collect top 10 results from a variety of queries
all_sampled_results = []

# Collect from T2I (cfg_v5_10)
for q in t2i_dev[:10]:
    res, parsed, _ = svc.search_text_to_image(q["query_text"], "cfg_v5_10", top_k=10)
    for r in res:
        all_sampled_results.append(("Text->Image (cfg_v5_10)", q["query_text"], r))

# Collect from CIR (cir_v1_06)
for q in cir_dev[:10]:
    res, parsed, _ = svc.search_cir_catalog(q["product_id"], q["modifier_text"], "cir_v1_06", top_k=10, exclude_reference=False)
    for r in res:
        all_sampled_results.append(("CIR (cir_v1_06)", f"PID {q['product_id']} + {q['modifier_text']}", r))

# Random sample 50 items with fixed seed 42
random.seed(42)
sample_50 = random.sample(all_sampled_results, 50)

print(f"{'STT':<4} | {'Luồng':<25} | {'ID':<8} | {'Lĩnh vực':<18} | {'Nhóm':<22} | {'Loại sản phẩm':<20} | {'Màu':<10} | {'Điểm':<7}")
print("-" * 125)
for i, (stream, q_desc, r) in enumerate(sample_50, 1):
    print(f"{i:<4} | {stream:<25} | {r['item_id']:<8} | {r['domain']:<18} | {r['group']:<22} | {r['articleType']:<20} | {r['baseColour']:<10} | {r['final_score']:<7.4f}")

print("\n" + "=" * 80)
print("PHẦN 4.c: 20 TRUY VẤN TEXT SANG ẢNH KHÓ / TỪ ĐƠN / LỖI GÕ / VIẾT TẮT")
print("=" * 80)

noisy_queries = [
    # (query, expected_domain, note)
    ("son", "Chăm sóc cá nhân", "Từ đơn mỹ phẩm (ngoài gallery thời trang)"),
    ("túi", "Túi & Ví", "Từ đơn tiếng Việt không có chữ xách"),
    ("quần", "Quần áo", "Từ đơn danh mục quần"),
    ("áo", "Quần áo", "Từ đơn danh mục áo"),
    ("ao phong", "Quần áo", "Từ lóng không dấu (áo phông = t-shirt)"),
    ("quan bo", "Quần áo", "Từ lóng (quần bò = jeans)"),
    ("giay chay bo", "Giày dép", "Không dấu, thể thao"),
    ("dong ho vang", "Đồng hồ", "Không dấu, màu vàng"),
    ("kinh ram", "Kính mắt", "Từ lóng kính râm = sunglasses"),
    ("that lung da", "Phụ kiện thời trang", "Không dấu"),
    ("vay chu a", "Quần áo", "Váy chữ A"),
    ("dam da hoi", "Quần áo", "Đầm dạ hội"),
    ("dep tong", "Giày dép", "Từ lóng dép tông = flip flops"),
    ("vi da", "Túi & Ví", "Ví da"),
    ("nhan bac", "Trang sức", "Nhẫn bạc"),
    ("lac tay", "Trang sức", "Lắc tay = vòng tay"),
    ("mu luoi chai", "Phụ kiện thời trang", "Lỗi chính tả nhẹ: chai thay vì trai"),
    ("ca vat", "Phụ kiện thời trang", "Cà vạt không dấu"),
    ("ao lot", "Quần áo", "Đồ lót không dấu"),
    ("quan sip", "Quần áo", "Từ mượn tiếng Pháp slip = brief"),
]

print(f"{'STT':<4} | {'Truy vấn':<18} | {'Kỳ vọng':<18} | {'Bộ lọc KH?':<12} | {'Domain trích':<18} | {'Domain Error':<12} | {'Ghi chú'}")
print("-" * 115)

activated_count = 0
correct_domain_count = 0

for i, (q_txt, exp_dom, note) in enumerate(noisy_queries, 1):
    parsed = svc.parser.parse(q_txt)
    tax = match_query_taxonomy(q_txt, parsed)
    extracted_dom = tax["domain"]

    is_activated = (extracted_dom is not None)
    if is_activated:
        activated_count += 1

    # Search with cfg_v5_10
    res, _, _ = svc.search_text_to_image(q_txt, "cfg_v5_10", top_k=10)

    # If domain is Chăm sóc cá nhân (out of scope), hard filter returns 0 items (100% correct, 0 domain error)
    if exp_dom == "Chăm sóc cá nhân":
        dom_err = 0.0 if len(res) == 0 else 1.0
        dom_match = (extracted_dom == exp_dom)
    else:
        # If filter not activated, counted as error per user requirement!
        if not is_activated:
            dom_err = 1.0
            dom_match = False
        else:
            err_items = sum(1 for r in res if r.get("domain") != exp_dom)
            dom_err = err_items / len(res) if res else (0.0 if exp_dom not in in_scope_domains else 1.0)
            dom_match = (dom_err == 0.0)

    if dom_match:
        correct_domain_count += 1

    act_str = "CÓ" if is_activated else "KHÔNG"
    dom_str = extracted_dom or "None"
    err_str = f"{dom_err*100:.1f}%"
    print(f"{i:<4} | {q_txt:<18} | {exp_dom:<18} | {act_str:<12} | {dom_str:<18} | {err_str:<12} | {note}")

print("-" * 115)
print(f"Tổng kết 20 truy vấn khó:")
print(f"- Tỷ lệ kích hoạt bộ lọc: {activated_count}/20 ({activated_count/20*100:.1f}%)")
print(f"- Tỷ lệ thỏa mãn lĩnh vực (không kích hoạt = lỗi): {correct_domain_count}/20 ({correct_domain_count/20*100:.1f}%)")
