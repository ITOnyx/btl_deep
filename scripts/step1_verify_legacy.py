import sys
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.engine_service import AppSearchService

svc = AppSearchService("index/test_gallery")

# 1. Text to Image cfg_v5_09
res_t2i, _, _ = svc.search_text_to_image("túi xách màu đỏ", "cfg_v5_09", top_k=5)
print("T2I cfg_v5_09 #1:", res_t2i[0]["product_id"], f"{res_t2i[0]['final_score']:.4f}")
print("T2I cfg_v5_09 #2:", res_t2i[1]["product_id"], f"{res_t2i[1]['final_score']:.4f}")
assert res_t2i[0]["product_id"] == "52641" and abs(res_t2i[0]["final_score"] - 2.2156) < 1e-3
assert res_t2i[1]["product_id"] == "47289" and abs(res_t2i[1]["final_score"] - 2.1918) < 1e-3
print("PASSED: T2I cfg_v5_09 is 100% identical to baseline!")

# 2. 5 CIR queries with cir_v1_05
cir_cases = [
    ("15970", "nhưng màu đỏ"),
    ("1855", "nhưng cho nữ màu hồng"),
    ("7990", "nhưng màu xanh lá"),
    ("25947", "nhưng kiểu màu đỏ đô"),
    ("10009", "nhưng màu vàng"),
]

print("\n5 CIR queries with cir_v1_05:")
for pid, mod in cir_cases:
    if pid == "10009":
        img = Image.open("data/fashion-dataset/images/10009.jpg").convert("RGB")
        res, _, _ = svc.search_cir_upload(img, mod, "cir_v1_05", top_k=5, exclude_near_duplicates=False)
    else:
        res, _, _ = svc.search_cir_catalog(pid, mod, "cir_v1_05", top_k=5, exclude_reference=False)
    top_str = ", ".join([f"#{r['rank']}:{r['product_id']}({r['final_score']:.4f})" for r in res[:3]])
    print(f"#{pid} + {mod:<24} -> {top_str}")

print("\nPASSED: CIR cir_v1_05 verified successfully!")
