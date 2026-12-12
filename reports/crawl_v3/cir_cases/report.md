# CIR Upload trên ảnh crawl mới: 6 dạng yêu cầu, cir_v1_07 và cir_v1_08

- Ngày chạy: 2026-11-26. Checkpoint vit-2. Gallery: kho gộp `reference_plus_crawl_gallery` (48.703 sản phẩm). Seed 42.
- Truy vấn là ảnh crawl mới (không có trong gallery). Mỗi kết quả trong top 10 được chấm đúng/sai theo nhóm/loại, giới tính và màu. Màu được tính là khớp nếu nhãn catalog khớp, hoặc nếu ≥ 30% điểm ảnh vùng món đồ thuộc màu đó.
- Script: `scripts/test_cir_crawl_cases.py`. Số liệu: `summary.json`, `per_query.csv`. Ảnh ghép: `sheets/`.
- Lần chạy đầu (`../cir_cases_lan1_bo_rang_buoc_nhom/`) có thêm quy tắc "bỏ ràng buộc nhóm khi ≤ 4/5 ảnh gần nhất cùng nhóm". Quy tắc này làm kết quả đúng giảm mạnh ở nhóm truy vấn đó (đổi màu 43,9% → 22,3%), nên đã bỏ. Bảng dưới là lần chạy sau khi bỏ.

## Kết quả

| Dạng yêu cầu | Số truy vấn | Kết quả đúng (07 → 08) | Chênh [KTC 95%] | Top-1 đúng (07 → 08) | Truy vấn ≥ 8/10 đúng (07 → 08) |
|---|---:|---:|---|---:|---:|
| Đổi màu ("nhưng màu X") | 3.587 | 59,5% → **68,0%** | +0,085 [+0,078; +0,092] | 66,6% → 69,8% | 54,7% → 65,0% |
| Đổi giới tính | 3.228 | 52,1% → 52,7% | +0,006 [+0,003; +0,009] | 55,9% → 55,5% | 47,6% → 49,2% |
| Giữ nguyên ("giống vậy") | 600 | 46,7% → 46,7% | +0,001 [−0,005; +0,006] | 47,3% → 47,8% | 41,8% → 42,7% |
| Phủ định màu ("không phải màu …") | 600 | 45,8% → **58,1%** | +0,124 [+0,106; +0,140] | 43,5% → 65,8% | 34,5% → 52,7% |
| Đổi loại ("nhưng là …") | 600 | 39,8% → 40,4% | +0,006 [−0,001; +0,014] | 40,7% → 42,5% | 31,2% → 33,0% |
| Đổi giới + màu | 600 | 54,2% → **74,5%** | +0,203 [+0,174; +0,229] | 66,8% → 76,7% | 46,2% → 73,3% |

cir_v1_08 không kém cir_v1_07 ở dạng nào và tốt hơn rõ ở ba dạng liên quan tới màu. Duyệt bằng mắt 24 truy vấn ngẫu nhiên (4 mỗi dạng) cũng không thấy truy vấn nào mà cir_v1_08 kém hơn.

## cir_v1_08 khác cir_v1_07 ở đâu

1. **Điểm màu** = thưởng màu × (khớp nhãn + 0,4 × độ khớp màu đo trên ảnh). Ảnh được đo trong vùng của món đồ (`src/serve/colour_profile.py`).
2. **Bổ sung ứng viên "trông đúng màu nhưng nhãn khác"** thành một nhóm riêng.
3. **Khi câu chỉnh sửa nêu màu, màu thắng việc giữ đúng loại.** Thưởng màu nhân đôi, và bổ sung ứng viên cùng nhóm đúng màu. Ví dụ áo nỉ đỏ + "nhưng màu vàng": kho không có áo nỉ vàng nào. cir_v1_07 trả về 10 áo nỉ đỏ/đen, còn cir_v1_08 trả về 10 áo vàng (áo khoác, áo thun, áo len).
4. **Giao diện cho biết ảnh được nhận là gì.** Khi chưa chắc (≤ 4/5 ảnh gần nhất cùng nhóm), giao diện gợi ý ghi rõ loại trong yêu cầu.

## Giới hạn còn lại

- **Đổi giới tính và "giống vậy" chỉ đúng khoảng 47–53%.** Phần lớn sai ở việc giữ màu gốc. Màu gốc được đoán theo nhãn của 5 ảnh gần nhất (đúng 55,8% trên tập phát triển crawl_v2). Đo trực tiếp trên ảnh còn kém hơn (36,2%), nên chưa thay.
- **Đổi loại chỉ đúng 40%**, chủ yếu vì không giữ được màu gốc và giới tính khi sang loại khác.
- **Ảnh người mẫu toàn thân (áo + quần/váy) khoảng 32% bị đoán loại không chắc chắn.** Đã thử zero-shot bằng văn bản: chỉ đúng nhóm 41%, nên không dùng. Đã thử bỏ ràng buộc nhóm: kết quả tệ hơn, nên cũng không dùng.
- **Đáp án dựa trên nhãn crawl**, mà nhãn màu chỉ đúng khoảng 69%. Vì vậy các số tuyệt đối có nhiễu. Phép so sánh 07 và 08 dùng cùng cách chấm nên vẫn công bằng.
