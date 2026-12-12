# Đánh giá bổ sung trên merged_test_gallery (13.914 ảnh chưa thấy khi huấn luyện)

Tạo bởi `scripts/build_merged_test_gallery.py` + `scripts/run_merged_test_gallery_eval.py`. Số liệu gốc: `summary.json`, `per_query.csv`.

## Gallery
- Toàn bộ phần **test** của merged_dataset (tập huấn luyện vit-2): 13.914 ảnh = 4.095 Myntra + 9.819 Shopping100k. Không ảnh nào thuộc train/val.
- Chứa trọn 1.290 sản phẩm của test_gallery cũ.
- Vector: 9.943 dùng lại từ kho demo cùng checkpoint (mã hóa lại 32 ảnh mẫu: cosine nhỏ nhất 1,00000), 3.971 mã hóa mới. HNSW M=32, efC=200, efS=128 như test_gallery.
- 1.824 ảnh (13,1%) không có nhãn màu (Shopping100k).

## Kiểm tra trước khi chấm
- Dựng lại nhãn đúng trên test_gallery cũ bằng đúng quy tắc của dự án: trùng khớp 151/151 câu và 120/120 cặp đã khóa.
- Chạy lại trên test_gallery cũ: model_only R@10 = 0,5629, cfg_v5_11 = 0,9868, cir_v1_08 = 0,9917, đúng số đã công bố.
- Bộ câu/cặp giữ nguyên (khớp SHA-256), cấu hình không chỉnh sau khi xem kết quả.

## Kết quả (cách chấm nghiêm ngặt; khoảng tin cậy 95% bootstrap 1.000 lần)

| Luồng | Cấu hình | Gallery | n | R@1 | R@5 | R@10 | mAP (top-100) |
|---|---|---|---:|---:|---:|---:|---:|
| Text→Ảnh | model_only | cũ 1.290 | 151 | 0,3179 | 0,4967 | 0,5629 | 0,2986 |
| Text→Ảnh | model_only | **mới 13.914** | 151 | 0,2914 | 0,4371 | 0,4834 [0,404; 0,570] | 0,1901 |
| Text→Ảnh | cfg_v5_11 | cũ 1.290 | 151 | 0,9139 | 0,9801 | 0,9868 | 0,9188 |
| Text→Ảnh | cfg_v5_11 | **mới 13.914** | 151 | 0,9007 | 0,9404 | **0,9536** [0,921; 0,987] | 0,6924 [0,634; 0,746] |
| CIR | chỉ ảnh tham chiếu | cũ | 120 | 0,1667 | 0,4750 | 0,6000 | 0,2765 |
| CIR | chỉ ảnh tham chiếu | **mới** | 120 | 0,1083 | – | 0,4917 | 0,1562 |
| CIR | cir_v1_08 | cũ | 120 | 0,9750 | 0,9833 | 0,9917 | 0,9765 |
| CIR | cir_v1_08 | **mới** | 120 | 0,9833 | – | **0,9833** [0,958; 1,000] | 0,8522 [0,801; 0,901] |
| Ảnh→Ảnh | cosine | cũ | 156 | 0,5449 | 0,7949 | 0,8526 | 0,5459 |
| Ảnh→Ảnh | cosine | **mới** | 192 | 0,5312 | 0,7604 | **0,8281** [0,776; 0,880] | 0,2506 |

Chênh lệch so với baseline trên gallery mới:
- Text→Ảnh cfg_v5_11 − model_only: R@10 +0,470 [+0,384; +0,556], mAP +0,502 [+0,443; +0,563].
- CIR cir_v1_08 − chỉ ảnh tham chiếu: R@10 +0,492 [+0,400; +0,583], mAP +0,696 [+0,645; +0,748].

Lát cắt Text→Ảnh cfg_v5_11: có dấu R@10 0,9529 (n=85), không dấu 0,9545 (n=66).
CIR cir_v1_08: đổi màu R@10 0,975 (n=80), đổi giới tính 1,000 (n=40).
Ảnh→Ảnh theo nguồn ảnh truy vấn: Myntra R@10 0,877 (n=57), Shopping100k 0,807 (n=135).

Độ trễ (service, RTX 2050): Text→Ảnh cfg_v5_11 p50 32,7 ms, p95 67,7 ms, p99 77,8 ms; CIR cir_v1_08 p95 42,7 ms; Ảnh→Ảnh p95 107,7 ms. Đều dưới 200 ms.

## Cách đọc
- **Recall@10 giảm ít** khi gallery lớn gấp ~10,8 lần và có thêm nguồn Shopping100k: Text→Ảnh 0,9868 → 0,9536, CIR 0,9917 → 0,9833, Ảnh→Ảnh 0,8526 → 0,8281. Vẫn vượt ngưỡng 0,85 cho Text→Ảnh.
- **mAP giảm mạnh hơn, một phần do cách đo**: mAP chỉ tính trên 100 kết quả đầu nhưng chia cho tổng số sản phẩm liên quan. Ở gallery mới, trung vị số sản phẩm liên quan mỗi câu tăng từ 8 lên 28, và 32/151 câu Text→Ảnh có hơn 100 sản phẩm liên quan, nên mAP tối đa đạt được chỉ còn trung bình 0,883 (CIR: 0,958). Vì vậy mAP trên gallery mới không so trực tiếp với gallery cũ.
- Bộ câu được viết cho catalog Myntra; chỉ 45/151 câu có sản phẩm liên quan từ Shopping100k. Shopping100k chiếm trung bình 16% top-10 của cfg_v5_11.
- 7 câu Text→Ảnh trượt top-10 trên gallery mới: giày nữ theo mùa (3 câu), quần lửng/quần sịp/boxer (4 câu).
- Cách chấm "bỏ qua ảnh thiếu nhãn màu" gần như không đổi kết quả Text→Ảnh và CIR; Ảnh→Ảnh R@10 lên 0,8594.

## Giới hạn
- Nhãn đúng dựng tự động từ nhãn (loại, giới tính, màu); nhãn Shopping100k thô hơn Myntra (16 loại quần áo, 13,1% thiếu màu) nên có thể có sản phẩm đúng bị chấm sai.
- Cấu hình cfg_v5_11 / cir_v1_08 được chọn trên bộ crawl, không phải trên gallery này.
- Vẫn là ảnh nền trắng/catalog; phép đo khác miền là bộ crawl thương hiệu Việt (Mục 6.5).
