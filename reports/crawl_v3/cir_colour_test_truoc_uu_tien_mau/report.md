# CIR Upload đổi màu trên toàn bộ ảnh crawl mới: cir_v1_07 và cir_v1_08

- Ngày chạy: 2026-11-26. Checkpoint vit-2. Gallery: kho gộp `reference_plus_crawl_gallery` (48.703 sản phẩm). Seed 42.
- Truy vấn: 3.587 ảnh crawl mới (pass + nhãn ok; không có trong gallery). Mỗi ảnh kèm một câu "nhưng màu X", với X chọn ngẫu nhiên trong 10 màu và khác màu gốc.
- `cir_v1_07`: điểm màu chỉ theo nhãn catalog.
- `cir_v1_08`: `cir_v1_07` cộng bằng chứng màu đo trên ảnh (`src/serve/colour_profile.py`):
  - điểm màu = thưởng màu × (khớp nhãn + 0,4 × min(1, tỷ lệ điểm ảnh của màu X / 0,3));
  - đo trong vùng của món đồ (áo: thân trên; quần/váy: thân dưới; còn lại: cả ảnh);
  - bổ sung thêm một nhóm ứng viên "trông đúng màu" tách riêng khỏi nhóm khớp nhãn.
- Script: `scripts/test_cir_colour_crawl.py`. Số liệu: `summary.json`, `per_query.csv`. Ảnh ghép để duyệt: `sheets/`.

## Kết quả (trung bình trên 10 kết quả đầu, 3.587 truy vấn)

| | cir_v1_07 | cir_v1_08 | Chênh lệch [KTC 95%] |
|---|---:|---:|---|
| Nhãn màu = X | 79,5% | 79,6% | +0,2 điểm [+0,1; +0,3] |
| Trông đúng màu X (≥ 30% điểm ảnh) ¹ | 35,3% | 58,6% | +23,3 điểm [+22,6; +24,1] |
| Sai màu theo cả nhãn lẫn ảnh | 20,2% | **16,3%** | −4,0 điểm [−4,3; −3,6] |
| Truy vấn có ít nhất 1 kết quả sai màu | 32,4% | 28,4% | |
| Giữ đúng loại sản phẩm | 71,3% | 71,3% | 0 |
| Thời gian p50 | 139 ms | 143 ms | |

¹ Đo bằng chính bộ đo của `cir_v1_08`, nên thiên vị cho nó; xem phần duyệt bằng mắt bên dưới.

**Khi kho có ít hàng đúng màu.** Có 1.237 truy vấn (34%) mà kho có dưới 10 sản phẩm cùng loại, cùng giới, có nhãn màu X. Ở nhóm này, kết quả sai màu giảm từ 46,1% xuống 37,5%, nhưng vẫn cao. Lý do là kho không đủ hàng để lấp đầy 10 kết quả, nên phải lấy cả hàng khác màu. Màu vàng và tím bị nặng nhất.

## Duyệt bằng mắt 16 truy vấn ngẫu nhiên (`sheets/`)

- **cir_v1_08 tốt hơn rõ ở 10/16 truy vấn.** Ví dụ:
  - sơ mi xanh navy → vàng: bản cũ có nhiều áo nhãn "Yellow" nhưng trông trắng, kem hoặc kẻ caro hồng;
  - áo thun đen → xanh dương;
  - ví → tím;
  - sơ mi → nâu: bản cũ có áo xám, trắng, xanh rêu mang nhãn "Brown".
- **Tương đương ở 4/16.**
- **Cả hai đều sai ở 2/16:** quần jean → đỏ và quần đen → đỏ. Kho không có quần đỏ cùng loại, nên cả hai cấu hình đều trả về quần màu khác.
- **Không truy vấn nào mà cir_v1_08 kém hơn.**

## Tập phát triển crawl_v2 (chấm theo nhãn, `reports/crawl_v2_eval/vit2_mau_anh_v2`)

| | R@10 | mAP@10 | Đúng màu trong top 10 |
|---|---:|---:|---:|
| cfg_v5_11 → cfg_v5_12 | 0,872 → 0,872 | 0,7475 → 0,7471 | 0,752 → 0,762 |
| cir_v1_07 → cir_v1_08 | 0,950 → 0,958 | 0,9125 → 0,9217 | 0,804 → 0,810 |

Các cấu hình cũ khớp từng số với lần chạy đóng băng `vit2_sau_sua3`. Các tham số (vùng đo, ngưỡng nền 25, τ = 0,3, hệ số 0,4) được chọn trên 245 ảnh duyệt tay và tập crawl_v2, nên các bộ này là tập phát triển. Chưa chạy trên held-out v2, `cir_eval_test` hay bộ đánh giá crawl mới (bộ này khóa chạy một lần).

## Hạn chế còn lại

- Bộ đo màu theo luật HSV chỉ đúng màu trội ở 58,8% ảnh. Nó hay nhầm đen/xanh navy thành xám, và be thành trắng. Vì vậy ảnh chỉ được dùng để cộng thêm điểm, không thay nhãn.
- Khi kho không có hàng đúng màu, giao diện chưa báo cho người dùng mà vẫn lấp bằng hàng khác màu.
