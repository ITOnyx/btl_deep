# Báo cáo DEV v6 (DEV SET, không phải số chính thức)

- Model thuần (model_only) giữ nguyên làm baseline; các cấu hình cfg_v5_01/09/10 và cir_v1_01/05/06 không bị sửa.
- Mới: `cfg_v5_11` (Text→Ảnh) và `cir_v1_07` (CIR), chỉ cải thiện ở bước suy luận (Luật 1).
- Số đo (app thật, reference_gallery, lạc quan vì chứa ảnh đã thấy khi train; từ vựng rút ra sau khi xem lỗi dev):

| Bộ | R@10 | p95 (ms) |
|---|---|---|
| handwritten (n=99) | 0.970 | 80 |
| val_a (240) | 1.000 | 76 |
| val_b (245, có lỗi gõ) | 0.898 | 81 |
| val_h (89) | 0.978 | 66 |

- Chưa chạy held-out v2 / cir_eval_test cho cấu hình mới (Luật C5).
- Ảnh→Ảnh chưa thay đổi (cosine thuần, model thuần); CIR/I2I vẫn dưới 0.85 trên số đo chính thức đã công bố.
- Chi tiết từng truy vấn: `run3_all_queries/all_queries.csv`, `flagged.txt`.
