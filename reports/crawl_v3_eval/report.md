# Đánh giá ngoài miền trên crawl_v3 (checkpoint vit-2 `best_model.pt`)

- Ngày chạy: 2026-11-26. Git HEAD `0d7982a` (có thay đổi chưa commit). Seed 42. Chạy một lần, thời gian 59 s.
- Checkpoint: `data/checkpoints_siglip-vit-2/best_model.pt`, SHA-256 `5ceac018…cd22111`, khớp `config.yaml` và manifest gallery.
- Gallery: `index/crawl_v3_gallery`, 3.587 ảnh (14 thương hiệu Việt, `filter_flag=pass`, `label_status=ok`). Không trùng crawl_v2 / catalog theo URL, SHA-1 và pHash.
- Bộ truy vấn sinh một lần từ nhãn, không dùng model, đóng băng trước khi chạy (`eval/crawl_v3_eval_set.sha256`):
  - 209 truy vấn T2I: 109 template, 100 tên sản phẩm thật, 33 câu không dấu.
  - 120 cặp CIR: 84 đổi màu, 36 đổi giới tính.
- Script: `EVAL_NAME=crawl_v3 scripts/make_crawl_v2_eval_set.py`, `EVAL_NAME=crawl_v3 scripts/run_crawl_v2_eval.py`. Số liệu: `summary.json`, `per_query.csv`.
- Parser, lexicon và cấu hình **không chỉnh** sau khi xem kết quả. Với cfg_v5_11 / cir_v1_07, đây là bộ chưa thấy: parser v3 được phát triển trên crawl_v2 (DEV SET).

## Text → Ảnh

| Cấu hình | R@1 | R@10 | mAP@10 | Template R@10 | Tên SP thật R@10 | Không dấu R@10 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| model_only (cosine thuần) | 0,215 | 0,617 | 0,170 | 0,716 | 0,510 | 0,424 | 21,8 |
| cfg_v5_09 (chính thức Pha 5c) | 0,665 | 0,756 | 0,487 | 0,890 | 0,610 | 0,788 | 24,3 |
| cfg_v5_10 | 0,756 | 0,828 | 0,621 | | | | |
| **cfg_v5_11 (mặc định app)** | **0,866** | **0,900** | **0,769** | 0,973 | 0,820 | 0,970 | 30,1 |

- cfg_v5_11 − cfg_v5_09: R@10 +0,144 [+0,091; +0,201], mAP@10 +0,282 [+0,231; +0,334] (bootstrap 1.000 lần).
- model_only − cfg_v5_09: R@10 −0,139 [−0,191; −0,091].

## CIR (catalog, loại ảnh tham chiếu)

| Cấu hình | R@1 | R@10 | mAP@10 | Đổi màu R@10 | Đổi giới tính R@10 |
|---|---:|---:|---:|---:|---:|
| cir_v1_01 | 0,025 | 0,142 | 0,008 | | |
| cir_v1_05 (chính thức Pha 5c) | 0,200 | 0,383 | 0,088 | 0,441 | 0,250 |
| cir_v1_06 | 0,392 | 0,542 | 0,191 | | |
| **cir_v1_07 (mặc định app)** | **0,933** | **0,958** | **0,908** | 0,941 | 1,000 |

- cir_v1_07 − cir_v1_05: R@10 +0,575 [+0,483; +0,667], mAP@10 +0,819 [+0,766; +0,868].
- Ground truth CIR dựa trên thuộc tính, nên có tính vòng tròn: lợi cho cấu hình ràng buộc thuộc tính như cir_v1_07.

## So với crawl_v2 (cùng checkpoint vit-2, `reports/crawl_v2_eval/vit2_sau_sua2`)

| | crawl_v2 R@10 (gallery 10.057) | crawl_v3 R@10 (gallery 3.587) |
|---|---:|---:|
| model_only | 0,476 | 0,617 |
| cfg_v5_09 | 0,644 | 0,756 |
| cfg_v5_11 | 0,872 | 0,900 |
| cir_v1_05 | 0,317 | 0,383 |
| cir_v1_07 | 0,950 | 0,958 |

Hai bộ khác nhau về gallery (crawl_v3 nhỏ hơn khoảng 2,8 lần nên dễ hơn), thương hiệu và tỉ lệ loại. Bảng này chỉ để tham khảo, **không phải so sánh ghép cặp**. Thứ tự các cấu hình giữ nguyên trên dữ liệu mới.

## Hạn chế

- Ground truth là nhãn crawl. Trên 300 ảnh duyệt tay (`reports/crawl_v3/label_audit`), nhãn đúng loại 96,3%, đúng giới tính 96,7%, đúng màu 69,1%. Vì vậy các chỉ số liên quan đến màu bị nhiễu bởi nhãn.
- Kết quả là R@10 / mAP@10 trên gallery ngoài miền, không phải chỉ tiêu chính thức (chỉ tiêu chính thức đo trên gallery test split, mục C.2).
