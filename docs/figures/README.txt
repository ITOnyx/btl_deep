DANH MỤC HÌNH ẢNH VÀ SƠ ĐỒ BÁO CÁO (docs/figures/)
Định dạng: PNG, độ phân giải 250 dpi, nền trắng, phông chữ tiếng Việt >= 10-13.5 pt.

1. fig01_pipeline_offline.png | Mục 3.1 (Hình 1) | Sơ đồ pipeline offline từ thu thập dữ liệu, lọc chất lượng, dense captioning, trích xuất vector SigLIP đến dựng chỉ mục FAISS HNSW.
2. fig02_pipeline_online.png | Mục 3.2 (Hình 2) | Sơ đồ pipeline online cho hai luồng tra cứu Text->Ảnh (có parser và tái xếp hạng hybrid) và Ảnh->Ảnh (trên RAM).
3. fig03_pipeline_cir.png | Mục 3.3 (Hình 3) | Sơ đồ luồng Composed Image Retrieval (CIR) cho cả ảnh catalog và ảnh tải lên kết hợp văn bản chỉnh sửa qua UpgradedAttentionCIRCombiner và C3 Bonus.
4. fig04_eval_t2i_comparison.png | Mục 6.1 (Hình 4) | Biểu đồ so sánh Recall@10 và mAP (kèm 95% Bootstrap CI) giữa Model thuần, các cấu hình hệ thống và Oracle trên Official Test Gallery (held-out v2, n=151).
5. fig05_eval_latency_sla.png | Mục 6.2 (Hình 5) | Biểu đồ độ trễ SLA (p50, p95, p99) trên 4 luồng nghiệp vụ (RAM PIL và Disk JPEG) cùng phân rã 6 giai đoạn của luồng CIR Upload.
6. fig06_eval_cir_comparison.png | Mục 6.3 (Hình 6) | Biểu đồ đánh giá CIR trên cir_eval_test (n=120) đối chiếu hai quy ước (N=1.290 và N=1.289) và ma trận phân rã 2x2 (Đổi màu / Đổi giới x Có dấu / Không dấu).
7. fig07_vit2_baseline_vs_config_test.png | So sánh baseline vit-2 | R@1/R@5/R@10/mAP (95% CI) của baseline vit-2 (T2I: model_only; CIR: chỉ ảnh tham chiếu và combiner thuần cir_v1_01) với cấu hình đang dùng cfg_v5_11 / cir_v1_07 trên test_gallery (held-out v2 n=151, cir_eval_test n=120).
8. fig08_vit2_baseline_vs_config_slices.png | So sánh baseline vit-2 | Recall@10 theo nhóm truy vấn (có/không dấu, màu, ngoài lexicon, slot mỏng, giới) và theo loại chỉnh sửa CIR.
9. fig09_vit2_baseline_vs_config_crawl.png | So sánh baseline vit-2 | Bộ ngoài miền Crawl v2 (10.057 ảnh): R@10, mAP@10, đúng loại/giới/màu, sai lĩnh vực và độ trễ p95.
10. fig10_vit2_baseline_vs_config_delta.png | So sánh baseline vit-2 | Chênh lệch (cấu hình đang dùng − baseline) kèm 95% bootstrap CI ghép cặp trên cả 4 phép đo.
Sinh lại hình 7–10: python scripts/plot_vit2_baseline_vs_config.py
