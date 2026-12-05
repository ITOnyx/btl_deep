# Mục lục tư liệu Pha 1–5 (ánh xạ trực tiếp vào báo cáo khóa luận)

Tệp tổng hợp toàn bộ bảng số liệu, hình ảnh, tệp JSON/CSV và script sinh kết quả từ Pha 1 đến Pha 5, phục vụ rà soát và đưa vào các chương của báo cáo (`bao_cao/`). Không sửa tệp `.docx` trong giai đoạn này.

- Quy ước tên gọi thống nhất khi đưa vào báo cáo:
  - Mô hình chính: **SigLIP2** (`google/siglip2-so400m-patch16-256`, checkpoint `2a67b15f…`, batch size `256`).
  - Mô hình đối chứng: **SigLIP** (`google/siglip-so400m-patch14-224`, checkpoint `5ceac018…`).
  - Bộ đánh giá ngoài miền: **"bộ crawl đầu tiên"** (10.057 ảnh, 11 thương hiệu, tách dev 30% / test 70%) và **"bộ crawl mới"** (3.587 ảnh, 14 thương hiệu, chạy lần thứ hai cho SigLIP2 theo duyệt của người dùng).
  - Không dùng tham chiếu chéo dạng "như Hình X", "ở Chương Y", "(Mục Z)" trong văn bản báo cáo.

---

## 1. Bảng ánh xạ tư liệu theo Chương báo cáo

| Vị trí báo cáo | Nội dung tư liệu | Báo cáo nguồn (`.md`) | Dữ liệu máy đọc (`.json` / `.csv`) | Hình ảnh (`.png`) | Script sinh kết quả |
|---|---|---|---|---|---|
| **Chương 1 — Giới thiệu & Khảo sát** | Khảo sát bài toán, đặc tả use case, yêu cầu chức năng & phi chức năng (4 luồng tìm kiếm, tiếng Việt có/không dấu, độ trễ < 200 ms) | `reports/hoan_thien/02_khao_sat_usecase.md` | — | `reports/hoan_thien/figures/uc_usecase.png`, `reports/hoan_thien/figures/uc_dataflow.png` | — |
| **Chương 2 — Kiến trúc & Phương pháp** | Kiểm tra thực tế phần tham số đã fine-tune (8 khối Transformer cuối mỗi nhánh: SigLIP2 `21,47%`, SigLIP `27,79%`; lớp đầu ra đóng băng; `cir_combiner` chưa được huấn luyện) | `reports/hoan_thien/01_kiem_tra_checkpoint.md` | `reports/hoan_thien/data/checkpoint_check_siglip2.json`, `reports/hoan_thien/data/checkpoint_check_vit2.json` | `reports/hoan_thien/figures/checkpoint_check_blocks.png` | `scripts/check_finetune.py`, `scripts/plot_checkpoint_check.py` |
| **Chương 2 — Kiến trúc & Phương pháp** | Phân tích tokenizer & độ dài token (Gemma 64 token `0,00%` cắt so với SentencePiece 32k tiếng Việt dài hơn `3,4–4,9×`) | `reports/hoan_thien/05_token_tham_so.md` | `reports/hoan_thien/data/p5_token_stats.json` | `reports/hoan_thien/figures/p5_token_length_dist.png` | `scripts/p5_token_stats.py` |
| **Chương 2 — Kiến trúc & Phương pháp** | Phân tích tham số mở khóa (2/4/8/12/16 khối, LoRA r=4..32), ước tính VRAM giải tích (4/16/40 GB) và đo VRAM thật RTX 2050 4 GB | `reports/hoan_thien/05_token_tham_so.md` | `reports/hoan_thien/data/p5_params_vram.json`, `reports/hoan_thien/data/p5_vram_probe.json` | `reports/hoan_thien/figures/p5_params_vram.png` | `scripts/p5_params_memory.py`, `scripts/p5_vram_probe.py` |
| **Chương 2 / 3 — Hệ thống & Giao diện** | Kiểm thử chức năng ứng dụng, thiết kế giao diện Streamlit 4 luồng, kịch bản thử người dùng | `reports/hoan_thien/03_chuc_nang_app.md`, `reports/hoan_thien/03b_thiet_ke_giao_dien.md`, `reports/hoan_thien/03b_giao_dien_nguoi_dung.md`, `reports/hoan_thien/03c_kich_ban_thu_nguoi_dung.md` | `reports/hoan_thien/usability/` | `reports/hoan_thien/figures/app_t2i.png`, `reports/hoan_thien/figures/app_i2i.png`, `reports/hoan_thien/figures/app_cir_catalog.png`, `reports/hoan_thien/figures/app_cir_upload.png` | `app/main.py`, `app/engine_service.py` |
| **Chương 3 — Đánh giá thực nghiệm** | Benchmark công khai Fashion200K (I2I, T2I EN & VI bản dịch v2 chính thức) và FashionIQ (CIR EN & VI) cho B0–B3 (bản `full`, TB 3 loại), kiểm định rò rỉ dữ liệu, bootstrap 95% CI | `reports/hoan_thien/04_danh_gia.md` | `reports/hoan_thien/data/bench_fashion200k_B0.json`..`B3.json`, `reports/hoan_thien/data/bench_fashioniq_B0.json`..`B3.json`, `reports/hoan_thien/data/bench_bootstrap.json`, `reports/hoan_thien/data/bench_f200k_vi_v2_comparison.json`, `reports/hoan_thien/data/bench_b2_diagnosis.json`, `reports/hoan_thien/data/bench_summary.csv` | `reports/hoan_thien/figures/bench_fashion200k_t2i_examples_good.png`, `reports/hoan_thien/figures/bench_fashion200k_t2i_examples_bad.png`, `reports/hoan_thien/figures/bench_fashion200k_i2i_examples_good.png`, `reports/hoan_thien/figures/bench_fashion200k_i2i_examples_bad.png`, `reports/hoan_thien/figures/bench_fashioniq_cir_examples_good.png`, `reports/hoan_thien/figures/bench_fashioniq_cir_examples_bad.png` | `scripts/p4_encode_queries.py`, `scripts/p4_eval_from_cache.py`, `scripts/p4_eval_f200k_vi_v2.py`, `scripts/p4_bootstrap.py`, `scripts/p4_examples.py` |
| **Chương 3 — Đánh giá thực nghiệm** | Benchmark tự xây (Pha 4.F, 4.F.4 & 4.F.5): kiểm kê, kiểm toàn vẹn 8/8 hash, khử trùng SHA-1 với 139.052 ảnh train trên máy; đánh giá B0–B3 Model thuần trên tập test bộ crawl đầu tiên (250 T2I + 120 CIR `sum`) và bộ crawl mới (209 T2I + 120 CIR `sum`, chạy một lần có duyệt 05/12/2026), bootstrap 95% CI, bảng tổng hợp Công khai vs Tự xây và phân tích theo nhóm số ảnh đúng `g` (`1–5`, `6–20`, `21–100`, `>100`) kèm mốc ngẫu nhiên | `reports/hoan_thien/04_danh_gia.md` | `reports/hoan_thien/data/own_bench_inventory.json`, `reports/hoan_thien/data/own_bench_results.json`, `reports/hoan_thien/data/own_bench_bootstrap.json`, `reports/hoan_thien/data/own_bench_crawl_v3_results.json`, `reports/hoan_thien/data/own_bench_crawl_v3_bootstrap.json`, `reports/hoan_thien/data/own_bench_by_ngt.json` | `reports/hoan_thien/figures/bench_own_vs_public.png`, `reports/hoan_thien/figures/bench_by_ngt_difficulty.png` | `scripts/p4f_own_bench_inventory.py`, `scripts/p4f_build_own_gallery.py`, `scripts/p4f_encode_own_queries.py`, `scripts/p4f_eval_own_bench.py`, `scripts/p4f5_by_ngt.py` |
| **Chương 3 — Đánh giá thực nghiệm** | Đo độ trễ máy nguội (p50/p95/p99): 5/5 luồng < 200 ms trên kho vận hành 110.677 SP và 4 luồng Model thuần B1 trên Fashion200K / FashionIQ | `reports/hoan_thien/04_danh_gia.md` | `reports/hoan_thien/data/03d_router_latency_reference_plus_crawl_v4_s100k_gallery_test.json`, `reports/hoan_thien/data/bench_latency_B1_fashion200k.json`, `reports/hoan_thien/data/bench_latency_B1_fashioniq_shirt.json` | — | `scripts/measure_router_latency.py`, `scripts/p4_latency.py` |
| **Chương 3 — Phân tích sâu (Ablation)** | Thí nghiệm cắt nội dung văn bản giữ nguyên độ dài đệm (`N_min = 16` cho SigLIP2, `N_min = 32` cho SigLIP; đối chiếu trùng khít tại `N = 64 / 128`) | `reports/hoan_thien/05_token_tham_so.md` | `reports/hoan_thien/data/p5_trunc_eval.json` | `reports/hoan_thien/figures/p5_trunc_curves.png` | `scripts/p5_encode_trunc.py`, `scripts/p5_eval_trunc.py` |
| **Chương 3 — Phân tích quá trình học** | Lượng token huấn luyện tích lũy của SigLIP2 (43 epoch, giữ epoch 33; ≥ 95% đỉnh Val R@10 ở epoch 8 / 19,43 M token, Val mAP ở epoch 9 / 21,86 M token — tập val cùng nguồn chỉ tham khảo) | `reports/hoan_thien/05_token_tham_so.md` | `reports/hoan_thien/data/p5_train_tokens.json` | `reports/hoan_thien/figures/p5_train_curves_tokens.png` | `scripts/p5_train_tokens.py` |
| **Kết luận & Hướng phát triển** | Đề xuất kịch bản Colab giảm quên tổng quát (4 khối hoặc LoRA `r=16`, 15 epoch, LR `5e-5`, trộn 25% EN + 75% InternVL2-2B VI, WiSE-FT, khử trùng SHA-1 + pHash ≤ 4 chống rò rỉ — gắn nhãn *đề xuất, chưa kiểm chứng*) | `reports/hoan_thien/05_token_tham_so.md` | `scripts/proposals/finetune_siglip2_anti_forget.yaml` | — | `scripts/proposals/finetune_siglip2_anti_forget.py` |

---

## 2. Bộ kiểm thử tự động & bảo toàn tái lập

- Kiểm thử Pha 4 & 4.F (benchmark công khai + tự xây, toàn vẹn, cache, dịch thuật, rò rỉ): `tests/test_p4_benchmarks.py`.
- Kiểm thử Pha 5 (thống kê token, cắt nội dung giữ đệm, đếm tham số, ước tính VRAM, kiểm tra khớp Pha 1 & Pha 4): `tests/test_p5_token_params.py`.
- Thư mục cache/gallery nặng đã đưa vào `.gitignore` (không commit):
  - `reports/hoan_thien/data/bench_perquery/`
  - `index/bench_query_cache/`
  - `index/bench_own_query_cache/`, `index/bench_own_query_cache_crawl_v3/`
  - `index/bench_own_crawl_v2_test_B0/`, `index/bench_own_crawl_v2_test_B3/`
  - `index/bench_own_crawl_v3_B0/`, `index/bench_own_crawl_v3_B3/`
  - `index/p5_trunc_cache/`
