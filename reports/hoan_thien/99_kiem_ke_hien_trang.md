# 99 — Kiểm kê hiện trạng (chỉ đọc, 06/12/2026)

Phiên kiểm kê không sửa code, không chạy đánh giá, không dựng index, không commit. Đã chạy: đọc tệp, `git log/status/diff`, đọc JSON/CSV, `sha256sum` hai checkpoint, `scripts/setup_env.ps1 -CheckOnly`, `pytest` trong `.venv_siglip2`.
HEAD lúc kiểm: `2f9f065` (05/12/2026 08:28). `git stash list`: rỗng.

## Tóm tắt 10 dòng

1. Pha 1, 2, 3, 3b/3c (phần tài liệu + chạy khô), 3d, 4, 4.F, 5, 6 (mục lục): **Xong**, tệp đúng như kế hoạch, số chính khớp JSON nguồn.
2. Pha 3c phần thử người dùng thật (SUS): **Chưa làm** — `usability/sus.csv`, `tasks.csv` chỉ có dòng tiêu đề.
3. Pha 3e (đo độ trễ nguội/nóng có nhiệt độ GPU cho 5 luồng app; đề xuất 3 thu nhỏ ảnh): **Chưa làm**. Bảng độ trễ 3d không ghi nhiệt độ/trạng thái máy, nhưng `00_MUC_LUC_TU_LIEU.md` gọi là "máy nguội".
4. **Rủi ro lớn nhất:** 7 tệp đã theo dõi chưa commit gồm lõi hỗ trợ SigLIP2 (`src/model/siglip_model.py` → `checkpoint_settings()`, `src/preprocess/pipeline.py`, `config.yaml` trỏ SigLIP2). Code đã commit (`app/engine_service.py`, `src/eval/benchmarks/encoders.py`, `tests/test_phase3_parity.py`) gọi `checkpoint_settings()` nên **HEAD không tự chạy được** nếu clone sạch.
5. Rủi ro thứ hai: tư liệu Pha 1 (`data/checkpoint_check_*.json`, `figures/checkpoint_check_blocks.png`) và script Pha 1 (`scripts/check_finetune.py`, `plot_checkpoint_check.py`) **không nằm trong git** (mẫu `checkpoint*` trong `.gitignore` chặn nhầm; script chưa add).
6. Báo cáo Word mới nhất `bao_cao/BAO_CAO_siglip2.docx` (05/12 08:45): lề, phông, giãn dòng đúng; có Fashion200K/FashionIQ/B0–B3; còn 1 câu nêu tên thư mục `reports/hoan_thien`; mục lục tự động có dấu hiệu chưa cập nhật.
7. Luật AGENTS: hai checkpoint đúng SHA-256; index cũ không bị ghi sau khi Pha 4 bắt đầu; `docs/context.md`, notebooks đã theo dõi không đổi. Nghi vấn: bộ crawl mới được chạy thêm ngày 05/12 (4.F.4, có ghi "duyệt 05/12") — cần người dùng xác nhận.
8. Số liệu: không phát hiện số lệch so với nguồn ở các số đã đối chiếu; có 2 chỗ mâu thuẫn nội bộ nhỏ trong `03b_giao_dien_nguoi_dung.md` và 1 dòng lệnh bị hỏng ký tự trong `03c`.
9. `bench_summary.csv` chỉ chứa bản dịch VI v1 của Fashion200K, trong khi số chính thức là v2 — mục lục vẫn liệt kê CSV này làm nguồn Chương 3.
10. pytest (`.venv_siglip2`, 06/12): **332 passed, 2 skipped, 0 lỗi**. Số ghi gần nhất là 311/2; phần tăng thêm là test Pha 4/5.

---

## 1. Bảng tổng các pha

| Pha | Việc | Trạng thái | Commit |
|---|---|---|---|
| 1 | Kiểm tra checkpoint đã fine-tune chưa | Xong (tư liệu chưa vào git) | `8ddc1be` (chỉ `.md`) |
| 2 | Khảo sát, use case, gap analysis | Xong | `8ddc1be` |
| 3 | Chức năng P1 (G3–G8, G10) | Xong; G9 chưa làm (đã ghi) | `6d507f2`, `3d75d0e`, `8ddc1be` |
| 3b/3c | Giao diện người dùng mới, V1–V13, A–E | Xong | `3d75d0e`, `ea47307`, `8ddc1be`, `4ae697e` |
| 3c | Kịch bản thử + chạy khô 6 nhiệm vụ | Chạy khô: Xong. Buổi thử thật/SUS: **Chưa làm** | `ea47307`, `8ddc1be` |
| 3d | Tối ưu độ trễ (đề xuất 1+2), `use_fast_ranking`, VRAM, parity, top-100 | Xong | `6d507f2`, `4ae697e` |
| 3e | Độ trễ nguội/nóng có nhiệt độ; đề xuất 3 | **Chưa làm** | — |
| 4 | Benchmark công khai B0–B3, EN/VI, bootstrap, Đạt/Không đạt, độ trễ | Xong | `cce477d`, `5348690`, `33459e1`, `9713b1f` |
| 4.F | Benchmark tự xây (crawl đầu tiên, crawl mới, theo `g`) | Xong | `4ebdacc`, `5dfc35b`, `7118653`, `c7c2028`, `15d09bd`, `2f9f065` |
| 5 | Token, cắt nội dung, token huấn luyện, tham số/VRAM, đề xuất | Xong | `d8d8275`, `33459e1` |
| 6 | Mục lục tư liệu | Xong (cần sửa nhỏ, mục 4) | `33459e1` … `2f9f065` |
| Báo cáo | 3 chương | Có bản `BAO_CAO_siglip2.docx` (chưa vào git, đúng quy định) | — |

---

## 2. Chi tiết từng pha

### Pha 1 — Kiểm tra checkpoint

| Hạng mục | Trạng thái | Bằng chứng | Ghi chú |
|---|---|---|---|
| `01_kiem_tra_checkpoint.md` | Xong | commit `8ddc1be` | |
| `data/checkpoint_check_{siglip2,vit2,vit1}.json` | Xong (không trong git) | tệp tồn tại; `git check-ignore` → `.gitignore:18 checkpoint*` | Bị mẫu `checkpoint*` chặn nhầm |
| `figures/checkpoint_check_blocks.png` | Xong (không trong git) | như trên | |
| Số chính: 21,47% / 27,79%; 243.832.064; 9.844.097 | Khớp | `summary.pct_params_in_changed_tensors` = 21,4703 / 27,7937 | |
| Script `check_finetune.py`, `plot_checkpoint_check.py` | Có, **chưa add** | `git status` `??` | |
| Có cột vit-1 trong tài liệu | Ghi chú | 01 Bảng 1.1/1.2 | Quy ước hiện tại chỉ so SigLIP2 với SigLIP (vit-2); cột vit-1 không được đưa vào báo cáo |

### Pha 2 — Khảo sát, use case

| Hạng mục | Trạng thái | Bằng chứng | Ghi chú |
|---|---|---|---|
| `02_khao_sat_usecase.md` (đối tượng, hạn chế từ khóa, use case, gap analysis, đề xuất P3) | Xong | `8ddc1be` | |
| `figures/uc_usecase.png`, `uc_dataflow.png` | Xong | tồn tại, đã commit | |

### Pha 3 — Chức năng P1

| Hạng mục | Trạng thái | Bằng chứng | Ghi chú |
|---|---|---|---|
| G3 chi tiết + tìm tương tự, G4 lọc, G5 phân trang, G6 lỗi thân thiện, G7 log độ trễ, G8 cài một lệnh, G10 sửa 4 test | Xong | `03_chuc_nang_app.md` mục 1; `6d507f2`, `3d75d0e` | G9 (thêm SP vào index) chưa làm, đã ghi ở mục 4 |
| `figures/app_*.png` (10 hình) | Xong | đủ 10 tệp | |
| `setup_env.ps1 -CheckOnly` | Chạy lại 06/12: **Sẵn sàng** | torch 2.6.0+cu124, RTX 2050, transformers 5.25.0; checkpoint khớp `2a67b15f…`; Hash Guard kho mặc định khớp; base model có trong cache | Khớp với ghi ngày 03/12 |
| pytest ghi ở 03 (271 passed, 2 skipped) | Cũ nhưng không sai | số tại thời điểm Pha 3 | Số mới nhất ở 03b mục 1 |

### Pha 3b/3c — Giao diện người dùng mới

| Hạng mục | Trạng thái | Bằng chứng | Ghi chú |
|---|---|---|---|
| `03b_thiet_ke_giao_dien.md` (router, wireframe, tên, nhãn, phân trang, LAN) | Xong | `8ddc1be` | |
| `03b_giao_dien_nguoi_dung.md` mục 1–11 | Xong | `8ddc1be`, `4ae697e` | Có mâu thuẫn nhỏ (mục 4) |
| `figures/ux_before_*` (4), `ux_after_*` (22), `name_audit_*` (3), `s100k_audit20_*` (3), `s100k_audit_*` (6) | Xong | tồn tại | |
| Hồi quy 150/150 | Khớp | `data/router_regression.json` → 5 luồng × `identical = 30` | |
| V5 0,605; 10/10 tên khác nhau 3 → 18 | Khớp | `v5_distinct_names.distinct_name_ratio_new = 0.6049`, `queries_all_10_names_distinct_new = 18` | |
| Mẹo "thêm loại sản phẩm" 7,14% (16/224) | Khớp | `out_of_domain_rates.json` → `text.all_fashion.tip_shown_pct = 7.14`, `n_tip_shown = 16` | |
| Báo nhầm ảnh 0,14% | Khớp | `image.n_flagged = 3` / `n_images = 2134` | |

### Pha 3c — Kịch bản thử người dùng

| Hạng mục | Trạng thái | Bằng chứng | Ghi chú |
|---|---|---|---|
| `03c_kich_ban_thu_nguoi_dung.md` | Xong | `8ddc1be` | |
| `scripts/sus_score.py` | Xong | tồn tại | |
| Chạy khô 6 nhiệm vụ (2 lần) | Xong | `data/usability_dry_run_data.json`, `usability_dry_run_ui.json`, `dry_run_usability_03c.json` | |
| Buổi thử nháp + buổi thử chính, SUS | **Chưa làm** | `usability/sus.csv` 43 byte, `tasks.csv` 76 byte (chỉ tiêu đề) | 03b mục 1 ghi đúng "CHƯA ĐO" |
| Dòng lệnh chạy lại cuối mục 5.1 | Lỗi ký tự | `dataashion-dataset\images970.jpg` (mất `\f`, `\15`) | Nên sửa thành `data\fashion-dataset\images\15970.jpg` |

### Pha 3d — Tối ưu độ trễ

| Hạng mục | Trạng thái | Bằng chứng | Ghi chú |
|---|---|---|---|
| Đề xuất 1+2 trong `app/engine_service.py`, cờ `use_fast_ranking` | Xong | `engine_service.py:268`, `:734`; `6d507f2` | |
| p95 kho vận hành 110.677 (T2I 91,2 · I2I 125,2 · Tương tự 12,4 · CIR catalog 56,8 · CIR upload 124,3) | Khớp | `data/03d_router_latency_reference_plus_crawl_v4_s100k_gallery_test.json` (04/12 14:33) | |
| p95 `crawl_v2_test_gallery` (65,2 · 134,7 · 14,8 · 41,5 · 140,4) | Khớp | `data/03d_router_latency_crawl_v2_test_gallery_test.json` | |
| Parity, tương đương top-100, hồi quy I2I/similar, VRAM khi đổi kho | Xong | `03d_parity_v2_v3.json`, `03d_equivalence_dev.json`, `03d_i2i_similar_regression.json`, 03b mục 12.8 | |
| Ghi nhiệt độ / máy nguội-nóng cho 5 luồng app | **Không có** | JSON 3d không có trường nhiệt độ | "5/5 đạt" ở 03b không kèm điều kiện máy; 00 lại ghi "máy nguội" — xem mục 4 |

### Pha 3e — chưa làm

| Hạng mục | Trạng thái | Ghi chú |
|---|---|---|
| Đo độ trễ 5 luồng app nguội/nóng có nhiệt độ GPU | Chưa làm | Pha 4.E đã có khung đo nhiệt độ (`scripts/p4_latency.py`) nhưng chỉ cho Model thuần B1 trên benchmark, không phải router trên kho 110.677 |
| Đề xuất 3 (thu nhỏ ảnh trước processor) | Chưa làm | 03b mục 11.4 dòng 444, mục 12 ghi rõ "không làm đề xuất 3, 4" |

### Pha 4 — Benchmark công khai

| Hạng mục | Trạng thái | Bằng chứng | Ghi chú |
|---|---|---|---|
| `04_danh_gia.md` | Xong | 6 commit Pha 4 | |
| Dữ liệu `data/public_benchmarks/{fashion200k,fashioniq,_train_hashes}` | Có | tồn tại | |
| `index/bench_{fashion200k,fashioniq}_B0..B3` (8) | Có | ngày 04/12 17:06–20:22 | |
| Ô đánh giá F200K T2I: B0–B3 × EN/VI v1/VI v2 × full/dedup | Đủ | `bench_perquery/` 24 tệp t2i | |
| F200K I2I (thay DeepFashion): B0–B3 | Đủ | | DeepFashion không tải (cần đăng ký), đã ghi |
| FashionIQ CIR: B0–B3 × 3 loại × EN/VI × sum/text/img | Đủ | `bench_fashioniq_B*.json` | |
| Số F200K T2I EN (B1 R@10 0,2144, mAP 0,0622) | Khớp | `bench_fashion200k_B1.json` `t2i__en__full` | |
| Số F200K T2I VI v2 (B0 0,335/0,142; B1 0,1062/0,0276; B2 0,0105/0,0019; B3 0,0618/0,0187) | Khớp | `bench_f200k_vi_v2_comparison.json` `by_code.*.all_full.v2` | |
| I2I B0 0,9329/0,6797; B3 0,9212/0,6637 | Khớp | `bench_fashion200k_B0/B3.json` `i2i__full` | |
| FIQ `sum` avg R@10 EN/VI (B0 0,2777/0,2338; B1 0,0927/0,0762; B2 0,0266/0,045; B3 0,2603/0,1397) | Khớp | `bench_fashioniq_B*.json` | |
| Bootstrap 95% CI | Có | `bench_bootstrap.json`, mục 5 | |
| Bảng Đạt/Không đạt | Có | 04 mục 6 | |
| Ví dụ ảnh tốt/lỗi | Có | 6 hình `bench_*_examples_{good,bad}.png` | |
| Độ trễ có nhiệt độ | Có | 4.E: idle 58,0 °C, chờ ≤ 63 °C mỗi lượt; `bench_latency_B1_*.json` (`summary.t2i.p95.mean = 31.5` khớp) | |
| Bảng gộp 4.D (số bộ crawl) | Khớp | `crawl_v2_test_eval/siglip2_app/summary.json`, `crawl_v3_eval/siglip2/summary.json` | |
| `bench_summary.csv` | Thiếu VI v2 | chỉ có hàng `vi` (v1: B1 R@10 0,0962) | Mục lục liệt kê làm nguồn Chương 3 |
| Logs `reports/hoan_thien/logs/` | Có, **chưa add** | 9 tệp `??` | |

### Pha 4.F — Benchmark tự xây

| Hạng mục | Trạng thái | Bằng chứng | Ghi chú |
|---|---|---|---|
| Kiểm kê, toàn vẹn, khử trùng | Xong | `own_bench_inventory.json` | |
| B0–B3 trên test bộ crawl đầu tiên | Xong | `own_bench_results.json` (B1 R@10 0,888, mAP 0,4423 khớp) | Lệch 0,0002 mAP so với `crawl_v2_test_eval` (0,4421) — đã được ghi chú ở 04 dòng 495 |
| B0–B3 trên bộ crawl mới | Xong | `own_bench_crawl_v3_results.json` (commit ghi trong JSON `9713b1f`), index `bench_own_crawl_v3_B0/B3` ngày 05/12 07:43–07:49 | Chạy sau 03/12, có ghi "duyệt 05/12" — xem mục 5 |
| Theo nhóm `g` + mốc ngẫu nhiên | Xong | `own_bench_by_ngt.json`, `figures/bench_by_ngt_difficulty.png` | |
| Hình Công khai vs Tự xây | Xong | `figures/bench_own_vs_public.png` | |

### Pha 5 — Token, tham số

| Hạng mục | Trạng thái | Bằng chứng | Ghi chú |
|---|---|---|---|
| `05_token_tham_so.md` | Xong | `33459e1` | |
| `data/p5_{token_stats,trunc_eval,train_tokens,params_vram,vram_probe}.json` | Xong | tồn tại | |
| `figures/p5_*` (4) | Xong | tồn tại | |
| `scripts/proposals/finetune_siglip2_anti_forget.{py,yaml}` | Xong | tồn tại | Gắn nhãn "đề xuất, chưa kiểm chứng" |
| Số: TB token train 22,1 / 25,9 / 11,3 | Khớp | `siglip2.splits.train_*.mean` = 22,06 / 25,91 / 11,27 | |
| Cắt nội dung B1 N=16 dev R@10 0,9216, Δ = 0 | Khớp | `p5_trunc_eval.json` | |
| ≥ 95% đỉnh Val R@10 ở epoch 8 / 19,43 M token | Khớp | `first_ge_95pct_max_val_r10.epoch = 8`, `content_tokens_cum = 19426918` | |
| VRAM `last_8` B=8 reserved 4.028 MB | Khớp | `p5_vram_probe.json` | Phép đo forward+backward 1 bước được ghi là "ngoại lệ Luật 1 đã duyệt"; không tạo optimizer, không lưu trọng số |

### Pha 6 — Mục lục

| Hạng mục | Trạng thái | Ghi chú |
|---|---|---|
| `00_MUC_LUC_TU_LIEU.md` ánh xạ vào 3 chương | Xong | Cần sửa: "máy nguội" không có nguồn; `bench_summary.csv` chưa có v2; tư liệu Pha 1 ngoài git |

### Báo cáo Word (`bao_cao/`)

| Hạng mục | Kết quả | Ghi chú |
|---|---|---|
| Bản mới hơn `BAO_CAO_vit2.docx` | Có: `BAO_CAO_siglip2.docx` (05/12 08:45) | `BAO_CAO_RULES.md` **không tồn tại**; kiểm theo `.agents/AGENTS.md` mục G |
| Lề trên/dưới/trái/phải | 3,5 / 3 / 3,5 / 2 cm (3 section) | Đạt |
| Phông / cỡ / giãn dòng | Times New Roman 13 (sz 26), Normal `line=360` (1,5) | Đạt |
| Cấu trúc | Mở đầu, Chương 1–3, Kết luận, Tài liệu tham khảo, Phụ lục | Đạt |
| Tham chiếu chéo ("như Hình X", "(Mục Z)") | 0 | Đạt |
| Tên thư mục trong thân bài | **1**: "…lưu cùng script sinh kết quả trong thư mục reports/hoan_thien của mã nguồn" | Vi phạm nhẹ quy tắc G |
| "vit-1/vit-2", "lần huấn luyện trước" | 0 | Đạt |
| Batch size | 256 | Đạt |
| Vintern | 10 lần, ở vai trò bổ trợ caption/cảm ơn | Cần đọc tay để chắc không có câu "caption train của vit-2 do Vintern sinh" |
| Chú thích hình/bảng | 28 chú thích, đánh số theo chương (Hình 1.1, Bảng 2.1…) | Vị trí trên/dưới chưa kiểm tự động — cần xem trong Word |
| Mục lục tự động | Có dấu hiệu chưa cập nhật (trường TOC còn số 4.x, 5.x, 6.x như cấu trúc cũ) | Cần mở Word, Update field để xác minh |
| SUS trong báo cáo | 0 lần | Phù hợp vì chưa đo |
| Bản `.bak` trong `bao_cao/` | Không có | Đạt |
| Bìa phụ, chú thích trên/dưới | Không kiểm được tự động | Cần xem bằng mắt |

---

## 3. Số liệu đã đối chiếu

Tất cả các số sau **khớp** nguồn: 01 (21,47 %, 27,79 %, số tham số); 03b (150/150, V5 0,605, 3 → 18, 7,14 %, 0,14 %, 10 giá trị p95 hai kho); 04 (bảng F200K T2I EN, VI v2, I2I, FIQ `sum`, 4.D crawl, 4.E p95 + nhiệt độ, 4.F.2a B1/B2); 05 (token TB, cắt nội dung N=16, epoch 8 / 19,43 M, VRAM 4.028 MB).

## 4. Số liệu lệch, mâu thuẫn nội bộ hoặc không có nguồn

| Tệp | Số / câu ghi | Trong nguồn | Ghi chú |
|---|---|---|---|
| `00_MUC_LUC_TU_LIEU.md` dòng 24 | "Đo độ trễ **máy nguội**: 5/5 luồng < 200 ms trên kho 110.677" | `03d_router_latency_*.json` không có nhiệt độ, không ghi trạng thái máy | Không có nguồn cho "máy nguội"; đó là việc của Pha 3e |
| `03b_giao_dien_nguoi_dung.md` mục 1 | "5/5 luồng đạt p95 < 200 ms" | khớp JSON | Không kèm điều kiện máy nguội/nóng, không có nhiệt độ |
| `03b` mục 1 dòng 23 | "0,37 → 0,605 … số câu 10/10: 3 → 18" | `router_regression.json`: 0,3735 → 0,6049; 3 → 18 | Khớp nguồn, nhưng mục 11.1 (dòng 315) ghi "trước" = 0,636 / **24** câu — hai mốc "trước" khác nhau (trước 3b vs trước 03c) ghi cạnh nhau dễ nhầm |
| `03b` dòng 319 | "Con số 0,64 ở mục 1…" | Mục 1 hiện không còn số 0,64 (đã đổi thành 0,605) | Câu tham chiếu số cũ |
| `03b` mục 11.4 dòng 406–412 | Bảng "trước 3d": CIR không đạt, T2I sát ngưỡng | `router_latency_reference_plus_crawl_v4_s100k_gallery_test.json` | Có nhãn "Số trước Pha 3d; số sau xem mục 12.4" — chấp nhận được, nhưng câu **Kết luận** in đậm "hai luồng CIR không đạt" vẫn đứng như kết luận hiện hành |
| `03b` dòng 568 vs dòng 30 | 309 passed vs 311 passed | — | Không mâu thuẫn: 311 = 309 + 2 test VRAM ở 12.8 (có ghi) |
| `03_chuc_nang_app.md` | 271 passed, 2 skipped | — | Số tại thời điểm Pha 3, không cập nhật (không sai) |
| `00_MUC_LUC` + `04` | Nguồn `bench_summary.csv` | CSV chỉ có VI v1 | Số VI chính thức v2 nằm ở `bench_f200k_vi_v2_comparison.json` |
| `04` 4.F.2a vs 4.D | B1 mAP 0,4423 vs 0,4421; B2 0,1727 vs 0,1725 | `own_bench_results.json` vs `crawl_v2_test_eval/*/summary.json` | Hai lần chạy khác nhau, chênh ≤ 0,0002, đã ghi chú ở 04 dòng 495 |
| `03c` mục 5.1 | Dòng lệnh `dataashion-dataset\images970.jpg` | — | Hỏng ký tự thoát `\f`, `\15` |

## 5. Vi phạm hoặc nghi vi phạm luật

| Luật | Kết quả |
|---|---|
| Luật 1 — checkpoint | `data/checkpoints_siglip2/best_model.pt` SHA-256 `2a67b15f…bb5a` = `config.yaml` = AGENTS. `data/checkpoints_siglip-vit-2/best_model.pt` `5ceac018…2111` = `config.yaml.bak_vit2`. vit-1 không có trên đĩa (đã ở Thùng rác, theo quy ước). **Không phát hiện** sửa checkpoint. Phép đo VRAM forward+backward Pha 5 có ghi duyệt. |
| Luật 3 — index cũ | Không có thư mục `index_v*` ở gốc. Mọi index có trước Pha 4 (23 thư mục) không có tệp nào sửa sau 04/12 15:00. `index/display_meta/` (04/12 13:10, Pha 3b) là thư mục mới, có `id_map_sha256 = c01f35da…` **khớp** `id_map.json` của kho mặc định. **Không phát hiện** ghi đè. |
| Luật 3 — `docs/context.md`, `notebooks/` | `git diff` rỗng cho cả hai. Có 3 notebook mới chưa theo dõi (`…_vit2/3/4.ipynb`) và 1 `.ipynb.bak` — không do agent sửa notebook đã có. **Không phát hiện.** |
| Quy tắc C.1 — bộ crawl mới một lần | **Nghi vấn:** ngoài lần chạy SigLIP2 ngày 02/12 (lần 2, đã được phép), ngày 05/12 có chạy thêm B0–B3 Model thuần trên bộ crawl mới (`own_bench_crawl_v3_*.json`, `index/bench_own_crawl_v3_B0/B3`). `04_danh_gia.md` 4.F.4 ghi "chạy một lần, có duyệt ngày 05/12/2026". Nếu duyệt là thật thì không vi phạm; cần người dùng xác nhận. |
| Luật 3 — `.bak` | Không có trong `bao_cao/`. Trong repo: `config.yaml.bak_vit1`, `config.yaml.bak_vit2` (do Luật 1 yêu cầu), `app/engine_service.py.bak_vit2_thresholds`, `notebooks/…final (1).ipynb.bak`. Hai tệp sau nên chuyển ra scratchpad hoặc `.gitignore`. |
| Mục H — chỉ commit khi được yêu cầu | Không kiểm được từ git. |

## 6. Kiểm thử

| Môi trường | Kết quả | So với lần ghi gần nhất |
|---|---|---|
| `.venv_siglip2`, `python -m pytest -q` | **332 passed, 2 skipped, 0 failed**, 3 cảnh báo (symlink cache HuggingFace, vô hại); 1.079 s — chậm do app chạy cùng GPU một lúc giữa chừng | 311 passed, 2 skipped (03b mục 1). Tăng 21 test, nhiều khả năng từ `test_p4_benchmarks.py`, `test_p5_token_params.py` thêm sau 03b (chưa đếm từng tệp); số 311 chưa được cập nhật trong tài liệu nào |

## 7. Git

**Commit theo pha:** Pha 3/3b/3c/3d: `6d507f2`, `3d75d0e`, `ea47307`, `8ddc1be`, `4ae697e` · Pha 4: `cce477d`, `5348690` · Pha 5: `d8d8275`, `33459e1` · Pha 4.F: `4ebdacc`, `5dfc35b`, `9713b1f`, `7118653`, `c7c2028`, `15d09bd`, `2f9f065`. Pha 1, 2 chỉ có `.md` trong `8ddc1be`.

**Tệp đã theo dõi, đang sửa, chưa commit (nên commit — ưu tiên cao):**
`src/model/siglip_model.py`, `src/model/__init__.py`, `src/preprocess/pipeline.py`, `config.yaml`, `scripts/rebuild_indexes_for_checkpoint.py`, `scripts/run_crawl_v2_eval.py`, `.agents/AGENTS.md`. Code đã commit phụ thuộc `checkpoint_settings()` chỉ có trong bản chưa commit.

**Chưa theo dõi — nên commit:**
- Script: `scripts/check_finetune.py`, `plot_checkpoint_check.py`, `eval_checkpoint_gallery.py`, `build_crawl_all_gallery.py`, `cleanup_fashion_dataset_nested.py`, `plot_siglip2_*.py` (3), `run_report_eval_crawl.py`, `run_report_eval_test_gallery.py`.
- Tư liệu nhẹ: `reports/hoan_thien/logs/` (9 log), `reports/hoan_thien/data/checkpoint_check_*.json` + `figures/checkpoint_check_blocks.png` (cần thêm ngoại lệ `!reports/hoan_thien/**/checkpoint_check*` trong `.gitignore`), `reports/crawl_v2_test_eval/`, `reports/crawl_v3_eval/`, `reports/crawl_v2_split/`, `docs/BAO_CAO_PIPELINE.md`, `.context`.
- Bộ đánh giá khóa trong `eval/` (`crawl_v2_*`, `crawl_v3_*` + `.sha256`): nên commit để có bằng chứng hash; cần người dùng quyết vì có thể chứa nhãn dữ liệu.

**Không được commit:** `data/` (chưa bị `.gitignore` chặn toàn bộ — chỉ chặn thư mục con), checkpoint, `index/` (đã chặn), `.venv_siglip2/` (đã chặn), `bao_cao/` (chưa chặn), `config.yaml.bak_*`, `app/engine_service.py.bak_vit2_thresholds`, `notebooks/*.bak`, notebook mới (Luật 3: không đụng `notebooks/`).

**Tệp rác tạm:** `reports/siglip2_idmap_before.txt`, các log `reports/rebuild_*.log`, `reports/crawl_v2_eval/vit2_*` thử nghiệm (11 thư mục), `reports/dev_v6/`, `results/` — cần người dùng quyết giữ hay bỏ.

**`.gitignore`:** chặn đúng `index/*`, `.venv_siglip2/`, `*.npy/*.npz/*.bin`, các cache Pha 4/5. Thiếu: `data/` toàn bộ, `bao_cao/`, `*.bak*`. Chặn nhầm: `checkpoint*` (ăn cả `checkpoint_check_*`).

## 8. Việc còn lại (ưu tiên cho buổi bảo vệ 12/2026)

**Bắt buộc cho báo cáo 3 chương**

| Việc | Thời gian | GPU / mạng |
|---|---|---|
| Commit 7 tệp lõi SigLIP2 đang sửa (để HEAD chạy được) | 15 phút | Không |
| Sửa `.gitignore` (ngoại lệ `checkpoint_check*`, chặn `data/`, `bao_cao/`, `*.bak*`) và commit tư liệu + script Pha 1 | 15 phút | Không |
| Đối chiếu Chương 3 trong `BAO_CAO_siglip2.docx` với bảng 4.D, 4.F.4, 4.F.5 và bảng Đạt/Không đạt (xem đã có số crawl mới B0–B3 và phân tích theo `g` chưa, vì docx 08:45 sau commit 4.F.5 08:28) | 1–2 giờ | Không |
| Sửa trong docx: bỏ tên thư mục `reports/hoan_thien`; cập nhật mục lục tự động; xem bằng mắt bìa phụ, vị trí chú thích | 30 phút | Không |
| Ghi rõ điều kiện đo cho "5/5 đạt" (bỏ chữ "máy nguội" ở 00 hoặc đo 3e) | 10 phút (sửa chữ) | Không |
| Bổ sung VI v2 vào `bench_summary.csv` hoặc đổi nguồn trong mục lục | 15 phút | Không |
| Sơ đồ các bước pipeline trong Chương 2 (đã có `uc_dataflow.png`; kiểm docx có 8 hình — đủ chưa) | 30 phút | Không |

**Nên có**

| Việc | Thời gian | GPU / mạng |
|---|---|---|
| Thử người dùng: 1 buổi nháp + 5–8 người, chạy `sus_score.py` | 1 ngày (tổ chức) + 30 phút tính | GPU (app chạy), mạng LAN |
| Pha 3e: đo 5 luồng app ở trạng thái nguội/nóng, ghi nhiệt độ (dùng lại khung `p4_latency.py`) | 1–2 giờ | GPU |
| Sửa mâu thuẫn nhỏ trong 03b (dòng 315–319, kết luận mục 11.4) và dòng lệnh hỏng trong 03c | 15 phút | Không |
| Dọn `.bak` khỏi repo (chuyển ra scratchpad) | 5 phút | Không |

**Có thể bỏ**

| Việc | Ghi chú |
|---|---|
| Đề xuất 3 (thu nhỏ ảnh trước processor) | p95 đã đạt; chỉ là tối ưu thêm, cần chạy lại hồi quy 150/150 — GPU, 2–3 giờ |
| G9 (thêm sản phẩm vào index) và P2 khác | Ngoài phạm vi bảo vệ |
| DeepFashion In-shop | Cần đăng ký; đã thay bằng Fashion200K I2I |
| Cập nhật số pytest cũ trong `03_chuc_nang_app.md` | Không ảnh hưởng báo cáo |

## 9. Câu hỏi cho người dùng

1. Lần chạy B0–B3 trên bộ crawl mới ngày 05/12 (4.F.4) có đúng là anh đã duyệt không? Nếu có, báo cáo cần ghi đây là lần chạy thứ ba trên bộ này (thứ hai với SigLIP2 cho phần CIR `sum` Model thuần).
2. Có commit 7 tệp lõi đang sửa (`src/model`, `src/preprocess`, `config.yaml`, AGENTS) không? Đây là điều kiện để code đã commit chạy được.
3. Bộ đánh giá trong `eval/` (`crawl_v2_*`, `crawl_v3_*`) có commit không?
4. Có tổ chức buổi thử người dùng SUS trước bảo vệ không, hay báo cáo chỉ ghi "đã chuẩn bị kịch bản, chưa đo"?
5. Các thư mục thử nghiệm `reports/crawl_v2_eval/vit2_*`, `reports/dev_v6/`, `results/` giữ hay bỏ?
