# BÁO CÁO TỔNG HỢP DỰ ÁN — HỆ THỐNG TRA CỨU SẢN PHẨM THƯƠNG MẠI ĐIỆN TỬ ĐA PHƯƠNG THỨC (SigLIP + Dense Captioning + FAISS HNSW)

- **Dự án:** `Hoc_sau_ver4` — SigLIP + Dense Captioning cho Hệ thống Tra cứu Sản phẩm Thời trang Tiếng Việt
- **Ngày tổng hợp:** `2026-11-19`
- **Git Commit (HEAD):** `0c8e49e2afe14328bcd272fa2a50e184389702ea` (Nhánh hiện tại: `add/test-crawl-img`)
- **Seed cố định:** `42` (áp dụng cho toàn bộ phân chia dữ liệu, lấy mẫu và bootstrap)
- **Checkpoint tái sử dụng (chỉ đọc — Luật 1):** `data/checkpoints_siglip-vit/best_model.pt`
  - **SHA-256 (Hash Guard — Luật 6):** `e2f82fee26c786c2ea9e521d8341e7bbfc29c0980cebac46688c5522ff64215d`
- **Phần cứng thực nghiệm:** Windows 11, Python `3.12.0`, `torch 2.6.0+cu124`, `faiss 1.15.1`, `bitsandbytes 0.50.2`, GPU **NVIDIA GeForce RTX 2050 Laptop (4.00 GB VRAM)**, RAM 15.71 GB.
- **Tuyên bố tuân thủ:** Toàn bộ dự án tuân thủ các luật bất biến trong `.agents/AGENTS.md` (không huấn luyện lại, không xóa vĩnh viễn, đường tiền xử lý duy nhất, Hash Guard, số liệu lấy từ script chạy thật, tách biệt Model thuần và Hệ thống, không tự hạ chỉ tiêu). Cấu hình huấn luyện trong `docs/context.md` (batch 256, AdamW, `lr=1e-4`, warmup 1.000 step, 10 epoch) **không áp dụng** trong giai đoạn xây lại này do tái sử dụng nguyên trạng checkpoint theo Luật 1.

---

## 1. Tóm tắt Điều hành & Đối chiếu Chỉ tiêu Đề tài

### 1.1. Bảng Đối chiếu Chỉ tiêu Chính thức (`docs/context.md` & `AGENTS.md` Phần A)

Đánh giá chính thức thực hiện **đúng 1 lần duy nhất** trên **Official Test Gallery** (`index/test_gallery/`, $N = 1,290$ sản phẩm thời trang sạch `in_scope` chưa từng xuất hiện khi huấn luyện) với bộ **151 truy vấn unseen** (`eval/test_queries_heldout_v2.json`, `SHA-256: 96c75433...3e11e40`) và chính sách ground truth chính thức **`hybrid`**, bootstrap 1.000 lần (95% CI, `seed = 42`):

| Chỉ tiêu | Ngưỡng bắt buộc | Model thuần (`model_only`) | Hệ thống (`cfg_v5_09`) | Kết luận | Ghi chú & Hạn chế đi kèm |
|---|:---:|:---:|:---:|:---:|---|
| **Text→Image Recall@10** | **≥ 0.85** | `0.7020` `[0.6291, 0.7748]` | **`0.9669`** `[0.9338, 0.9934]` | **Đạt chắc chắn** | Nguồn `held-out v2`, GT `hybrid`; có yếu tố vòng tròn GT thuộc tính cấu trúc |
| **Text→Image mAP** | **≥ 0.75** | `0.3386` `[0.2944, 0.3870]` | **`0.9028`** `[0.8611, 0.9401]` | **Đạt chắc chắn** | Cải thiện `+0.5642 mAP` từ tầng suy luận; thứ tự trong nhóm khớp thuộc tính do cosine SigLIP quyết định |
| **Độ trễ SLA (p95 — RAM PIL)** | **< 200 ms** | T2I: `29.70 ms`<br>I2I: `129.84 ms`<br>CIR cat: `31.91 ms`<br>CIR up: `164.04 ms` | T2I: **`32.52 ms`**<br>I2I: **`129.84 ms`**<br>CIR cat: **`36.19 ms`**<br>CIR up: **`158.54 ms`** | **Đạt chắc chắn (4/4 luồng)** | Pooled p99 luồng `CIR upload (RAM)` = `201.24 ms` (> 200 ms, ghi nhận cảnh báo cơ học) |
| **Độ trễ SLA (p95 — Disk JPEG)** | **< 200 ms** | I2I: `168.73 ms`<br>CIR up (`cir_v1_01`): `201.51 ms` | I2I: **`168.73 ms`**<br>CIR up (`cir_v1_05`): **`196.72 ms`** (max `205.51 ms`) | **Đạt có điều kiện** | Chỉ áp dụng Luồng 2 & 4; `cir_v1_01` Disk **Chưa đạt** (`201.51 ms`); pooled p99 CIR Disk = `240.43 ms` |

### 1.2. Tổng quan Kết quả Chức năng Mở rộng CIR (Composed Image Retrieval)

Đánh giá trên `eval/cir_eval_test.json` ($n = 120$ cặp: 80 đổi màu + 40 đổi giới tính, `SHA-256: d6e33f4e...0961b`) trên `index/test_gallery/`:

- **Hệ thống CIR (`cir_v1_05`, có C3 Attribute Bonus):**
  - Giao thức chính thức ($N=1,290$): `Recall@10 = 0.6000 [0.5083, 0.6917]`, `mAP = 0.3259 [0.2695, 0.3847]`.
  - Quy ước chuẩn (loại ảnh tham chiếu, $N=1,289$): `Recall@10 = 0.6000 [0.5083, 0.6917]`, `mAP = 0.3261 [0.2696, 0.3848]`.
- **Kết luận ngưỡng:** Nếu áp dụng ngưỡng chung `Recall@10 ≥ 0.85` thì CIR **Chưa đạt** (cận trên `0.6917 < 0.85`). Nếu coi CIR là chức năng thử nghiệm/thăm dò đa phương thức, `cir_v1_05` vượt baseline chỉ-ảnh-tham-chiếu có ý nghĩa thống kê về mAP (`ΔmAP = +0.1715` chính thức / `+0.1384` chuẩn) nhưng chủ yếu ở tác vụ đổi màu sắc, chưa chứng minh được cải thiện trên đổi giới tính và chưa kết luận được sự khác biệt về Recall@10 (CI chứa 0).

---

## 2. Kiến trúc Hệ thống & Lộ trình Triển khai (Pha 1 → Pha 6)

### 2.1. Kiến trúc Tổng thể

1. **Backbone Thị giác–Ngôn ngữ:** `HighlyEffectiveSigLIP` dựa trên `google/siglip-so400m-patch14-224` (vector 1152 chiều, chuẩn hóa $L_2$, mở rộng `position_embeddings` lên 128 tokens, 908/908 tensor keys khớp 100% với `best_model.pt`) tích hợp nhánh `UpgradedAttentionCIRCombiner` cho luồng CIR.
2. **Đường Tiền xử lý Duy nhất (Luật 4):** `SigLIPPreprocessor` (`src/preprocess/pipeline.py`) dùng chung cho tạo chỉ mục, suy luận trực tuyến và đánh giá (`SiglipProcessor` chuẩn hóa 224×224 BILINEAR; văn bản `max_length=128`, `padding="max_length"`).
3. **Dense Captioning (Luật 5):** Mô hình chính `OpenGVLab/InternVL2-2B` (8-bit `bitsandbytes`, `revision: e4f6747b...`) kết hợp mô hình bổ trợ `5CD-AI/Vintern-1B-v3_5` (`revision: b98f263e...`), `metadata_extractor` và `rule_cleaner` qua thuật toán hợp nhất xác định `merge_v1` (đảm bảo 100% $\le 128$ tokens SigLIP). Không nạp VLM vào runtime ứng dụng Streamlit để giữ VRAM ~1.72 GB / 4 GB.
4. **Chỉ mục Vector:** FAISS `IndexHNSWFlat` ($D=1152$, $M=32$, `efConstruction=200`, `efSearch=128`, Inner Product trên vector $L_2$-normalized) kèm cơ chế tuần tự hóa nhị phân tương thích đường dẫn Unicode Windows và `manifest.json` kiểm chứng SHA-256 (Hash Guard).
5. **Tầng Suy luận Hybrid Tiếng Việt:** Hỗ trợ có dấu và không dấu gồm khôi phục dấu/chuẩn hóa văn bản, bộ phân tích cú pháp thuộc tính (`parser_v2.1` + từ điển `lexicon` + `brands_v2.json`), cộng điểm mềm theo tầng (`tier_soft` bonus, `cfg_v5_09` với $\gamma=1.0$ cho T2I; C3 attribute bonus `cir_v1_05` cho CIR).
6. **Ứng dụng Giao diện:** Streamlit 4 luồng (`app/main.py`, `app/engine_service.py`) hỗ trợ Text→Ảnh, Ảnh→Ảnh, CIR Catalog, CIR Upload (xử lý ảnh hoàn toàn trên RAM, không ghi ra đĩa).

### 2.2. Tóm tắt Kết quả Theo Từng Pha

| Pha | Nội dung chính | Kết quả định lượng cốt lõi | Kiểm thử (Pytest) | Nguồn báo cáo chi tiết |
|---|---|---|---:|---|
| **Pha 1** | Dọn repo cũ (cách ly 736 tệp), kiểm kê nguồn, lọc chất lượng ảnh, khử trùng không bắc cầu, dựng catalog chuẩn hóa tiếng Việt, khóa split chống rò rỉ | 44,424 metadata → 40,891 ảnh `pass` (92.05%) → **38,644** sản phẩm sạch `in_scope` (`37,354` train + **`1,290` test** khóa SHA-256); 4 contact sheets kiểm duyệt | `6/6 PASS` | [phase1_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase1/phase1_report.md), [data_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/data_report.md) |
| **Pha 2** | Kiểm tra VRAM (4 GB), thử nghiệm 200 ảnh pilot & sinh caption theo shard cho tập `val` (1,884) và `test` (1,500) với Cấu hình A (`InternVL2-2B`) & B (`merge_v1`) | Peak VRAM: 2.80 GB (InternVL2 8-bit), 1.03 GB (Vintern 8-bit). Config B đạt 0% > 128 tokens, 0% tiếng Trung, 100% khớp metadata; phát hiện hiện tượng lặp đề bài ở Config A | `11/11 PASS` | [phase2_pilot_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase2/phase2_pilot_report.md), [manual_review_20.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase2/manual_review_20.md) |
| **Pha 3** | Nạp checkpoint `best_model.pt`, kiểm định Hash Guard & Parity Check tiền xử lý trên 200 ảnh mẫu đối chứng (Luật 4) | **200/200 (100%)** mẫu đạt Cosine ≥ 0.999; Min = **`0.99966007`**, Mean = `0.99998093`, Std = `3.40e-5`; VRAM 1.73 GB | `18/18 PASS` | [phase3_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase3/phase3_report.md) |
| **Pha 4** | Embed gallery, dựng 2 chỉ mục FAISS HNSW (`test_gallery` 1,290 và `reference_gallery` 38,646), tạo `manifest.json`, chạy 4 Sanity Check bắt buộc | ANN Recall@10 vs Flat = **100.00%** (`efSearch=128`); query FAISS thuần `0.032 ms` (test) / `0.121 ms` (full); **4/4 Sanity Check ĐẠT** (0 trùng, 0 rò rỉ, self-query Rank 1 Cosine 1.0000) | `21/21 PASS` | [phase4_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase4/phase4_report.md) |
| **Pha 5** | Đánh giá sơ bộ trên `handwritten_queries.json` (100 câu, 86 có GT), phân tích hubness, mean-centering, caption A/B/C và SLA độ trễ | Hệ thống ban đầu (`gamma=0.3`): R@10 = `0.8488` (chưa đạt 0.85), mAP = `0.5537` (chưa đạt 0.75); không dấu yếu (`R@10=0.6667`). Chuyển `handwritten_queries.json` thành **DEV SET** (Luật C.5) | `28/28 PASS` | [phase5_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase5/phase5_report.md) |
| **Pha 5b & 5c** | Chẩn đoán lỗi, cải tiến tầng suy luận trên `val_gallery` (1,884), khóa quy tắc chọn (`selection_rule_v5`, `selection_rule_cir_v1`), đánh giá 1 lần duy nhất trên `held-out v2` (151 câu) & `cir_eval_test` (120 cặp) + kiểm toán Prompt 14d–14j | T2I `cfg_v5_09`: **R@10 = `0.9669`**, **mAP = `0.9028`** (Đạt chắc chắn); 4/4 luồng RAM < 200 ms p95; CIR `cir_v1_05`: R@10 = `0.6000`, mAP = `0.3259`; Hubness skewness giảm `1.7627 → 0.8937` | `94/94 PASS` (tới 14j) | [final_eval_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase5c/final_eval_report.md), [final_summary_for_chat.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase5c/final_summary_for_chat.md) |
| **Pha 6** | Xây dựng ứng dụng Streamlit 4 luồng, thanh bên cấu hình, bảo mật upload RAM, cảnh báo CIR thử nghiệm, smoke test 12 truy vấn không trùng tập test | 4/4 luồng hoạt động ổn định; I2I tự truy xuất Rank 1 (Cosine `1.0000`); VRAM `1,716.3 MB`; Hash Guard từ chối nạp khi manifest lệch | **`105/105 PASS`** | [phase6_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase6/phase6_report.md), [README_run.md](file:///d:/Kì%207/Hoc_sau_ver4/README_run.md) |

---

## 3. Dữ liệu, Catalog & Dense Captioning

### 3.1. Kiểm kê Nguồn Dữ liệu & Làm sạch

Theo kiểm chứng trực tiếp trên đĩa tại [reports/data_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/data_report.md):

- **Catalog chính thức (`data/fashion-dataset/` — Kaggle Myntra, CC0):** 44,424 dòng metadata (`styles.csv`) / 44,419 ảnh thực tế (thiếu 5 ảnh).
- **Lọc chất lượng ảnh (`filter_flag`):** `pass` = **40,891** (92.05%), `blurry` (`< 12.0`) = 1,286 (2.89%), `duplicate` (pHash Hamming $\le 1$ cùng loại/giới/màu, không bắc cầu) = 1,188 (2.67%), `banner` = 935 (2.10%), `low_res` (`< 224 px`) = 119 (0.27%), `missing_image` = 5 (0.01%). Toàn bộ tệp loại được chuyển vào `data/_quarantine/` và ghi nhật ký `reports/quarantine_log.csv` (Luật 2).
- **Lọc phạm vi thời trang (`in_scope == True`):** Giữ 41,893 dòng (loại `Personal Care`, `Home`, `Sporting Goods` trừ phụ kiện hợp lệ, `Key chain`, `Water Bottle`, v.v.). Giao của `pass` và `in_scope` cho ra **38,644 sản phẩm sạch** thuộc 102 `articleType` và 47 `baseColour` (`Apparel` 51.28%, `Accessories` 27.33%, `Footwear` 21.35%).
- **Phân chia chống rò rỉ (`inherit_checkpoint_train`, `seed=42`):**
  - `train`: 42,924 gốc / **37,354** sạch `in_scope` (các sản phẩm checkpoint đã từng thấy).
  - `val` (`eval/val_split.json`): 2,000 gốc / **1,884** sạch `in_scope` (trích từ non-test để tune tham số suy luận, 0 trùng lặp với `test`).
  - `test` (`eval/test_split.json`, `SHA-256: d61bd87b...8addad681`): 1,500 gốc / **1,290** sạch `in_scope` (100% unseen với checkpoint, phủ 80/102 `articleType`, trong đó 39 loại có < 5 mẫu).
- **Các nguồn bổ sung trên đĩa:** `Shopping100k` (100,586 ảnh, chưa ánh xạ schema catalog); `data/images_crawled` (0 ảnh); `data/external_test/` (94 bản ghi / 172 ảnh crawl từ 5 thương hiệu Việt Nam: `Coolmate`, `Juno`, `Biti's`, `IVY moda`, `YaMe` — hiện 68 `ok`, 21 `needs_review`).

### 3.2. Dense Captioning (InternVL2-2B + Bổ trợ theo Luật 5)

- **Pilot 200 ảnh (tập train, `seed=42`):**
  - **Config A (`InternVL2-2B`, 8-bit):** 0% > 128 tokens (median 120), 0% tiếng Trung/Anh, nhưng bị suy thoái sinh văn bản tiếng Việt (`metadata_match_all = 0.0%`). Khi thử bằng tiếng Anh, mô hình mô tả thị giác sắc bén — chứng tỏ rào cản nằm ở giải mã tiếng Việt chứ không phải năng lực thị giác.
  - **Config C (`Vintern-1B-v3_5`, 8-bit, tham chiếu):** 100% vượt trần 128 tokens (median 330, max 402), xuất hiện ảo giác giới tính/loại ở ~15–20% mẫu đánh giá thủ công.
  - **Config B (`merge_v1` = InternVL2-2B + Vintern + Metadata Extractor + Rule Cleaner):** 0% > 128 tokens (median 128), 0% tiếng Trung, 100% khớp metadata ở đầu câu.
- **Đánh giá Paired Retrieval (Pha 5, 1,290 mẫu test, Luật 5 & D.5):** Config B (`R@10 = 0.0907`, `mAP = 0.0421`) vượt Config A (`R@10 = 0.0101`, `mAP = 0.0061`) với `ΔR@10 = +0.0806 [+0.0659, +0.0969]`, `ΔmAP = +0.0360 [+0.0291, +0.0433]`.
- **Kiểm toán Caption Pha 5c (Bước 1c):** Phát hiện lỗi echo đề bài trong `caption_A` (InternVL2-2B): `841/1,290` ảnh test (65.19%) lặp 68 token prompt và `413/1,290` ảnh (32.02%) bị cắt còn `'1. Thô'` (do regex cắt sau dấu hai chấm khi `max_new_tokens` giảm 96 → 48). Do đó `cfg_v5_08a` không phản ánh đúng năng lực sinh mô tả độc lập của InternVL2-2B.

---

## 4. Kết quả Đánh giá Chi tiết (Pha 5c — Kết quả Đóng băng)

### 4.1. Text→Image Retrieval trên `test_gallery` ($N=1,290$, `held-out v2` $n=151$, GT `hybrid`)

| Cấu hình | Vai trò | Recall@1 `[95% CI]` | Recall@5 `[95% CI]` | Recall@10 `[95% CI]` | mAP `[95% CI]` |
|---|---|:---:|:---:|:---:|:---:|
| `model_only` | Model thuần SigLIP | `0.3510` `[0.2781, 0.4305]` | `0.6291` `[0.5563, 0.7086]` | `0.7020` `[0.6291, 0.7748]` | `0.3386` `[0.2944, 0.3870]` |
| `cfg_v5_01` | Cấu hình an toàn | `0.9007` `[0.8543, 0.9470]` | `0.9470` `[0.9073, 0.9801]` | `0.9536` `[0.9205, 0.9801]` | **`0.9186`** `[0.8815, 0.9518]` |
| **`cfg_v5_09`** | **Cấu hình chiến thắng** | `0.8874` `[0.8344, 0.9338]` | `0.9404` `[0.9007, 0.9735]` | **`0.9669`** `[0.9338, 0.9934]` | `0.9028` `[0.8611, 0.9401]` |
| `cfg_v5_08a` | Luật 5 — Config A (cảnh báo echo) | `0.8874` `[0.8344, 0.9338]` | `0.9404` `[0.9007, 0.9735]` | `0.9603` `[0.9272, 0.9868]` | `0.8861` `[0.8389, 0.9259]` |
| `cfg_v5_08b` | Luật 5 — Config B (`merge_v1`) | `0.8742` `[0.8212, 0.9272]` | `0.9338` `[0.8940, 0.9735]` | `0.9404` `[0.9007, 0.9735]` | `0.8919` `[0.8477, 0.9314]` |
| `Oracle` | Trần lý thuyết (Perfect Parser) | — | — | `0.9934` | `0.9874` |

- **So sánh Paired Bootstrap (1.000 lần, `seed=42`):**
  - `cfg_v5_09 vs model_only`: `ΔmAP = +0.5642 [+0.5066, +0.6200]`, `ΔR@10 = +0.2649 [+0.1921, +0.3377]` (khác biệt có ý nghĩa thống kê).
  - `cfg_v5_09 vs cfg_v5_01`: `cfg_v5_01` có mAP cao hơn có ý nghĩa thống kê (`ΔmAP = -0.0158 [-0.0273, -0.0063]`), còn `ΔR@10 = +0.0132 [+0.0000, +0.0331]` chưa kết luận được. `cfg_v5_09` được chốt ở Pha 5c do thắng theo CV Score (`0.7031`) và tie-break bootstrap trên tập val.
- **Ổn định theo chính sách GT (`cfg_v5_09`):** `Strict` (`R@10=0.9669`, `mAP=0.8676`), `Relaxed` (`R@10=0.9669`, `mAP=0.8995`), `Hybrid` (`R@10=0.9669`, `mAP=0.9028`).
- **Phân rã theo lát cắt (`cfg_v5_09`):**
  - **Có dấu ($n=85$):** `R@10 = 0.9765`, `mAP = 0.8965` | **Không dấu ($n=66$):** `R@10 = 0.9545`, `mAP = 0.9109` (đã khắc phục triệt để điểm yếu không dấu ở Pha 5).
  - **Slot mỏng ($n=136$):** `R@10 = 0.9632`, `mAP = 0.8921` | **Không mỏng ($n=15$, cỡ mẫu nhỏ):** `R@10 = 1.0000`, `mAP = 1.0000`.
  - **Giới tính:** Nam ($n=52$, `R@10=0.9808`, `mAP=0.9388`), Nữ ($n=49$, `R@10=0.9592`, `mAP=0.8705`), Unisex/Trẻ em ($n=50$, `R@10=0.9600`, `mAP=0.8971`).
  - **Màu sắc:** Có tên màu ($n=93$, `R@10=1.0000`, `mAP=0.8959`), Không tên màu ($n=58$, `R@10=0.9138`, `mAP=0.9139`).
  - **Ngoài Lexicon ($n=71$):** `R@10 = 1.0000`, `mAP = 0.8950`.
- **Ground Truth phụ Non-Circular (`usage/season`, $n=65$):** `within_group_mAP` của `cfg_v5_09` (`0.5177 [0.4578, 0.5750]`) và `model_only` (`0.5095 [0.4482, 0.5686]`) chồng lấn hoàn toàn (`+0.0082`), khẳng định bên trong nhóm đã khớp thuộc tính chính, thứ tự xếp hạng do không gian cosine SigLIP quyết định.
- **Bóc tách đóng góp:** Model thuần đóng góp `0.3386 mAP` (`0.7020 R@10`), tầng suy luận đóng góp `+0.5642 mAP`. Khoảng cách giữa Parser thực tế và Oracle là `-0.0846 mAP` (nguyên nhân chi tiết theo từng câu lỗi: **không xác minh được**).
- **Reference Full Gallery ($N=38,646$ — Ước lượng lạc quan, tham khảo ở Pha 5):** Trên 99 truy vấn `handwritten_queries` có GT, `model_only` đạt `R@1=0.3131, R@10=0.5859, mAP=0.1027`; hệ thống sơ bộ (`gamma=0.3`) đạt `R@1=0.6768, R@10=0.7172, mAP=0.1514` (không dùng đối chiếu chỉ tiêu chính thức theo Quy tắc C.3).

### 4.2. Composed Image Retrieval (CIR) — Đối chiếu 2 Quy ước & Baseline Chỉ-Ảnh ($n=120$)

| Cấu hình / Baseline | Chính thức ($N=1,290$) R@10 | Chính thức mAP | Chuẩn ($N=1,289$) R@10 | Chuẩn mAP |
|---|:---:|:---:|:---:|:---:|
| Baseline chỉ-ảnh-tham-chiếu (`cir_i2i_baseline`) | `0.5833` `[0.4998, 0.6667]` | `0.1544` `[0.1319, 0.1804]` | `0.6000` `[0.5083, 0.6917]` | `0.1877` `[0.1566, 0.2241]` |
| `cir_v1_01` (Model thuần CIR) | `0.2667` `[0.1917, 0.3500]` | `0.0971` `[0.0705, 0.1256]` | `0.2917` `[0.2167, 0.3750]` | `0.1032` `[0.0745, 0.1339]` |
| **`cir_v1_05` (Hệ thống CIR + C3)** | **`0.6000`** `[0.5083, 0.6917]` | **`0.3259`** `[0.2695, 0.3847]` | **`0.6000`** `[0.5083, 0.6917]` | **`0.3261`** `[0.2696, 0.3848]` |

- `cir_v1_01` **kém** baseline chỉ-ảnh có ý nghĩa thống kê trên cả R@10 và mAP do `UpgradedAttentionCIRCombiner` được huấn luyện với modifier tiếng Anh (Giới hạn F.2) và không được fine-tune lại (Luật 1).
- `cir_v1_05` **hơn** baseline có ý nghĩa thống kê về mAP (`ΔmAP = +0.1715` chính thức / `+0.1384` chuẩn) nhưng **chỉ tập trung ở đổi màu sắc** ($n=80$: `ΔmAP = +0.2495` chính thức / `+0.2102` chuẩn). Ở tác vụ **đổi giới tính** ($n=40$), không chứng minh được sự cải thiện (`ΔmAP = +0.0155 [-0.0291, +0.0637]` chính thức; `-0.0053 [-0.0508, +0.0420]` chuẩn). Trên Recall@10, chênh lệch với baseline **chưa kết luận được** (`ΔR@10 = +0.0167` chính thức / `+0.0000` chuẩn, CI chứa 0).

### 4.3. Phân tích Hubness & Mean-Centering (Quy tắc C.8)

| Cấu hình (`test_gallery`, $N=1,290$) | Skewness $S_{N_{10}}$ | $\max(N_{10})$ | Zero-ratio | Robin Hood Index | mAP |
|---|---:|---:|:---:|:---:|---:|
| Model thuần (`model_only`) | `1.7627` | 10 | `541/1,290` (41.9%) | `0.4602` | `0.3386` |
| **Hệ thống (`cfg_v5_09`)** | **`0.8937`** | **6** | **`355/1,290` (27.5%)** | **`0.3345`** | **`0.9028`** |
| Model thuần + Mean-centering | `1.9283` | 10 | `637/1,290` (49.4%) | `0.5241` | `0.3098` (`-0.0288`) |

Hệ thống hybrid tự giảm mạnh hiện tượng hubness; trong khi Mean-centering làm tăng skewness và giảm mAP (`-0.0288`), do đó giữ tắt (`use_mean_centering = False`).

### 4.4. Độ trễ SLA 4 Luồng (Quy tắc C.9 — Prompt 14f, làm nguội < 60°C, 5 runs × 200 queries, warmup 20)

| Luồng | Cấu hình | Đường RAM PIL `p50 / p95 / p99` (ms) | Đường Disk JPEG `p50 / p95 / p99` (ms) | Kết luận SLA (< 200 ms p95) |
|---|---|---:|---:|---|
| 1. Text→Ảnh | `cfg_v5_09` | `24.28 / 32.52 / 47.88` | Không áp dụng | **Đạt chắc chắn** |
| 2. Ảnh→Ảnh | `model_only` | `78.51 / 129.84 / 166.22` | `93.82 / 168.73 / 207.52` | **Đạt chắc chắn** (RAM & Disk) |
| 3. CIR Catalog | `cir_v1_05` | `25.45 / 36.19 / 52.98` | Không áp dụng | **Đạt chắc chắn** |
| 4. CIR Upload | `cir_v1_05` | `105.00 / 158.54 / 201.24` | `120.68 / 196.72 / 240.43` | **Đạt chắc chắn (RAM)** / **Đạt có điều kiện (Disk, max run 205.51 ms)** |

Bóc tách 6 giai đoạn `CIR upload (cir_v1_05)` cho thấy nút thắt lớn nhất là **Resize 224 + SiglipProcessor** (`p95 = 87.76 ms`), tiếp theo là **Đọc đĩa + JPEG decode** (`p95 = 50.48 ms`), **Vision Tower** (`p95 = 40.62 ms`), **Text Tower + Parser** (`p95 = 34.13 ms`), **CIR Combiner** (`p95 = 5.14 ms`), và **FAISS HNSW + C3 Bonus** (`p95 = 1.27 ms`).

---

## 5. Ứng dụng Streamlit (Pha 6) & Các Cải tiến Đang Triển khai Hậu Pha 6

### 5.1. Ứng dụng Streamlit 4 Luồng (Pha 6 — Đã kiểm thử 105/105 tests PASS)

- Khởi chạy cục bộ: `streamlit run app/main.py --server.port 8501 --server.address 127.0.0.1` (chi tiết tại [README_run.md](file:///d:/Kì%207/Hoc_sau_ver4/README_run.md)).
- Hỗ trợ chọn Gallery (`test_gallery` mặc định, `reference_gallery` gắn nhãn ước lượng lạc quan), chọn cấu hình T2I (`cfg_v5_09`, `cfg_v5_01`, `model_only`) và CIR (`cir_v1_05`, `cir_v1_01`), hiển thị cảnh báo chức năng CIR thử nghiệm và thẻ sản phẩm Top-10 kèm điểm cosine/bonus.
- Smoke test 12 truy vấn độc lập (khai báo trước, 0 trùng tập test): cả 4 luồng vận hành ổn định; Luồng 2 đạt tự truy xuất **3/3 Rank 1 (Cosine = `1.0000`)**; VRAM thực tế `1,716.3 MB`.

### 5.2. Mở rộng Đang phát triển Hậu Pha 6 (WIP trên nhánh `add/test-crawl-img`, chưa chốt vào gói đóng băng)

Các thành phần mới xuất hiện trong working tree sau commit `0c8e49e`:
1. **Xếp hạng 3 tầng chặn nhầm lẫn lĩnh vực (`src/serve/taxonomy.py`, `cfg_v5_10` / `cir_v1_06`, `config.yaml` mục `domain_ranking`):**
   - Áp dụng lọc cứng theo lĩnh vực (`domain_hard_filter: true`, `candidate_pool_k: 200`) kết hợp phạt lệch nhóm (`group_mismatch_penalty: 1.20`) và thưởng khớp loại/màu/giới.
   - Kết quả đo thử trên bộ held-out domain (`results/domain_eval_heldout.csv`, 50 câu T2I + 50 cặp CIR):
     - **Text→Image (`cfg_v5_09` → `cfg_v5_10`):** Tỉ lệ lỗi sai lĩnh vực (`dom_err`) giảm từ **`20.2%` → `0.0%`**, lỗi lệch nhóm (`grp_err`) giảm từ `25.4%` → `5.8%`, độ chính xác đồng thời (`joint_prec`) tăng từ **`31.2%` → `41.6%`**.
     - **CIR (`cir_v1_05` → `cir_v1_06`):** `dom_err` giảm từ **`54.2%` → `0.0%`**, `grp_err` giảm từ `62.2%` → `1.0%`, `joint_prec` tăng từ **`25.0%` → `45.2%`**.
   - *Lưu ý:* Các cấu hình `cfg_v5_10` / `cir_v1_06` chưa chạy trên bộ đóng băng `held-out v2` (do Luật C.5 cấm chạy lại trên tập test đã mở).
2. **Thu thập tập kiểm thử ngoài miền Việt Nam (`data/external_test/`):** Đã crawl 94 bản ghi (172 ảnh) từ 5 thương hiệu VN (`Coolmate`, `Juno`, `Biti's`, `IVY moda`, `YaMe`); còn 21/94 bản ghi ở trạng thái `needs_review` cần duyệt nhãn trước khi đánh giá chính thức.
3. **Việt hóa giao diện (`app/i18n_vi.py`)** và **Báo cáo dữ liệu độc lập (`reports/data_report.md`)**.

---

## 6. Giới hạn Đã biết & Đề xuất Hướng Phát triển

### 6.1. Bảy Giới hạn Chính (Ghi nhận Trung thực theo Luật 7 & Phần F)

1. **Vòng tròn Ground Truth (một phần):** Ground truth `hybrid` dựng từ 3 thuộc tính catalog (`articleType`, `gender`, `baseColour`), trùng với trường thuộc tính mà parser/bonus cộng điểm (`Oracle mAP = 0.9874`). Do đó điểm số cao phản ánh năng lực truy xuất có cấu trúc, chưa chứng minh năng lực truy xuất thế giới mở (bằng chứng: `within_group_mAP` trên `usage/season` chỉ chênh `+0.0082` so với model thuần).
2. **Model thuần chưa tự đạt chỉ tiêu (Phần F.3 & Luật 1):** `model_only` đạt `R@10 = 0.7020`, `mAP = 0.3386`; toàn bộ phần vượt ngưỡng đến từ tầng suy luận hybrid (`+0.5642 mAP`).
3. **Bộ kết hợp CIR chưa tối ưu tiếng Việt (Phần F.2):** `UpgradedAttentionCIRCombiner` huấn luyện với modifier tiếng Anh; `cir_v1_01` kém baseline chỉ-ảnh, còn `cir_v1_05` chưa cải thiện được tác vụ đổi giới tính (`n=40`) và chưa đạt ngưỡng `R@10 ≥ 0.85`.
4. **Lỗi Echo Caption `InternVL2-2B` & Ghi chú lịch sử checkpoint (Phần F.1, Luật 5, D.5):** 65.19% ảnh test bị lặp đề bài và 32.02% bị cắt cụt ở `caption_A`; đồng thời checkpoint `best_model.pt` trong lịch sử được huấn luyện với caption từ `Vintern-1B-v3.5` và chưa qua fine-tune lại với `InternVL2-2B`.
5. **Độ trễ đường đọc đĩa JPEG thực tế:** `CIR upload (Disk)` của `cir_v1_05` có run chạm `205.51 ms` (pooled p99 `240.43 ms`), còn `cir_v1_01` đạt `201.51 ms` (Chưa đạt). Nguồn tải GPU nền 23–28.5% trong lúc đo 14e: **không xác minh được**.
6. **Giới hạn tập kiểm thử & dữ liệu:** `held-out v2` có $n=151$ (lát cắt không mỏng chỉ có $n=15$), không có nhãn kiểm thử lỗi gõ (typo) độc lập (**không xác minh được**). `reference_gallery` lệch +2 sản phẩm `Key chain` (38,646 vs 38,644; không ảnh hưởng `test_gallery`). Dense caption mới phủ `val` + `test` (chưa chạy 37,354 ảnh `train`).
7. **Đánh đổi cấu hình T2I:** `cfg_v5_01` có mAP cao hơn `cfg_v5_09` có ý nghĩa thống kê (`ΔmAP = -0.0158`), trong khi `cfg_v5_09` có R@10 điểm ước lượng cao hơn (`0.9669` vs `0.9536`).

### 6.2. Đề xuất Cho Giai đoạn Tiếp theo

1. **Trong phạm vi không train lại (giữ Luật 1):**
   - Hoàn tất duyệt nhãn 21 bản ghi `needs_review` trong `data/external_test/` để đánh giá ngoài miền (out-of-domain) khách quan cho cả `cfg_v5_09` và `cfg_v5_10` (chống nhầm lẫn lĩnh vực).
   - Tối ưu tiền xử lý ảnh (`Resize 224` + JPEG decode bất đồng bộ / cache parser) để kéo `CIR upload (Disk)` p95 và p99 xuống dưới 200 ms (bắt buộc kiểm định lại Parity Cosine ≥ 0.999 theo Luật 4).
   - Sửa lỗi prompt/post-processor cho `InternVL2-2B` (ví dụ: sinh caption tiếng Anh rồi ánh xạ thuộc tính sang tiếng Việt, hoặc bỏ dấu hai chấm gây cắt regex) nếu cần tái tạo bộ caption sạch hoàn toàn.
2. **Nếu mở khóa huấn luyện (ngoài phạm vi Luật 1 — do người dùng quyết định):**
   - Fine-tune lại SigLIP với dữ liệu đa dạng tiếng Việt có dấu + không dấu + dense caption sạch để nâng trực tiếp hiệu năng `model_only`.
   - Fine-tune `UpgradedAttentionCIRCombiner` với cặp ảnh–modifier tiếng Việt (đặc biệt cân bằng tác vụ đổi giới tính và kiểu dáng).

---

## 7. Danh mục Tài liệu & Tệp Kiểm chứng Chính

- **Đề cương & Cấu hình:** [docs/context.md](file:///d:/Kì%207/Hoc_sau_ver4/docs/context.md), [config.yaml](file:///d:/Kì%207/Hoc_sau_ver4/config.yaml), [README_run.md](file:///d:/Kì%207/Hoc_sau_ver4/README_run.md)
- **Dữ liệu & Các Pha 1–4:** [reports/data_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/data_report.md), [phase1_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase1/phase1_report.md), [phase2_pilot_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase2/phase2_pilot_report.md), [phase3_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase3/phase3_report.md), [phase4_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase4/phase4_report.md)
- **Đánh giá Đóng băng (Pha 5 & 5c):** [phase5_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase5/phase5_report.md), [final_eval_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase5c/final_eval_report.md), [final_summary_for_chat.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase5c/final_summary_for_chat.md)
- **Ứng dụng & Mở rộng (Pha 6+):** [phase6_report.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase6/phase6_report.md), [results/domain_eval_heldout.csv](file:///d:/Kì%207/Hoc_sau_ver4/results/domain_eval_heldout.csv)
