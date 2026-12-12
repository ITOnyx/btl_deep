# BÁO CÁO TỔNG HỢP VỀ DỮ LIỆU (DATA REPORT)

**Dự án:** SigLIP + Dense Captioning cho Hệ thống Tra cứu Sản phẩm Thời trang Tiếng Việt (`Hoc_sau_ver4`)  
**Commit Hash (HEAD):** `0c8e49e2afe14328bcd272fa2a50e184389702ea`  
**Seed cố định:** `42`  
**Ngày kiểm chứng số liệu:** `2026-11-19`  
**Nguồn số liệu:** Trích xuất trực tiếp từ các tệp thực tế trên đĩa (`data/`, `eval/`, `index/`, `reports/`), không ước lượng hay lấy lại số chưa kiểm chứng.

---

## 1. Tổng quan Nguồn Dữ liệu Trên Đĩa

| Nguồn dữ liệu | Vị trí | Quy mô thực tế | Ngôn ngữ nhãn | Vai trò trong hệ thống |
|---|---|---:|---|---|
| **Kaggle Fashion Dataset (Myntra)** | `data/fashion-dataset/` | **44,424** metadata (`styles.csv`) / **44,419** ảnh (thiếu 5 ảnh) | Tiếng Anh (CC0) | **Catalog chính thức** (đầy đủ phân cấp `masterCategory` / `subCategory` / `articleType` / `gender` / `baseColour`, đã dịch chuẩn tiếng Việt) |
| **Shopping100k** | `data/Shopping100k/` | **100,586** ảnh + thư mục `Attributes/` | Tiếng Anh (phi thương mại) | Nguồn lưu trữ độc lập trên đĩa, chưa ánh xạ vào schema catalog chính thức |
| **External Test (Crawl sàn VN)** | `data/external_test/` | **94** bản ghi (`raw_crawled.jsonl`) / **172** tệp ảnh từ 5 thương hiệu (`Biti's`, `Coolmate`, `IVY moda`, `Juno`, `YaMe`) | Tiếng Việt | Bộ kiểm thử ngoài miền (out-of-domain) đang thu thập/duyệt nhãn |
| **Tiki / Shopee cũ (`images_crawled`)** | `data/images_crawled` | **0** ảnh | N/A | Không có trên đĩa |

---

## 2. Quy trình Lọc Chất lượng Ảnh & Cách ly (Quarantine)

### 2.1. Thông số ảnh gốc trên đĩa
Theo phép đo thực tế tại [`reports/phase1/phase1a/quality_metrics.parquet`](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase1/phase1a/quality_metrics.parquet) (**44,419** ảnh tồn tại):

| Chỉ số | Min | P25 | Trung vị (P50) | Trung bình | P75 | Max |
|---|---:|---:|---:|---:|---:|---:|
| `width` (px) | 150 | 1,080 | 1,080 | 1,397.25 | 1,800 | 3,744 |
| `height` (px) | 200 | 1,440 | 1,440 | 1,863.02 | 2,400 | 5,616 |
| `short_side` (px) | 150 | 1,080 | 1,080 | 1,397.25 | 1,800 | 3,744 |
| `blur_score` (Laplacian var) | 0.00 | 49.80 | 110.16 | 236.11 | 246.66 | 16,018.23 |

### 2.2. Kết quả gắn cờ chất lượng (`filter_flag` trên 44,424 sản phẩm)

| Nhãn `filter_flag` | Điều kiện áp dụng | Số lượng | Tỷ lệ |
|---|---|---:|---:|
| **`pass`** | Đạt toàn bộ tiêu chuẩn | **40,891** | **92.05%** |
| `blurry` | `blur_score < 12.0` | 1,286 | 2.89% |
| `duplicate` | pHash Hamming ≤ 1 trong cùng `(articleType, gender, baseColour)`, không gom cụm bắc cầu | 1,188 | 2.67% |
| `banner` | Phát hiện viền/dải màu quảng cáo đơn sắc | 935 | 2.10% |
| `low_res` | `short_side < 224` px | 119 | 0.27% |
| `missing_image` | Không tìm thấy tệp ảnh trên đĩa | 5 | 0.01% |
| **Tổng** | | **44,424** | **100.00%** |

### 2.3. Nhật ký cách ly (Luật 2 — Không xóa vĩnh viễn)
- Tệp nhật ký: [`reports/quarantine_log.csv`](file:///d:/Kì%207/Hoc_sau_ver4/reports/quarantine_log.csv) gồm **17,494** dòng:
  - **4,268** bản ghi đang ở trạng thái `quarantined`: **3,528** ảnh lỗi chất lượng (`blurry`: 1,286; `duplicate`: 1,188; `banner`: 935; `low_res`: 119) + **740** tệp tài sản/code/eval/report cũ chuyển vào `data/_quarantine/`.
  - **13,226** bản ghi ở trạng thái `restored` (khôi phục sau khi sửa lỗi gom cụm duplicate bắc cầu ở Pha 1b).

---

## 3. Catalog Chuẩn hóa & Phân bố Dữ liệu

- **Tệp chính:** [`data/catalog/catalog_rebuild.parquet`](file:///d:/Kì%207/Hoc_sau_ver4/data/catalog/catalog_rebuild.parquet)
  - **SHA-256:** `aaec78681b80a39ebd6e07f70130ab600b0df1f13315354312741f930b9474ab`
  - **Cấu trúc:** **44,424 dòng × 35 cột** (metadata gốc tiếng Anh, nhãn chuẩn tiếng Việt có dấu & không dấu cho `articleType`, `gender`, `baseColour`, `title_vi`, mã băm `sha1`/`phash`, cờ `filter_flag`, `in_scope`, `split`, và các cột caption).
- **Tệp thương hiệu phụ trợ:** [`data/catalog/product_brands.json`](file:///d:/Kì%207/Hoc_sau_ver4/data/catalog/product_brands.json) (**38,644** phần tử).
- **Lọc phạm vi thời trang (`in_scope == True`):** giữ **41,893** sản phẩm, loại **2,531** sản phẩm ngoài phạm vi (`Personal Care`, `Home`, `Sporting Goods` trừ phụ kiện thời trang, `Key chain`, `Water Bottle`, v.v.).
- **Tập sạch phục vụ chính thức (`filter_flag == 'pass'` và `in_scope == True`):** **38,644** sản phẩm (**102** `articleType`, **47** `baseColour`).

### 3.1. Phân bố theo Nhóm danh mục (`masterCategory`) & Giới tính (`gender`) trên 38,644 sản phẩm sạch

| `masterCategory` | Số lượng | Tỷ lệ | | `gender` (`gender_vi`) | Toàn tập sạch | Tỷ lệ | Tập `test` (1,290) |
|---|---:|---:|---|---|---:|---:|---:|
| `Apparel` | 19,818 | 51.28% | | `Men` (`nam`) | 19,855 | 51.38% | 558 (43.26%) |
| `Accessories` | 10,563 | 27.33% | | `Women` (`nữ`) | 15,861 | 41.04% | 582 (45.12%) |
| `Footwear` | 8,251 | 21.35% | | `Unisex` (`nam nữ`) | 1,913 | 4.95% | 103 (7.98%) |
| `Free Items` | 10 | 0.03% | | `Boys` (`bé trai`) | 578 | 1.50% | 27 (2.09%) |
| `Sporting Goods` | 2 | 0.01% | | `Girls` (`bé gái`) | 437 | 1.13% | 20 (1.55%) |

### 3.2. Top 10 Danh mục (`articleType`) & Top 10 Màu sắc (`baseColour`) — Tập sạch `in_scope`

| # | `articleType` (`articleType_vi`) | Tổng | Train | Test | | # | `baseColour` (`baseColour_vi`) | Số lượng |
|---:|---|---:|---:|---:|---|---:|---|---:|
| 1 | `Tshirts` (áo thun) | 6,687 | 6,471 | 216 | | 1 | `Black` (đen) | 8,710 |
| 2 | `Shirts` (áo sơ mi) | 2,921 | 2,820 | 101 | | 2 | `White` (trắng) | 4,769 |
| 3 | `Casual Shoes` (giày thường) | 2,547 | 2,460 | 87 | | 3 | `Blue` (xanh dương) | 4,265 |
| 4 | `Watches` (đồng hồ) | 2,502 | 2,421 | 81 | | 4 | `Brown` (nâu) | 2,921 |
| 5 | `Kurtas` (áo kurta) | 1,837 | 1,776 | 61 | | 5 | `Grey` (xám) | 2,566 |
| 6 | `Sports Shoes` (giày thể thao) | 1,795 | 1,736 | 59 | | 6 | `Red` (đỏ) | 2,102 |
| 7 | `Handbags` (túi xách) | 1,736 | 1,677 | 59 | | 7 | `Green` (xanh lá) | 1,858 |
| 8 | `Tops` (áo kiểu) | 1,625 | 1,570 | 55 | | 8 | `Navy Blue` (xanh navy) | 1,674 |
| 9 | `Heels` (giày cao gót) | 1,269 | 1,228 | 41 | | 9 | `Pink` (hồng) | 1,443 |
| 10 | `Wallets` (ví tiền) | 886 | 855 | 31 | | 10 | `Purple` (tím) | 1,418 |

### 3.3. Đặc trưng Đuôi dài & Slot mỏng (Thin Slots)
- Toàn tập sạch có **102** `articleType`, trong đó **19** loại có dưới 10 sản phẩm.
- Trong tập `test` sạch (1,290 sản phẩm), chỉ xuất hiện **80/102** `articleType`:
  - **22** loại có **0** mẫu trong `test`.
  - **39** loại có **< 5** mẫu trong `test` (nhiều loại chỉ có 1–2 mẫu như `Camisoles`, `Messenger Bag`, `Mufflers`, `Jumpsuit`, `Tracksuits`, `Bracelet`, `Lounge Pants`, `Sports Sandals`).
- Độ mất cân bằng lớn giữa nhóm dẫn đầu (`Tshirts`: 6,687; `Black`: 8,710; `Men`/`Women`: 92.4%) và nhóm đuôi dài (`Boys`/`Girls`: 2.63%; các `articleType` hiếm).

---

## 4. Phân chia Tập Dữ liệu Chống Rò rỉ (Zero-Leakage Split)

Áp dụng chế độ `inherit_checkpoint_train` (seed `42`), kế thừa đúng lịch sử huấn luyện của checkpoint `best_model.pt` (`SHA-256: e2f82fee26c786c2ea9e521d8341e7bbfc29c0980cebac46688c5522ff64215d`):

| Tập | Tệp khóa | Tổng dòng | Sạch (`pass`) | Sạch `in_scope` | Tình trạng với checkpoint | Vai trò |
|---|---|---:|---:|---:|---|---|
| **`train`** | `catalog_rebuild.parquet` | 42,924 | 39,519 | **37,354** | Đã thấy khi train | Tham chiếu gallery lớn (ước lượng lạc quan) |
| **`val`** | [`eval/val_split.json`](file:///d:/Kì%207/Hoc_sau_ver4/eval/val_split.json) | 2,000 | — | **1,884** | Trích từ non-test (đã thấy khi train) | Chỉ dùng so sánh tương đối / tune tham số suy luận; **0 phần tử trùng với `test`** |
| **`test`** | [`eval/test_split.json`](file:///d:/Kì%207/Hoc_sau_ver4/eval/test_split.json) (`SHA-256: d61bd87b...8addad681`) | 1,500 | 1,372 | **1,290** | **Chưa từng thấy (Unseen)** | **Gallery đánh giá chính thức** |

---

## 5. Dữ liệu Dense Caption (Pha 2 — `data/catalog/captions/`)

Tuân thủ Luật 5 và Quy tắc D, dữ liệu caption được lưu tách theo shard (seed `42`, tách riêng cấu hình chỉ dùng `InternVL2-2B` và cấu hình kết hợp bổ trợ `merge_v1`):

| Nhóm shard | Số tệp | Số dòng | Mô hình (`caption_model`) | Độ dài token SigLIP (`token_len`) | Tỷ lệ > 128 token |
|---|---:|---:|---|---|---:|
| `shard_val_core_0000..0003.parquet` | 4 | **1,884** | `OpenGVLab/InternVL2-2B` (Cấu hình A — thuần) | Nằm trong giới hạn ≤ 128 | 0.0% |
| `shard_val_0000..0003.parquet` | 4 | **1,884** | `OpenGVLab/InternVL2-2B + 5CD-AI/Vintern-1B-v3_5` (Cấu hình B — `merge_v1`) | min 97, median 128, max 128 | **0.0%** |
| `shard_test_0000..0002.parquet` | 3 | **1,500** | `OpenGVLab/InternVL2-2B + 5CD-AI/Vintern-1B-v3_5` (Cấu hình B — `merge_v1`) | min 111, median 128, max 128 | **0.0%** |

- **Kết quả pilot 200 ảnh** ([`eval/pilot_200_summary.json`](file:///d:/Kì%207/Hoc_sau_ver4/eval/pilot_200_summary.json) & [`eval/val_pilot_200_summary.json`](file:///d:/Kì%207/Hoc_sau_ver4/eval/val_pilot_200_summary.json)):
  - **Cấu hình A (`InternVL2-2B` thuần):** 0% > 128 token (median 120), 0% lẫn tiếng Trung/Anh, nhưng `metadata_match_all_rate = 0.0%`.
  - **Cấu hình B (`merge_v1`):** 0% > 128 token (median 128), 0% lẫn tiếng Trung, 1.5%–4.5% lẫn từ tiếng Anh, `metadata_match_all_rate = 100.0%`.
  - **Cấu hình C (`Vintern-1B-v3_5` thuần):** 100% vượt 128 token (median 330, max 402), không đạt yêu cầu SigLIP.
- **Lưu ý Luật D.5:** Checkpoint `best_model.pt` không được huấn luyện với caption từ `InternVL2-2B`, nên điểm đánh giá dùng caption mới không so trực tiếp với số liệu cũ của checkpoint.

---

## 6. Dữ liệu Đánh giá (`eval/`), External Test & Chỉ mục (`index/`)

### 6.1. Các bộ truy vấn đánh giá (`eval/`)
- **Held-out Test (`Text→Image`):** [`eval/test_queries_heldout_v2.json`](file:///d:/Kì%207/Hoc_sau_ver4/eval/test_queries_heldout_v2.json) — **151** truy vấn (66 không dấu, 71/151 = 47.0% ngoài lexicon, 65 có `usage`/`season`, phủ **39/39** `articleType` slot mỏng, 0 lỗi dữ liệu; seed `42`).
- **Truy vấn viết tay:** [`eval/handwritten_queries.json`](file:///d:/Kì%207/Hoc_sau_ver4/eval/handwritten_queries.json) — **100** truy vấn.
- **CIR (Composed Image Retrieval):**
  - [`eval/cir_eval_test.json`](file:///d:/Kì%207/Hoc_sau_ver4/eval/cir_eval_test.json): **120** cặp (80 đổi màu + 40 đổi giới tính, 33 `articleType`, `min_gt_per_pair=3`).
  - [`eval/cir_eval_val.json`](file:///d:/Kì%207/Hoc_sau_ver4/eval/cir_eval_val.json): **120** cặp (80 đổi màu + 40 đổi giới tính, 39 `articleType`, `min_gt_per_pair=3`).
- **Các bộ Validation / Stress-test:** `val_queries_a_synthetic.json` (240), `val_queries_b_synth.json` (245), `val_queries_b_human_v4.validated.json` (89), `val_queries_c_error_injection.json` (160), `val_queries_c_old_missing_probe.json` (47).

### 6.2. Tập External Test thực tế Việt Nam (`data/external_test/`)
- Tổng **94** bản ghi crawl trong [`data/external_test/raw_crawled.jsonl`](file:///d:/Kì%207/Hoc_sau_ver4/data/external_test/raw_crawled.jsonl) và **172** tệp ảnh tải về:
  - Theo nguồn: `coolmate` (23 bản ghi / 35 ảnh), `juno` (22 / 40), `bitis` (20 / 40), `ivymoda` (20 / 39), `yame` (9 / 18).
  - Trạng thái crawl: **89** `ok`, 2 `dropped_out_of_scope`, 3 `dropped_image_filter` (1 `promo_banner_overlay`, 2 `download_failed`).
  - Trạng thái duyệt nhãn (`review_status`): **68** `ok`, **21** `needs_review`, 5 `None` (cần hoàn tất duyệt nhãn trước khi dùng đánh giá chính thức).

### 6.3. Các chỉ mục FAISS HNSW & Embedding đã dựng (`index/`)
Tất cả dùng chung checkpoint `best_model.pt`, `catalog_hash: aaec7868...4ab`, vector 1152-d L2-normalized, `IndexHNSWFlat` (`M=32`, `efConstruction=200`, `efSearch=128`), seed `42`:
- `index/test_gallery/`: **1,290** vector ảnh (gallery đánh giá chính thức) + `index/test_gallery_text_v5/`: **1,290** vector text (3 biến thể: `internvl2_only`, `internvl2_plus_aux`, `metadata_aux`).
- `index/val_gallery/` & `index/val_gallery_text_v5/`: **1,884** vector ảnh / text.
- `index/reference_gallery/`: **38,646** vector ảnh (gallery tham khảo chứa cả ảnh train — ước lượng lạc quan).
- `index/template_cache_v5/`: **4,356** vector template.

---

## 7. Các Vấn đề & Sai lệch Phát hiện Khi Kiểm chứng Dữ liệu

1. **Sai lệch nhỏ trong `reference_gallery` (38,646 vs 38,644):** `index/reference_gallery/id_map.json` chứa **2** sản phẩm `Key chain` (`product_id` `42066` và `43230`, `in_scope=False`, `split=train`) ngoài tập 38,644 sản phẩm sạch `in_scope`. Không ảnh hưởng đến `test_gallery` (khớp đúng 1,290/1,290).
2. **Giá trị mặc định ở cột thông số ảnh trong `catalog_rebuild.parquet`:** 4 cột `width`, `height`, `short_side`, `blur_score` của 38,644 dòng sạch đang mang giá trị hằng số (`300`, `400`, `300`, `45.0`). Khi cần thống kê kích thước/độ nét thật phải đọc từ [`reports/phase1/phase1a/quality_metrics.parquet`](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase1/phase1a/quality_metrics.parquet).
3. **Sai khác bảng Top-10 trong báo cáo Pha 1 cũ:** Bảng Top-10 `articleType` trong `reports/phase1/phase1_report.md` ghi `Tshirts = 6,854`, `Shirts = 3,191`..., lệch nhẹ so với số liệu thực tế trong `catalog_rebuild.parquet` (`Tshirts = 6,687`, `Shirts = 2,921`, `Wallets = 886` đứng thứ 10 thay vì `Sunglasses`). Báo cáo này sử dụng số liệu trích xuất trực tiếp từ parquet.
4. **Độ phủ Dense Caption:** Hiện mới sinh dense caption cho tập `test` (1,500) và `val` (1,884) trong `data/catalog/captions/`; 37,354 dòng `train` trong `catalog_rebuild.parquet` chưa gộp caption (`non-null = 0`).
5. **Tập `external_test` chưa duyệt xong 100%:** Còn 21/94 bản ghi ở trạng thái `needs_review` (trong đó 19 bản ghi thiếu/chờ duyệt `gender` và 6 bản ghi chờ duyệt `category_mapped`).
