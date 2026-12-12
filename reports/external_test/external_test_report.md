# BÁO CÁO XÂY DỰNG & KIỂM ĐỊNH BỘ EXTERNAL TEST (NGOÀI MIỀN, TIẾNG VIỆT)

- **Thời điểm đóng băng (UTC):** `2026-11-19T17:48:28+00:00`
- **Commit Hash (HEAD):** `21433c0eca272106d9a028a67c1cf37847ab0087`
- **Seed cố định:** `42`
- **Tệp dữ liệu đóng băng:** `data/external_test/metadata.parquet` (+ `.csv`)
- **SHA-256 (`metadata.parquet`):** `ebb67d14b90409411d7e7b3a279e1460772bfd36194ea4281acf732c5c245844`
- **Tệp kiểm định rò rỉ:** `reports/external_test/leakage_check.csv`
- **Danh sách duyệt tay:** `reports/external_test/review_queue.csv` (84 ca `needs_review`)

---

## 1. Tổng hợp phễu xử lý & Tỉ lệ loại theo từng bước

| Bước xử lý | Số lượng | Tỉ lệ / Ghi chú |
|---|---:|---|
| Tổng bản ghi đi qua crawler (`raw_crawled.jsonl`) | 1373 | 11 nguồn thương hiệu VN công khai |
| Loại do ngoài phạm vi (`dropped_out_of_scope`) | 172 | Mỹ phẩm/quà tặng/gia dụng (12.5%) |
| Loại do bộ lọc ảnh (`dropped_image_filter`) | 52 | short_side < 224, banner, lỗi tải (3.8%) |
| Ảnh tải hợp lệ trước chống rò rỉ (Bước D) | 1149 | 100% đầu vào Bước D |
| D.1 Loại trùng MD5 với tập đã thấy | 0 | Đối chiếu 139,052 MD5 đã thấy |
| D.1 Loại trùng MD5/URL nội bộ | 1 | |
| D.2 Loại trùng pHash với tập đã thấy (Hamming ≤ 8) | 373 | Đối chiếu 140,077 pHash đã thấy |
| D.3 Loại near-duplicate ngữ nghĩa (cosine ≥ 0.95) | 169 | Truy vấn top-1 trên `index/reference_gallery` (38.646 vector) |
| D.4 Loại trùng nội bộ (pHash ≤ 8 hoặc cosine ≥ 0.95) | 190 | Giữa các nguồn & biến thể gần y hệt |
| **Tổng số ảnh bị loại ở Bước D** | **733** | Chuyển vào `data/external_test/_rejected/` + ghi `quarantine_log.csv` |
| Gắn cờ `suspect/` (pHash 9–12 hoặc cosine 0.90–0.95) | 330 | `suspect_phash=149`, `suspect_semantic=32`, `suspect_both=149` |
| **Tổng số sản phẩm đóng băng (`metadata.parquet`)** | **416** | Trong đó **`86` `clean`** (chắc chắn sạch) + `330` `suspect_*` |
| Trong đó nhãn hoàn tất (`review_status == ok`) | 332 | 79.8% (`needs_review`: 84) |

**Nguồn đối chiếu chống rò rỉ đã kiểm tra:**
- reports/phase1/phase1a/quality_metrics.parquet (Kaggle fashion-dataset): 44419 pHash
- data/fashion-dataset/images: 40913 MD5
- data/Shopping100k/Images: 100586 pHash / 100586 MD5
- data/images: 0 (không tồn tại trên đĩa)
- data/merged_dataset: 0 (không tồn tại trên đĩa)
- `index/reference_gallery/faiss_hnsw.bin` (38.646 vector, chế độ read-only, checkpoint SHA-256 khớp `best_model.pt`).
- *Giới hạn:* `Shopping100k` (100.586 ảnh) chưa có FAISS index nên kiểm tra bằng MD5 + pHash 64-bit 100% ảnh; kiểm tra cosine 1152-d áp dụng trên `index/reference_gallery` (Kaggle Fashion/Myntra).

## 2. Phân bố theo Nguồn (`source`) — Kiểm tra cân bằng (≤ 15%/nguồn)

- Tỷ lệ lớn nhất của một nguồn: **22.6%** (VƯỢT NHẸ ngưỡng ~15%).
- Tỷ lệ lớn nhất của một `articleType`: **17.8%** (ĐẠT ngưỡng ~25%).

| Nguồn | Tổng giữ lại | `clean` | `suspect` | `review=ok` | `needs_review` | Tỷ lệ (%) |
|---|---:|---:|---:|---:|---:|---:|
| `aristino` | 28 | 2 | 26 | 23 | 5 | 6.7% |
| `bitis` | 16 | 0 | 16 | 16 | 0 | 3.8% |
| `coolmate` | 64 | 11 | 53 | 33 | 31 | 15.4% |
| `ivymoda` | 87 | 28 | 59 | 55 | 32 | 20.9% |
| `juno` | 44 | 8 | 36 | 42 | 2 | 10.6% |
| `leonardo` | 13 | 0 | 13 | 8 | 5 | 3.1% |
| `matkinhshady` | 15 | 4 | 11 | 15 | 0 | 3.6% |
| `mia` | 41 | 6 | 35 | 32 | 9 | 9.9% |
| `rabity` | 94 | 27 | 67 | 94 | 0 | 22.6% |
| `watchstore` | 2 | 0 | 2 | 2 | 0 | 0.5% |
| `yame` | 12 | 0 | 12 | 12 | 0 | 2.9% |

## 3. Phân bố theo Giới tính (`gender_mapped`) & Nhóm danh mục (`masterCategory`)

| Giới tính | Số lượng | Tỷ lệ (%) |
|---|---:|---:|
| `Men` | 111 | 26.7% |
| `Women` | 107 | 25.7% |
| `needs_review` | 62 | 14.9% |
| `Boys` | 53 | 12.7% |
| `Unisex` | 42 | 10.1% |
| `Girls` | 41 | 9.9% |

| `masterCategory` | Số lượng | Tỷ lệ (%) |
|---|---:|---:|
| `Apparel` | 271 | 65.1% |
| `Accessories` | 78 | 18.8% |
| `UNMAPPED` | 37 | 8.9% |
| `Footwear` | 30 | 7.2% |

## 4. Độ phủ 102 `articleType` của Catalog (34/102 phủ được)

- **Tổng số `articleType` phủ được:** **34 / 102**
- **Phủ nhóm 22 loại có 0 mẫu trong `test` cũ:** **2 / 22** (Blazers, Trolley Bag)
- **Phủ nhóm 39 slot mỏng (1–4 mẫu trong `test` cũ):** **7 / 39** (Boxers, Jumpsuit, Leggings, Messenger Bag, Skirts, Swimwear, Waistcoat)

| `articleType` | `masterCategory` | Số lượng | Tỷ lệ (%) | Nhóm test cũ |
|---|---|---:|---:|---|
| `Tshirts` | Apparel | 74 | 17.8% | normal |
| `needs_review` | UNMAPPED | 37 | 8.9% | unmapped |
| `Trousers` | Apparel | 34 | 8.2% | normal |
| `Dresses` | Apparel | 33 | 7.9% | normal |
| `Shirts` | Apparel | 27 | 6.5% | normal |
| `Jackets` | Apparel | 25 | 6.0% | normal |
| `Shorts` | Apparel | 21 | 5.0% | normal |
| `Trolley Bag` | Accessories | 20 | 4.8% | 0-in-test |
| `Sunglasses` | Accessories | 15 | 3.6% | normal |
| `Sports Shoes` | Footwear | 13 | 3.1% | normal |
| `Handbags` | Accessories | 12 | 2.9% | normal |
| `Sandals` | Footwear | 10 | 2.4% | normal |
| `Skirts` | Apparel | 10 | 2.4% | thin-slot |
| `Sweatshirts` | Apparel | 9 | 2.2% | normal |
| `Messenger Bag` | Accessories | 8 | 1.9% | thin-slot |
| `Backpacks` | Accessories | 8 | 1.9% | normal |
| `Tops` | Apparel | 7 | 1.7% | normal |
| `Jumpsuit` | Apparel | 7 | 1.7% | thin-slot |
| `Socks` | Accessories | 6 | 1.4% | normal |
| `Track Pants` | Apparel | 5 | 1.2% | normal |
| `Flats` | Footwear | 4 | 1.0% | normal |
| `Blazers` | Apparel | 4 | 1.0% | 0-in-test |
| `Briefs` | Apparel | 3 | 0.7% | normal |
| `Wallets` | Accessories | 3 | 0.7% | normal |
| `Sweaters` | Apparel | 3 | 0.7% | normal |
| `Jeans` | Apparel | 3 | 0.7% | normal |
| `Belts` | Accessories | 3 | 0.7% | normal |
| `Heels` | Footwear | 3 | 0.7% | normal |
| `Watches` | Accessories | 2 | 0.5% | normal |
| `Waistcoat` | Apparel | 2 | 0.5% | thin-slot |
| `Bra` | Apparel | 1 | 0.2% | normal |
| `Leggings` | Apparel | 1 | 0.2% | thin-slot |
| `Swimwear` | Apparel | 1 | 0.2% | thin-slot |
| `Boxers` | Apparel | 1 | 0.2% | thin-slot |
| `Ties` | Accessories | 1 | 0.2% | normal |

## 5. Phân bố Màu sắc (`baseColour_mapped` — Top 15)

| `baseColour_mapped` | Số lượng | Tỷ lệ (%) |
|---|---:|---:|
| `Black` | 89 | 21.4% |
| `White` | 57 | 13.7% |
| `(trống / chưa ghi trên nguồn)` | 52 | 12.5% |
| `Blue` | 44 | 10.6% |
| `Beige` | 33 | 7.9% |
| `Pink` | 33 | 7.9% |
| `Grey` | 22 | 5.3% |
| `Navy Blue` | 15 | 3.6% |
| `Red` | 15 | 3.6% |
| `Brown` | 11 | 2.6% |
| `Yellow` | 9 | 2.2% |
| `Off White` | 9 | 2.2% |
| `Purple` | 6 | 1.4% |
| `Orange` | 5 | 1.2% |
| `Green` | 4 | 1.0% |

## 6. Các ô còn thiếu & Rủi ro nhãn

- **Top 15 `articleType` lớn trong catalog chưa có mặt trong `external_test`** (phần lớn là trang phục Ấn Độ hoặc danh mục đặc thù chưa có nguồn VN tương ứng): `Casual Shoes` (2547), `Kurtas` (1837), `Flip Flops` (804), `Formal Shoes` (506), `Sarees` (427), `Earrings` (377), `Clutches` (289), `Caps` (257), `Innerwear Vests` (237), `Kurtis` (234), `Tunics` (227), `Nightdress` (188), `Pendant` (149), `Night suits` (139), `Trunk` (139).
- **Ca `needs_review` còn lại (84 sản phẩm):** đã xuất đầy đủ tại `reports/external_test/review_queue.csv` (chủ yếu do trang nguồn Coolmate/IVY moda/MIA không ghi rõ giới tính hoặc loại sản phẩm cụ thể trong metadata).
- **Ca `suspect/` (330 sản phẩm):** có khoảng cách pHash 9–12 hoặc cosine 0.90–0.95 với ảnh tập cũ, đã sao chép ảnh vào `data/external_test/suspect/` để kiểm tra trực quan nếu cần loại chặt hơn.
- **Thông số độ nét (`blur_score`):** chỉ gắn cờ theo quy tắc Pha 7a, không loại theo blur; phân vị blur_score: min=2.4, median=119.9, p95=890.7.
