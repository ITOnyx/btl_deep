# BÁO CÁO BÀI TẬP LỚN: HỆ THỐNG TRA CỨU SẢN PHẨM THƯƠNG MẠI ĐIỆN TỬ ĐA PHƯƠNG THỨC SỬ DỤNG SIGLIP, DENSE CAPTIONING VÀ FAISS HNSW

**Mã dự án:** `Hoc_sau_ver4`  
**Đề tài:** SigLIP + Dense Captioning cho hệ thống tra cứu sản phẩm thương mại điện tử (E-commerce Visual Search)  
**Thông tin sinh viên / nhóm thực hiện:** [CẦN BỔ SUNG: Họ tên, mã sinh viên, lớp, giảng viên hướng dẫn]  
**Ngày tổng hợp số liệu:** 24/11/2026  
**Phiên bản mã nguồn tham chiếu:** Git commit `0c8e49e2afe14328bcd272fa2a50e184389702ea` (nhánh `add/test-crawl-img`), bộ đánh giá đóng băng tại commit `785f4519ca690fb4e6a263bca8cff7301267a7e0` (nhánh `phase7a`), seed cố định `42`.

---

## 1. Giới thiệu và mục tiêu

### 1.1. Bối cảnh và bài toán

Trên các sàn thương mại điện tử (TMĐT) thời trang, người mua thường gặp khó khăn khi mô tả sản phẩm chỉ bằng từ khóa ngắn rời rạc. Nhu cầu tìm kiếm thực tế bao gồm ba tình huống phổ biến: (1) nhập câu mô tả tự nhiên bằng tiếng Việt có dấu hoặc không dấu (ví dụ: *"áo sơ mi nam màu xanh dương"*, *"giay the thao nu mau trang"*), (2) tải lên một ảnh chụp sản phẩm để tìm các mặt hàng tương tự về kiểu dáng và màu sắc, và (3) tìm kiếm kết hợp đa phương thức (Composed Image Retrieval — CIR), trong đó người dùng chọn một ảnh sản phẩm mẫu kèm yêu cầu chỉnh sửa thuộc tính (ví dụ: ảnh một chiếc áo thun nam kèm mô tả *"nhưng đổi sang màu đỏ"* hoặc *"phiên bản dành cho nữ"*).

Các hệ thống tìm kiếm dựa trên đối khớp từ khóa truyền thống không khai thác được đặc trưng thị giác của ảnh sản phẩm và dễ bỏ sót khi tiêu đề sản phẩm thiếu chi tiết hoặc truy vấn bị mất dấu tiếng Việt. Đồ án này xây dựng một hệ thống tra cứu sản phẩm thời trang đa phương thức kết hợp mô hình thị giác–ngôn ngữ SigLIP (`ViT-SO400M`) [1], kỹ thuật sinh mô tả chi tiết (Dense Captioning) với `InternVL2-2B` [4] kết hợp mô hình bổ trợ tiếng Việt `Vintern-1B-v3_5` [5], chỉ mục tìm kiếm vector xấp xỉ `FAISS IndexHNSWFlat` [6, 7], tầng suy luận xử lý ngôn ngữ tiếng Việt lai (hybrid parser và soft attribute bonus), và giao diện tương tác xây dựng bằng `Streamlit`.

### 1.2. Phạm vi triển khai và nguyên tắc tái sử dụng checkpoint

Hệ thống được xây dựng lại theo quy trình 7 pha nghiêm ngặt quy định trong tệp `.agents/AGENTS.md` và `docs/context.md`, với các ràng buộc bất biến sau:

1. **Tái sử dụng nguyên trạng checkpoint đã huấn luyện:** Không huấn luyện lại, không tinh chỉnh (fine-tune) hay sửa đổi trọng số của tệp `data/checkpoints_siglip-vit-2/best_model.pt` (mã băm SHA-256: `5ceac0189763ea383f4abbb7d47aacdb4232dc61941b9e91f16439039cd22111`). Mọi cải tiến chất lượng truy vấn được thực hiện ở tầng tiền xử lý, phân tích truy vấn tiếng Việt, chỉ mục và tái xếp hạng suy luận.
2. **Bảo vệ toàn vẹn dữ liệu và mô hình:** Mọi tệp bị loại không xóa vĩnh viễn mà chuyển vào thư mục cách ly `data/_quarantine/` kèm nhật ký `reports/quarantine_log.csv`. Cơ chế Hash Guard đối chiếu SHA-256 giữa `config.yaml` và `manifest.json` của chỉ mục trước khi khởi động, tự động từ chối nạp nếu sai lệch.
3. **Đường tiền xử lý duy nhất:** Toàn bộ bước dựng chỉ mục, truy vấn trực tuyến và đánh giá dùng chung một lớp `SigLIPPreprocessor` (`src/preprocess/pipeline.py`), đã được kiểm định tương đương (Parity Check) với độ tương đồng cosine tối thiểu $\ge 0.999$ trên 200 ảnh mẫu.
4. **Đánh giá trung thực và không rò rỉ:** Phân chia tập dữ liệu theo sản phẩm chống rò rỉ (`inherit_checkpoint_train`, seed `42`). Chỉ tiêu chính thức chỉ đối chiếu trên gallery gồm tập kiểm thử chưa từng thấy với checkpoint vit-1 (`test_gallery`, $N = 1.290$; với checkpoint vit-2 xem lưu ý ở Mục 2.3); mọi số liệu trên gallery đầy đủ có chứa ảnh huấn luyện (`reference_gallery`, $N = 38.646$) đều gắn nhãn ước lượng lạc quan mang tính tham khảo.

### 1.3. Mục tiêu và chỉ tiêu kỹ thuật

Các chỉ tiêu định lượng bắt buộc trích từ đề cương `docs/context.md` và `config.yaml` được tổng hợp tại Bảng 1.1.

Bảng 1.1. Các chỉ tiêu kỹ thuật và yêu cầu công nghệ bắt buộc của đồ án.

| Hạng mục | Yêu cầu bắt buộc | Công nghệ / Cấu hình áp dụng | Ghi chú kiểm định |
|---|---|---|---|
| Độ bao phủ Top-10 | Recall@10 $\ge 0.85$ | SigLIP ViT-SO400M + Hybrid Reranking | Đo trên `test_gallery` ($N = 1.290$), bootstrap 1.000 lần |
| Độ chính xác xếp hạng | Text→Image mAP $\ge 0.75$ | SigLIP + Parser v2.1 + `tier_soft` bonus | Tách riêng Model thuần và Hệ thống |
| Độ trễ truy vấn (SLA) | p95 $< 200$ ms/query | FAISS `IndexHNSWFlat`, FP16 trên GPU | Đo riêng 4 luồng, 3 lượt $\times$ toàn bộ bộ đánh giá (151 câu T2I, 120 cặp CIR, 200 ảnh Ảnh→Ảnh), warmup 20 (Mục 6.2) |
| Biểu diễn đa phương thức | Vector 1152 chiều, L2-norm | `google/siglip-so400m-patch14-224` | Khớp 908/908 tensor keys với `best_model.pt` |
| Dense Captioning | Mô tả tiếng Việt $\le 128$ token | `OpenGVLab/InternVL2-2B` (+ bổ trợ) | Tách riêng số liệu Config A và Config B |
| Giao diện ứng dụng | 4 luồng, tiếng Việt có/không dấu | Streamlit `1.65.0`, hiển thị Top-10 | Hỗ trợ Text→Ảnh, Ảnh→Ảnh, CIR Catalog, CIR Upload |

### 1.4. Môi trường phần cứng và phần mềm thực nghiệm

Môi trường triển khai cục bộ được ghi nhận tại `reports/phase1/env.json` và kiểm chứng trực tiếp từ hệ thống chạy thử tại Pha 5c và Pha 6:

- **Hệ điều hành và CPU:** Windows 11, CPU 8 nhân vật lý / 12 luồng (xung tối đa 2.100 MHz), RAM hệ thống 15,71 GB.
- **GPU:** NVIDIA GeForce RTX 2050 Laptop GPU, VRAM 4,00 GB (CUDA 12.4).
- **Môi trường Python và thư viện chính:** Python `3.12.0`, `torch 2.6.0+cu124`, `faiss-cpu 1.15.1`, `bitsandbytes 0.50.2`, `streamlit 1.65.0`, `pillow 10.2.0`, `numpy 2.5.3`, `pandas 3.0.0`, `opencv-python 5.0.0.93`, `ImageHash 4.3.2`.
- **Ghi chú sai lệch phiên bản thư viện:** Tệp nhật ký `reports/phase1/env.json` (ghi ngày 11/11/2026) ghi nhận `transformers 5.19.0`, trong khi kiểm tra môi trường Python hiện hành trả về `transformers 4.46.3`.

---

## 2. Dữ liệu và quy trình xử lý (bao gồm dữ liệu tự sưu tập)

### 2.1. Kiểm kê các nguồn dữ liệu

Theo đề cương `docs/context.md`, dự án dự kiến kết hợp ba nhóm nguồn dữ liệu: Shopping100k, tập sản phẩm từ Kaggle và dữ liệu tự thu thập (crawl) từ sàn TMĐT Việt Nam. Quá trình kiểm kê thực tế trên đĩa (`reports/phase1/sources_inventory.json`, `reports/data_report.md`) cùng lịch sử huấn luyện trong notebook Colab (`notebooks/siglip_vietnamese_ecommerce_colab_ver2.ipynb`, Cell 12) được tổng hợp trong Bảng 2.1.

Bảng 2.1. Tổng hợp các nguồn dữ liệu theo đề cương, lịch sử huấn luyện và hiện trạng trên đĩa.

| Nguồn dữ liệu | Quy mô thực tế trên đĩa | Cách thu thập | Vai trò trong hệ thống | Phân loại tự sưu tập |
|---|---|---|---|---|
| Fashion Product Images — Kaggle (Myntra, CC0) [8] | 44.424 metadata (`styles.csv`), 44.419 ảnh (thiếu 5 ảnh) | Tải bộ dữ liệu công khai Kaggle (`data/fashion-dataset/`) | **Catalog chính thức** để lọc, chuẩn hóa tiếng Việt, dựng index và đánh giá chính thức | Bộ dữ liệu công khai |
| Shopping100k [9] | 100.586 ảnh trong `data/Shopping100k/Images/` + `Attributes/` (`config.yaml` ghi 100.713) | Bộ dữ liệu học thuật phi thương mại | Đã dùng khi huấn luyện checkpoint vit-1 (100.713 mẫu, 65,77% tập train, theo notebook ver2) và nằm trong tập gộp huấn luyện vit-2; trên đĩa hiện chưa ánh xạ vào schema catalog | Bộ dữ liệu học thuật |
| Dữ liệu crawl Tiki cũ (`images_crawled`) | 0 ảnh trên đĩa (`data/images_crawled` rỗng) | Tự crawl Tiki trước khi dựng lại; đã dùng 10.972 mẫu (7,17%) trong tập train Colab của vit-1 | Không có mặt trong catalog dựng lại trên đĩa cục bộ | Dữ liệu tự sưu tập (lịch sử train) |
| External Test — Crawl sàn TMĐT Việt Nam | 94 bản ghi (`data/external_test/raw_crawled.jsonl`), 172 ảnh tải về | Tự crawl bằng script `scripts/crawl_external_test/` từ 5 thương hiệu VN | Bộ kiểm thử ngoài miền (out-of-domain) đang duyệt nhãn (68 `ok`, 21 `needs_review`) | **Dữ liệu tự sưu tập trực tiếp** |
| Crawl v2 — trang chính thức 11 thương hiệu Việt Nam | 10.057 ảnh có nhãn tin cậy trong `index/crawl_v2_gallery` (ảnh gốc ở `data/crawl_v2/`) | Tự crawl (IVY moda, Aristino, Biti's, Mắt Kính Shady, WatchStore, Rabity, YaMe, Juno, MIA.vn, Leonardo, Coolmate) | Bộ đánh giá ngoài miền: 250 truy vấn Text→Ảnh, 120 cặp CIR, khóa SHA-256 (Mục 6.9) | **Dữ liệu tự sưu tập trực tiếp** |

**Chỉ rõ phần dữ liệu tự sưu tập:** Trong kho mã nguồn hiện tại, dữ liệu tự sưu tập bao gồm hai nhóm rõ rệt:

1. **Tập kiểm thử ngoài miền tự crawl từ 5 thương hiệu thời trang Việt Nam (`data/external_test/`):** Gồm 94 bản ghi sản phẩm (172 ảnh thực tế) thu thập từ `Coolmate` (23 bản ghi / 35 ảnh), `Juno` (22 / 40), `Biti's` (20 / 40), `IVY moda` (20 / 39) và `YaMe` (9 / 18). Sau lọc crawl có 89 bản ghi `ok`, 2 loại do ngoài phạm vi thời trang (`dropped_out_of_scope`), 3 loại do lỗi ảnh (`1 promo_banner_overlay`, `2 download_failed`). Hiện trạng duyệt nhãn thủ công: 68 bản ghi `ok`, 21 bản ghi `needs_review` (19 bản ghi chờ duyệt `gender`, 6 bản ghi chờ duyệt `category_mapped`), 5 bản ghi chưa gán.
2. **Các bộ truy vấn tiếng Việt tự biên soạn và cặp kiểm thử CIR (`eval/`):** Tập truy vấn viết tay `eval/handwritten_queries.json` (100 câu, sau Pha 5 chuyển nhãn DEV SET), tập truy vấn đánh giá chính thức chưa từng thấy `eval/test_queries_heldout_v2.json` (151 câu có dấu và không dấu, phủ 39/39 danh mục slot mỏng), và bộ cặp kiểm thử CIR `eval/cir_eval_test.json` (120 cặp gồm 80 đổi màu và 40 đổi giới tính). Ngoài ra, trong lịch sử huấn luyện checkpoint trên Google Colab có 10.972 mẫu tự crawl từ Tiki (`7,17%` của 153.126 mẫu train), nhưng ảnh gốc của nguồn này không còn lưu trên đĩa cục bộ.

**Đối chiếu nguồn dữ liệu với đề tài 18 (danh sách bài tập lớn 2026).** Đề gợi ý ba nguồn: Shopping100k (101 nghìn sản phẩm), Shopee Product Dataset trên Kaggle (42 nghìn) và tự crawl khoảng 10 nghìn sản phẩm từ Tiki/Shopee. Dự án khác ở hai điểm: (1) không dùng Shopee Product Dataset (không có trong `data/`); vai trò catalog do Fashion Product Images (Myntra) đảm nhận, là bộ có sẵn nhãn loại, giới tính và màu cho từng sản phẩm mà toàn bộ cách xác định độ liên quan ở Mục 6 dựa vào; (2) dữ liệu Tiki tự crawl trước đây chỉ dùng cho huấn luyện (ảnh không còn trên đĩa), còn bộ tự crawl dùng để đánh giá là Crawl v2 lấy từ trang chính thức của 11 thương hiệu Việt Nam, cùng quy mô khoảng 10 nghìn ảnh. Shopping100k được dùng đúng như đề. Điểm khác về huấn luyện (số epoch, warmup, hàm mất mát) được đối chiếu ở Bảng 5.1.

### 2.2. Quy trình làm sạch, khử trùng và lọc phạm vi thời trang

Trên 44.424 dòng metadata gốc của Fashion Product Images (`data/fashion-dataset/styles.csv`), hệ thống thực thi pipeline kiểm định chất lượng ảnh (`src/data/image_quality.py`, `src/data/builder.py`) với các ngưỡng cố định trong `config.yaml`:

- **Thông số ảnh gốc thực đo (`reports/phase1/phase1a/quality_metrics.parquet`, 44.419 ảnh):** Chiều rộng trung vị 1.080 px (min 150, max 3.744), chiều cao trung vị 1.440 px (min 200, max 5.616), độ sắc nét `blur_score` (phương sai Laplacian) trung vị 110,16 (trung bình 236,11).
- **Quy tắc lọc chất lượng và khử trùng:**
  - `low_res`: cạnh ngắn `short_side < 224` px.
  - `blurry`: phương sai Laplacian `blur_score < 12.0`.
  - `banner`: phát hiện viền hoặc dải màu quảng cáo đơn sắc bao quanh ảnh.
  - `duplicate`: kiểm tra mã băm SHA-1 và pHash (khoảng cách Hamming $\le 1$) trong cùng nhóm thuộc tính `(articleType, gender, baseColour)` theo quy tắc **không gom cụm bắc cầu** (`dedup_transitive = false`). Lưu ý lịch sử: ở lần chạy đầu, lỗi gom cụm bắc cầu từng đẩy số bản ghi cách ly lên 14.414; sau khi sửa ở Pha 1b, hệ thống đã khôi phục 13.226 bản ghi về trạng thái `restored` trong `reports/quarantine_log.csv`.
  - `missing_image`: tệp ảnh không tồn tại trên đĩa.
- **Lọc phạm vi thời trang (`in_scope == True`):** Loại bỏ các nhóm ngoài thời trang (`Personal Care`, `Home`, `Sporting Goods` trừ phụ kiện thời trang hợp lệ `Wristbands`) và các mặt hàng phi thời trang (`Ipad`, `Free Gifts`, `Fragrance Gift Set`, `Key chain`, `Water Bottle`, `Perfume and Body Mist`).

Bảng 2.2. Kết quả lọc chất lượng ảnh và phạm vi thời trang trên catalog chính thức (44.424 bản ghi).

| Nhãn lọc (`filter_flag`) | Điều kiện áp dụng | Số lượng | Tỷ lệ (%) | Xử lý lưu trữ |
|---|---|---:|---:|---|
| `pass` (Đạt chuẩn ảnh) | Thỏa toàn bộ tiêu chuẩn | 40.891 | 92,05 | Giữ lại xét phạm vi `in_scope` |
| `blurry` (Ảnh mờ) | Laplacian var $< 12.0$ | 1.286 | 2,89 | Cách ly vào `data/_quarantine/` |
| `duplicate` (Trùng lặp) | pHash Hamming $\le 1$, không bắc cầu | 1.188 | 2,67 | Cách ly vào `data/_quarantine/` |
| `banner` (Ảnh quảng cáo) | Phát hiện viền/khung đơn sắc | 935 | 2,10 | Cách ly vào `data/_quarantine/` |
| `low_res` (Độ phân giải thấp) | `short_side < 224` px | 119 | 0,27 | Cách ly vào `data/_quarantine/` |
| `missing_image` (Thiếu ảnh) | Không có tệp trên đĩa | 5 | 0,01 | Ghi nhận lỗi trong catalog |
| **Tổng cộng metadata gốc** | **Toàn bộ `styles.csv`** | **44.424** | **100,00** | **3.528 ảnh lỗi đã cách ly** |

Giao giữa tập ảnh đạt chuẩn chất lượng (`pass`, 40.891 sản phẩm) và tập thuộc phạm vi thời trang (`in_scope == True`, 41.893 sản phẩm) tạo ra **38.644 sản phẩm thời trang sạch**, lưu trong `data/catalog/catalog_rebuild.parquet` (44.424 dòng $\times$ 35 cột, SHA-256: `aaec78681b80a39ebd6e07f70130ab600b0df1f13315354312741f930b9474ab`). Các trường nhãn tiếng Anh (`articleType`, `gender`, `baseColour`) được dịch chuẩn sang cả tiếng Việt có dấu và không dấu, bao phủ 102 danh mục sản phẩm và 47 màu sắc (`Apparel` 51,28%, `Accessories` 27,33%, `Footwear` 21,35%).

### 2.3. Phân chia tập dữ liệu chống rò rỉ (Zero-Leakage Split)

Do dự án tái sử dụng checkpoint `best_model.pt` đã huấn luyện trước đó (Luật 1), việc chia tập ngẫu nhiên lại từ đầu sẽ gây rò rỉ ảnh đã thấy khi train vào tập test. Vì vậy, hệ thống áp dụng chế độ phân chia kế thừa `inherit_checkpoint_train` theo sản phẩm (`seed = 42`), đối soát trực tiếp với danh sách 4.372 mẫu kiểm thử của checkpoint gốc (`data/checkpoints_siglip-vit/dense_captions_catalog.json`, trong đó có đúng 1.500 ID thuộc Myntra chưa từng xuất hiện trong tập train/val của checkpoint).

Bảng 2.3. Phân chia tập dữ liệu chống rò rỉ (`inherit_checkpoint_train`, seed 42).

| Tập dữ liệu | Tệp khóa danh sách | Tổng dòng gốc | Sạch `in_scope` | Tình trạng với checkpoint | Vai trò sử dụng |
|---|---|---:|---:|---|---|
| `train` | `catalog_rebuild.parquet` | 42.924 | 37.354 | Đã thấy khi train | Tham chiếu gallery đầy đủ (ước lượng lạc quan) |
| `val` | `eval/val_split.json` | 2.000 | 1.884 | Trích từ non-test (đã thấy) | So sánh tương đối và chọn cấu hình suy luận; 0 trùng với `test` |
| `test` | `eval/test_split.json` (khóa SHA-256) | 1.500 | 1.290 | **100% chưa từng thấy với vit-1**; với vit-2 chưa kiểm chứng (xem lưu ý dưới bảng) | **Official Test Gallery đánh giá chính thức** |

Tập `test` sạch ($N = 1.290$, mã băm tệp `eval/test_split.sha256`: `d61bd87b7ae495cbfe047c4852b9fec06d8479158f1664b5c0712388addad681`) phủ 80/102 `articleType`, trong đó có 39 danh mục thuộc nhóm đuôi dài (slot mỏng, dưới 5 mẫu/loại) và 22 danh mục không có mẫu trong test. Phân bố giới tính trên tập test gồm: Nam 558 (43,26%), Nữ 582 (45,12%), Unisex 103 (7,98%), Bé trai 27 (2,09%), Bé gái 20 (1,55%).

**Lưu ý với checkpoint vit-2:** việc đối soát ở trên dùng danh sách mẫu kiểm thử của checkpoint vit-1 (`data/checkpoints_siglip-vit/dense_captions_catalog.json`; tệp cùng tên trong `data/checkpoints_siglip-vit-2/` là bản chép giống hệt, không phải danh sách chia tập của lần huấn luyện vit-2). Checkpoint vit-2 được huấn luyện lại trên một tập gộp khác có ảnh Myntra, và kho mã không lưu danh sách chia tập của lần huấn luyện đó, nên chưa kiểm chứng được 1.290 sản phẩm của `test_gallery` có hoàn toàn nằm ngoài tập train của vit-2 hay không. Nếu có trùng, các số đo trên `test_gallery` với vit-2 sẽ lạc quan hơn thực tế; bộ Crawl v2 (ảnh thương hiệu Việt, không nằm trong ba nguồn của tập huấn luyện vit-2 là Shopping100k, Myntra và Tiki theo mô tả trong báo cáo bài tập lớn) là phép đo độc lập hơn về mặt này.

### 2.4. Dữ liệu Dense Captioning (Pha 2)

Tuân thủ Luật 5 và quy tắc D (`AGENTS.md`), hệ thống sử dụng `OpenGVLab/InternVL2-2B` (revision `e4f6747bd20f139e637642c6a058c6bd00b36919`, lượng tử hóa 8-bit `bitsandbytes` do giới hạn 4 GB VRAM) làm mô hình sinh dense caption chính, kết hợp mô hình bổ trợ tiếng Việt `5CD-AI/Vintern-1B-v3_5` (revision `b98f263eab246eb5269ade64edbdca8a887dc44d`, 8-bit), bộ trích xuất thuộc tính `metadata_extractor` và bộ làm sạch `rule_cleaner` theo chiến lược hợp nhất xác định `merge_v1`.

Trên thử nghiệm 200 ảnh pilot (`eval/pilot_200_summary.json`), Cấu hình A (`InternVL2-2B` thuần) đạt 0% vượt 128 token (trung vị 120 token, peak VRAM 2,80 GB, tốc độ 14,32 s/ảnh) nhưng bị lặp đề bài tiếng Việt (`metadata_match_all = 0,0%`); Cấu hình C (`Vintern-1B-v3_5` thuần, peak VRAM 1,03 GB, 18,48 s/ảnh) có văn phong tiếng Việt tự nhiên nhưng 100% vượt trần 128 token (trung vị 330, tối đa 402 token) và ảo giác thuộc tính ở ~15–20% mẫu duyệt thủ công. Cấu hình B (`merge_v1`) khắc phục cả hai nhược điểm: 0% vượt 128 token (trung vị 128), 0% lẫn chữ Hán, 100% khớp thuộc tính phân biệt (loại, giới, màu) ngay đầu câu. Các shard caption đã được sinh đầy đủ cho tập `val` (1.884 ảnh) và `test` (1.500 ảnh) tại `data/catalog/captions/`; 37.354 ảnh `train` chưa sinh lại caption do thời gian ước tính ~147 giờ trên GPU 4 GB.

---

## 3. Sơ đồ tổng thể hệ thống

Kiến trúc hệ thống được tách biệt thành ba luồng vận hành chính: pipeline xử lý ngoại tuyến (offline) để chuẩn bị dữ liệu và chỉ mục vector, pipeline phục vụ trực tuyến (online) cho hai luồng Text→Ảnh và Ảnh→Ảnh, và luồng tìm kiếm kết hợp đa phương thức CIR.

### 3.1. Pipeline offline (Dữ liệu → Caption → Embedding → FAISS)

```mermaid
flowchart LR
    A["1. Nguồn dữ liệu thô\nKaggle 44.424 / Shopping100k / Crawl VN"] --> B["2. Lọc chất lượng & Khử trùng\nshort_side>=224, blur>=12, pHash<=1, banner"]
    B --> Q["Cách ly (Luật 2)\ndata/_quarantine/ + quarantine_log.csv"]
    B --> C["3. Catalog & Chia Split (Seed 42)\n38.644 sạch in_scope\nTrain 37.354 | Val 1.884 | Test 1.290"]
    C --> D["4. Dense Captioning (Luật 5)\nInternVL2-2B (8-bit) + Vintern + merge_v1\nChuẩn hóa <= 128 token (val + test)"]
    C --> E["5. SigLIP ViT-SO400M (Đóng băng)\nSigLIPPreprocessor 224x224 BILINEAR\nParity >= 0.999 -> Vector 1152-d L2"]
    D -.-> E
    E --> F["6. Chỉ mục FAISS HNSW\nIndexHNSWFlat (M=32, efC=200, efS=128)\ntest (1.290) & ref (38.646) + manifest.json"]
```

![Hình 3.1. Pipeline offline của hệ thống tra cứu sản phẩm](figures/fig01_pipeline_offline.png)

Hình 3.1. Sơ đồ pipeline offline từ nguồn dữ liệu thô đến chỉ mục FAISS HNSW và tệp manifest bảo vệ Hash Guard.

Chú thích các khối trong Hình 3.1:
- **Khối 1 (Nguồn dữ liệu thô):** Tiếp nhận metadata và ảnh sản phẩm từ Kaggle Fashion (44.424 bản ghi), lưu trữ Shopping100k (100.586 ảnh) và tập tự crawl ngoài miền Việt Nam (94 bản ghi).
- **Khối 2 (Lọc chất lượng & Khử trùng):** Loại ảnh độ phân giải thấp, mờ, chứa banner quảng cáo và ảnh trùng lặp theo pHash không bắc cầu; mọi ảnh lỗi (3.528 ảnh) chuyển sang kho cách ly `data/_quarantine/` và ghi log.
- **Khối 3 (Catalog & Chia Split):** Lọc phạm vi thời trang (38.644 sản phẩm sạch), chuẩn hóa nhãn tiếng Việt có/không dấu và khóa phân chia `train/val/test` theo chế độ `inherit_checkpoint_train` không rò rỉ.
- **Khối 4 (Dense Captioning):** Sinh mô tả chi tiết tiếng Việt cho tập `val` và `test` bằng `InternVL2-2B` kết hợp `Vintern-1B-v3_5` qua thuật toán `merge_v1`, cắt tỉa nghiêm ngặt $\le 128$ token SigLIP.
- **Khối 5 (SigLIP ViT-SO400M):** Trích xuất vector đặc trưng ảnh 1152 chiều chuẩn hóa $L_2$ bằng checkpoint đóng băng `best_model.pt` sau khi vượt qua kiểm định Parity Check ($\min \cos = 0,99978 \ge 0,999$ trên 200 ảnh với checkpoint vit-2, `reports/best_config_eval/parity_ann_vit2.json`; vit-1: 0,99966).
- **Khối 6 (Chỉ mục FAISS HNSW):** Đóng gói đồ thị `IndexHNSWFlat` ($M = 32$, `efConstruction = 200`, `efSearch = 128`, metric Inner Product), ánh xạ `id_map.json` và tệp `manifest.json` chứa SHA-256 checkpoint, SHA-256 catalog và seed.

### 3.2. Pipeline online (Truy vấn Text→Ảnh và Ảnh→Ảnh)

```mermaid
flowchart LR
    subgraph L1["Luồng 1: Text -> Ảnh"]
        T1["Truy vấn tiếng Việt\n(Có dấu / Không dấu)"] --> T2["Khôi phục dấu &\nParser v2.1 (Loại, Giới, Màu)"]
        T1 --> T3["SigLIP Text Encoder\nmax_length=128 -> 1152-d L2"]
        T3 --> T4["FAISS HNSW Search\nefSearch=128, pool=100"]
        T4 --> T5["Tái xếp hạng Hybrid (cfg_v5_09)\nScore = cos + gamma*(mf+tier)\n-> Top-10"]
        T2 --> T5
    end
    subgraph L2["Luồng 2: Ảnh -> Ảnh"]
        I1["Ảnh Upload trên RAM\nJPG/PNG/WebP <= 10MB"] --> I2["SigLIPPreprocessor\nResize 224x224 BILINEAR"]
        I2 --> I3["SigLIP Vision Encoder\nViT-SO400M -> 1152-d L2"]
        I3 --> I4["FAISS HNSW Cosine Search\nmodel_only -> Top-10"]
    end
```

![Hình 3.2. Pipeline online cho hai luồng Text→Ảnh và Ảnh→Ảnh](figures/fig02_pipeline_online.png)

Hình 3.2. Sơ đồ pipeline online phục vụ truy vấn thời gian thực trên giao diện Streamlit cho Luồng 1 (Text→Ảnh) và Luồng 2 (Ảnh→Ảnh).

Chú thích các khối trong Hình 3.2:
- **Nhánh Text→Ảnh:** Câu truy vấn tiếng Việt đi đồng thời qua hai nhánh: (1) bộ khôi phục dấu và `VietnameseQueryParser` (`parser_v2.1`) trích xuất ba slot thuộc tính (loại sản phẩm, giới tính, màu sắc), và (2) `SigLIPPreprocessor` + SigLIP Text Encoder tạo vector 1152 chiều truy vấn `FAISS HNSW` lấy tập ứng viên (`candidate_pool = 100` hoặc `200`). Bộ tái xếp hạng cộng điểm thưởng mềm (`tier_soft` trong `cfg_v5_09` hoặc 3 tầng chặn sai lĩnh vực trong `cfg_v5_10`) để trả về Top-10.
- **Nhánh Ảnh→Ảnh:** Ảnh người dùng tải lên được kiểm định định dạng, kích thước (10×10 đến 8.000×8.000 px, $\le 10$ MB) và giải mã sang RGB hoàn toàn trên RAM (tuyệt đối không ghi ra đĩa), tiền xử lý qua `SigLIPPreprocessor`, mã hóa bằng SigLIP Vision Encoder và truy vấn trực tiếp cosine similarity trên `FAISS HNSW` để trả về Top-10.

### 3.3. Luồng CIR (Composed Image Retrieval)

```mermaid
flowchart LR
    C1["Luồng 3: Ảnh Catalog\nproduct_id -> Vector 1152-d sẵn"] --> V1["ref_img_emb (1152-d L2)"]
    C2["Luồng 4: Ảnh Upload (RAM)\nSigLIPPreprocessor -> Vision Encoder"] --> V1
    M1["Văn bản chỉnh sửa (Modifier)\nVD: 'nhưng đổi sang màu đỏ'"] --> V2["SigLIP Text Encoder\nmod_txt_emb (1152-d L2)"]
    M1 --> P1["Parser v2.1 (Modifier)\nTrích màu / giới mục tiêu"]
    V1 --> CB["UpgradedAttentionCIRCombiner\nCross-Attention 8 heads + Gate alpha\n+ Residual -> cir_emb (1152-d L2)"]
    V2 --> CB
    CB --> R1["FAISS HNSW + C3 Attribute Bonus\ncir_v1_05 (gamma=1.0, tier_soft)\n-> Top-10 sản phẩm biến thể"]
    P1 --> R1
```

![Hình 3.3. Sơ đồ luồng CIR cho cả ảnh catalog và ảnh tải lên](figures/fig03_pipeline_cir.png)

Hình 3.3. Sơ đồ luồng Composed Image Retrieval (CIR) hòa trộn đặc trưng ảnh tham chiếu và văn bản chỉnh sửa tiếng Việt.

Chú thích các khối trong Hình 3.3:
- **Nguồn ảnh tham chiếu:** Hỗ trợ hai chế độ: Luồng 3 (CIR Catalog) lấy trực tiếp vector 1152 chiều đã tính sẵn trong `image_embeddings.npy` (không tốn chi phí Vision Encoder), và Luồng 4 (CIR Upload) giải mã ảnh tải lên trên RAM rồi đi qua `SigLIPPreprocessor` và SigLIP Vision Encoder.
- **Nhánh văn bản chỉnh sửa (Modifier):** Câu modifier tiếng Việt đi qua SigLIP Text Encoder để tạo `mod_txt_emb`, đồng thời đi qua `parser_v2.1` để trích thuộc tính đích (màu sắc hoặc giới tính) phục vụ cơ chế thưởng C3.
- **Bộ kết hợp `UpgradedAttentionCIRCombiner`:** Chiếu hai vector ảnh và văn bản từ 1152 chiều về 1024 chiều, thực hiện Multi-head Cross-Attention (8 heads), qua tầng Fusion MLP và cổng Sigmoid $\alpha$ kết hợp đường cộng tắt (residual connection) trước khi chuẩn hóa LayerNorm và $L_2$.
- **Truy vấn và tái xếp hạng C3:** Vector hòa trộn `cir_emb` truy vấn `FAISS HNSW`, sau đó áp dụng điểm thưởng mềm C3 (`cir_v1_05`, $\gamma = 1.0$) cho các sản phẩm khớp thuộc tính chỉnh sửa để trả về Top-10 biến thể.

---

## 4. Đặc tả chi tiết từng pipeline

### 4.1. Pipeline Text→Ảnh (Luồng 1)

#### 4.1.1. Đầu vào (Input)
- **Định dạng:** Chuỗi văn bản Unicode UTF-8 tiếng Việt tự nhiên (hỗ trợ cả có dấu đầy đủ và không dấu), kèm tham số cấu hình (`config_id`: `cfg_v5_11` mặc định trên giao diện, `cfg_v5_09` là cấu hình báo số chính thức, ngoài ra `cfg_v5_10`, `cfg_v5_01` hoặc `model_only`; `top_k = 10`; `gallery`: `test_gallery` hoặc `reference_gallery`).
- **Ví dụ thực tế:** `"áo sơ mi công sở nam màu xanh dương"` (có dấu), `"ao so mi nam mau xanh"` (không dấu), `"giày thể thao chạy bộ nam màu đen"`, `"dam da hoi nu mau do sang trong"`.

#### 4.1.2. Yêu cầu và ràng buộc
- **Chỉ tiêu hiệu năng:** Recall@10 $\ge 0.85$, Text→Image mAP $\ge 0.75$, độ trễ p95 $< 200$ ms/truy vấn trên `test_gallery` ($N = 1.290$).
- **Ràng buộc tiền xử lý văn bản (Luật 4):** Tokenizer của `google/siglip-so400m-patch14-224` với `max_length = 128`, `padding = "max_length"`, `truncation = True` (đã mở rộng `position_embeddings` của mô hình từ 16 token của bản gốc lên 128 token).
- **Ràng buộc ngôn ngữ tiếng Việt:** Xử lý ổn định cả truy vấn có dấu và không dấu thông qua chuẩn hóa bỏ dấu nội bộ, khôi phục dấu theo từ điển (`restore_diacritics_for_query`), và đối chiếu lexicon/thương hiệu (`src/brands_v2.json`, SHA-256 `c5283096...`).
- **Ghi chú về BM25 và RRF:** Trong `config.yaml` mục `inference` (gắn cờ `legacy: true`) và tài liệu cũ `docs/PROJECT.md` có khai báo BM25 + Reciprocal Rank Fusion ($k = 60$). Tuy nhiên, ở quá trình chọn cấu hình có kiểm chứng tại Pha 5b (`reports/phase5b/step3_selection_report.md`), cấu hình dùng BM25 (`cfg_19`) hòa thống kê với cấu hình không dùng BM25 (`cfg_13`, 95% CI chứa 0) nên bị loại theo quy tắc ưu tiên đơn giản (`simplicity_order`). Hệ thống đóng băng chính thức (`cfg_v5_09`) sử dụng SigLIP Dense Vector + FAISS HNSW + Parser v2.1 + `tier_soft` bonus (không chạy BM25/RRF trong runtime mặc định).

#### 4.1.3. Các bước xử lý chi tiết

Bảng 4.1. Đặc tả từng bước trong pipeline Text→Ảnh (cấu hình chính thức `cfg_v5_09` và mở rộng `cfg_v5_10`).

| Bước | Việc làm | Thuật toán / Kỹ thuật | Công cụ (Phiên bản) | Input | Output |
|---:|---|---|---|---|---|
| 1 | Chuẩn hóa & khôi phục dấu | Trim khoảng trắng, khôi phục dấu dựa trên từ điển miền thời trang | Python `3.12.0`, `src/serve/query_rewriter.py` | Chuỗi truy vấn thô (có/không dấu) | Chuỗi truy vấn chuẩn hóa |
| 2 | Phân tích cú pháp thuộc tính | Đối khớp từ điển `lexicon` + thương hiệu (`brands_v2.json`) trích `articleType`, `gender`, `baseColour` | `parser_v2.1` (`src/serve/parser.py`, `parser_v2_conf.py`) | Chuỗi truy vấn | Dict `parsed_query` kèm độ tin cậy slot |
| 3 | Tiền xử lý & Mã hóa văn bản | SigLIP Tokenizer (`max_length=128`, `padding="max_length"`) + SigLIP Text Tower (FP16 GPU) + L2-norm | `transformers 4.46.3`, `torch 2.6.0+cu124`, `best_model.pt` | Chuỗi truy vấn | Vector `q_vec` shape `(1, 1152)` float32 |
| 4 | Tìm kiếm ứng viên gần nhất | Đồ thị HNSW (`IndexHNSWFlat`, $M=32$, `efSearch=128`, Inner Product) lấy `candidate_pool` | `faiss-cpu 1.15.1` (`src/index/faiss_index.py`) | Vector `q_vec` `(1, 1152)` | Danh sách `candidate_pool` (100 hoặc 200) ứng viên + `cosine_score` |
| 5 | Tái xếp hạng Hybrid | Cộng điểm thưởng mềm `tier_soft` ($\gamma=1.0$, `+0.5` nếu khớp 100% slot, chính sách giới `hybrid`); tùy chọn 3 tầng lọc lĩnh vực (`cfg_v5_10`) | `numpy 2.5.3`, `app/engine_service.py`, `src/serve/taxonomy.py` | Tập ứng viên + `parsed_query` + `id_map.json` | Danh sách sắp giảm dần theo `final_score` |
| 6 | Định dạng & Hiển thị | Cắt Top-10, ánh xạ đường dẫn ảnh, điểm cosine, điểm bonus và nhãn thuộc tính | `streamlit 1.65.0`, `app/tabs/text_to_image.py` | Danh sách đã xếp hạng | Lưới Top-10 thẻ sản phẩm + thời gian suy luận |

Công thức tính điểm tái xếp hạng trong cấu hình chiến thắng `cfg_v5_09` ($\gamma = 1.0$) và cấu hình an toàn `cfg_v5_01` ($\gamma = 1.5$) tại `app/engine_service.py`:

$$S_{\text{final}}(q, d) = \cos(\mathbf{v}_q, \mathbf{v}_d) + \gamma \cdot \left(m_f(q, d) + \mathbb{I}[m_f(q, d) \ge 0.999] \cdot 0.5\right)$$

trong đó $m_f(q, d) \in [0, 1]$ là tỷ lệ khớp mềm giữa các thuộc tính trích xuất từ truy vấn $q$ và metadata sản phẩm $d$ theo chính sách giới tính `hybrid` (cho phép `Unisex` khớp các danh mục không nghiêm ngặt giới tính).

#### 4.1.4. Đầu ra (Output) và thời gian xử lý
- **Định dạng đầu ra:** Danh sách Top-10 đối tượng JSON/Dict hiển thị dạng lưới thẻ sản phẩm, mỗi mục gồm: `item_id`, tiêu đề tiếng Việt/Anh, đường dẫn ảnh, `cosine_score`, `attribute_bonus`, `final_score`, nhóm danh mục (`articleType`, `gender`, `baseColour`), cùng badge hiển thị các slot parser đã nhận diện.
- **Thời gian xử lý thực đo (`test_gallery`, $N=1.290$, GPU RTX 2050):** Trung vị p50 = `27,75 ms`, p95 = **`36,46 ms`**, p99 = `47,66 ms` (`cfg_v5_09`), đạt xa ngưỡng SLA $< 200$ ms.

---

### 4.2. Pipeline Ảnh→Ảnh (Luồng 2)

#### 4.2.1. Đầu vào (Input)
- **Định dạng:** Tệp ảnh sản phẩm do người dùng tải lên qua giao diện web dưới dạng luồng byte trong RAM (`bytes` / `BytesIO`), định dạng `.jpg`, `.jpeg`, `.png` hoặc `.webp`, dung lượng tối đa 10 MB, kích thước từ $10 \times 10$ px đến $8.000 \times 8.000$ px.
- **Ví dụ thực tế:** Ảnh chụp áo sơ mi nam (`15970.jpg`), giày thể thao (`1855.jpg`), áo thun (`7990.jpg`) hoặc ảnh chụp sản phẩm thời trang ngoài đời thực từ bộ `external_test`.

#### 4.2.2. Yêu cầu và ràng buộc
- **Chỉ tiêu hiệu năng:** Độ trễ p95 $< 200$ ms/truy vấn; bắt buộc vượt qua Sanity Check tự truy xuất (Self-Retrieval): ảnh thuộc gallery phải trả về chính nó ở Rank 1 với độ tương đồng cosine $\ge 0.9999$.
- **Ràng buộc tiền xử lý ảnh (Luật 4):** Chuyển đổi sang không gian màu RGB, đưa trực tiếp ảnh PIL RGB vào `SiglipProcessor` (tích hợp chuẩn hóa `Resize((224, 224), BILINEAR)` và chuẩn hóa pixel về $[-1, 1]$). Lưu ý kỹ thuật phát hiện ở Pha 3: không gọi thêm `torchvision.transforms.Resize` trước `SiglipProcessor` vì nội suy hai lần làm giảm cosine xuống 0,90–0,97; đưa trực tiếp vào `SiglipProcessor` giúp 200/200 ảnh mẫu đạt Parity Cosine $\ge 0,99978$ với checkpoint vit-2 (vit-1: $\ge 0,99966$).
- **Ràng buộc bảo mật tải lên:** Toàn bộ kiểm định định dạng, `Image.verify()` và chuyển RGB diễn ra trong RAM, không ghi tệp người dùng xuống ổ đĩa.

#### 4.2.3. Các bước xử lý chi tiết

Bảng 4.2. Đặc tả từng bước trong pipeline Ảnh→Ảnh (Luồng 2).

| Bước | Việc làm | Thuật toán / Kỹ thuật | Công cụ (Phiên bản) | Input | Output |
|---:|---|---|---|---|---|
| 1 | Kiểm định ảnh trên RAM | Kiểm tra đuôi tệp, dung lượng $\le 10$ MB, giải mã `Image.verify()`, ép hệ màu RGB, kiểm tra kích thước | `pillow 10.2.0`, `app/engine_service.py` | Luồng byte ảnh upload | Đối tượng `PIL.Image` (RGB) trên RAM |
| 2 | Tiền xử lý ảnh thống nhất | `SiglipProcessor`: Resize $224 \times 224$ nội suy `BILINEAR`, chuẩn hóa giá trị pixel, ép kiểu FP16 trên CUDA | `transformers 4.46.3`, `src/preprocess/pipeline.py` | `PIL.Image` (RGB) | Tensor `pixel_values` shape `(1, 3, 224, 224)` float16 |
| 3 | Mã hóa thị giác (Vision) | Forward qua `SigLIP ViT-SO400M` Vision Tower (`best_model.pt`), chuẩn hóa $L_2$ | `torch 2.6.0+cu124`, `src/model/siglip_model.py` | Tensor `pixel_values` | Vector `q_vec` shape `(1, 1152)` float32 |
| 4 | Truy vấn tương đồng vector | Tìm kiếm xấp xỉ gần nhất trên đồ thị `IndexHNSWFlat` ($M=32$, `efSearch=128`, Inner Product) chế độ `model_only` | `faiss-cpu 1.15.1`, `src/index/faiss_index.py` | Vector `q_vec` `(1, 1152)` | Top-10 chỉ số sản phẩm + điểm `cosine_score` |
| 5 | Trả kết quả giao diện | Ánh xạ `id_map.json` lấy metadata, ảnh minh họa và thông số độ trễ | `streamlit 1.65.0`, `app/tabs/image_to_image.py` | Top-10 chỉ số và điểm | Lưới Top-10 sản phẩm tương đồng + thời gian xử lý |

#### 4.2.4. Đầu ra (Output) và thời gian xử lý
- **Định dạng đầu ra:** Top-10 sản phẩm tương đồng về mặt thị giác kèm điểm `cosine_score` (trong khoảng $[-1, 1]$), mã sản phẩm và thuộc tính catalog. Trên smoke test Pha 6, cả 3 ảnh mẫu thuộc gallery (`15970.jpg`, `1855.jpg`, `7990.jpg`) đều tự truy xuất đúng Rank 1 với `cosine_score = 1.0000`.
- **Thời gian xử lý thực đo (`test_gallery`, $N=1.290$, GPU RTX 2050):**
  - Đường RAM PIL (ảnh đã nạp vào bộ nhớ): p50 = `85,72 ms`, p95 = **`119,26 ms`**, p99 = `133,84 ms` (Đạt chắc chắn).
  - Đường Disk JPEG (gồm cả đọc đĩa và giải mã JPEG): p50 = `102,56 ms`, p95 = **`155,74 ms`**, p99 = `190,74 ms` (Đạt chắc chắn).

---

### 4.3. Pipeline Composed Image Retrieval — CIR (Luồng 3 & Luồng 4)

#### 4.3.1. Đầu vào (Input)
- **Định dạng:** Cặp đầu vào gồm (a) **Ảnh tham chiếu** — là `product_id` có sẵn trong catalog (Luồng 3: CIR Catalog) hoặc tệp ảnh tải lên trên RAM định dạng JPG/PNG/WebP $\le 10$ MB (Luồng 4: CIR Upload) — và (b) **Văn bản chỉnh sửa (Modifier)** bằng tiếng Việt có dấu hoặc không dấu.
- **Ví dụ thực tế:** Ảnh sản phẩm `#15970` (áo sơ mi nam) + `"nhưng màu vàng tươi rực rỡ"`; ảnh `#1855` + `"thay bằng màu tím lavender"`; ảnh `#7990` + `"kiểu áo thun cho nữ màu hồng phấn"`; hoặc truy vấn không dấu `"doi sang mau den"`, `"mau danh cho nu"`.

#### 4.3.2. Yêu cầu và ràng buộc
- **Chỉ tiêu hiệu năng:** Độ trễ p95 $< 200$ ms/truy vấn cho cả CIR Catalog và CIR Upload. Về độ chính xác, đề cương không đặt ngưỡng tách biệt cho CIR; nếu áp ngưỡng chung Recall@10 $\ge 0.85$ thì hệ thống ghi nhận trung thực là **Chưa đạt** (xem Mục 6.3) và hiển thị cảnh báo chức năng thử nghiệm cố định trên giao diện Streamlit.
- **Ràng buộc tiền xử lý (Luật 4):** Ảnh tải lên dùng `SigLIPPreprocessor` ($224 \times 224$ BILINEAR); câu modifier dùng SigLIP Tokenizer (`max_length = 128`, `padding = "max_length"`).
- **Ràng buộc mô hình (Luật 1 & Giới hạn F.2):** Không được huấn luyện lại `UpgradedAttentionCIRCombiner`. Mọi cải tiến tiếng Việt được thực hiện ở tầng suy luận (`cir_v1_05` với C3 attribute bonus và bản mở rộng `cir_v1_06` với lọc 3 tầng lĩnh vực).

#### 4.3.3. Các bước xử lý chi tiết

Bảng 4.3. Đặc tả từng bước trong pipeline CIR (Luồng 3: CIR Catalog và Luồng 4: CIR Upload, cấu hình `cir_v1_05`).

| Bước | Việc làm | Thuật toán / Kỹ thuật | Công cụ (Phiên bản) | Input | Output |
|---:|---|---|---|---|---|
| 1 | Lấy vector ảnh tham chiếu | Luồng 3: tra bảng `image_embeddings.npy` theo `item_id_to_idx`; Luồng 4: kiểm định RAM + `SigLIPPreprocessor` + Vision Tower | `pillow 10.2.0`, `torch 2.6.0+cu124`, `numpy 2.5.3` | `product_id` hoặc ảnh upload (bytes) | Tensor `ref_img_emb` `(1, 1152)` float16 |
| 2 | Mã hóa & phân tích Modifier | Nhánh vector: `SigLIPPreprocessor` + Text Tower; nhánh thuộc tính: khôi phục dấu + `parser_v2.1` trích màu/giới đích | `transformers 4.46.3`, `src/serve/parser.py`, `src/serve/cir_enhancer.py` | Chuỗi `modifier_text` tiếng Việt | `mod_txt_emb` `(1, 1152)` và `parsed_mod` |
| 3 | Hòa trộn đa phương thức | `UpgradedAttentionCIRCombiner`: chiếu 1024-d, Multi-head Cross-Attention (8 heads), Fusion MLP, cổng Sigmoid $\alpha$, residual + LayerNorm + L2-norm | `torch 2.6.0+cu124`, `src/model/siglip_model.py` | `ref_img_emb` và `mod_txt_emb` | Vector hòa trộn `cir_emb` `(1, 1152)` float32 |
| 4 | Truy vấn ứng viên FAISS | Tìm `candidate_pool` (100 hoặc 200) ứng viên gần `cir_emb` trên `IndexHNSWFlat` ($M=32$, `efSearch=128`) | `faiss-cpu 1.15.1`, `src/index/faiss_index.py` | Vector `cir_emb` `(1, 1152)` | Tập ứng viên + `cosine_score` |
| 5 | Tái xếp hạng C3 Attribute Bonus | Cộng điểm thưởng mềm `tier_soft` ($\gamma=1.0$) cho ứng viên khớp thuộc tính đích từ `parsed_mod` (chính sách `hybrid`); tùy chọn chặn sai lĩnh vực (`cir_v1_06`) | `app/engine_service.py`, `src/serve/cir_enhancer.py` | Tập ứng viên + `parsed_mod` | Top-10 sản phẩm biến thể sắp theo `final_score` |
| 6 | Hiển thị kèm cảnh báo | Trình bày Top-10 biến thể, điểm cosine, bonus C3 và khung cảnh báo chức năng CIR thử nghiệm | `streamlit 1.65.0`, `app/tabs/cir_catalog.py`, `cir_upload.py` | Danh sách Top-10 | Giao diện kết quả Top-10 + thời gian xử lý |

Cơ chế hòa trộn trong `UpgradedAttentionCIRCombiner` (`src/model/siglip_model.py`, dòng 131–153) được biểu diễn như sau:

$$\mathbf{z}_{\text{out}} = \text{L2Norm}\Big(\text{LayerNorm}\big(\text{MLP}_{\text{fusion}}(\text{Norm}(\mathbf{p}_{\text{img}} + \text{CrossAttn}(\mathbf{p}_{\text{img}}, \mathbf{p}_{\text{txt}}))) + \alpha \hat{\mathbf{e}}_{\text{txt}} + (1 - \alpha)\hat{\mathbf{e}}_{\text{img}}\big)\Big)$$

trong đó $\hat{\mathbf{e}}_{\text{img}}, \hat{\mathbf{e}}_{\text{txt}} \in \mathbb{R}^{1152}$ là các vector đã chuẩn hóa $L_2$, $\mathbf{p}_{\text{img}}, \mathbf{p}_{\text{txt}} \in \mathbb{R}^{1024}$ là đặc trưng sau lớp chiếu tuyến tính + GELU, và $\alpha = \sigma(\text{MLP}_{\text{gate}}([\mathbf{p}_{\text{img}}; \mathbf{p}_{\text{txt}}])) \in (0, 1)$ là trọng số cổng điều tiết.

#### 4.3.4. Đầu ra (Output) và thời gian xử lý
- **Định dạng đầu ra:** Top-10 sản phẩm biến thể kèm điểm tổng hợp (`final_score`), điểm cosine từ combiner (`cosine_score`), điểm thưởng C3 (`attribute_bonus`), các thuộc tính modifier đã trích xuất và cảnh báo trạng thái thử nghiệm.
- **Thời gian xử lý thực đo (`test_gallery`, $N=1.290$, GPU RTX 2050, cấu hình `cir_v1_05`):**
  - **Luồng 3 (CIR Catalog):** p50 = `32,07 ms`, p95 = **`39,33 ms`**, p99 = `51,43 ms` (Đạt chắc chắn).
  - **Luồng 4 (CIR Upload — RAM PIL):** p50 = `114,46 ms`, p95 = **`152,85 ms`**, p99 = `170,07 ms` (Đạt chắc chắn).
  - **Luồng 4 (CIR Upload — Disk JPEG):** p50 = `143,49 ms`, p95 = **`191,64 ms`**, p99 = `229,53 ms` (Đạt có điều kiện: p95 sát ngưỡng, p99 vượt 200 ms).

---

## 5. Huấn luyện và cấu hình mô hình

### 5.1. Đối chiếu cấu hình huấn luyện giữa đề cương và mã nguồn thực tế

Theo Luật 1 (`.agents/AGENTS.md`), toàn bộ giai đoạn xây dựng lại hệ thống trong `Hoc_sau_ver4` **không chạy lại huấn luyện** mà sử dụng nguyên trạng tệp trọng số `data/checkpoints_siglip-vit-2/best_model.pt`. Tuy nhiên, để đảm bảo tính minh bạch khoa học, Bảng 5.1 đối chiếu chi tiết giữa cấu hình dự kiến trong đề cương (`docs/context.md`), mã nguồn huấn luyện lưu trong kho (`notebooks/siglip_vietnamese_ecommerce_colab_ver2.ipynb`) và đặc tính thực tế đo được từ tệp checkpoint `best_model.pt`.

Bảng 5.1. Đối chiếu cấu hình huấn luyện giữa đề cương, notebook Colab và checkpoint thực tế.

| Tham số huấn luyện | Đề cương (`docs/context.md`) | Notebook Colab (`colab_ver2.ipynb`, lần huấn luyện vit-1) | Thực tế checkpoint `best_model.pt` |
|---|---|---|---|
| Mô hình Backbone | SigLIP ViT-SO400M | Cell 32 ghi `siglip-base-patch16-256-multilingual` | `google/siglip-so400m-patch14-224` (1152-d, 908 keys) |
| Hàm mất mát (Loss) | NT-Xent hoặc Sigmoid contrastive loss | `EnhancedECommerceLoss` (SigLIP Sigmoid + 3-Tier FN Masking + Triplet margin 0,25, weight 0,5) | Đã huấn luyện Text–Image; nhánh CIR Combiner chưa được cập nhật |
| Batch size | 256 | 256 trên A100 ($\ge 35$ GB VRAM), 128 nếu VRAM nhỏ hơn; Eval = 128 | Tương thích huấn luyện trên Colab A100 |
| Optimizer | AdamW, `lr = 1e-4` | Fused `AdamW`, `lr = 1e-4`, `weight_decay = 1e-2` (Cell 52: `2.5e-2`) | Không lưu trạng thái optimizer trong `state_dict` |
| Scheduler & Warmup | Linear warmup 1.000 steps | `get_cosine_schedule_with_warmup`, `WARMUP_STEPS = 800` | [CẦN BỔ SUNG: log scheduler của nhánh SO400M] |
| Số epoch | 10 epochs | `MAX_EPOCHS = 100`, `EarlyStopping` (Cell 28 ghi 3, Cell 29 code `patience = 5`); log Cell 33–34 resume từ Epoch 25 | **[CẦN BỔ SUNG: số epoch thực tế của `best_model.pt` SO400M]** |

### 5.2. Các phát hiện quan trọng khi kiểm định checkpoint và notebook

Quá trình kiểm tra trực tiếp mã nguồn notebook và trọng số `best_model.pt` ghi nhận bốn điểm khác biệt quan trọng cần nêu trung thực:

1. **Khác biệt backbone giữa notebook Colab hiện lưu và checkpoint `best_model.pt`:** Trong `notebooks/siglip_vietnamese_ecommerce_colab_ver2.ipynb` (Cell 32–33), bản chạy gần nhất trên Google Colab A100-40GB (BFloat16 + TF32, 161.870 ảnh gồm 153.126 train, 4.372 val, 4.372 test) sử dụng `google/siglip-base-patch16-256-multilingual` (độ phân giải 256, 768 chiều) và ghi nhận resume từ `last_model.pt` ở **Epoch 25**. Trong khi đó, tệp `data/checkpoints_siglip-vit-2/best_model.pt` (3,39 GB, 3.549.699.293 byte) sử dụng chính thức trong đồ án này là kiến trúc `google/siglip-so400m-patch14-224` (độ phân giải 224, vector 1152 chiều, mở rộng `position_embeddings` lên 128 token) đúng theo yêu cầu của `docs/context.md`. Vì tệp `best_model.pt` chỉ lưu thuần `state_dict` (không lưu metadata số epoch), **số epoch thực tế lúc lưu checkpoint SO400M hiện chưa có log đối chứng trong kho** (`[CẦN BỔ SUNG]`).
2. **Trạng thái chưa được huấn luyện của `UpgradedAttentionCIRCombiner`:** Kiểm tra mã vòng lặp huấn luyện trong `notebooks/siglip_vietnamese_ecommerce_colab_ver2.ipynb` (Cell 27 dòng 2255–2276 và Cell 32 dòng 2809) cho thấy quá trình huấn luyện chỉ sử dụng `OptimizedTextToImageDataset` và gọi `model(pixel_values, input_ids, attention_mask)` mà không đi qua nhánh `cir_combiner`. Kiểm tra trực tiếp trọng số trong `best_model.pt` (`reports/phase5c/step5c_cir_report.md`, Mục 3.2) xác nhận `norm_att.weight = 1.000000` (độ lệch chuẩn `0.000000`), `norm_final.weight = 1.000000`, các bias bằng `0.000000`, và cổng `gate` luôn xuất $\alpha \approx 0.5062$. Do đó, nhánh `cir_combiner` thuần hoạt động chủ yếu nhờ đường cộng tắt (residual connection) giữa vector ảnh và vector text đã được SigLIP tinh chỉnh.
3. **Lịch sử caption khi huấn luyện checkpoint:** Theo `AGENTS.md` (Phần F.1) và Cell 0 của notebook Colab, checkpoint vit-1 được huấn luyện với đa mô tả (multi-caption sampling) sinh từ `5CD-AI/Vintern-1B-v3_5` trên tổng 161.870 ảnh (65,77% Shopping100k, 27,06% Myntra, 7,17% Tiki). Checkpoint vit-2 đang dùng được huấn luyện lại trên một tập gộp khác (`config.yaml` ghi `merged_dataset`, Colab A100); nhật ký huấn luyện và danh sách chia tập của lần này không lưu trong kho mã, nên các thông tin về tập train ở mục này là của vit-1. Trong giai đoạn xây dựng lại hiện tại, hệ thống sử dụng `InternVL2-2B` làm mô hình sinh dense caption chính theo đề cương nhưng không huấn luyện lại trọng số SigLIP.
4. **Cơ chế chống học vẹt trong mã huấn luyện gốc:** Notebook huấn luyện tích hợp `AntiOverfitMegaClusterBatchSampler` ($k = 4$ biến thể/nhóm/epoch, tối đa 2 mẫu cùng `semantic_cluster_id`/batch) và `3-Tier False-Negative Masking` (che các cặp cùng nhóm nhãn, cùng chuỗi chuẩn hóa hoặc $\cos(\text{txt}_i, \text{txt}_j) > 0.95$) nhằm giảm hiện tượng phạt nhầm mẫu dương tính giả trong mini-batch lớn ($B = 256$).

---

## 6. Thực nghiệm và kết luận về độ chính xác

### 6.1. Kết quả Text→Ảnh (T2I) trên các bộ đánh giá

#### 6.1.1. Định nghĩa độ liên quan (Relevance / Ground Truth)
Trong toàn bộ quá trình đánh giá Text→Ảnh (`src/eval/metrics.py`, `eval/gender_gt_policy.json`), một sản phẩm $d$ trong gallery được coi là liên quan (relevant) với câu truy vấn $q$ khi thỏa đồng thời các thuộc tính mục tiêu của $q$ (`articleType`, `baseColour`, `gender`) theo ba chính sách giới tính:
- **`strict`:** `gender` của sản phẩm phải trùng khớp tuyệt đối với nhãn giới tính mục tiêu.
- **`relaxed`:** Cho phép sản phẩm gắn nhãn `Unisex` khớp với mọi truy vấn `Men` hoặc `Women`.
- **`hybrid` (chính thức):** Giữ khớp tuyệt đối ở các danh mục đặc thù giới tính (như váy đầm, áo ngực, giày cao gót) và cho phép `Unisex` khớp ở các danh mục trung tính (như áo thun, balo, đồng hồ, kính mắt).
- **Ground Truth phụ không vòng tròn (`usage/season`):** Đo `within_group_mAP` bên trong nhóm các sản phẩm đã khớp đủ 3 thuộc tính chính, dùng nhãn mùa vụ/dịp sử dụng (`usage`, `season`) không có trong bộ quy tắc parser/bonus để đánh giá khách quan năng lực ngữ nghĩa thị giác.

#### 6.1.2. Kết quả chính thức trên `test_gallery` ($N = 1.290$, `held-out v2`, $n = 151$)

Đánh giá chính thức được thực thi đúng một lần duy nhất trên `index/test_gallery/` ($N = 1.290$ sản phẩm chưa từng thấy khi huấn luyện checkpoint vit-1; với vit-2 xem lưu ý ở Mục 2.3) với bộ 151 truy vấn unseen (`eval/test_queries_heldout_v2.json`, SHA-256 `96c75433...3e11e40`, gồm 85 có dấu, 66 không dấu, 71 ngoài lexicon, 136 slot mỏng) và bootstrap 1.000 lần (95% CI, `seed = 42`), tổng hợp tại Bảng 6.1 và Hình 6.1. Số liệu checkpoint vit-2 đo bằng `scripts/run_best_config_official_eval.py` (AP tính trên Top-100, là cận dưới), kết quả tại `reports/best_config_eval/report_numbers_vit2.json`; các dòng ghi *(vit-1)* là số đo trên checkpoint cũ, chưa đo lại.

Bảng 6.1. Kết quả Text→Ảnh chính thức trên `test_gallery` ($N = 1.290$, `held-out v2` $n = 151$, chính sách GT `hybrid`).

| Cấu hình | Vai trò | Recall@1 [95% CI] | Recall@5 [95% CI] | Recall@10 [95% CI] | mAP [95% CI] |
|---|---|---:|---:|---:|---:|
| `model_only` | Model thuần SigLIP | 0,3179 [0,2450; 0,4040] | 0,4967 [0,4172; 0,5828] | 0,5629 [0,4768; 0,6490] | 0,2986 [0,2455; 0,3566] |
| `cfg_v5_01` | Cấu hình an toàn ($\gamma=1,5$) | 0,6490 [0,5762; 0,7285] | 0,7020 [0,6356; 0,7748] | 0,7219 [0,6490; 0,7947] | **0,5719** [0,5014; 0,6447] |
| **`cfg_v5_09`** | **Cấu hình chiến thắng ($\gamma=1,0$)** | 0,6490 [0,5762; 0,7285] | 0,6954 [0,6291; 0,7682] | **0,7219** [0,6490; 0,7947] | 0,5719 [0,5014; 0,6446] |
| `cfg_v5_08a` | Luật 5 — Config A (cảnh báo echo) *(vit-1)* | 0,8874 [0,8344; 0,9338] | 0,9404 [0,9007; 0,9735] | 0,9603 [0,9272; 0,9868] | 0,8861 [0,8389; 0,9259] |
| `cfg_v5_08b` | Luật 5 — Config B (`merge_v1`) *(vit-1)* | 0,8742 [0,8212; 0,9272] | 0,9338 [0,8940; 0,9735] | 0,9404 [0,9007; 0,9735] | 0,8919 [0,8477; 0,9314] |
| `Oracle` | Trần lý thuyết (Perfect Parser) *(vit-1)* | — | — | 0,9934 | 0,9874 |

![Hình 6.1. So sánh Text→Ảnh trên Official Test Gallery (held-out v2, n=151)](figures/fig04_eval_t2i_comparison_vit2.png)

Hình 6.1. So sánh Recall@10 và mAP (kèm khoảng tin cậy 95% Bootstrap CI) giữa Model thuần và các cấu hình hệ thống trên Official Test Gallery ($N = 1.290$, `held-out v2` $n = 151$, GT `hybrid`).

Kiểm định paired bootstrap 1.000 lần cho thấy `cfg_v5_09` vượt `model_only` có ý nghĩa thống kê với $\Delta\text{Recall@10} = +0,1589$ $[+0,0993; +0,2185]$ và $\Delta\text{mAP} = +0,2732$ $[+0,2279; +0,3237]$. Khi so sánh giữa `cfg_v5_09` và `cfg_v5_01`, hai cấu hình cho kết quả trùng nhau ($\Delta\text{mAP} = 0,0000$ $[-0,0001; 0,0000]$, $\Delta\text{R@10} = 0,0000$ $[0,0000; 0,0000]$), không có khác biệt thống kê; `cfg_v5_09` được chọn theo quy tắc khóa tại Pha 5c (CV Score `0,7031` và tie-break bootstrap trên tập val).

*(Số đo vit-1, chưa đo lại trên vit-2.)* Xét tính ổn định theo chính sách GT, `cfg_v5_09` duy trì Recall@10 = `0,9669` trên cả ba chính sách, với mAP lần lượt là `0,8676` (`strict`), `0,8995` (`relaxed`) và `0,9028` (`hybrid`). Trên GT phụ không vòng tròn `usage/season` ($n = 65$), `within_group_mAP` của `cfg_v5_09` (`0,5177 [0,4578; 0,5750]`) và `model_only` (`0,5095 [0,4482; 0,5686]`) chồng lấn gần như hoàn toàn ($\Delta = +0,0082$), khẳng định thứ tự chi tiết bên trong nhóm đã khớp thuộc tính hoàn toàn do không gian cosine của SigLIP quyết định.

#### 6.1.3. Phân rã hiệu năng theo lát cắt (`cfg_v5_09`, `held-out v2`)

Bảng 6.2. Phân rã kết quả Text→Ảnh theo dấu tiếng Việt, slot mỏng, giới tính, màu sắc và lexicon (`cfg_v5_09`).

| Nhóm lát cắt | Lát cắt cụ thể | Số câu ($n$) | Recall@10 (`cfg_v5_09`) | mAP (`cfg_v5_09`) | mAP (`model_only`) |
|---|---|---:|---:|---:|---:|
| Dấu tiếng Việt | Có dấu đầy đủ | 85 | 0,8941 | 0,7663 | 0,4555 |
| Dấu tiếng Việt | Không dấu | 66 | 0,5000 | 0,3215 | 0,0966 |
| Độ thưa danh mục | Slot mỏng | 136 | 0,7279 | 0,5685 | 0,3003 |
| Độ thưa danh mục | Không mỏng (cảnh báo $n$ nhỏ) | 15 | 0,6667 | 0,6022 | 0,2838 |
| Giới tính | Nam / Nữ / Unisex-Trẻ em | 52 / 49 / 50 | 0,7308 / 0,7347 / 0,7000 | 0,5965 / 0,6114 / 0,5076 | 0,3080 / 0,3518 / 0,2368 |
| Màu sắc & Từ điển | Có màu / Không màu / Ngoài lexicon | 93 / 58 / 71 | 0,7742 / 0,6379 / 0,7887 | 0,6193 / 0,4958 / 0,6390 | 0,3092 / 0,2817 / 0,2874 |

#### 6.1.4. Đối chiếu trên các bộ đánh giá phụ (DEV Pha 5, `reference_gallery`, `val_gallery`, Ảnh→Ảnh và `domain_eval_heldout`)

Bảng 6.3 tổng hợp kết quả trên các tập đánh giá khác trong lịch sử dự án nhằm bảo đảm tính đầy đủ và tránh nhầm lẫn phạm vi.

Bảng 6.3. Kết quả đối chiếu trên các tập đánh giá phụ và ước lượng lạc quan (tham khảo).

| Bộ đánh giá / Gallery | Mô tả & Chính sách GT | Cấu hình | Recall@1 | Recall@10 | mAP |
|---|---|---|---:|---:|---:|
| Pha 5 DEV (`test_gallery`, $N=1.290$) *(vit-1)* | `handwritten_queries` (86/100 có GT, `hybrid`) | `model_only` (HNSW) | 0,2907 | 0,7093 | 0,3279 |
| Pha 5 DEV (`test_gallery`, $N=1.290$) *(vit-1)* | `handwritten_queries` (86 có GT, `hybrid`) | Hệ thống sơ bộ ($\gamma=0,3$, pool 100) | 0,6047 | 0,8488 | 0,5537 |
| `reference_gallery` ($N=38.646$) *(vit-1)* | **Ước lượng lạc quan** (chứa train, 99 có GT) | `model_only` / Hệ thống ($\gamma=0,3$) | 0,3131 / 0,6768 | 0,5859 / 0,7172 | 0,1027 / 0,1514 |
| Ảnh→Ảnh (`test_gallery`, $N=1.290$) | 156/200 ảnh có GT cùng loại+giới+màu | `model_only` (không Mean-Centering) | 0,5449 | 0,8526 | 0,5459 |
| `val_gallery` ($N=1.884$, Pha 5b) *(vit-1)* | Tập tuning `B-human validated` ($n=65$) | `cfg_01` ($\gamma=0,3$) / `cfg_13` ($\gamma=1,5$, RW) | — / 0,7538 | — / 0,8615 | 0,3249 / 0,6285 |

*(Số đo vit-1, chưa đo lại trên vit-2.)* Ngoài gói đánh giá đóng băng Pha 5c, bản mở rộng đang phát triển hậu Pha 6 (`cfg_v5_10` và `cir_v1_06`, áp dụng lọc cứng lĩnh vực `domain_hard_filter: true` trên `candidate_pool_k = 200` tại `src/serve/taxonomy.py`) được đo thử trên `results/domain_eval_heldout.csv` (50 câu T2I + 50 cặp CIR): ở luồng T2I, tỷ lệ lỗi sai lĩnh vực (`dom_err`) giảm từ `20,2%` xuống `0,0%`, lỗi lệch nhóm (`grp_err`) giảm từ `25,4%` xuống `5,8%`, và độ chính xác đồng thời (`joint_prec`) tăng từ `31,2%` lên `41,6%`; ở luồng CIR, `dom_err` giảm từ `54,2%` xuống `0,0%`, `grp_err` giảm từ `62,2%` xuống `1,0%`, và `joint_prec` tăng từ `25,0%` lên `45,2%`. Hai cấu hình này không chạy lại trên tập đóng băng `held-out v2` nhằm tuân thủ Luật C.5.

---

### 6.2. Kết quả độ trễ SLA 4 luồng và phân rã thời gian

Đánh giá độ trễ trên checkpoint vit-2 (`reports/best_config_eval/report_numbers_vit2.json`): đo trên NVIDIA GeForce RTX 2050 (`cuda`, FP16), `test_gallery` ($N = 1.290$), `efSearch = 128`, `top_k = 10`, 3 lượt $\times$ toàn bộ bộ đánh giá (151 câu T2I, 120 cặp CIR, 200 ảnh Ảnh→Ảnh), warmup 20, có `torch.cuda.synchronize()` quanh mỗi truy vấn.

Bảng 6.4. Tổng hợp độ trễ SLA 4 luồng (đường RAM PIL và đường Disk JPEG, đơn vị: ms).

| Luồng nghiệp vụ | Cấu hình | Đường RAM `p50 / p95 / p99` | Đường Disk `p50 / p95 / p99` | Kết luận SLA ($< 200$ ms p95) |
|---|---|---:|---:|---|
| 1. Text→Ảnh | `model_only` | 24,45 / 43,27 / 55,73 | Không áp dụng | Đạt chắc chắn |
| 1. Text→Ảnh | `cfg_v5_09` | 27,75 / **36,46** / 47,66 | Không áp dụng | Đạt chắc chắn |
| 2. Ảnh→Ảnh | `model_only` | 85,72 / **119,26** / 133,84 | 102,56 / **155,74** / 190,74 | Đạt chắc chắn (RAM & Disk) |
| 3. CIR Catalog | `cir_v1_05` | 32,07 / **39,33** / 51,43 | Không áp dụng | Đạt chắc chắn |
| 4. CIR Upload | `cir_v1_01` | 116,99 / 165,41 / 195,17 | 137,04 / **203,81** / 246,12 | Đạt (RAM) / **Không đạt (Disk, p95 vượt 3,81 ms)** |
| 4. CIR Upload | `cir_v1_05` | 114,46 / **152,85** / 170,07 | 143,49 / **191,64** / 229,53 | Đạt (RAM) / **Đạt có điều kiện (Disk)** |

![Hình 6.2. Biểu đồ độ trễ SLA 4 luồng và phân rã 6 bước CIR Upload](figures/fig05_eval_latency_sla_vit2.png)

Hình 6.2. (a) Độ trễ p50, p95 và p99 trên 4 luồng nghiệp vụ so với ngưỡng SLA 200 ms; (b) Tỷ trọng thời gian trung bình của 6 giai đoạn luồng CIR Upload, đường Disk (`cir_v1_05` và `cir_v1_07`, đo lại trên vit-2).

Phân rã 6 giai đoạn của luồng chậm nhất (CIR Upload, đường Disk) được đo lại trên vit-2 (`reports/best_config_eval/vit1_items_on_vit2_latency_rerun.json`; 3 lượt × 120 cặp `cir_eval_test`, có `torch.cuda.synchronize` quanh từng giai đoạn). Lần đo này diễn ra khi máy chậm hơn lúc đo Bảng 6.4 (GPU 78°C khi nghỉ, CPU nền khoảng 39%): cùng lần chạy, tổng thời gian không gắn bộ đo của `cir_v1_05` có p95 = `361,06 ms`, so với `191,64 ms` ở Bảng 6.4. Vì vậy số mili-giây tuyệt đối dưới đây **không** thay cho số độ trễ SLA; chỉ dùng tỷ trọng giữa các giai đoạn. Với `cir_v1_05` (thời gian trung bình mỗi truy vấn): **Resize 224 BILINEAR + `SiglipProcessor`** chiếm `30%` (`77,43 ms`), Vision Tower `24%` (`62,70 ms`), Text Tower + parser v2.1 `22%` (`57,10 ms`), **đọc đĩa + giải mã JPEG** `17%` (`44,46 ms`), CIR Combiner `2%` (`5,47 ms`), HNSW + xếp hạng + phần còn lại `4%` (`9,01 ms`). Với `cir_v1_07` (cấu hình mặc định, không chạy text encoder): Resize + `SiglipProcessor` `40%`, Vision Tower `30%`, đọc đĩa + giải mã JPEG `22%`, parser v3 `2%`, phần còn lại `6%`. Kết luận giữ như số vit-1: nút thắt lớn nhất là bước tiền xử lý ảnh trên CPU (resize + processor, cộng đọc/giải mã JPEG trên đường Disk), không phải FAISS HNSW; khác vit-1 ở chỗ Vision Tower chiếm tỷ trọng lớn hơn trong lần đo này (số vit-1 cũ: resize + processor p95 `87,76 ms`, JPEG `50,48 ms`, Vision Tower `40,62 ms`, Text Tower + parser `34,13 ms`, Combiner `5,14 ms`, HNSW + C3 `1,27 ms`).

Về hiệu năng riêng của chỉ mục FAISS HNSW (đo lại trên vit-2: `reports/best_config_eval/parity_ann_vit2.json`; số vit-1 ở `reports/phase4/ann_benchmark.json`), tại `efSearch = 128`, thuật toán đạt **ANN Recall@10 = 100,00%** so với tìm kiếm chính xác `IndexFlatIP`, với thời gian tìm kiếm thuần chỉ `0,028 ms`/truy vấn trên `test_gallery` ($N = 1.290$) và `0,082 ms`/truy vấn trên `reference_gallery` ($N = 38.646$) khi tìm theo lô 200 truy vấn (từng truy vấn riêng lẻ: `0,354 ms` và `0,505 ms`; vit-1: `0,032 ms` và `0,121 ms`).

---

### 6.3. Kết quả Composed Image Retrieval (CIR)

Đánh giá CIR được thực hiện trên `eval/cir_eval_test.json` ($n = 120$ cặp: 80 đổi màu + 40 đổi giới tính, SHA-256 `d6e33f4e...0961b`) trên `test_gallery` theo hai quy ước song song: (1) **Giao thức chính thức ($N = 1.290$)** giữ nguyên toàn bộ gallery, và (2) **Quy ước chuẩn ($N = 1.289$)** loại bỏ ảnh tham chiếu khỏi danh sách ứng viên (tránh ảnh gốc đứng Rank 1 làm false positive).

Bảng 6.5. Kết quả đánh giá CIR trên `eval/cir_eval_test.json` ($n = 120$) theo hai quy ước so với baseline chỉ-ảnh.

| Cấu hình / Baseline | Chính thức ($N=1.290$) R@10 | Chính thức mAP | Chuẩn ($N=1.289$) R@10 | Chuẩn mAP |
|---|---:|---:|---:|---:|
| `cir_i2i_baseline` (Chỉ ảnh gốc) | 0,5750 [0,4917; 0,6583] | 0,2202 [0,1908; 0,2535] | 0,6000 [0,5167; 0,6835] | 0,2765 [0,2348; 0,3220] |
| `cir_v1_01` (Model thuần CIR) | 0,2917 [0,2167; 0,3833] | 0,1042 [0,0738; 0,1415] | 0,3000 [0,2250; 0,3917] | 0,1113 [0,0775; 0,1515] |
| **`cir_v1_05` (Hệ thống + C3)** | **0,5500** [0,4665; 0,6333] | **0,2433** [0,1924; 0,3016] | **0,5500** [0,4665; 0,6333] | **0,2444** [0,1933; 0,3028] |

![Hình 6.3. Kết quả đánh giá CIR theo hai quy ước và phân rã theo tác vụ](figures/fig06_eval_cir_comparison_vit2.png)

Hình 6.3. (a) So sánh Recall@10 và mAP của CIR theo hai quy ước trên `cir_eval_test` ($n = 120$); (b) Phân rã mAP theo tác vụ Đổi màu / Đổi giới tính (cả 120/120 câu modifier đều có dấu nên không tách được theo dấu).

Phân tích thống kê từ Bảng 6.5 và Hình 6.3 rút ra ba kết luận trung thực:
1. **Model thuần CIR (`cir_v1_01`) kém hơn baseline chỉ-ảnh có ý nghĩa thống kê** ở cả hai quy ước ($\Delta\text{R@10} = -0,2833$ chính thức / $-0,3000$ chuẩn; $\Delta\text{mAP} = -0,1160$ chính thức / $-0,1652$ chuẩn), do `UpgradedAttentionCIRCombiner` trong `best_model.pt` chưa từng được cập nhật trọng số bằng hàm loss CIR (xem Mục 5.2).
2. **Hệ thống CIR (`cir_v1_05`) chưa vượt baseline chỉ-ảnh có ý nghĩa thống kê về mAP** ($\Delta\text{mAP} = +0,0232$ $[-0,0347; +0,0818]$ chính thức; $-0,0322$ $[-0,0989; +0,0310]$ chuẩn); mức cải thiện **chỉ có ở tác vụ đổi màu sắc** ($n = 80$, $\Delta\text{mAP} = +0,0967$ $[+0,0270; +0,1694]$ chính thức / $+0,0435$ $[-0,0358; +0,1226]$ chuẩn). Ở tác vụ **đổi giới tính** ($n = 40$), hệ thống kém hơn baseline có ý nghĩa thống kê ($\Delta\text{mAP} = -0,1239$ $[-0,1911; -0,0571]$ chính thức; $-0,1835$ $[-0,2726; -0,1031]$ chuẩn).
3. **Trên Recall@10**, chênh lệch giữa `cir_v1_05` và baseline chỉ-ảnh là **chưa kết luận được** (CI chứa 0 ở cả hai quy ước). Nếu áp ngưỡng đề cương chung Recall@10 $\ge 0,85$, CIR đạt `0,5500` (cận trên `0,6333 < 0,85`) và bị kết luận **Chưa đạt**.

---

### 6.4. Phân tích Hubness, Mean-Centering và Dense Captioning A/B/C

#### 6.4.1. Hubness và thử nghiệm Mean-Centering (Quy tắc C.8)
Đo độ tập trung hubness trên `test_gallery` ($N = 1.290$, `held-out v2`) cho thấy:
- `model_only`: Skewness $S_{N_{10}} = 3,6393$, $\max(N_{10}) = 21$, tỷ lệ sản phẩm không bao giờ xuất hiện trong Top-10 (zero-ratio) là `629/1.290` (`48,8%`), chỉ số Robin Hood = `0,5245` (vit-1: `0,4602`), mAP = `0,2986`.
- **`cfg_v5_09` (Hệ thống):** Tự động giảm mạnh hubness với Skewness giảm xuống **`2,3776`**, $\max(N_{10}) = 13$, zero-ratio giảm còn `502/1.290` (`38,9%`), Robin Hood = `0,4371` (vit-1: `0,3345`), mAP = `0,5719`.
- `model_only + Mean-centering` (đo lại trên vit-2, trừ vector trung bình gallery khỏi cả truy vấn lẫn gallery rồi chuẩn hóa lại, xếp hạng chính xác; `reports/best_config_eval/vit1_items_on_vit2.json`): Skewness giảm nhẹ còn `3,3938`, $\max(N_{10}) = 18$, zero-ratio gần như không đổi (`630/1.290`, `48,8%`), Robin Hood `0,5244`; Recall@10 giữ nguyên `0,5629`, mAP tăng `+0,0038` $[+0,0006; +0,0080]$ (từ `0,2986` lên `0,3024`). Kết quả này **khác với vit-1** (khi đó mean-centering làm skewness tăng lên `1,9283` và mAP giảm `0,0288`). Mức tăng trên vit-2 rất nhỏ, không giảm số sản phẩm không bao giờ xuất hiện trong Top-10, và được đo trên chính tập kiểm thử; cấu hình phục vụ vẫn giữ tắt Mean-Centering (`use_mean_centering = False`) như đã khóa ở Pha 5c, không chỉnh theo số đo trên tập kiểm thử.

#### 6.4.2. Đánh giá Paired Retrieval cho Dense Captioning (Luật 5 & D.5)
Trên 1.290 sản phẩm test, truy xuất cặp 1-1 từ caption sang đúng ảnh gốc (cùng cách tính với `src/eval/eval_captions.py`) được đo lại trên vit-2 (`reports/best_config_eval/vit1_items_on_vit2.json`; số vit-1 ở `reports/phase5/caption_eval_ab.json` ghi trong ngoặc):
- **Config A (`InternVL2-2B` thuần):** Recall@1 = `0,0008`, Recall@10 = `0,0078`, mAP = `0,0058` (vit-1: `0,0008` / `0,0101` / `0,0061`).
- **Config B (`InternVL2-2B` + `Vintern` + `merge_v1.1`):** Recall@1 = `0,1147`, Recall@10 = **`0,4233`**, mAP = **`0,2147`** ($\Delta\text{R@10} = +0,4155$ $[+0,3884; +0,4411]$ so với Config A; trước khi sửa lỗi cắt caption (`merge_v1`): `0,1031` / `0,3969` / `0,2000`; vit-1: `0,0124` / `0,0907` / `0,0421`).
- **Config C (`Vintern-1B-v3_5` thuần, tham chiếu):** Recall@1 = `0,0178`, Recall@10 = `0,1023`, mAP = `0,0497` (vit-1: `0,0023` / `0,0364` / `0,0170`).

Ngày 26/11/2026, caption B của val/test được ghép lại bằng `merge_v1.1` (`scripts/remerge_captions_v1_1.py`). Bản `merge_v1` cắt caption quá 128 token theo token SigLIP rồi decode lại, làm 889/3.384 caption kết thúc bằng ký tự UTF-8 hỏng và mất dấu câu, và 1 caption in ra "màu nan". Caption A, C và phần nội dung trước điểm cắt không đổi. Trên vit-2, caption B mới tăng Recall@10 thêm +0,026 [+0,014; +0,039] và mAP thêm +0,015 [+0,009; +0,021] so với bản cũ (`reports/best_config_eval/caption_eval_merge_v1_1.json`, `caption_B_merge_v1_vs_v1_1.json`). Bản cũ lưu ở `data/_quarantine/caption_merge_v1_truncation/`; chỉ mục `index/*_text_v5` của Pha 5c dựng từ bản cũ và được giữ nguyên.

Config B trên vit-2 cao hơn vit-1 khoảng 4 lần ở Recall@10. Kho mã không lưu dữ liệu và caption dùng khi huấn luyện vit-2 (Mục 2.3), nên chưa tách được mức tăng này đến từ việc vit-2 học tốt hơn kiểu mô tả có thuộc tính catalog hay từ việc các sản phẩm của `test_gallery` (hoặc caption tương tự của chúng) có trong tập train của vit-2. Con số này vì vậy không dùng để kết luận về năng lực tổng quát hóa.

Tuân thủ Luật D.5, do checkpoint `best_model.pt` chưa từng được huấn luyện với caption của `InternVL2-2B` và kết quả kiểm toán Bước 1c phát hiện lỗi echo đề bài trong `caption_A` (`841/1.290` ảnh test lặp 68 token prompt, `413/1.290` ảnh bị cắt còn `"1. Thô"`), số liệu Config A không phản ánh năng lực thị giác thực sự của `InternVL2-2B` và không so sánh trực tiếp với kết quả lúc huấn luyện gốc.

---

### 6.5. Bảng tổng hợp đối chiếu chỉ tiêu và cảnh báo thiên lệch

Bảng 6.6. Tổng hợp đối chiếu chỉ tiêu bắt buộc của đề tài (`docs/context.md`, `AGENTS.md`).

| Chỉ tiêu | Ngưỡng bắt buộc | Model thuần | Hệ thống đề xuất | Kết luận | Ghi chú điều kiện |
|---|---:|---:|---:|---|---|
| T2I Recall@10 | $\ge 0,85$ | 0,5629 | **0,7219** (`cfg_v5_09`) | **Không đạt** | Trên `test_gallery`, `held-out v2`; có yếu tố vòng tròn thuộc tính |
| T2I mAP | $\ge 0,75$ | 0,2986 | **0,5719** (`cfg_v5_09`) | **Không đạt** | Cải thiện `+0,2732` đến từ tầng suy luận hybrid |
| Độ trễ p95 (RAM PIL) | $< 200$ ms | 43,27 – 165,41 ms | **36,46 – 152,85 ms** (4 luồng) | **Đạt** | Cả 4/4 luồng đạt; p99 CIR upload = `170,07 ms` |
| Độ trễ p95 (Disk JPEG) | $< 200$ ms | I2I `155,74` / CIR **`203,81`** | I2I `155,74` / CIR **`191,64 ms`** | **Đạt có điều kiện** | `cir_v1_05` Disk p99 = `229,53 ms`; model thuần `cir_v1_01` Disk p95 = `203,81 ms` vượt ngưỡng ở lần đo lại (p99 = `246,12 ms`) |
| CIR Recall@10 (mở rộng) | $\ge 0,85$ (nếu áp chung) | 0,2917 (`cir_v1_01`) | **0,5500** (`cir_v1_05`) | **Không đạt** | Gắn nhãn thử nghiệm; chỉ vượt baseline ở mAP đổi màu |

*Bảng 6.6 dùng cấu hình chính thức `cfg_v5_09` / `cir_v1_05`. Cấu hình mặc định trên giao diện `cfg_v5_11` / `cir_v1_07` đạt các chỉ tiêu độ chính xác trên cùng bộ đánh giá; cách đọc hai bộ số này được giải thích ở Mục 6.9.*

**Các cảnh báo về nguy cơ thiên lệch và mâu thuẫn số liệu đã kiểm chứng:**

1. **Nguy cơ vòng tròn Ground Truth (Catalog-Attribute Circularity):** Ground truth `hybrid` của cả `held-out v2` và `cir_eval_test` được xây dựng từ 3 trường thuộc tính catalog (`articleType`, `gender`, `baseColour`), trùng với các thuộc tính mà `parser_v2.1` và `tier_soft` bonus cộng điểm (`Oracle mAP = 0,9874`, vit-1). Kết quả `within_group_mAP` trên `usage/season` (`0,5177` vs `0,5095`, vit-1) chứng minh hệ thống chưa cải thiện thêm xếp hạng thế giới mở ngoài 3 thuộc tính cấu trúc này.
2. **Sự lệch baseline giữa các pha và kịch bản đo:**
   - Giữa Pha 5 (`retrieval_eval_results.json`, FAISS HNSW `pool=100`) và Pha 5b Bước 1b (Exact numpy matmul): `model_only` R@1 chênh nhẹ `0,2907` vs `0,3023` do đúng 1 truy vấn (`Query 56: dép quai hậu sandal nam đi học đi chơi`) có hai ảnh đầu bảng chênh $6 \times 10^{-6}$ giữa dấu phẩy động C++ FAISS và numpy (`reports/phase5/baseline_frozen/ERRATUM.md`).
   - (vit-1) Giữa đo độ trễ Prompt 14e (vi phạm nhiệt độ $\ge 60^\circ\text{C}$, tải GPU nền 23–28,5% chưa xác minh được nguồn, p95 T2I tăng lên `109,35 ms`, CIR upload lên `358,17 ms`) và Prompt 14f (làm nguội $< 60^\circ\text{C}$, T2I `32,52 ms`, CIR upload RAM `158,54 ms`): toàn bộ số đo 14e bị bác bỏ; số đo độ trễ trong báo cáo hiện dùng lần đo lại trên vit-2 (Mục 6.2).
   - Đính chính phân loại Disk SLA: trường `latency_conclusion_secondary_disk` trong JSON đóng băng ghi nhầm `PASS_FULL 4/4` đã được đính chính chính thức thành `PASS_CONDITIONAL` tại `reports/phase5c/final_eval_report.md` (Mục 14.3).
   - Sai lệch nhẹ giữa `reports/phase1/phase1_report.md` (ghi Top-10 `Tshirts = 6.854`, `Shirts = 3.191`, hạng 10 là `Sunglasses = 1.040`) và số liệu đọc trực tiếp từ `catalog_rebuild.parquet` trong `reports/data_report.md` (`Tshirts = 6.687`, `Shirts = 2.921`, hạng 10 là `Wallets = 886`); báo cáo này ghi nhận cả hai và ưu tiên số đọc trực tiếp từ parquet.
   - Sai lệch `+2` sản phẩm trong `index/reference_gallery/` (`38.646` vs `38.644` sản phẩm `in_scope` sạch) do sót 2 mã `Key chain` (`42066`, `43230`) thuộc tập train; không ảnh hưởng `test_gallery` (`1.290/1.290`).

---

### 6.6. Phân tích nguyên nhân, hạn chế và các ca lỗi tiêu biểu

#### 6.6.1. Nguyên nhân gốc rễ của các hạn chế
1. **Model thuần SigLIP chưa tự đạt chuẩn:** `model_only` chỉ đạt `R@10 = 0,5629` và `mAP = 0,2986` do checkpoint không được huấn luyện lại theo Luật 1, chưa được tăng cường đầy đủ cho tiếng Việt không dấu (trên `held-out v2`, `model_only` không dấu chỉ đạt `R@10 = 0,3030`, `mAP = 0,0966`) và khoảng cách phân tách các danh mục gần nhau (như `Messenger Bag` vs `Handbags`, `Trunk/Boxers` vs `Briefs`) còn hẹp.
2. **Suy giảm của nhánh CIR và bất đối xứng đổi giới tính (số đo vit-1):** Do `UpgradedAttentionCIRCombiner` chưa được huấn luyện bằng loss CIR, vector đầu ra có tương quan rất yếu với ảnh gốc ($\text{mean }\cos(\text{out}, \text{ref\_img}) = 0,0769$ trên tập val đổi giới). Khi đổi giới tính, tầng ứng viên khớp `mf = 1,0` chiếm tới `47,89%` gallery (`902,3/1.884` sản phẩm, rộng gấp 4,11 lần so với đổi màu `11,66%`), khiến Top-10 của `cir_v1_05` sai trung bình `7,25/10` loại sản phẩm và `7,88/10` màu sắc. Ngoài ra, ở các câu không dấu `"mau danh cho..."`, bộ khôi phục dấu dễ nhầm `"mau"` (mẫu) thành `"màu"`.
3. **Lỗi cắt cụt và lặp đề bài caption `InternVL2-2B`:** Do `InternVL2-2B` chủ yếu được huấn luyện song ngữ Trung–Anh, khi ép sinh tiếng Việt bằng greedy decoding, mô hình lặp lại prompt đề bài kèm dấu hai chấm; kết hợp việc giảm `max_new_tokens` từ 96 xuống 48 ở shard test 1–2 khiến regex cắt còn `"1. Thô"` ở 32,02% ảnh test.
4. **Giới hạn độ dài 128 token và truy vấn ngoài lexicon:** Các mô tả dài từ `Vintern-1B-v3_5` (trung vị 330 token) đều bị cắt cụt nếu không qua bước `merge_v1`. Khoảng cách `-0,0846 mAP` giữa `cfg_v5_09` (`0,9028`) và `Oracle` (`0,9874`) trên `held-out v2` (vit-1, chưa đo lại trên vit-2) hiện chưa có phân rã lỗi từng câu đã đóng băng nên ghi nhận nguyên nhân chi tiết là *không xác minh được*.

#### 6.6.2. Các ca lỗi tiêu biểu kèm truy vấn thật

*(Số đo vit-1, chưa đo lại trên vit-2.)* Bảng 6.7 tổng hợp các ca lỗi thực tế trích từ nhật ký chẩn đoán Pha 5b (`reports/phase5b/diagnostics_summary.md`, DEV `handwritten_queries`) và đánh giá lỗi sai lĩnh vực (`results/domain_eval_heldout.csv`, `cfg_v5_09`).

Bảng 6.7. Một số ca lỗi tiêu biểu kèm truy vấn thật và phân tích nguyên nhân.

| Mã / Nguồn | Truy vấn thật | Dấu TV | Kết quả sai / Rank | Nguyên nhân kỹ thuật |
|---|---|---:|---|---|
| DEV ID 26 (`diagnostics`) | `"quan jean nam xanh"` | Không dấu | Model & HT > 100 (pool 100) | Vector SigLIP câu không dấu trôi xa, 0 ảnh đúng lọt vào Top-100 ứng viên |
| DEV ID 81 (`diagnostics`) | `"dong ho nam day da mau den"` | Không dấu | Model & HT > 100 (cả pool 1290) | Đồng hồ không dấu bị nhiễu từ `"day da"` và yếu đặc trưng không dấu |
| DEV ID 76 (`diagnostics`) | `"túi đeo chéo nam đựng ipad thể thao"` | Có dấu | Rank 40 (`parsed = Handbags`) | Parser ánh xạ nhầm `Messenger Bag` thành `Handbags` (lệch từ điển loại) |
| DEV ID 77 (`diagnostics`) | `"túi trống thể thao tập gym đựng đồ"` | Có dấu | Model Rank 5 → HT tụt Rank 12 | Thiếu từ khóa `Duffel Bag` và giới `Unisex` trong parser nên mất điểm bonus |
| DEV ID 41 (`diagnostics`) | `"quần lót boxer nam co giãn tốt"` | Có dấu | Rank 14 (`parsed = []`) | Parser v1 chưa phủ từ khóa `Trunk`/`Boxers` (slot mỏng đuôi dài) |
| Heldout Domain (`cfg_v5_09`) | `"quan tay nu mau den"` | Không dấu | `dom_err = 1,0` (10/10 sai lĩnh vực) | Không lọc cứng lĩnh vực nên từ `"mau den"` kéo sản phẩm khác nhóm lên Top-10 (`cfg_v5_10` giảm `dom_err` về `0,0`) |
| Heldout CIR (`cir_v1_05`) | `PID 45144 + "nhưng màu đỏ"` | Có dấu | `dom_err = 1,0`, `joint_prec = 0,0` | Combiner không giữ được lĩnh vực `Đồng hồ`, thưởng màu đỏ kéo quần áo/túi màu đỏ lên Top-10 (`cir_v1_06` giảm `dom_err` về `0,0`) |

### 6.7. So sánh checkpoint vit-1 và vit-2 trên cùng truy vấn

Để biết việc chuyển từ checkpoint vit-1 (`e2f82fee…`) sang vit-2 (`5ceac018…`) thay đổi kết quả ở đâu, hệ thống được khởi tạo hai lần trên cùng `test_gallery` ($N = 1.290$, `id_map.json` giống hệt nhau) với hai cấu hình chỉ khác phần checkpoint; Hash Guard khớp ở cả hai lần. Cùng một bộ truy vấn được chạy với `top_k = 10`: 12 câu Text→Ảnh (có dấu, không dấu, ngoài lexicon) cho `cfg_v5_09` và `cfg_v5_11`, 6 cặp CIR Catalog lấy từ `eval/cir_eval_test.json` (3 đổi màu, 3 đổi giới tính) cho `cir_v1_05` và `cir_v1_07`, và 5 ảnh Ảnh→Ảnh. Không có truy vấn nào lỗi. Với mỗi truy vấn, Top-10 của hai checkpoint được so bằng số item trùng nhau (overlap@10) và số item khớp loại / giới / màu đích. Số truy vấn nhỏ nên đây là so sánh định tính; khoảng tin cậy 95% là bootstrap theo truy vấn (2.000 lần, seed 42) của chênh lệch vit-2 − vit-1, CI chứa 0 nghĩa là nằm trong sai số. Dữ liệu và script: `reports/compare_vit1_vit2/` (`report.md`, `per_query.csv`).

Bảng 6.8. So sánh vit-1 và vit-2 theo cấu hình (chênh lệch vit-2 − vit-1 của số item đúng trong Top-10, kèm 95% CI).

| Luồng / cấu hình | $n$ | overlap@10 TB | Δ đúng loại | Δ đúng giới | Δ đúng màu | Kết luận |
|---|---:|---:|---|---|---|---|
| Text→Ảnh `cfg_v5_09` | 12 | 4,4 / 10 | +0,50 [−0,67; +2,17] | −0,25 [−0,75; 0,00] | +0,50 [−0,33; +1,33] | Thứ hạng đổi nhiều, chênh lệch trong sai số |
| Text→Ảnh `cfg_v5_11` | 12 | 6,9 / 10 | +0,08 [0,00; +0,25] | 0,00 [0,00; 0,00] | −0,25 [−0,75; 0,00] | Gần như giống nhau |
| CIR Catalog `cir_v1_05` | 6 | 0,5 / 10 | **+2,33** [+0,67; +4,00] | +0,50 [0,00; +1,17] | **+4,00** [+1,83; +6,50] | vit-2 tốt hơn rõ về loại và màu |
| CIR Catalog `cir_v1_07` | 6 | 7,0 / 10 | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] | 0,00 [0,00; 0,00] | Giống nhau |
| Ảnh→Ảnh `model_only` | 5 | 5,0 / 10 | 0,00 [0,00; 0,00] | **−0,80** [−1,40; −0,20] | +0,80 [−0,20; +2,20] | vit-2 kém hơn về giới tính |

Ba nhận xét chính rút ra từ Bảng 6.8 và bảng từng truy vấn trong `reports/compare_vit1_vit2/report.md`:
1. **Các cấu hình dựa trực tiếp vào cosine của model thay đổi nhiều nhất.** Với `cir_v1_05` (vector từ combiner), Top-10 của hai checkpoint gần như không trùng nhau (overlap trung bình 0,5) và vit-2 đúng loại, đúng màu nhiều hơn rõ, ví dụ cặp `#31107` + `"mẫu dành cho nam"` có số item đúng màu tăng từ 0 lên 9. Với `cfg_v5_09`, câu không dấu `"quan jean nam xanh"` tăng từ 0 lên 9 item đúng loại: parser đều trích đúng `Jeans` ở cả hai checkpoint, nhưng với vit-1 nhóm ứng viên ban đầu theo cosine không có sản phẩm `Jeans` nào nên điểm thưởng thuộc tính không thể đưa chúng lên Top-10.
2. **Các cấu hình có bổ sung ứng viên cùng loại và lọc theo thuộc tính gần như không phụ thuộc checkpoint.** `cfg_v5_11` và `cir_v1_07` cho số item đúng loại / giới / màu như nhau ở cả hai checkpoint, chỉ thứ tự bên trong Top-10 thay đổi (overlap 6,9 và 7,0).
3. **vit-2 không tốt hơn ở mọi chỗ.** Ở Ảnh→Ảnh, vit-2 trả về ít sản phẩm cùng giới tính hơn có ý nghĩa thống kê; câu `"ao so mi nam mau xanh"` giảm số item đúng màu (10 → 8 với `cfg_v5_09`, 6 → 3 với `cfg_v5_11`, do parser v3 không nhận `"xanh"` là màu nên thứ tự màu phụ thuộc cosine). Ở cả hai checkpoint, `cfg_v5_09` vẫn trả về 0–1 item đúng loại cho ba câu không dấu (`"ao so mi nam mau xanh"`, `"dam da hoi nu mau do sang trong"`, `"quan tay nu mau den"`) dù parser trích đúng loại, vì ứng viên đúng loại không lọt vào nhóm ứng viên ban đầu. Độ trễ trung vị của hai checkpoint chênh dưới 5 ms ở mọi luồng.


### 6.8. Sửa lỗi sau rà soát mã nguồn và đo lại (24/11/2026)

Sau khi rà soát toàn bộ mã nguồn của ứng dụng, các lỗi dưới đây đã được sửa trong `app/engine_service.py`, `src/serve/parser_v3.py`, `src/serve/query_rewriter.py` và `src/eval/metrics.py`. Mọi thay đổi chỉ nằm ở tầng suy luận (Luật 1): không sửa checkpoint, index hay `config.yaml`. Sau khi sửa, toàn bộ 249 kiểm thử `pytest` đều đạt (2 bỏ qua), trong đó có 56 kiểm thử hồi quy mới cho các lỗi dưới đây (`tests/test_review_fixes.py`).

1. **Chỉ kiểm tra tệp ảnh cho kết quả trả về:** trước đây mọi ứng viên trong nhóm 100–200 sản phẩm đều bị kiểm tra tệp ảnh trên đĩa, khoảng 0,03 ms mỗi ảnh khi đĩa đã có bộ đệm và 0,35 ms mỗi ảnh khi chưa có; khi phải quét toàn bộ `reference_gallery` thì mất khoảng 3,3 s.
2. **CIR Upload `cir_v1_07` giữ màu của ảnh tải lên** khi câu chỉnh sửa không đổi màu, giống cách CIR Catalog giữ màu sản phẩm gốc. Màu được suy từ đa số các láng giềng cùng loại và chỉ dùng khi hệ thống đã nhận diện được ảnh.
3. **Dùng chung một mô hình cho mọi gallery:** đổi gallery trên giao diện không nạp thêm bản mô hình thứ hai. Đo được: VRAM giữ ở 1.716 MB sau khi nạp cả hai gallery; gallery thứ hai nạp trong 0,8 s thay vì 16,9 s.
4. **Hiểu câu phủ định màu** (`parser_v3`): các câu như "không phải màu đen", "trừ màu đỏ" trước đây bị hiểu thành màu đích; nay màu đó bị loại khỏi màu đích và kết quả mang màu đó bị trừ điểm. Không câu nào trong các bộ đánh giá có dạng này nên số liệu đã công bố không đổi.
5. **`cir_v1_07` không chạy text encoder:** câu chỉnh sửa chỉ đi qua parser nên bỏ bước mã hoá văn bản vốn bị tính ra rồi bỏ đi.
6. **Khôi phục dấu có thêm từ vựng v3** cho `cfg_v5_11` (vd. "dep lao" thành "dép lào", "quan lot" thành "quần lót"). Bảng khôi phục dấu cũ được giữ nguyên để các cấu hình cũ tái lập đúng số liệu. Thay đổi này không làm đổi câu nào trong held-out v2 (0/151); chỉ đổi 1/250 câu của crawl_v2 và 1 câu dev.
7. **Hai lỗi đọc màu và loại của parser v3:** "nhưng màu xanh", "cho nữ màu xanh" trước đây không ra màu nào (nay là Blue), "áo sọc xanh trắng" trước đây chỉ ra White (nay là Blue rồi White); bước khớp mờ từng đọc "áo không" thành "áo phông" (áo thun), nay các từ chức năng như "không", "nhưng", "phải" không được coi là lỗi gõ. Không câu nào trong 7 bộ đánh giá (held-out v2, `cir_eval_test`, crawl_v2, các tập dev) đổi kết quả phân tích.
8. **Khớp mờ (sửa lỗi gõ) của parser v3 phải giữ chữ cái đầu** (hoặc chỉ đảo hai chữ đầu như "htun", "igày"): trước đây "Patches" bị đọc thành "Watches" (đồng hồ), "năng động" thành "vàng đồng", "dành" thành "cánh" (áo cánh). Các lỗi gõ thật trong tập dev vẫn được sửa như cũ. Thay đổi này làm 2/250 câu crawl_v2 (nhóm tên sản phẩm thật) hết bị gán sai, nên `cfg_v5_11` trên crawl_v2 tăng nhẹ: Recall@10 toàn bộ 0,868 → 0,872, nhóm tên sản phẩm thật 0,760 → 0,770 (`reports/crawl_v2_eval/vit2_sau_sua2/`). Held-out v2 và `cir_eval_test` không đổi.
9. **Hiểu câu phủ định giới tính** ("không phải cho nam", "không dành cho nữ"): trước đây hiểu thành đúng giới tính bị phủ định; nay giới tính đó bị trừ điểm và CIR không giữ giới tính gốc nếu chính nó bị phủ định. Trên thẻ kết quả, phần chi tiết điểm có thêm dòng thưởng/phạt giới tính để các dòng cộng lại đúng bằng điểm tổng.
10. **Lĩnh vực theo danh từ đứng đầu câu** (`src/serve/taxonomy.py`): khi câu chứa từ sản phẩm của nhiều lĩnh vực, trước đây từ khóa cụ thể hơn thắng bất kể vị trí, nên "áo in hình đồng hồ" bị lọc cứng sang Đồng hồ, "túi đựng giày" sang Giày dép, "áo phối kính" sang Kính mắt. Nay từ khóa sản phẩm đứng đầu câu (sau các từ đệm như "tìm mua", "nhưng là") quyết định lĩnh vực khi có mâu thuẫn. Held-out v2, `cir_eval_test` và mọi kết quả của `cfg_v5_11` không đổi; chỉ 2/250 câu crawl_v2 của `cfg_v5_10` ("Túi Tote … Nâu Đậm" từng bị hiểu là Đầm) được sửa đúng.
11. **Ảnh tải lên được xoay theo EXIF và ghép nền trắng khi có nền trong suốt**: đo trên 30 ảnh `test_gallery`, tự truy xuất hạng 1 tăng từ 29/30 lên 30/30 với PNG nền trong suốt và từ 27/30 lên 30/30 với ảnh chụp có cờ xoay. Ảnh gallery dựng chỉ mục không đi qua bước này.
12. Trình khởi chạy dạng ứng dụng Windows (`app/desktop.py`) đọc đúng mã lỗi khi kiểm tra chỉ chạy một phiên, tránh phiên thứ hai nạp thêm một bản mô hình.
13. Đổi các phép kiểm tra trọng số cấu hình từ `assert` (bị bỏ qua khi chạy `python -O`) sang báo lỗi tường minh; viết gọn hàm AP (kết quả giữ nguyên).

**Độ chính xác của mọi cấu hình trên `test_gallery` giữ nguyên đến 4 chữ số thập phân** (đã chạy lại `scripts/run_best_config_official_eval.py`). Chỉ CIR Upload `cir_v1_07` thay đổi do mục 2 (Bảng 6.9).

Bảng 6.9. CIR Upload `cir_v1_07` trước và sau khi giữ màu ảnh tải lên (120 cặp `cir_eval_test`, ảnh tham chiếu tải lên, depth 100, khoảng tin cậy 95% bootstrap).

| Nhóm | Chỉ số | Trước | Sau |
|---|---|---:|---:|
| Toàn bộ (120) | Recall@1 | 0,7917 [0,7167; 0,8667] | **0,8500** [0,7833; 0,9167] |
| Toàn bộ (120) | Recall@10 | 0,8917 [0,8333; 0,9500] | **0,9083** [0,8583; 0,9583] |
| Toàn bộ (120) | mAP | 0,7920 [0,7324; 0,8483] | **0,8701** [0,8147; 0,9214] |
| Đổi giới tính (40) | Recall@1 | 0,6750 | **0,8500** |
| Đổi giới tính (40) | mAP | 0,6265 | **0,8612** |
| Đổi giới tính (40) | Tỉ lệ đúng màu đích trong Top-10 | 44,75% | **63,25%** |
| Đổi màu (80) | mAP | 0,8748 | 0,8745 |

Có 32/120 cặp thay đổi AP: 31 cặp tăng, 1 cặp giảm ("chuyển sang màu đồng thanh", AP 0,153 → 0,133).

Bảng 6.10. Độ trễ của cấu hình mặc định trên giao diện trước và sau khi sửa (`scripts/run_latency_best_config.py`, `top_k = 10`, 3 lượt × bộ đánh giá, đơn vị ms).

| Luồng | Trước `p50 / p95 / p99` | Sau `p50 / p95 / p99` |
|---|---:|---:|
| Text→Ảnh `cfg_v5_11` | 28,62 / 80,30 / 97,77 | 25,03 / **34,17** / 51,15 |
| CIR Catalog `cir_v1_07` | 28,82 / 48,31 / 56,51 | 5,12 / **8,60** / 9,49 |
| CIR Upload `cir_v1_07` | 123,67 / 193,67 / 213,38 | 89,44 / **128,68** / 149,01 |
| Ảnh→Ảnh (RAM) | 90,49 / 152,25 / 166,00 | 84,82 / **117,53** / 134,32 |
| Ảnh→Ảnh (Disk) | 106,20 / 189,44 / 216,51 | 98,99 / **151,16** / 177,88 |

CIR nhanh hơn chủ yếu nhờ bỏ text encoder (mục 5). Các luồng khác giảm ít hơn, và trong đó có cả nhiễu đo: số đo Bảng 6.4 của `model_only` (không bị ảnh hưởng bởi lần sửa này) vẫn dao động từ 29,77 ms lên 43,27 ms giữa hai lần đo. Vì vậy chênh lệch dưới khoảng 10 ms ở p95 không nên coi là cải thiện thật.


### 6.9. Hai cấu hình được báo cáo và cách đọc số liệu

Dự án có hai bộ cấu hình suy luận cùng chạy trên một checkpoint vit-2, và hai báo cáo của dự án dùng hai bộ khác nhau nên đi đến kết luận khác nhau về chỉ tiêu Text→Ảnh:

- **Cấu hình chính thức `cfg_v5_09` / `cir_v1_05`** được khóa ở Pha 5c, *trước* khi chạy bộ đánh giá held-out v2 và `cir_eval_test`. Báo cáo này dùng chúng làm số chính thức, nên kết luận T2I là **Không đạt** (Bảng 6.6).
- **Cấu hình mặc định trên giao diện `cfg_v5_11` / `cir_v1_07`** được phát triển sau Pha 6 trên các tập truy vấn phát triển (DEV SET), được chọn dựa trên kết quả ở bộ Crawl v2, rồi mới chạy **một lần** trên held-out v2 và `cir_eval_test` (`scripts/run_best_config_official_eval.py`). Báo cáo bài tập lớn (`BAO_CAO_BAI_TAP_LON`) dùng cấu hình này, nên kết luận T2I là **Đạt**.

Bảng 6.11. Hai cấu hình trên cùng bộ đánh giá (checkpoint vit-2, `test_gallery`, depth 100, khoảng tin cậy 95% bootstrap 1.000 lần, seed 42; `reports/best_config_eval/summary.json`, `reports/crawl_v2_eval/vit2_sau_sua3/summary.json`).

| Bộ đánh giá | Chỉ số | `model_only` | Chính thức `cfg_v5_09` / `cir_v1_05` | Mặc định `cfg_v5_11` / `cir_v1_07` |
|---|---|---:|---:|---:|
| Held-out v2 (151 câu) | Recall@10 | 0,5629 | 0,7219 [0,6490; 0,7947] | **0,9868** [0,9669; 1,0000] |
| Held-out v2 (151 câu) | mAP | 0,2986 | 0,5719 [0,5014; 0,6446] | **0,9188** [0,8842; 0,9503] |
| `cir_eval_test` (120 cặp) | Recall@10 | — | 0,5500 [0,4665; 0,6333] | **0,9833** [0,9583; 1,0000] |
| `cir_eval_test` (120 cặp) | mAP | — | 0,2444 [0,1933; 0,3028] | **0,9825** [0,9590; 0,9987] |
| Crawl v2 T2I (250 câu) | Recall@10 / mAP@10 | — | 0,644 / 0,451 | 0,872 / 0,747 |
| Crawl v2 CIR (120 cặp) | Recall@10 / mAP@10 | — | 0,317 / 0,081 | 0,950 / 0,913 (0,891 nếu chấm chặt giới tính) |

Khi đọc bộ số của `cfg_v5_11` / `cir_v1_07` cần lưu ý:

1. **Mức tăng đến từ tầng suy luận, không từ mô hình.** Cùng checkpoint, cosine thuần (`model_only`) chỉ đạt Recall@10 = 0,5629. Phần tăng lên 0,9868 đến từ khôi phục dấu, parser v3, ràng buộc lĩnh vực/loại và bổ sung ứng viên cùng loại.
2. **Vòng tròn ground truth vẫn còn** (Mục 6.5): độ liên quan dựng từ chính ba thuộc tính loại, giới, màu mà các cấu hình này ràng buộc, nên có lợi cho chúng; với CIR, `cir_v1_07` gần như giữ nguyên các thuộc tính đúng như cách dựng ground truth.
3. **Số trên Crawl v2 là ước lượng lạc quan**, không phải phép thử chưa từng thấy: hai cấu hình được chọn dựa trên chính bộ này, và một lỗi parser ("giống vậy" → "váy") được sửa sau khi đã xem kết quả trên nó. Ngoài ra, khi chấm CIR trên Crawl v2 (`scripts/run_crawl_v2_eval.py`, chính sách giới tính `hybrid`), sản phẩm Unisex được tính là đúng cho yêu cầu "cho nam"/"cho nữ"; nếu chỉ tính đúng giới tính như `gt_product_ids` của chính bộ này và như `cir_eval_test`, Recall@1 và Recall@10 của `cir_v1_07` không đổi (0,933 và 0,950), còn mAP@10 giảm từ 0,913 xuống 0,891.
4. **Held-out v2 và `cir_eval_test` vẫn là phép đo chạy một lần** cho `cfg_v5_11` / `cir_v1_07`: các sửa lỗi ở Mục 6.8 đều được kiểm tra không làm đổi kết quả phân tích của câu nào trong hai bộ này, nên số trên không bị tinh chỉnh theo chúng.

### 6.10. Toàn bộ cấu hình và kết quả trên bộ ngoài miền Crawl v3 (26/11/2026)

Crawl v3 gồm 3.587 ảnh nhãn ok của 14 thương hiệu Việt Nam. Bộ này không trùng Crawl v2 hay catalog theo URL, SHA-1 và pHash (`reports/crawl_v3/dataset_summary.md`). Truy vấn được sinh một lần từ nhãn và khóa SHA-256 trước khi chạy (`eval/crawl_v3_eval_set.sha256`): 209 câu Text→Ảnh (109 câu ghép thuộc tính, trong đó 33 câu không dấu; 100 tên sản phẩm thật) và 120 cặp CIR (84 đổi màu, 36 đổi giới tính). Đánh giá chạy một lần với checkpoint vit-2 (`best_model.pt`, SHA-256 `5ceac018…cd22111`), không chỉnh parser hay cấu hình sau khi xem kết quả. Đáp án lấy từ nhãn crawl. Trên 300 ảnh duyệt tay, nhãn đúng loại 96,3%, đúng giới tính 96,7%, đúng màu 69,1% (`reports/crawl_v3/label_audit/`).

Bảng 6.12. Thành phần các cấu hình (`app/engine_service.py`, `config.yaml`).

| Luồng | Cấu hình | Thành phần |
|---|---|---|
| Text→Ảnh | `model_only` | Cosine SigLIP thuần, không parser |
| Text→Ảnh | `cfg_v5_01` | Parser + cộng điểm thuộc tính $\gamma = 1{,}5$, tier_soft |
| Text→Ảnh | `cfg_v5_09` | Parser + cộng điểm thuộc tính $\gamma = 1{,}0$, tier_soft (chính thức Pha 5c) |
| Text→Ảnh | `cfg_v5_10` | `cfg_v5_09` + phân loại 3 tầng, chặn kết quả lệch lĩnh vực |
| Text→Ảnh | `cfg_v5_11` | `cfg_v5_10` + khôi phục dấu trước khi encode, parser v3, bổ sung 30 ứng viên cùng loại, trọng số giới tính ×3 (mặc định giao diện) |
| CIR | `cir_v1_01` | Bộ nối ảnh + câu chỉnh sửa (huấn luyện bằng câu tiếng Anh), không parser |
| CIR | `cir_v1_05` | Bộ nối + cộng điểm thuộc tính C3 (chính thức Pha 5c) |
| CIR | `cir_v1_06` | Bộ nối + phân loại 3 tầng, giữ lĩnh vực/loại của ảnh tham chiếu |
| CIR | `cir_v1_07` | Vector ảnh tham chiếu (bỏ bộ nối), giữ loại/màu/giới gốc và đổi theo câu chỉnh sửa (giới tính tường minh ×5), loại ảnh gốc khỏi kết quả, parser v3 (mặc định giao diện) |
| Caption | A | Chỉ `InternVL2-2B` (8-bit) |
| Caption | B | `InternVL2-2B` + `Vintern-1B-v3_5` + nhãn catalog + `merge_v1.1` (đang dùng) |
| Caption | C | Chỉ `Vintern-1B-v3_5` (tham chiếu) |

Bảng 6.13. Text→Ảnh trên Crawl v3 (gallery 3.587 ảnh, top 10; `reports/crawl_v3_eval/summary.json`). Các cột P@10 là tỉ lệ kết quả trong top 10 đúng thuộc tính đó. "Lệch lĩnh vực" là tỉ lệ kết quả trong top 10 thuộc nhầm lĩnh vực sản phẩm.

| Cấu hình | R@1 | R@10 | mAP@10 | R@10 ghép thuộc tính | R@10 tên SP thật | R@10 không dấu | P@10 loại | P@10 giới | P@10 màu | Lệch lĩnh vực | p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `model_only` | 0,215 | 0,617 | 0,170 | 0,716 | 0,510 | 0,424 | 0,386 | 0,890 | 0,341 | 17,0% | 21,8 / 36,5 |
| `cfg_v5_01` | 0,665 | 0,756 | 0,488 | 0,890 | 0,610 | 0,788 | 0,568 | 0,985 | 0,715 | 16,7% | 27,1 / 52,8 |
| `cfg_v5_09` | 0,665 | 0,756 | 0,487 | 0,890 | 0,610 | 0,788 | 0,568 | 0,985 | 0,714 | 16,6% | 24,3 / 41,6 |
| `cfg_v5_10` | 0,756 | 0,828 | 0,621 | 0,945 | 0,700 | 0,939 | 0,708 | 0,941 | 0,696 | 1,9% | 26,3 / 42,5 |
| `cfg_v5_11` | **0,866** | **0,900** | **0,769** | **0,973** | **0,820** | **0,970** | **0,780** | **1,000** | **0,736** | **1,0%** | 30,1 / 49,5 |

So với `cfg_v5_09` (bootstrap 1.000 lần, seed 42): `cfg_v5_11` có ΔR@10 = +0,144 [+0,091; +0,201] và ΔmAP@10 = +0,282 [+0,231; +0,334]. `cfg_v5_10` có ΔR@10 = +0,072 [+0,029; +0,120]. `model_only` có ΔR@10 = −0,139 [−0,191; −0,091].

Bảng 6.14. CIR trên Crawl v3 (120 cặp, loại ảnh tham chiếu khỏi kết quả).

| Cấu hình | R@1 | R@10 | mAP@10 | R@10 đổi màu | R@10 đổi giới tính | P@10 loại | P@10 giới | P@10 màu | Lệch lĩnh vực | p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cir_v1_01` | 0,025 | 0,142 | 0,008 | 0,143 | 0,139 | 0,349 | 0,593 | 0,096 | 6,7% | 24,6 / 32,6 |
| `cir_v1_05` | 0,200 | 0,383 | 0,088 | 0,441 | 0,250 | 0,290 | 0,748 | 0,391 | 6,5% | 25,8 / 33,4 |
| `cir_v1_06` | 0,392 | 0,542 | 0,191 | 0,548 | 0,528 | 0,773 | 0,815 | 0,294 | 2,5% | 27,8 / 35,5 |
| `cir_v1_07` | **0,933** | **0,958** | **0,908** | **0,941** | **1,000** | **0,997** | **0,989** | **0,751** | **0,0%** | **8,9 / 16,9** |

So với `cir_v1_05`: `cir_v1_07` có ΔR@10 = +0,575 [+0,483; +0,667] và ΔmAP@10 = +0,819 [+0,766; +0,868]. `cir_v1_06` có ΔR@10 = +0,158 [+0,092; +0,233]. `cir_v1_01` có ΔR@10 = −0,242 [−0,317; −0,167].

Bảng 6.15. Dense caption trên 300 ảnh Crawl v3 duyệt tay (8-bit, greedy, `max_new_tokens=48`, seed 42; `reports/crawl_v3/caption_ab/`). Thuộc tính được trích từ caption bằng parser v3 rồi so với nhãn duyệt tay. Truy xuất caption→ảnh dùng cosine thuần trên gallery 3.587 ảnh. Cột “Có nhắc đúng màu” tính đúng khi caption nhắc màu đúng ở bất kỳ đâu; cột “Đúng cả 3” chặt hơn, đòi hỏi loại, giới tính và màu được nhắc đầu tiên đều đúng. Theo Luật D.5, các số truy xuất này không so trực tiếp với số liệu lúc huấn luyện.

| Cấu hình | Lặp đề bài | Caption trùng nhau | Token SigLIP trung vị / max | Vượt 128 token | Đúng loại | Đúng giới tính | Có nhắc đúng màu | Đúng cả 3 | R@1 | R@10 | MRR | Thời gian / ảnh | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 96,3% | 93,7% | 68 / 72 | 0% | 1,8% | 8,7% | 2,4% | 0% | 0% | 0,7% | 0,003 | 6,15 s | 3,44 GB |
| B | 0% | 0% | 125 / 128 | 0% | **96,1%** | **96,3%** | **87,8%** | **61,5%** | **4,3%** | **16,3%** | **0,090** | ≈ 14,8 s | 3,44 GB |
| C | 0% | 0% | 166 / 217 | 97,7% | 48,9% | 57,3% | 70,6% | 22,5% | 0% | 3,0% | 0,014 | 8,65 s | 1,51 GB |

B − A: đúng cả 3 +61,5 điểm [+55,4; +68,0], R@10 +15,7 điểm [+11,3; +19,7], MRR +0,087 [+0,065; +0,111]. Loại được chấm trên 282 ảnh và màu trên 245 ảnh, vì đã bỏ các nhãn parser không biểu diễn được và ảnh không có màu / nhiều màu. Đúng cả 3 được chấm trên 231 ảnh.

---

## 7. Lý do chọn thuật toán

Để đáp ứng yêu cầu về tính cập nhật của giải pháp và phù hợp với bài toán tra cứu đa phương thức tiếng Việt trên phần cứng hạn chế (GPU 4 GB VRAM), Bảng 7.1 so sánh ba nhóm thuật toán cốt lõi của hệ thống với các phương án truyền thống hoặc thay thế.

Bảng 7.1. So sánh các thuật toán được lựa chọn với các phương án thay thế.

| Hạng mục | Thuật toán chọn (Năm) | Phương án so sánh (Năm) | Ưu điểm cốt lõi của thuật toán chọn | Lý do phù hợp với bài toán TMĐT |
|---|---|---|---|---|
| Vision-Language Backbone | **SigLIP ViT-SO400M** — Sigmoid Loss (2023) [1] | CLIP — Softmax InfoNCE Loss (2021) [10] | Hàm mất mát sigmoid theo cặp độc lập từng phần tử, không cần chuẩn hóa toàn cục theo batch; hội tụ tốt hơn ở cả batch nhỏ và lớn | Phù hợp huấn luyện trên 1 GPU (batch 256), kết hợp dễ dàng với 3-Tier False-Negative Masking; vector 1152-d giữ chi tiết thị giác tốt |
| Dense Captioning | **InternVL2-2B** (2024) [4] (+ bổ trợ `Vintern-1B-v3_5` [5]) | BLIP / BLIP-2 (2022–2023) [2] | Hỗ trợ độ phân giải động (Dynamic High-Resolution), khả năng nhận diện chi tiết thời trang, chữ in trên áo và hoa văn vượt trội; chạy được ở 8-bit trên 4 GB VRAM (2,80 GB) | Đáp ứng đề cương `context.md`; kết hợp `Vintern` và `merge_v1` khắc phục rào cản giải mã tiếng Việt và đảm bảo chuẩn $\le 128$ token |
| Chỉ mục Vector | **FAISS IndexHNSWFlat** (2018/2020) [6, 7] | `IndexFlatIP` (vet cạn) và `IndexIVFFlat` (phân cụm) | Tìm kiếm đồ thị đa tầng $O(\log N)$ không cần bước train centroid như IVF; giữ nguyên vector gốc (không mất mát lượng tử hóa PQ) | Đạt ANN Recall@10 = `100,00%` so với Flat trên cả 1.290 và 38.646 vector với độ trễ chỉ `0,028–0,082 ms` (tìm theo lô; dưới `0,51 ms` khi tìm từng truy vấn), dư biên độ cho SLA $< 200$ ms |

---

## 8. Hạn chế và hướng phát triển

### 8.1. Các hạn chế chính hiện tồn tại
1. **Phụ thuộc vào tầng suy luận hybrid để đạt chỉ tiêu T2I:** Do bị khóa huấn luyện theo Luật 1, model thuần SigLIP (`R@10 = 0,5629`, `mAP = 0,2986`) chưa tự đạt chỉ tiêu nếu không có parser và điểm thưởng thuộc tính.
2. **Vòng tròn Ground Truth một phần:** Bộ kiểm thử chính thức đánh giá độ khớp trên 3 thuộc tính cấu trúc catalog; chưa có bộ đánh giá gán nhãn thủ công độc lập hoàn toàn trên ảnh ngoài miền (tập `data/external_test/` 94 bản ghi crawl từ 5 thương hiệu Việt Nam vẫn còn 21 bản ghi `needs_review`).
3. **Chất lượng CIR còn hạn chế, đặc biệt ở tác vụ đổi giới tính:** `UpgradedAttentionCIRCombiner` chưa qua huấn luyện chuyên biệt cho CIR; `cir_v1_05` đạt `R@10 = 0,5500` (chưa đạt ngưỡng 0,85 nếu áp chung) và không cải thiện được nhóm đổi giới tính ($n = 40$).
4. **Độ trễ đường Disk JPEG của CIR Upload sát ngưỡng 200 ms:** p95 = `191,64 ms` và p99 = `229,53 ms` (`cir_v1_05`; với `cir_v1_01` p95 = `203,81 ms`, đã vượt ngưỡng ở lần đo lại) do bước `Resize 224 + SiglipProcessor` và đọc/giải mã JPEG trên CPU (lần đo lại trên vit-2: khoảng `30%` và `17%` thời gian của `cir_v1_05`, Mục 6.2).
5. **Độ phủ và lỗi echo của Dense Caption `InternVL2-2B`:** Mới sinh dense caption cho tập `val` (1.884) và `test` (1.500), chưa chạy 37.354 ảnh `train`; nhánh `caption_A` thuần tiếng Việt bị lỗi lặp prompt (65,19%) và cắt cụt (32,02%).
6. **Thiếu log epoch chính xác của checkpoint SO400M:** Tệp `best_model.pt` chỉ chứa `state_dict` thuần nên không trích xuất được trực tiếp số epoch lưu checkpoint tốt nhất.

### 8.2. Hướng phát triển đề xuất
- **Giai đoạn ngắn hạn (giữ nguyên Luật 1 — không huấn luyện lại):**
  1. Hoàn tất duyệt nhãn 21 bản ghi `needs_review` trong tập tự crawl `data/external_test/` (5 thương hiệu Việt Nam) để đánh giá ngoài miền khách quan cho cả `cfg_v5_09` và `cfg_v5_10` (chặn sai lĩnh vực).
  2. Tối ưu tiền xử lý ảnh trên CPU/GPU (giải mã JPEG nhanh bằng thư viện tối ưu, giảm sao chép bộ nhớ, cache kết quả parser) nhằm kéo p95 và p99 của `CIR upload (Disk)` xuống dưới 150 ms, kèm kiểm định lại Parity Cosine $\ge 0,999$.
  3. Cải tiến pipeline `InternVL2-2B` theo hướng cho mô hình sinh mô tả thị giác bằng tiếng Anh (đã chứng minh sắc bén ở Pha 2) rồi dịch/ánh xạ thuộc tính có kiểm soát sang tiếng Việt để loại bỏ hoàn toàn lỗi echo đề bài.
- **Giai đoạn dài hạn (nếu mở khóa huấn luyện):**
  1. Fine-tune lại SigLIP ViT-SO400M với dữ liệu tăng cường tiếng Việt cả có dấu và không dấu cùng dense caption sạch để nâng trực tiếp hiệu năng `model_only` tiệm cận chỉ tiêu.
  2. Huấn luyện chuyên biệt nhánh `UpgradedAttentionCIRCombiner` với cặp ảnh–modifier tiếng Việt có cân bằng tác vụ đổi màu, đổi giới tính và đổi kiểu dáng, có ghi đầy đủ metadata epoch và nhật ký huấn luyện.

---

## 9. Kết luận

Đồ án đã xây dựng hoàn chỉnh và kiểm định nghiêm ngặt hệ thống tra cứu sản phẩm thời trang thương mại điện tử đa phương thức `Hoc_sau_ver4` kết hợp **SigLIP ViT-SO400M**, **Dense Captioning (`InternVL2-2B` + bổ trợ `Vintern-1B-v3_5`)**, **FAISS `IndexHNSWFlat`** và giao diện **Streamlit 4 luồng**, tuân thủ chặt chẽ nguyên tắc không huấn luyện lại checkpoint, không rò rỉ dữ liệu và báo cáo số liệu trung thực.

Trên **Official Test Gallery** ($N = 1.290$ sản phẩm chưa từng thấy khi huấn luyện checkpoint vit-1; với vit-2 chưa kiểm chứng được, xem Mục 2.3) với bộ **151 truy vấn unseen (`held-out v2`)**, hệ thống đề xuất `cfg_v5_09` đạt **Recall@10 = `0,7219`** `[0,6490; 0,7947]` (chưa đạt ngưỡng $\ge 0,85$), **Text→Image mAP = `0,5719`** `[0,5014; 0,6446]` (chưa đạt ngưỡng $\ge 0,75$), xử lý tiếng Việt có dấu (`R@10 = 0,8941`) tốt hơn hẳn không dấu (`R@10 = 0,5000`), đồng thời giảm mạnh hiện tượng hubness (skewness từ `3,6393` xuống `2,3776`). Về độ trễ, cả **4/4 luồng trên đường RAM PIL** đều đạt chuẩn SLA $< 200$ ms p95 (`36,46 ms` cho Text→Ảnh, `119,26 ms` cho Ảnh→Ảnh, `39,33 ms` cho CIR Catalog và `152,85 ms` cho CIR Upload). Ứng dụng Streamlit 4 luồng cùng 249 kiểm thử tự động `pytest` đạt (2 bỏ qua) hoạt động ổn định trong giới hạn 1,72 GB / 4 GB VRAM.

Với cấu hình mặc định trên giao diện `cfg_v5_11` / `cir_v1_07` (chọn sau Pha 6 dựa trên bộ Crawl v2 rồi chạy một lần trên cùng bộ held-out v2 và `cir_eval_test`), hệ thống đạt Recall@10 = `0,9868`, mAP = `0,9188` cho Text→Ảnh và Recall@10 = `0,9833` cho CIR; cách đọc và các giới hạn của bộ số này nêu ở Mục 6.9.

Bên cạnh các chỉ tiêu đã đạt, báo cáo cũng ghi nhận minh bạch các giới hạn thực tế: mức cải thiện T2I chủ yếu đến từ tầng suy luận hybrid (model thuần đạt `R@10 = 0,5629`, `mAP = 0,2986`) nhưng `cfg_v5_09` vẫn chưa đạt ngưỡng T2I, tồn tại yếu tố vòng tròn thuộc tính trong ground truth cấu trúc, chức năng mở rộng CIR mới chỉ đạt `Recall@10 = 0,5500` (chưa đạt nếu áp ngưỡng 0,85 và còn yếu ở đổi giới tính), đường đọc đĩa JPEG của CIR Upload có run sát ngưỡng 200 ms, và tập tự crawl ngoài miền Việt Nam (`data/external_test/`) cần hoàn tất duyệt 21/94 nhãn để thực hiện đánh giá tổng quát hóa trong bước tiếp theo.

---

## 10. Tài liệu tham khảo

[1] X. Zhai, B. Mustafa, A. Kolesnikov, and L. Beyer, "Sigmoid Loss for Language Image Pre-Training," in *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2023, pp. 11975–11986.

[2] J. Li, D. Li, S. Savarese, and S. Hoi, "BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models," in *Proceedings of the 40th International Conference on Machine Learning (ICML)*, 2023, pp. 19730–19742.

[3] A. Baldrati, M. Bertini, T. Uricchio, and A. Del Bimbo, "Effective Conditioned and Composed Image Retrieval Combining CLIP-Based Features," in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022, pp. 21466–21474. (Kèm phiên bản mở rộng: "Composed Image Retrieval using Contrastive Learning and Task-Oriented CLIP-Based Features," *ACM Transactions on Multimedia Computing, Communications and Applications*, 2023).

[4] Z. Chen, W. Wang, H. Tian, S. Ye, Z. Gao, E. Cui, W. Tong, K. Hu, J. Luo, Z. Ma, J. Ma, J. Wang, X. Dong, H. Yan, H. Guo, C. He, B. Shi, Z. Jin, C. Xu, B. Wang, X. Wei, W. Li, W. Zhang, B. Zhang, P. Cai, L. Wen, X. Yan, M. Dou, L. Lu, X. Zhu, T. Lu, D. Lin, Y. Qiao, J. Dai, and W. Wang, "How Far Are We to GPT-4V? Closing the Gap to Commercial Multimodal Models with Open-Source Suites," *arXiv preprint arXiv:2404.16821*, 2024 (tài liệu nền tảng dòng mô hình InternVL2, `OpenGVLab/InternVL2-2B`).

[5] K. T. Doan, B. G. Huynh, D. T. Hoang, T. D. Pham, N. H. Pham, Q. T. M. Nguyen, B. Q. Vo, and S. N. Hoang, "Vintern-1B: An Efficient Multimodal Large Language Model for Vietnamese," *arXiv preprint arXiv:2408.12480*, 2024 (mô hình bổ trợ `5CD-AI/Vintern-1B-v3_5` [CẦN KIỂM TRA: xác minh mã arXiv và danh sách tác giả đầy đủ của phiên bản v3.5 trên Hugging Face]).

[6] Y. A. Malkov and D. A. Yashunin, "Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs," *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, vol. 42, no. 4, pp. 824–836, 2020 (bản tiền ấn phẩm arXiv:1603.09320, 2016/2018).

[7] M. Douze, A. Guzhva, C. Deng, J. Johnson, G. Szilvasy, P.-E. Mazaré, M. Lomeli, L. Hosseini, and H. Jégou, "The Faiss library," *arXiv preprint arXiv:2401.08281*, 2024 (kế thừa từ J. Johnson, M. Douze, and H. Jégou, "Billion-scale similarity search with GPUs," *IEEE Transactions on Big Data*, 2019).

[8] P. Aggarwal, "Fashion Product Images Dataset," Kaggle, 2019. Trực tuyến: https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset (giấy phép CC0: Public Domain).

[9] K. E. Ak, J. H. Lim, J. Y. Tham, and A. A. Kassim, "Efficient Multi-Attribute Similarity Learning Towards Attribute-Based Fashion Search," in *Proceedings of the IEEE Winter Conference on Applications of Computer Vision (WACV)*, 2018, pp. 1671–1679 (giới thiệu bộ dữ liệu Shopping100k).

[10] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, and I. Sutskever, "Learning Transferable Visual Models From Natural Language Supervision," in *Proceedings of the 38th International Conference on Machine Learning (ICML)*, 2021, pp. 8748–8763.

---

## 11. Phụ lục: Checklist đối chiếu yêu cầu giảng viên

Bảng 11.1 đối chiếu trực tiếp 4 nhóm yêu cầu từ slide "Lưu ý về bài tập lớn" với nội dung đã triển khai trong báo cáo và kho mã nguồn `Hoc_sau_ver4`.

Bảng 11.1. Checklist đối chiếu yêu cầu của giảng viên.

| STT | Yêu cầu của giảng viên | Mục đáp ứng trong báo cáo | Trạng thái | Ghi chú hoàn thiện |
|---:|---|---|---|---|
| 1.1 | Có báo cáo (bản in + bản mềm), không chép trên mạng, đủ số trang | Toàn bộ Mục 1–11 (`docs/BAO_CAO_PIPELINE.md` + 6 hình PNG trong `docs/figures/`) | Đã có | Viết mới từ số liệu thực nghiệm; cần điền tên SV/nhóm và chuyển sang Word để in |
| 1.2 | Chương trình chạy đúng theo yêu cầu của bài tập | Mục 4 (đặc tả 4 luồng), `app/main.py`, `README_run.md`, 249 `pytest` PASS (2 skipped) | Đã có | Chạy cục bộ trên Streamlit cổng 8501, có Hash Guard và smoke test 4 luồng |
| 1.3 | Chương trình chạy với dữ liệu tự sưu tập và có kết luận về độ chính xác | Mục 2.1 (tập crawl 5 thương hiệu VN + bộ truy vấn tự biên soạn), Mục 6 & Mục 9 | Đã có (một phần WIP) | Đã có kết luận độ chính xác đầy đủ trên `held-out v2` và `cir_eval_test`; tập `external_test` còn 21/94 nhãn `needs_review` |
| 2 | Giải pháp (thuật toán) cập nhật, đúng yêu cầu bài tập | Mục 1.3, Mục 4, Mục 7 (SigLIP 2023, InternVL2 2024, HNSW) | Đã có | Bám sát đề cương `docs/context.md`, kèm bảng so sánh lý do chọn thuật toán |
| 3 | Có thể chọn lại nếu không làm được (ngay lập tức) | Mục 1.2, Mục 6.5, Mục 8 (báo cáo trung thực phần đạt và chưa đạt) | Đã có | Đạt chỉ tiêu SLA, chưa đạt chỉ tiêu T2I; ghi nhận minh bạch giới hạn CIR thay vì che giấu |
| 4 | Báo cáo phải có: sơ đồ các bước hệ thống, kết luận, tài liệu tham khảo | Mục 3 (Hình 3.1–3.3, Mermaid + PNG), Mục 9 (Kết luận), Mục 10 (10 tài liệu tham khảo) | Đã có | Đầy đủ cả 3 thành phần bắt buộc, định dạng tương thích xuất Word |
