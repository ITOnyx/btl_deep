# 04 — Đánh giá trên benchmark công khai

Pha 4 · tạo 04/12/2026 · commit `4ae697e` (cây làm việc chưa commit phần Pha 4) · seed 42.
Số liệu kiểm kê: `reports/hoan_thien/data/bench_41_inventory.json`. Các tệp thăm dò (danh sách URL, nhãn test) chỉ tải vào scratchpad, chưa ghi gì vào `data/`.

## Kế hoạch (4.1, chờ duyệt)

### 1. Hiện trạng trên máy

| | DeepFashion In-shop | Fashion200K | FashionIQ |
|---|---|---|---|
| Có sẵn trên máy (ổ C, ổ D, cache HF) | Không | Không | Không |
| Luồng đánh giá | Ảnh→Ảnh | Text→Ảnh | CIR (ảnh + câu sửa) |
| Nguồn chính thức | mmlab.ie.cuhk.edu.hk/projects/DeepFashion, Google Drive của MMLAB | github.com/xthan/fashion-200k, Google Drive của tác giả | github.com/XiaoxiaoGuo/fashion-iq (caption, split); ảnh: danh sách URL Amazon trong github.com/hongwang600/fashion-iq-metadata (README chính thức trỏ tới) |
| Giấy phép | Chỉ nghiên cứu phi thương mại; ảnh **mã hóa**, mật khẩu cấp sau khi gửi Release Agreement đã ký từ email tổ chức | Apache-2.0 (tệp LICENSE, © 2017 Xintong Han) | CDLA (README không ghi phiên bản) |
| Cần người dùng làm gì | **Có: đăng ký** (ký thỏa thuận gửi email trường) | Không | Không |

Dung lượng trống: ổ D 72 GB, ổ C 27 GB. Tổng tải dự kiến cho Fashion200K + FashionIQ ≈ 1,1 GB, sau đó vẫn còn > 70 GB, nên không chạm ngưỡng dừng 10 GB.

Bản dịch: `vinai/vinai-translate-en2vi-v2` có đủ trọng số trong cache (1,6 GB, revision `82f8c91…`); `nllb-200-distilled-600M` chỉ có tokenizer, không có trọng số.

### 2. Phần tối thiểu cần tải và dung lượng

| Bộ | Tải gì | Không tải | Số lượng | Dung lượng |
|---|---|---|---|---|
| Fashion200K | 5 tệp `labels/*_test_detect_all.txt` (Drive chính thức) + ảnh test theo `image_urls.txt` (50 MB) | ảnh train (≈ 172 nghìn), thư mục `detection/` | 29.789 ảnh test, 10.665 sản phẩm | ≈ 0,86 GB (đo: trung bình 28,4 KB/ảnh trên 40 ảnh mẫu) |
| FashionIQ | `captions/cap.*.val.json`, `image_splits/split.*.val.json` + ảnh val theo `asin2url.*.txt` | train, test (test không có nhãn đích) | 15.536 ảnh val, 6.016 cặp (dress 2.017 / shirt 2.038 / toptee 1.961) | ≈ 0,21 GB (đo: 13,4 KB/ảnh trên 44 ảnh mẫu) |
| DeepFashion In-shop | `Img/img.zip` (bản thường, không tải `img_highres`), `Eval/list_eval_partition.txt`, `Anno/` phần cần | ảnh độ phân giải cao | 52.712 ảnh, 7.982 sản phẩm; số query/gallery đọc từ `list_eval_partition.txt` | CHƯA XÁC MINH (chỉ biết sau khi có quyền tải) |
| Index (4 cấu hình × 2 bộ) | vector 1152 chiều float32 + HNSW | | ≈ 45 nghìn ảnh × 4 | ≈ 1 GB |

Kết quả thăm dò (không tải ảnh hàng loạt, chỉ thử từng ảnh):
- Fashion200K: Drive chính thức **không còn** `women.tar.gz`, chỉ còn `detection/`, `labels/`, `image_urls.txt`. Link ảnh Lyst (2016) vẫn sống: 30/30 ảnh mẫu.
- FashionIQ: mọi ảnh val đều có URL; link Amazon sống 59/60 ảnh mẫu. Ảnh nào chết sẽ ghi lại; cặp thiếu ảnh bị loại và báo số cặp bị loại theo loại.
- Bản sao Marqo/fashion200k trên HF (201.624 ảnh, 3,47 GB, Apache-2.0) **không có cột split**, phải tải cả phần train. Không dùng nếu link chính thức còn tải được.

### 3. Giao thức sẽ dùng

| Bộ | Gallery | Truy vấn | Ground truth | Chỉ số | Nguồn giao thức |
|---|---|---|---|---|---|
| DeepFashion In-shop | ảnh `gallery` trong `list_eval_partition.txt` (split test) | mỗi ảnh `query` | ảnh gallery cùng `item_id` | Recall@1/10/20/50 (= hit@K, trùng định nghĩa `compute_recall_at_k` của dự án) + mAP@10 | Liu và cộng sự, CVPR 2016; định dạng tệp theo README trong Drive |
| Fashion200K | 29.789 ảnh test | mỗi mô tả sản phẩm duy nhất (chữ thường, bỏ khoảng trắng thừa): 9.853 câu, trung vị 5 từ | mọi ảnh test có mô tả trùng khít (261 mô tả trải trên ≥ 2 sản phẩm) | Recall@1/10/50 + mAP@10 | **Không có giao thức Text→Ảnh chính thức tải được.** `test_queries.txt` của TIRG (vốn cho CIR) báo AccessDenied ngày 04/12/2026. Giao thức trên là của dự án, ghi rõ "không theo giao thức công bố" và không so trực tiếp với số bài báo |
| FashionIQ | ảnh `split.<loại>.val.json` của đúng loại, bỏ ảnh tham chiếu khỏi gallery của truy vấn đó | ảnh tham chiếu (`candidate`) + 2 caption ghép thành một câu | ảnh `target` | Recall@10/50 từng loại + trung bình 3 loại | Wu và cộng sự, CVPR 2021; cách ghép 2 caption theo quy ước của CLIP4Cir (Baldrati và cộng sự) — CHƯA XÁC MINH bảng/trang cụ thể |

Ghi chú:
- Split test FashionIQ không có trường `target` (đã kiểm `cap.shirt.test.json`), nên chỉ dùng val. Không chỉnh gì trên val rồi đo lại: mọi chỉnh tham số (cách ghép CIR, câu dịch) làm trên tập dev của bộ crawl đầu tiên theo Luật đánh giá, val FashionIQ chạy một lần cho mỗi cấu hình đã khóa.
- Fashion200K có ~29% câu chỉ có 1 ảnh đúng; R@K ở đây gần với "tìm đúng sản phẩm" hơn là "tìm đúng thuộc tính".
- Kiểm rò rỉ (4.2): SHA-1 + pHash giữa ảnh benchmark và dữ liệu train (Kaggle/Myntra, Shopping100k). Shopping100k thu từ nhiều trang bán, nên có thể trùng ảnh Lyst/Amazon; nếu trùng sẽ báo cả bản đầy đủ và bản đã loại trùng.

### 4. DeepFashion: cần người dùng đăng ký

Agent không tự tải được, cũng không dùng bản sao lại trên HF/Kaggle (giấy phép cấm sao chép lại, ảnh gốc có mật khẩu).

Việc anh cần làm:
1. Tải và ký DeepFashion Release Agreement tại trang mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html.
2. Gửi từ **email trường** tới Ziwei Liu (zwliu.hust@gmail.com), cc Ping Luo (pluo@ie.cuhk.edu.hk), tiêu đề "DeepFashion Agreement". Họ duyệt rồi trả mật khẩu giải nén. Thời gian phản hồi không xác định.
3. Từ thư mục "In-shop Clothes Retrieval Benchmark" trên Drive của MMLAB, tải `Img/img.zip`, thư mục `Eval/` và `Anno/` rồi đặt vào:
   ```
   data/public_benchmarks/deepfashion_inshop/Img/img.zip
   data/public_benchmarks/deepfashion_inshop/Eval/list_eval_partition.txt
   data/public_benchmarks/deepfashion_inshop/Anno/...
   data/public_benchmarks/deepfashion_inshop/PASSWORD.txt   (mật khẩu; không commit)
   ```

Trong lúc chờ, Pha 4 chạy Fashion200K và FashionIQ trước.

### 5. Phương án dự phòng

| Tình huống | Dự phòng | Ghi trong báo cáo |
|---|---|---|
| Không có DeepFashion trước hạn | Ảnh→Ảnh trên Fashion200K test: truy vấn = 1 ảnh của sản phẩm có ≥ 2 ảnh, gallery = các ảnh test còn lại, đúng = cùng sản phẩm | "không theo giao thức chuẩn" |
| Link Lyst chết hàng loạt khi tải thật (> 5%) | Marqo/fashion200k (3,47 GB), lọc ảnh test theo đường dẫn trong `labels/*_test_*` nếu khớp được; nếu không khớp thì báo, không tự đặt split | nêu nguồn bản sao |
| Link Amazon của FashionIQ chết > 5% | Đo trên các cặp còn đủ ảnh, báo tỉ lệ cặp bị loại theo loại | "tập con val" |

### 6. Cấu hình, ngôn ngữ, ước tính thời gian

- B0–B3 (SigLIP2 gốc / SigLIP2 fine-tune / SigLIP fine-tune / SigLIP gốc), Model thuần, cosine.
- Hệ thống (`cfg_v5_11`, `cir_v1_08`): Fashion200K có loại (5 loại, từ tên tệp) và màu nằm trong mô tả, nhưng không có giới (toàn nữ) và màu không phải nhãn riêng. Dự kiến ghi "không áp dụng: thiếu nhãn thuộc tính"; sẽ xác nhận ở 4.3 trước khi quyết định.
- Dịch EN→VI: đề xuất `vinai/vinai-translate-en2vi-v2` (mô hình dịch chuyên dụng, đã có trong cache) thay vì InternVL2-2B chế độ chữ. Dịch **toàn bộ** 9.853 câu Fashion200K + 12.032 caption FashionIQ (≈ 22 nghìn câu); nếu đo tốc độ thấy > 2 giờ thì chuyển sang tập con seed 42 ≥ 1.000 câu mỗi bộ. Chấm tay 50 câu.
- Embed: ≈ 45 nghìn ảnh × 4 checkpoint trên RTX 2050; tốc độ sẽ đo ở bước parity trước khi chạy hàng loạt.

### 7. Cần anh quyết định

1. DeepFashion: anh có đăng ký bằng email trường không? Nếu không kịp, dùng dự phòng Ảnh→Ảnh trên Fashion200K.
2. Fashion200K: tải ảnh test từ URL chính thức (≈ 0,86 GB, đề xuất) hay dùng bản Marqo (3,47 GB, có cả train)?
3. Fashion200K Text→Ảnh: đồng ý giao thức "mô tả trùng khít" của dự án (ghi rõ không phải giao thức công bố)?
4. Dịch bằng `vinai-translate-en2vi-v2`, dịch toàn bộ (đề xuất)?
5. FashionIQ: tải ảnh val từ URL Amazon theo `asin2url` của repo mà README chính thức trỏ tới (đề xuất)?

## Môi trường chạy và đường nạp mô hình (4.2)

### Môi trường theo cấu hình

| Cấu hình | Python | transformers | Lý do |
|---|---|---|---|
| B0, B1 (SigLIP2) | `.venv_siglip2` | 5.25.0 | SigLIP2 cần transformers ≥ 4.49 |
| B2, B3 (SigLIP) | Python hệ thống 3.12 | 4.46.3 | Parity B2 với index SigLIP cũ **không đạt** trên transformers 5.25 (cosine min 0,996037; 2/200 < 0,999) nhưng **đạt** trên 4.46.3 (min 0,999985; 0/200) — cùng môi trường đã dựng index SigLIP cũ. Script dựng index từ chối chạy sai môi trường. |

Parity trước khi embed (200 ảnh, seed 42, fp16, batch 16): `reports/hoan_thien/data/bench_parity_index.json`, `bench_parity_index_sysPython.json`, `bench_parity_bench_venv.json`, `bench_parity_bench_sys.json`.

| | So với index đã có (min / mean) | Batch 16 vs batch 1 trên ảnh FashionIQ (min / mean) |
|---|---|---|
| B0 | — (mô hình gốc, không có index cũ) | 0,999787 / 0,999994 |
| B1 | `index/crawl_v2_test_gallery`: 0,999951 / 0,999999 | 0,999603 / 0,999978 |
| B2 | `index/_backup_vit2/crawl_v2_test_gallery`: 0,999985 / 1,000000 | 0,999725 / 0,999984 |
| B3 | — | 0,999822 / 0,999993 |

### Đường nạp ít RAM (sửa ngày 04/12/2026, người dùng duyệt)

Lý do: chuỗi chạy nền bị Claude Code dừng 2 lần vì máy thiếu RAM (RAM trống ≈ 9 GB / 15,7 GB), lần sau dừng đúng lúc nạp B2.
Chỉ sửa `src/eval/benchmarks/encoders.py` (đường nạp của benchmark); không sửa `app/`, `src/model/`, engine.

- `load_checkpoint_lowmem`: cùng Hash Guard, cùng số vị trí token lấy từ checkpoint, cùng `expand_siglip_position_embeddings`, cùng bỏ khóa `position_ids`, cùng ngữ nghĩa `load_state_dict(strict=False)` như `load_siglip_model`; khác ở cách nạp: mô hình gốc tạo thẳng ở fp16 (`_BenchSigLIP`, kế thừa nguyên `encode_image`/`encode_text` của `HighlyEffectiveSigLIP`) và đưa lên GPU trước, `torch.load(mmap=True, weights_only=True)`, chép **từng tensor** fp32 vào tham số fp16 trên GPU (`param.copy_`), xóa `state_dict` ngay (`del` + `gc.collect()`).
- Đã thử `load_state_dict(assign=True)` như đề xuất ban đầu: không giảm đỉnh vì sau đó phải ép kiểu cả mô hình fp32 trên CPU (đo theo giai đoạn: working set 2,8 → 9,1 GB ở bước `.to(float16)`), nên thay bằng chép từng tensor.
- Đường cũ giữ sau cờ `BenchEncoder(..., low_mem=False)` để so.
- Mỗi cấu hình chạy trong một tiến trình riêng; `close()` gọi `del model`, `gc.collect()`, `torch.cuda.empty_cache()`.

Đỉnh RAM của bước **nạp** (mỗi lần một tiến trình mới; Windows API `GetProcessMemoryInfo` qua ctypes — cùng bộ đếm psutil dùng trên Windows, vì `.venv_siglip2` không có psutil và không cài thêm gói; lấy mẫu 0,5 s + đỉnh do Windows ghi). Nguồn: `reports/hoan_thien/data/bench_ram_load.json`, script `scripts/p4_ram_load.py`.

| | Đường nạp | Thời gian nạp | Working set đỉnh (Windows) | Private đỉnh (Windows) | Sau khi nạp: working set / private | VRAM |
|---|---|---:|---:|---:|---:|---:|
| B1 | cũ | 21,9 s | 9,09 GB | 15,00 GB | 3,42 / 6,81 GB | 2,16 GB |
| B1 | mới | 22,2 s | **6,98 GB** | 11,41 GB | 2,95 / 6,73 GB | 2,16 GB |
| B2 | cũ | 13,2 s | 7,38 GB | 12,86 GB | 2,62 / 5,53 GB | 1,68 GB |
| B2 | mới | 13,4 s | **5,44 GB** | 14,74 GB | 1,36 / 4,35 GB | 1,68 GB |

- Working set (RAM vật lý) đỉnh giảm 2,1 GB (B1) và 1,9 GB (B2).
- Private (bộ nhớ cam kết) **không giảm tương ứng**: B1 giảm 3,6 GB, B2 còn **tăng** 1,9 GB. Phần lớn là cam kết cho vùng ánh xạ tệp checkpoint (`mmap` copy-on-write trên Windows: +4,3 GB ngay sau `torch.load`, đo theo giai đoạn) — tính vào giới hạn cam kết/tệp trang chứ không chiếm RAM vật lý. Với B2, transformers 4.46 nạp mô hình gốc ở fp16 tốn cam kết hơn.

Kiểm chứng tương đương (trước khi chạy tiếp):

| | Kiểm | Kết quả |
|---|---|---|
| B1, B2 | SHA-256 từng tensor của `state_dict` sau khi nạp, đường cũ vs mới | **trùng khít** cả 908 tensor (dấu tổng B1 `94faa69d…`, B2 `bcc6c48b…`; `reports/hoan_thien/data/bench_ram_load_digests/`) |
| B1 | 200 ảnh (seed 42, batch 16) mã hóa lại bằng đường mới vs vector trong `index/bench_fashion200k_B1` | min 0,999967, mean 0,999999, 0 ảnh < 0,999 — đạt |
| B2 | SHA-256 checkpoint, số tensor, 200 ảnh vs `index/bench_fashioniq_B2` | `5ceac018…` khớp, 908 tensor, min 0,999904, mean 0,999999, 0 < 0,999 — đạt |
| B0, B3 (thêm) | 200 ảnh vs `index/bench_fashion200k_B0`, `index/bench_fashioniq_B3` (đường tạo mô hình gốc cũng đổi sang fp16) | min 0,999988 / 0,999988 — đạt |

Nguồn: `reports/hoan_thien/data/bench_lowmem_parity.json`, script `scripts/p4_lowmem_parity.py`. Cosine không tròn 1 dù trọng số trùng khít là do gom batch khác lúc dựng index (sai số fp16). Index dựng trước khi sửa (FashionIQ B0–B3, Fashion200K B0, B1) giữ nguyên, không dựng lại.

### Chạy tiếp được khi bị dừng

`scripts/p4_run_all.sh` chạy lần lượt mọi bước; chạy lại thì phần đã xong được bỏ qua: dựng index lưu theo shard 2.048 ảnh (bội của batch 16 nên vector giống chạy liền một mạch) và kiểm hash danh sách ảnh trước khi dùng shard cũ; đánh giá ghi kết quả sau mỗi hạng mục; đo độ trễ ghi sau mỗi lượt.

---

## Tải dữ liệu, kiểm rò rỉ và dịch EN→VI (4.2)

### Dữ liệu tải được & kiểm rò rỉ với tập huấn luyện (`merged_dataset`, 139.139 ảnh)

Nguồn: `data/public_benchmarks/*/download_summary.json`, `leakage_summary.json`, `reports/hoan_thien/data/bench_index_sanity.json`.

| Bộ | Yêu cầu tải | Tải được (`ok`) | Lỗi HTTP | Thiếu URL | Trùng SHA-1 với train | Trùng pHash (Hamming ≤ 1) với train | Tỉ lệ rò rỉ | Sanity 8 index (B0–B3) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Fashion200K test | 29.787 | **29.786** (99,997%) | 1 | 0 | 0 | 6 (khớp 13 ảnh Kaggle) | 0,020% | Đạt (4/4: 100/100) |
| FashionIQ val | 15.415 | **14.975** (97,15%) | 440 | 0 | 0 | 2 (khớp 2 ảnh Kaggle) | 0,013% | Đạt sau tie-rule (12/12 sub-index; dress 3.653, shirt 6.182, toptee 5.140) |
| DeepFashion In-shop | — | Chưa có (chờ thỏa thuận) | — | — | — | — | — | Dùng dự phòng Fashion200K Ảnh→Ảnh |

- Số cặp FashionIQ val giữ lại sau khi loại cặp thiếu ảnh tham chiếu/đích: `dress` **1.861/2.017** (bỏ 57 thiếu tham chiếu, 86 thiếu đích, 13 thiếu cả hai), `shirt` **1.941/2.038** (bỏ 55/39/3), `toptee` **1.867/1.961** (bỏ 56/36/2); tổng **5.669/6.016** (94,23%).

### Dịch EN→VI và chấm tay 50 câu

Nguồn: `reports/hoan_thien/data/bench_translations_*.json`, `bench_translation_review_*.json`.

| Bộ | Mô hình dịch | Revision | Tham số sinh | Số câu dịch | Thời gian (RTX 2050, fp16) | Chấm tay 25 câu (seed 42): Đúng (D) / Sai thuộc tính (T) / Sai hẳn (S) | Lỗi hệ thống ghi nhận |
|---|---|---|---|---:|---:|---|---|
| Fashion200K T2I | `vinai/vinai-translate-en2vi-v2` | `82f8c91b…` | `num_beams=5`, `early_stopping=true`, `max_new_tokens=96` | 9.853 | 333,2 s | **13 / 12 / 0** | `"top"` → `"đầu"` ở 872/1.085 câu có `"top"` (80,4%; 8,85% toàn bộ); `"gown"` → `"áo choàng"` ở 285/318 câu |
| FashionIQ CIR | `vinai/vinai-translate-en2vi-v2` | `82f8c91b…` | `num_beams=5`, `early_stopping=true`, `max_new_tokens=96` | 5.975 câu duy nhất | 348,0 s | **15 / 10 / 0** | `"lighter"` → `"nhẹ hơn"` (thay vì sáng màu hơn), `"solid"` → `"rắn"`, `"belt"` → `"vành đai"`, `"more revealing"` → `"tiết lộ nhiều hơn"` |

- Giữ nguyên bản dịch đầu ra của `vinai-translate-en2vi-v2` (không sửa tay); sau dịch chuyển chữ thường qua `SigLIPPreprocessor` cho B0/B1.

---

## Tách mã hóa khỏi đánh giá (4.A)

### Kiến trúc tách hai bước

- **Bước mã hóa (`scripts/p4_encode_queries.py`)**: mỗi cấu hình B0–B3 chạy một lệnh tiền cảnh riêng, nạp mô hình **một lần** bằng đường ít RAM (`BenchEncoder(..., low_mem=True)`), mã hóa toàn bộ câu truy vấn EN/VI cho Fashion200K và FashionIQ; riêng B1/B2 tính thêm vector `cir_combiner(iv, tv)` với `iv` đọc từ `image_embeddings.npy` của index (không mã hóa lại ảnh). Lưu `.npy` + `manifest.json` (`checkpoint_hash`, `qids_sha256`, `texts_sha256`, `gallery_manifest_sha256`, `seed=42`) tại `index/bench_query_cache/<code>/`. Mục hợp lệ tự bỏ qua (không nạp mô hình).
- **Bước đánh giá (`scripts/p4_eval_from_cache.py`)**: chỉ đọc `.npy` đã xác thực manifest + Hash Guard và chỉ mục FAISS, **không nạp mô hình hay `torch`/`transformers`**.

### Kiểm chứng tương đương trước khi chạy toàn bộ

Đối chiếu đường mới (`p4_encode_queries.py` + `p4_eval_from_cache.py`) vs đường cũ (`p4_eval_bench.py`) trên **B1, FashionIQ (`dress`), 200 truy vấn đầu**, đủ 4 cách ghép × 2 ngôn ngữ × 2 biến thể gallery (nguồn: `reports/hoan_thien/data/bench_4a_verify_b1_dress200.json`, script `scripts/p4_verify_decoupled.py`):

| Hạng mục kiểm (14 tổ hợp) | Sai khác vector lớn nhất | Top-50 trùng khít | Sai khác chỉ số (R@1/10/50, AP@10) | Kết quả |
|---|---:|---:|---:|---|
| `img` (EN/NA), `text` (EN/VI), `sum` (EN/VI), `combiner` (EN/VI) × `{bo_tham_chieu, clip4cir}` | **0,00e+00** | **200/200** ở cả 14/14 tổ hợp | **0,0000** | **Đạt 14/14** |

### Đỉnh RAM của bước mã hóa và bước đánh giá (mẫu 0,5 s)

Nguồn: `reports/hoan_thien/data/bench_ram_4a.json` (dùng `psutil` trên Python hệ thống cho B2/B3; `win32_K32GetProcessMemoryInfo` trên `.venv_siglip2` cho B0/B1 và bước đánh giá do `.venv_siglip2` không cài `psutil`).

| Bước | Cấu hình | Nạp mô hình | Thời gian | RAM trống trước | Working set đỉnh (mẫu 0,5 s / OS Peak) | Private đỉnh (mẫu 0,5 s / OS Peak) | VRAM cấp phát đỉnh |
|---|---|---|---:|---:|---:|---:|---:|
| Mã hóa (`p4_encode_queries.py`) | B0 | Có | 292,9 s | 6,96 GB | 3,39 / 3,40 GB | 7,44 / 7,46 GB | 2,27 GB |
| Mã hóa (`p4_encode_queries.py`) | B1 | Có | 274,3 s | 6,33 GB | 6,55 / 7,04 GB | 11,44 / 11,44 GB | 2,27 GB |
| Mã hóa (`p4_encode_queries.py`) | B2 | Có | 580,5 s | 7,02 GB | 4,91 / 5,47 GB | 13,58 / 14,77 GB | 1,89 GB |
| Mã hóa (`p4_encode_queries.py`) | B3 | Có | 89,0 s | 7,02 GB | 5,07 / 5,47 GB | 10,27 / 11,45 GB | 1,71 GB |
| Đánh giá (`p4_eval_from_cache.py`) | B0–B3 (cả 2 bộ) | **Không** | 160,2 s | 7,64 GB | **0,76 / 0,76 GB** | **2,47 / 2,47 GB** | 0 GB (CPU) |

---

## Cấu hình đánh giá (4.B)

| Mã | Mô tả | Backbone / Checkpoint | Ngôn ngữ & tiền xử lý text | Môi trường |
|---|---|---|---|---|
| **B0** | SigLIP2 gốc zero-shot | `google/siglip2-so400m-patch16-256` (rev `e8708ab7…`) | chữ thường, Gemma, pad 64 | `.venv_siglip2` (transformers 5.25) |
| **B1** | SigLIP2 fine-tune — chính | `data/checkpoints_siglip2/best_model.pt` (`2a67b15f…`) | chữ thường, Gemma, pad 64 | `.venv_siglip2` (transformers 5.25) |
| **B2** | SigLIP fine-tune | `data/checkpoints_siglip-vit-2/best_model.pt` (`5ceac018…`) | nguyên hoa/thường, pad 128 | Python hệ thống (transformers 4.46) |
| **B3** | SigLIP gốc zero-shot | `google/siglip-so400m-patch14-224` (rev `d04cf29f…`) | nguyên hoa/thường, pad 16 | Python hệ thống (transformers 4.46) |

- **Hệ thống (`cfg_v5_11`, `cir_v1_08`)**: **không áp dụng: thiếu nhãn thuộc tính**.
  - Fashion200K: chỉ có 5 loại lớn từ tên tệp (`dress`, `jacket`, `pants`, `skirt`, `top`) và mô tả tự do tiếng Anh; không có cột nhãn giới tính và không có cột nhãn màu có cấu trúc (và không ánh xạ tự động 1-1 sang 40+ `articleType` của taxonomy dự án).
  - FashionIQ: chỉ có 3 loại lớn (`dress`, `shirt`, `toptee`); không có nhãn giới tính, màu sắc hay tiêu đề sản phẩm.

---

## Kết quả đánh giá trên benchmark công khai (4.C)

Nguồn số liệu: `reports/hoan_thien/data/bench_fashion200k_{B0..B3}.json`, `bench_f200k_vi_v2_comparison.json` (bản dịch VI chính thức v2 cho Fashion200K), `bench_fashioniq_{B0..B3}.json`, `bench_bootstrap.json`, `bench_breakdowns.json`, `bench_summary.csv`. Seed 42; FAISS `IndexHNSWFlat` (M=32, efC=200, efS=128, cosine).

### 1. Fashion200K — Text→Ảnh (giao thức của dự án, không so trực tiếp với bài báo)

- Gallery: 29.786 ảnh test tải được; truy vấn: **9.853** mô tả duy nhất (gộp mô tả trùng khít chữ thường).
- Bản dịch tiếng Việt chính thức của Fashion200K là **v2** (`bench_translations_fashion200k_v2.json`, sau chuẩn hóa 27 quy tắc thuật ngữ thời trang; bản gốc v1 và đối chiếu trước/sau đặt ở phần Phụ lục).
- Chỉ số dự án (`src/eval/metrics.py`): `R@K` = binary hit@K; `mAP@10` = AP@10 chia cho `min(số ảnh đúng, 10)` (cột `mAP@10 không cắt` chia cho tổng số ảnh đúng để đối chứng — chênh lệch ≤ 0,0009).

| Cấu hình | Ngôn ngữ | R@1 | R@5 | R@10 | R@50 | mAP@10 (dự án) | mAP@10 (không cắt) | Số truy vấn |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0 SigLIP2 gốc (zero-shot) | EN | 0,3167 | 0,5042 | **0,5993** | 0,7865 | **0,3227** | 0,3218 | 9.853 |
| B0 SigLIP2 gốc (zero-shot) | VI (v2) | 0,1370 | 0,2662 | **0,3350** | 0,5348 | **0,1420** | 0,1418 | 9.853 |
| B1 SigLIP2 fine-tune | EN | 0,0574 | 0,1509 | **0,2144** | 0,4072 | **0,0622** | 0,0619 | 9.853 |
| B1 SigLIP2 fine-tune | VI (v2) | 0,0281 | 0,0742 | **0,1062** | 0,2420 | **0,0276** | 0,0274 | 9.853 |
| B2 SigLIP fine-tune | EN | 0,0001 | 0,0006 | **0,0016** | 0,0077 | **0,0001** | 0,0001 | 9.853 |
| B2 SigLIP fine-tune | VI (v2) | 0,0015 | 0,0060 | **0,0105** | 0,0371 | **0,0019** | 0,0019 | 9.853 |
| B3 SigLIP gốc (zero-shot) | EN | 0,3156 | 0,5051 | **0,6005** | 0,7853 | **0,3173** | 0,3165 | 9.853 |
| B3 SigLIP gốc (zero-shot) | VI (v2) | 0,0188 | 0,0449 | **0,0618** | 0,1438 | **0,0187** | 0,0186 | 9.853 |

- Bản `dedup` (loại 6 ảnh trùng pHash với train): R@10 và mAP@10 chênh ≤ 0,0001 ở cả B0–B3 (vd. B1 EN `0,2144 → 0,2145`, B1 VI v2 `0,1062 → 0,1062`).

### 2. Fashion200K — Ảnh→Ảnh cùng sản phẩm (dự phòng cho DeepFashion, giao thức dự án)

- Không theo giao thức chuẩn DeepFashion. Gallery: 29.786 ảnh; truy vấn: **26.741** ảnh thuộc **7.620** sản phẩm có ≥ 2 ảnh tải được (bỏ chính ảnh truy vấn khỏi kết quả).

| Cấu hình | R@1 | R@5 | R@10 | R@20 | R@50 | mAP@10 | Số truy vấn | Số sản phẩm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 SigLIP2 gốc (zero-shot) | 0,8064 | 0,9076 | **0,9329** | 0,9508 | 0,9686 | **0,6797** | 26.741 | 7.620 |
| B1 SigLIP2 fine-tune | 0,5550 | 0,7005 | **0,7512** | 0,7960 | 0,8494 | **0,4066** | 26.741 | 7.620 |
| B2 SigLIP fine-tune | 0,5564 | 0,6839 | **0,7310** | 0,7765 | 0,8301 | **0,3991** | 26.741 | 7.620 |
| B3 SigLIP gốc (zero-shot) | 0,7989 | 0,8969 | **0,9212** | 0,9400 | 0,9591 | **0,6637** | 26.741 | 7.620 |

- Bản `dedup` (26.734 truy vấn, 7.619 sản phẩm): R@10 và mAP@10 chênh ≤ 0,0001 ở cả B0–B3.

### 2b. Kiểm tra chẩn đoán nhánh văn bản của B2 (SigLIP fine-tune)

Do B2 đạt kết quả rất thấp trên Fashion200K T2I (EN `0,0016`, VI v2 `0,0105`) trong khi Ảnh→Ảnh đạt `0,7310`, đã kiểm tra toàn diện pipeline văn bản và đối chứng trực tiếp trên bộ crawl đầu tiên (nguồn: `reports/hoan_thien/data/bench_b2_diagnosis.json`, script `scripts/p4_diagnose_b2.py`):

| Hạng mục kiểm tra | Kết quả đo thực tế | Kết luận |
|---|---|---|
| Tokenizer & tiền xử lý | `SiglipTokenizer`, `pad_token_id=1`, `eos_token_id=1`, `max_length=128`, `padding="max_length"`, `AutoTokenizer == AutoProcessor.tokenizer` (`true`) | Khớp lúc huấn luyện |
| Bảng nhúng vị trí & checkpoint | `position_embedding` `[128, 1152]`, `position_ids` `[1, 128]`; SHA-256 `5ceac018…` khớp `config.yaml.bak_vit2` và index đối chứng | Khớp |
| Chuẩn hóa L2 & giá trị vector cache | Không có NaN/inf; chuẩn L2 `0,9995–1,0005` trên cả EN và VI | Hợp lệ |
| Đường nạp ít RAM vs `load_siglip_model` cũ | Sai khác tuyệt đối lớn nhất trên 5 câu thử `max_abs_diff = 0,0` (cosine min `0,999591`) | Trùng khít từng bit |
| **Đối chứng 250 truy vấn bộ crawl đầu tiên** (đường `p4_encode_queries.py` trên `index/_backup_vit2/crawl_v2_test_gallery`) | **R@1 = 0,2400, R@5 = 0,4360, R@10 = 0,5560**, mAP@10 = 0,1727 (số đã lưu `reports/crawl_v2_test_eval/vit2_app/summary.json`: R@1 0,2400, R@5 0,4360, R@10 0,5560, mAP@10 0,1725) | **Không có lỗi pipeline** |
| Dấu hiệu quan sát về phân bố cosine vector chữ B2 (500 câu đầu Fashion200K) | **EN**: `text-text cos TB = 0,6524` (độ lệch `0,0999`), `text-img cos max = 0,6584`; **VI**: `text-text cos TB = 0,3798` (`0,1917`), `text-img cos max = 0,8330` | Dấu hiệu quan sát: vector EN có độ tương đồng chéo nội bộ cao hơn VI |

- Kết luận kiểm tra: **không có lỗi pipeline văn bản** ở B2 (tái lập trùng khít 250 truy vấn bộ crawl đầu tiên). Hiện tượng độ tương đồng chéo cao giữa các vector EN (`0,6524` so với VI `0,3798`) chỉ ghi nhận là dấu hiệu quan sát, chưa khẳng định nguyên nhân nhân quả.

### 3. Fashion200K T2I — Tách kết quả theo nhóm số ảnh đúng (EN và VI chính thức v2)

Phân bố số ảnh đúng trên 9.853 truy vấn: `1`: 2.858 (29,0%), `2`: 1.862 (18,9%), `3–5`: 4.536 (46,0%), `6–10`: 508 (5,2%), `>10`: 89 (0,9%); trung bình 3,023, lớn nhất 141.

| Cấu hình | Ngôn ngữ | 1 ảnh (n=2.858) R@10 / mAP@10 | 2 ảnh (n=1.862) R@10 / mAP@10 | 3–5 ảnh (n=4.536) R@10 / mAP@10 | 6–10 ảnh (n=508) R@10 / mAP@10 | >10 ảnh (n=89) R@10 / mAP@10 |
|---|---|---:|---:|---:|---:|---:|
| B0 | EN | 0,5584 / 0,3525 | 0,6042 / 0,3355 | 0,6193 / 0,3095 | 0,6043 / 0,2384 | 0,7640 / 0,2530 |
| B0 | VI (v2) | 0,2740 / 0,1537 | 0,2911 / 0,1334 | 0,3829 / 0,1432 | 0,3996 / 0,1064 | 0,4045 / 0,0883 |
| B1 | EN | 0,1641 / 0,0729 | 0,2137 / 0,0648 | 0,2330 / 0,0559 | 0,2835 / 0,0463 | 0,4944 / 0,0733 |
| B1 | VI (v2) | 0,0700 / 0,0287 | 0,0999 / 0,0268 | 0,1228 / 0,0276 | 0,1496 / 0,0213 | 0,3034 / 0,0376 |
| B2 | EN | 0,0007 / 0,0001 | 0,0005 / 0,0000 | 0,0022 / 0,0001 | 0,0020 / 0,0001 | 0,0225 / 0,0012 |
| B2 | VI (v2) | 0,0084 / 0,0020 | 0,0113 / 0,0026 | 0,0106 / 0,0016 | 0,0079 / 0,0008 | 0,0674 / 0,0040 |
| B3 | EN | 0,5689 / 0,3670 | 0,6176 / 0,3378 | 0,6135 / 0,2918 | 0,5807 / 0,2101 | 0,7079 / 0,2006 |
| B3 | VI (v2) | 0,0336 / 0,0167 | 0,0559 / 0,0181 | 0,0739 / 0,0195 | 0,1220 / 0,0230 | 0,1348 / 0,0251 |

### 4. FashionIQ CIR val (dress / shirt / toptee + trung bình)

- Cách ghép dùng để so sánh: `img` (chỉ ảnh tham chiếu), `text` (chỉ câu sửa ghép kiểu CLIP4Cir), `sum` (chuẩn hóa L2 của `ảnh + chữ`).
- Hai biến thể gallery: **bỏ ảnh tham chiếu** (`bo_tham_chieu`, chính) và **không bỏ ảnh tham chiếu** (`clip4cir`, để so tương đối với bài báo CLIP4Cir). Bản `dedup` (loại 2 ảnh trùng pHash) cho số liệu chênh ≤ 0,0001.

#### Gallery bỏ ảnh tham chiếu (chính)

| Cấu hình | Cách ghép | Ngôn ngữ | Dress R@10 / R@50 | Shirt R@10 / R@50 | Toptee R@10 / R@50 | **TB R@10 / R@50** |
|---|---|---|---:|---:|---:|---:|
| B0 | `img` | — | 0,0849 / 0,1945 | 0,1628 / 0,3035 | 0,1146 / 0,2501 | 0,1208 / 0,2494 |
| B0 | `text` | EN | 0,2692 / 0,4664 | 0,2741 / 0,4307 | 0,3299 / 0,5340 | **0,2911 / 0,4770** |
| B0 | `text` | VI | 0,1488 / 0,3176 | 0,2020 / 0,3318 | 0,2030 / 0,3680 | 0,1846 / 0,3391 |
| B0 | `sum` | EN | 0,2294 / 0,4121 | 0,3060 / 0,4699 | 0,2978 / 0,4847 | **0,2777 / 0,4556** |
| B0 | `sum` | VI | 0,1773 / 0,3450 | 0,2746 / 0,4261 | 0,2496 / 0,4183 | **0,2338 / 0,3965** |
| B1 | `img` | — | 0,0242 / 0,0666 | 0,0412 / 0,0871 | 0,0262 / 0,0819 | 0,0305 / 0,0785 |
| B1 | `text` | EN | 0,1016 / 0,2628 | 0,0907 / 0,2107 | 0,1296 / 0,3166 | 0,1073 / 0,2634 |
| B1 | `text` | VI | 0,0785 / 0,2053 | 0,0582 / 0,1510 | 0,0728 / 0,2175 | 0,0698 / 0,1913 |
| B1 | `sum` | EN | 0,0876 / 0,2101 | 0,0886 / 0,1942 | 0,1018 / 0,2566 | **0,0927 / 0,2203** |
| B1 | `sum` | VI | 0,0715 / 0,1795 | 0,0752 / 0,1824 | 0,0819 / 0,2062 | **0,0762 / 0,1894** |
| B2 | `img` | — | 0,0210 / 0,0645 | 0,0325 / 0,0886 | 0,0348 / 0,0836 | 0,0294 / 0,0789 |
| B2 | `text` | EN | 0,0038 / 0,0177 | 0,0036 / 0,0103 | 0,0037 / 0,0129 | 0,0037 / 0,0136 |
| B2 | `text` | VI | 0,0215 / 0,0677 | 0,0134 / 0,0500 | 0,0273 / 0,0830 | 0,0207 / 0,0669 |
| B2 | `sum` | EN | 0,0199 / 0,0575 | 0,0309 / 0,0778 | 0,0289 / 0,0830 | 0,0266 / 0,0728 |
| B2 | `sum` | VI | 0,0312 / 0,0924 | 0,0459 / 0,1221 | 0,0578 / 0,1344 | 0,0450 / 0,1163 |
| B3 | `img` | — | 0,0892 / 0,2037 | 0,1535 / 0,2942 | 0,1152 / 0,2421 | 0,1193 / 0,2467 |
| B3 | `text` | EN | 0,2337 / 0,4283 | 0,2324 / 0,3653 | 0,2732 / 0,4697 | 0,2464 / 0,4211 |
| B3 | `text` | VI | 0,0161 / 0,0548 | 0,0216 / 0,0541 | 0,0161 / 0,0439 | 0,0179 / 0,0509 |
| B3 | `sum` | EN | 0,2117 / 0,3928 | 0,2849 / 0,4281 | 0,2844 / 0,4553 | 0,2603 / 0,4254 |
| B3 | `sum` | VI | 0,1080 / 0,2300 | 0,1772 / 0,2978 | 0,1339 / 0,2587 | 0,1397 / 0,2622 |

- Biến thể `clip4cir` (không bỏ ảnh tham chiếu; toàn bộ bảng lưu tại `reports/hoan_thien/data/bench_tables.md`): R@10 `sum` thấp hơn `bo_tham_chieu` khoảng 0,005–0,010 do chính ảnh tham chiếu chiếm hạng 1 (B0 EN `0,2679 / 0,4534`, B1 EN `0,0870 / 0,2184`, B1 VI `0,0712 / 0,1869`, B3 EN `0,2519 / 0,4235`).

### 5. Bootstrap CI 95% (1.000 lần, ghép cặp theo truy vấn, seed 42)

Nguồn: `reports/hoan_thien/data/bench_bootstrap.json` và `bench_f200k_vi_v2_comparison.json` (`diff = B − A`).

| So sánh (B vs A) | n ghép cặp | Δ R@10 [CI 95%] | Δ chỉ số 2 (mAP@10 hoặc R@50) [CI 95%] | Ý nghĩa thống kê (R@10) |
|---|---:|---:|---:|---|
| Fashion200K T2I EN: **B1 vs B0** | 9.853 | **−0,3850** [−0,3959; −0,3746] | mAP −0,2605 [−0,2680; −0,2536] | Có (B1 thấp hơn) |
| Fashion200K T2I EN: **B1 vs B2** | 9.853 | **+0,2127** [+0,2050; +0,2214] | mAP +0,0621 [+0,0586; +0,0657] | Có (B1 cao hơn) |
| Fashion200K T2I VI (v2): **B1 vs B0** | 9.853 | **−0,2289** [−0,2390; −0,2194] | mAP −0,1145 [−0,1202; −0,1090] | Có (B1 thấp hơn) |
| Fashion200K T2I VI (v2): **B1 vs B2** | 9.853 | **+0,0957** [+0,0892; +0,1018] | mAP +0,0256 [+0,0232; +0,0280] | Có (B1 cao hơn) |
| Fashion200K T2I B1: **VI (v2) vs EN** | 9.853 | **−0,1082** [−0,1163; −0,1008] | mAP −0,0346 [−0,0381; −0,0315] | Có (VI thấp hơn EN) |
| Fashion200K I2I: **B1 vs B0** | 26.741 | **−0,1818** [−0,1873; −0,1767] | mAP −0,2731 [−0,2775; −0,2688] | Có (B1 thấp hơn) |
| Fashion200K I2I: **B1 vs B2** | 26.741 | **+0,0202** [+0,0149; +0,0252] | mAP +0,0075 [+0,0035; +0,0112] | Có (B1 cao hơn) |
| FashionIQ `sum` EN: **B1 vs B0** | 5.669 | **−0,1856** [−0,1979; −0,1734] | R@50 −0,2358 [−0,2500; −0,2208] | Có (B1 thấp hơn) |
| FashionIQ `sum` EN: **B1 vs B2** | 5.669 | **+0,0660** [+0,0582; +0,0734] | R@50 +0,1471 [+0,1358; +0,1575] | Có (B1 cao hơn) |
| FashionIQ `sum` VI: **B1 vs B0** | 5.669 | **−0,1582** [−0,1699; −0,1468] | R@50 −0,2076 [−0,2221; −0,1942] | Có (B1 thấp hơn) |
| FashionIQ `sum` VI: **B1 vs B2** | 5.669 | **+0,0312** [+0,0242; +0,0381] | R@50 +0,0729 [+0,0631; +0,0826] | Có (B1 cao hơn) |
| FashionIQ B1 EN: **`sum` vs `img`** | 5.669 | **+0,0619** [+0,0549; +0,0684] | R@50 +0,1413 [+0,1314; +0,1508] | Có (`sum` hơn `img`) |
| FashionIQ B1 VI: **`sum` vs `img`** | 5.669 | **+0,0455** [+0,0393; +0,0515] | R@50 +0,1106 [+0,1014; +0,1196] | Có (`sum` hơn `img`) |
| FashionIQ `img`: **B1 vs B0** | 5.669 | **−0,0907** [−0,0993; −0,0820] | R@50 −0,1715 [−0,1831; −0,1605] | Có (B1 thấp hơn) |
| FashionIQ `img`: **B1 vs B2** | 5.669 | +0,0012 [−0,0032; +0,0056] | R@50 −0,0004 [−0,0065; +0,0062] | Không khác biệt |

### 6. Bảng Đạt / Không đạt theo chỉ tiêu đề cương (`R@10 ≥ 0,85`, `mAP ≥ 0,75`)

| Bộ & tác vụ | Ngôn ngữ | B0 (SigLIP2 gốc) | B1 (SigLIP2 fine-tune) | B2 (SigLIP fine-tune) | B3 (SigLIP gốc) |
|---|---|---|---|---|---|
| Fashion200K T2I | EN | Không đạt (0,599 / 0,323) | Không đạt (0,214 / 0,062) | Không đạt (0,002 / 0,000) | Không đạt (0,601 / 0,317) |
| Fashion200K T2I | VI (v2) | Không đạt (0,335 / 0,142) | Không đạt (0,106 / 0,028) | Không đạt (0,011 / 0,002) | Không đạt (0,062 / 0,019) |
| Fashion200K I2I | — | **Chỉ đạt R@10 (0,933)**; **mAP@10 (0,680) KHÔNG đạt ≥ 0,75** | Không đạt (0,751 / 0,407) | Không đạt (0,731 / 0,399) | **Chỉ đạt R@10 (0,921)**; **mAP@10 (0,664) KHÔNG đạt ≥ 0,75** |
| FashionIQ CIR (`sum`) | EN | Không đạt (0,278) | Không đạt (0,093) | Không đạt (0,027) | Không đạt (0,260) |
| FashionIQ CIR (`sum`) | VI | Không đạt (0,234) | Không đạt (0,076) | Không đạt (0,045) | Không đạt (0,140) |

- **Kết luận chỉ tiêu**: không có cấu hình Model thuần nào đạt đồng thời cả hai chỉ tiêu (`R@10 ≥ 0,85` và `mAP ≥ 0,75`) trên các benchmark công khai; ngay cả B0 và B3 trên Fashion200K Ảnh→Ảnh cũng chỉ đạt R@10 (`0,9329` / `0,9212`), còn mAP@10 (`0,6797` / `0,6637`) vẫn không đạt ngưỡng `0,75`.

Giả thuyết và các nguyên nhân khả dĩ giải thích mức điểm thấp của các bản fine-tune (B1, B2) trên benchmark công khai:
- **Giả thuyết lệch miền và quên tổng quát sau fine-tune sâu**: B1 và B2 đều mở 8 khối Transformer cuối mỗi nhánh (21,47% tham số SigLIP2, 27,79% tham số SigLIP) và huấn luyện dài (SigLIP2 giữ epoch 33) thuần trên **caption dày tiếng Việt** ghép với ảnh studio thương mại điện tử. Sự khác biệt lớn giữa phong cách văn bản lúc huấn luyện (caption dày tiếng Việt giàu thuộc tính) với phong cách truy vấn benchmark (tiêu đề ngắn 5 từ tiếng Anh kèm tên thương hiệu phương Tây, hoặc câu chỉnh sửa so sánh trong FashionIQ) là nguyên nhân khả dĩ khiến điểm T2I và I2I của B1, B2 giảm so với bản gốc B0, B3. Các dấu hiệu quan sát đi kèm: (1) trên Ảnh→Ảnh thuần thị giác, B1/B2 giảm từ ~0,93 xuống 0,73–0,75, gợi ý không gian ảnh có thể thiên về thuộc tính thô thay vì phân biệt chi tiết cấp từng sản phẩm; (2) ở B2 (SigLIP), độ tương đồng chéo nội bộ giữa các vector EN cao (`0,6524`) hơn VI (`0,3798`) — ghi nhận là dấu hiệu quan sát, chưa khẳng định quan hệ nhân quả; (3) chưa có thí nghiệm kiểm soát tách riêng từng yếu tố (số khối mở, số epoch, tỉ lệ trộn EN/VI), nên đây là giả thuyết cần kiểm chứng thêm.
- **Khác biệt giao thức đánh giá (tìm đúng sản phẩm vs tìm đúng thuộc tính)**: Fashion200K có 29% câu chỉ có 1 ảnh đúng (trung bình 3,02 ảnh đúng / 29.786 ảnh), FashionIQ chỉ có đúng 1 ảnh đích duy nhất trong 3.653–6.182 ảnh cùng loại — nghiêm ngặt hơn nhiều so với đánh giá khớp thuộc tính trên các bộ dữ liệu thương hiệu Việt.
- **Nhiễu dịch máy EN→VI**: 48% câu mẫu Fashion200K và 40% câu mẫu FashionIQ sai thuộc tính ở bản dịch gốc; sau khi sửa 27 quy tắc thuật ngữ thời trang cho Fashion200K, R@10 tăng có ý nghĩa ở B0 (+0,0368), B1 (+0,0099) và B2 (+0,0022), cho thấy dịch máy là một phần nguyên nhân nhưng không phải nguyên nhân chính.
- **Thiếu tầng Hệ thống**: không áp dụng được parser/lexicon/rerank vì gallery benchmark không có nhãn thuộc tính có cấu trúc.

### 6b. Phụ lục — Ghi chú về `cir_combiner` chưa được huấn luyện

- Trong checkpoint B1 (SigLIP2 fine-tune) và B2 (SigLIP fine-tune) có mô-đun `UpgradedAttentionCIRCombiner` (9,84 triệu tham số), nhưng trọng số bộ kết hợp này **chưa được huấn luyện hiệu quả** với câu chỉnh sửa CIR (ứng dụng chính thức `cir_v1_07`/`cir_v1_08` không dùng bộ kết hợp này).
- Số đo ghi nhận chỉ để hoàn chỉnh kiểm kê kỹ thuật, **không dùng để so sánh giữa các cấu hình**: trên FashionIQ val (bỏ ảnh tham chiếu), B1 `combiner` đạt TB R@10 / R@50 `0,0184 / 0,0677` (EN) và `0,0153 / 0,0641` (VI); B2 `combiner` đạt `0,0058 / 0,0274` (EN) và `0,0113 / 0,0438` (VI) — thấp hơn cả phương án chỉ dùng ảnh tham chiếu (`img`: B1 `0,0305`, B2 `0,0294`).

### 6c. Phụ lục — Bản dịch VI gốc Fashion200K (v1) và đối chiếu trước/sau sửa thuật ngữ thời trang (v1 → v2)

- Bản dịch VI gốc v1 (`bench_translations_fashion200k.json`, đầu ra trực tiếp của `vinai/vinai-translate-en2vi-v2`) có nhiều lỗi dịch thuật ngữ thời trang theo nghĩa đen. Trên tập con **1.085 truy vấn** có từ `"top"` trong tiếng Anh gốc của bản v1, Recall@10 của B1 đạt `0,1221` (mAP@10 `0,0391`) trên **213 câu** không bị dịch thành `"đầu"`, và giảm còn `0,0608` (mAP@10 `0,0111`) trên **872 câu** bị dịch sai thành `"đầu"`.
- Bộ **27 quy tắc thuật ngữ thời trang** có điều kiện trên cả EN nguồn và VI dịch (`scripts/p4_fix_f200k_vi.py` → `bench_translations_fashion200k_v2.json`, chi tiết kiểm kê tại `bench_f200k_vi_fix_audit.json`) sửa **2.597/9.853 câu (26,36%)**: `top → đầu` → `áo kiểu` (862), `crop top` → `áo crop top` (3), `tank top` → `áo tank top` (7), `gown → áo choàng` → `đầm dạ hội` (285), `legging → xà cạp` → `quần legging` (272), `cropped → cắt` → `dáng lửng` (254), `skinny → gầy` → `skinny ôm` (137), `slim → mỏng` → `dáng ôm` (116), `tank → bể/xe tăng` → `áo ba lỗ` (112), `plus size → cộng với kích thước` → `cỡ lớn` (109), `sheath → vỏ` → `dáng ôm` (84), `bomber → máy bay ném bom` → `áo khoác bomber` (78), `cold/off-shoulder` → `trễ vai` (84), `shift → thay đổi` → `dáng suông` (61), `crop → cây trồng` → `dáng lửng` (37), `navy → hải quân` → `xanh navy` (36), `wrap → bọc` → `quấn eo` (34), `cargo → hàng hóa` → `túi hộp` (32), `flare → pháo sáng` → `dáng xòe` (29), `dress → ăn mặc` → `đầm` (29), `shell → vỏ` → `áo kiểu` (27), `skater → trượt băng` → `skater dáng xòe` (26), `slip → trượt` → `hai dây` (23), `track → theo dõi` → `thể thao` (21), `distressed → đau khổ` → `mài rách` (17), `trench → rãnh/chiến hào` → `măng tô` (3).
- Chỉ mã hóa lại 2.597 câu thay đổi (`scripts/p4_encode_f200k_vi_v2.py`) và đánh giá thuần CPU (`scripts/p4_eval_f200k_vi_v2.py`, nguồn: `bench_f200k_vi_v2_comparison.json`):

| Cấu hình | Tập đánh giá | R@10 v1 → v2 | Δ R@10 [CI 95%] | mAP@10 v1 → v2 | Δ mAP@10 [CI 95%] |
|---|---|---:|---:|---:|---:|
| **B0** | Toàn bộ (n=9.853) | 0,2982 → **0,3350** | **+0,0368** [+0,0326; +0,0414] | 0,1231 → **0,1420** | **+0,0189** [+0,0166; +0,0211] |
| **B0** | 2.597 câu đã sửa | 0,2226 → **0,3623** | **+0,1398** [+0,1251; +0,1560] | 0,0921 → **0,1638** | **+0,0717** [+0,0638; +0,0801] |
| **B0** | 872 câu `"top" → "đầu"` | 0,2122 → **0,3096** | **+0,0975** [+0,0734; +0,1204] | 0,0926 → **0,1406** | **+0,0480** [+0,0367; +0,0593] |
| **B1** | Toàn bộ (n=9.853) | 0,0962 → **0,1062** | **+0,0099** [+0,0072; +0,0126] | 0,0241 → **0,0276** | **+0,0034** [+0,0025; +0,0044] |
| **B1** | 2.597 câu đã sửa | 0,0647 → **0,1024** | **+0,0377** [+0,0277; +0,0493] | 0,0169 → **0,0300** | **+0,0130** [+0,0095; +0,0167] |
| **B1** | 872 câu `"top" → "đầu"` | 0,0608 → **0,0826** | **+0,0218** [+0,0069; +0,0390] | 0,0111 → **0,0238** | **+0,0126** [+0,0071; +0,0186] |
| **B2** | Toàn bộ (n=9.853) | 0,0082 → **0,0105** | **+0,0022** [+0,0012; +0,0033] | 0,0014 → **0,0019** | **+0,0005** [+0,0003; +0,0008] |
| **B2** | 2.597 câu đã sửa | 0,0023 → **0,0108** | **+0,0085** [+0,0046; +0,0127] | 0,0001 → **0,0020** | **+0,0018** [+0,0009; +0,0028] |
| **B2** | 872 câu `"top" → "đầu"` | 0,0023 → **0,0115** | **+0,0092** [+0,0023; +0,0172] | 0,0001 → **0,0027** | **+0,0026** [+0,0007; +0,0048] |
| **B3** | Toàn bộ (n=9.853) | 0,0611 → 0,0618 | +0,0007 [−0,0008; +0,0021] | 0,0181 → 0,0187 | +0,0006 [−0,0000; +0,0012] |
| **B3** | 872 câu `"top" → "đầu"` | 0,0562 → **0,0677** | **+0,0115** [+0,0034; +0,0195] | 0,0151 → **0,0198** | **+0,0047** [+0,0015; +0,0087] |

- Bootstrap v1 tham khảo (`bench_bootstrap.json`): `B1 vs B0` Δ R@10 `−0,2020 [−0,2118; −0,1923]`; `B1 vs B2` Δ R@10 `+0,0880 [+0,0819; +0,0942]`; `B1: VI v1 vs EN` Δ R@10 `−0,1181 [−0,1262; −0,1105]`.

### 7. So sánh tương đối với số công bố trên FashionIQ val (chỉ tham khảo)

| Phương pháp | Nguồn (bài, năm, bảng) | Huấn luyện trên FashionIQ? | Gallery & giao thức | Dress R@10 / R@50 | Shirt R@10 / R@50 | Toptee R@10 / R@50 | TB R@10 / R@50 |
|---|---|---|---|---:|---:|---:|---:|
| ARTEMIS | Baldrati và cs., CVPRW 2022, Table 1 | Có (có giám sát) | Đủ ảnh val (15.536), chuẩn bài báo | 27,16 / 52,40 | 21,78 / 43,64 | 29,20 / 54,83 | 26,05 / 50,29 |
| CoSMo | Baldrati và cs., CVPRW 2022, Table 1 | Có (có giám sát) | Đủ ảnh val | 25,64 / 50,30 | 24,90 / 49,18 | 29,21 / 57,46 | 26,58 / 52,31 |
| CLIP4Cir (RN50) | Baldrati và cs., CVPRW 2022, Table 1 | Có (fine-tune CLIP + combiner) | Đủ ảnh val, không bỏ ảnh tham chiếu | 31,73 / 56,02 | 35,77 / 57,02 | 36,46 / 62,77 | 34,65 / 58,60 |
| CLIP4Cir (RN50x4) | Baldrati và cs., CVPRW 2022, Table 1 | Có (fine-tune CLIP + combiner) | Đủ ảnh val, không bỏ ảnh tham chiếu | 33,81 / 59,40 | 39,99 / 60,45 | 41,41 / 65,37 | 38,32 / 61,74 |
| Zero-shot CLIP (công bố gốc) | — | Không | — | CHƯA XÁC MINH | CHƯA XÁC MINH | CHƯA XÁC MINH | CHƯA XÁC MINH |
| **B0 SigLIP2 gốc (`sum`, EN)** | Đo dự án (04/12/2026) | Không (zero-shot) | 14.975/15.415 ảnh tải được, `clip4cir` | 22,03 / 40,84 | 29,73 / 46,88 | 28,60 / 48,31 | 26,79 / 45,34 |
| **B1 SigLIP2 fine-tune (`sum`, EN)** | Đo dự án (04/12/2026) | Không (fine-tune TMĐT VI) | 14.975/15.415 ảnh tải được, `clip4cir` | 8,33 / 20,80 | 8,24 / 19,27 | 9,53 / 25,44 | 8,70 / 21,84 |
| **B1 SigLIP2 fine-tune (`sum`, VI)** | Đo dự án (04/12/2026) | Không (fine-tune TMĐT VI) | 14.975/15.415 ảnh tải được, `clip4cir` | 6,50 / 17,73 | 7,16 / 18,08 | 7,71 / 20,25 | 7,12 / 18,69 |

- Lưu ý: không so trực tiếp 1-1 do (1) các mô hình công bố được huấn luyện có giám sát trên FashionIQ train, (2) gallery của dự án thiếu 440 ảnh Amazon (chết link, giữ 5.669/6.016 cặp), (3) B0/B1 là đánh giá zero-shot / ngoài miền không huấn luyện trên FashionIQ. Fashion200K không có bảng so bài báo do dùng giao thức riêng của dự án.

### 8. Ví dụ tốt và lỗi có ảnh (B1, Model thuần, seed 42)

- Fashion200K Text→Ảnh (VI): `figures/bench_fashion200k_t2i_examples_good.png` (10 ví dụ đúng ở hạng 1), `figures/bench_fashion200k_t2i_examples_bad.png` (10 ví dụ không trúng trong top-10).
- Fashion200K Ảnh→Ảnh: `figures/bench_fashion200k_i2i_examples_good.png`, `figures/bench_fashion200k_i2i_examples_bad.png`.
- FashionIQ CIR (VI, `sum`, bỏ tham chiếu): `figures/bench_fashioniq_cir_examples_good.png`, `figures/bench_fashioniq_cir_examples_bad.png`.

![](figures/bench_fashion200k_t2i_examples_good.png)
![](figures/bench_fashion200k_t2i_examples_bad.png)
![](figures/bench_fashion200k_i2i_examples_good.png)
![](figures/bench_fashion200k_i2i_examples_bad.png)
![](figures/bench_fashioniq_cir_examples_good.png)
![](figures/bench_fashioniq_cir_examples_bad.png)

---

## Bảng gộp cho Chương 3 (4.D)

Tách rõ **Model thuần** và **Hệ thống**; số của **bộ crawl đầu tiên** và **bộ crawl mới** đọc trực tiếp từ kết quả đã lưu trong `reports/` (không chạy lại bộ crawl mới). Ghi chú: lần chạy SigLIP2 trên bộ crawl mới là **lần chạy thứ hai** trên tập kiểm thử độc lập này (đã được người dùng cho phép ngày 02/12/2026).

| Bộ dữ liệu | Tác vụ | Tầng | Mô hình / Cấu hình | Ngôn ngữ | n | R@1 | R@10 | mAP@10 | Nguồn & ngày đo |
|---|---|---|---|---|---:|---:|---:|---:|---|
| Bộ crawl đầu tiên (6.926 ảnh) | Text→Ảnh | Model thuần | SigLIP2 (`model_only`) | VI | 250 | 0,6160 | **0,8880** | 0,4421 | `reports/crawl_v2_test_eval/siglip2_app/summary.json` (02/12/2026) |
| Bộ crawl đầu tiên (6.926 ảnh) | Text→Ảnh | Hệ thống | SigLIP2 (`cfg_v5_11`) | VI | 250 | 0,8360 | **0,9000** | **0,7933** | `reports/crawl_v2_test_eval/siglip2_app/summary.json` (02/12/2026) |
| Bộ crawl đầu tiên (6.926 ảnh) | Text→Ảnh | Model thuần | SigLIP (`model_only`) | VI | 250 | 0,2400 | 0,5560 | 0,1725 | `reports/crawl_v2_test_eval/vit2_app/summary.json` (02/12/2026) |
| Bộ crawl đầu tiên (6.926 ảnh) | Text→Ảnh | Hệ thống | SigLIP (`cfg_v5_11`) | VI | 250 | 0,8240 | 0,8840 | 0,7561 | `reports/crawl_v2_test_eval/vit2_app/summary.json` (02/12/2026) |
| Bộ crawl đầu tiên (6.926 ảnh) | CIR Catalog | Hệ thống | SigLIP2 (`cir_v1_07` / `cir_v1_08`) | VI | 120 | 0,9000 / 0,9083 | **0,9250** / **0,9250** | **0,8838** / **0,8807** | `reports/crawl_v2_test_eval/siglip2_app/summary.json` (02/12/2026) |
| Bộ crawl đầu tiên (6.926 ảnh) | CIR Catalog | Hệ thống | SigLIP (`cir_v1_07` / `cir_v1_08`) | VI | 120 | 0,9000 / 0,8917 | 0,9250 / 0,9250 | 0,8760 / 0,8825 | `reports/crawl_v2_test_eval/vit2_app/summary.json` (02/12/2026) |
| Bộ crawl mới (3.587 ảnh, lần 2 cho SigLIP2) | Text→Ảnh | Model thuần | SigLIP2 (`model_only`) | VI | 209 | 0,5550 | **0,9426** | 0,3959 | `reports/crawl_v3_eval/siglip2/summary.json` (02/12/2026) |
| Bộ crawl mới (3.587 ảnh, lần 2 cho SigLIP2) | Text→Ảnh | Hệ thống | SigLIP2 (`cfg_v5_11`) | VI | 209 | 0,8565 | **0,9378** | **0,7735** | `reports/crawl_v3_eval/siglip2/summary.json` (02/12/2026) |
| Bộ crawl mới (3.587 ảnh) | Text→Ảnh | Model thuần | SigLIP (`model_only`) | VI | 209 | 0,2153 | 0,6172 | 0,1699 | `reports/crawl_v3_eval/summary.json` (26/11/2026) |
| Bộ crawl mới (3.587 ảnh) | Text→Ảnh | Hệ thống | SigLIP (`cfg_v5_11`) | VI | 209 | 0,8660 | 0,8995 | 0,7694 | `reports/crawl_v3_eval/summary.json` (26/11/2026) |
| Bộ crawl mới (3.587 ảnh, lần 2 cho SigLIP2) | CIR Catalog | Hệ thống | SigLIP2 (`cir_v1_07` / `cir_v1_08`) | VI | 120 | 0,9333 / 0,9417 | **0,9500** / **0,9500** | **0,9129** / **0,9180** | `reports/crawl_v3_eval/siglip2/summary.json` (02/12/2026) |
| Bộ crawl mới (3.587 ảnh) | CIR Catalog | Hệ thống | SigLIP (`cir_v1_07` / `cir_v1_08`) | VI | 120 | 0,9333 / 0,9333 | 0,9583 / 0,9583 | 0,9076 / 0,9115 | `reports/crawl_v3_eval/summary.json` (26/11), `bo_sung_v08/summary.json` (27/11/2026) |
| Fashion200K test (29.786 ảnh, giao thức dự án) | Text→Ảnh | Model thuần | B0 / **B1** / B2 / B3 | EN | 9.853 | 0,317 / **0,057** / 0,000 / 0,316 | 0,599 / **0,214** / 0,002 / 0,601 | 0,323 / **0,062** / 0,000 / 0,317 | `reports/hoan_thien/data/bench_fashion200k_*.json` (04/12/2026) |
| Fashion200K test (29.786 ảnh, giao thức dự án) | Text→Ảnh | Model thuần | B0 / **B1** / B2 / B3 | VI (v2) | 9.853 | 0,137 / **0,028** / 0,002 / 0,019 | 0,335 / **0,106** / 0,011 / 0,062 | 0,142 / **0,028** / 0,002 / 0,019 | `reports/hoan_thien/data/bench_f200k_vi_v2_comparison.json` (05/12/2026) |
| Fashion200K test (29.786 ảnh, thay DeepFashion) | Ảnh→Ảnh | Model thuần | B0 / **B1** / B2 / B3 | — | 26.741 | 0,806 / **0,555** / 0,556 / 0,799 | 0,933 / **0,751** / 0,731 / 0,921 | 0,680 / **0,407** / 0,399 / 0,664 | `reports/hoan_thien/data/bench_fashion200k_*.json` (04/12/2026) |
| Fashion200K test | Text→Ảnh / CIR | Hệ thống (`cfg_v5_11`, `cir_v1_08`) | Không áp dụng: thiếu nhãn thuộc tính | — | — | — | — | — | Thiếu nhãn giới tính & màu có cấu trúc |
| FashionIQ val (14.975 ảnh, bỏ tham chiếu) | CIR (`sum`) | Model thuần | B0 / **B1** / B2 / B3 | EN | 5.669 | — | 0,278 / **0,093** / 0,027 / 0,260 | — | `reports/hoan_thien/data/bench_fashioniq_*.json` (04/12/2026) |
| FashionIQ val (14.975 ảnh, bỏ tham chiếu) | CIR (`sum`) | Model thuần | B0 / **B1** / B2 / B3 | VI | 5.669 | — | 0,234 / **0,076** / 0,045 / 0,140 | — | `reports/hoan_thien/data/bench_fashioniq_*.json` (04/12/2026) |
| FashionIQ val | CIR | Hệ thống (`cir_v1_08`) | Không áp dụng: thiếu nhãn thuộc tính | — | — | — | — | — | Chỉ có 3 loại lớn, không có giới/màu/tiêu đề |

---

## Độ trễ Model thuần trên gallery benchmark lớn nhất mỗi bộ (4.E)

- Cấu hình đo: **B1** (SigLIP2 fine-tune, fp16 trên NVIDIA GeForce RTX 2050 4 GB), cosine + FAISS HNSW `efSearch=128`, warmup 20 truy vấn/luồng, `torch.cuda.synchronize()` quanh mỗi truy vấn, **5 lượt × 200 truy vấn/luồng** (xáo trộn thứ tự luồng theo seed 42 + lượt).
- Điều kiện đo: máy cắm sạc (`on_ac=true`, `battery_status=2`), Power Scheme `39ddbec8-c9a6-4e54-ad44-e9cab7fd33de (Acer)`, Windows AC overlay `961cc777-2547-4f9d-8174-7d86181b8a7a`; nhiệt độ GPU nghỉ ổn định **58,0 °C**, chờ GPU hạ ≤ 63 °C trước mỗi lượt; lấy mẫu `nvidia-smi` mỗi 1 giây; không chạy tiến trình khác song song.
- Nguồn: `reports/hoan_thien/data/bench_latency_B1_fashion200k.json`, `bench_latency_B1_fashioniq_shirt.json`, script `scripts/p4_latency.py`.

| Bộ & gallery lớn nhất | Luồng | p50 TB [min–max] (ms) | **p95 TB [min–max] (ms)** | p99 TB [min–max] (ms) | Nhiệt độ GPU TB / đỉnh (°C) | Xung SM TB (MHz) | Công suất TB (W) | Đạt p95 < 200 ms |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Fashion200K (29.786 ảnh) | `t2i` | 18,3 [16,6–20,2] | **31,5** [24,6–46,5] | 40,2 [27,5–58,0] | 78,0 / 84,0 | 1.685 | 31,4 | **Đạt** (5/5 lượt) |
| Fashion200K (29.786 ảnh) | `cir_catalog` | 18,0 [16,8–19,3] | **28,9** [27,1–30,3] | 37,9 [34,0–45,6] | 79,4 / 84,0 | 1.680 | 32,9 | **Đạt** (5/5 lượt) |
| Fashion200K (29.786 ảnh) | `i2i_upload` | 50,5 [46,0–64,9] | **62,9** [54,1–89,3] | 72,4 [57,1–102,0] | 80,2 / 84,0 | 1.594 | 32,6 | **Đạt** (5/5 lượt) |
| Fashion200K (29.786 ảnh) | `cir_upload` | 65,6 [64,4–66,8] | **82,5** [79,1–90,5] | 109,1 [96,4–122,8] | 77,1 / 82,0 | 1.575 | 31,9 | **Đạt** (5/5 lượt) |
| FashionIQ `shirt` (6.182 ảnh) | `t2i` | 17,1 [16,0–17,9] | **27,9** [26,6–30,7] | 38,5 [30,2–44,9] | 77,9 / 84,0 | 1.673 | 31,9 | **Đạt** (5/5 lượt) |
| FashionIQ `shirt` (6.182 ảnh) | `cir_catalog` | 17,8 [16,4–19,7] | **31,2** [24,3–40,9] | 39,4 [28,3–53,7] | 79,2 / 84,0 | 1.694 | 32,7 | **Đạt** (5/5 lượt) |
| FashionIQ `shirt` (6.182 ảnh) | `i2i_upload` | 46,4 [43,6–56,3] | **57,4** [50,7–74,5] | 68,1 [56,1–87,6] | 80,2 / 84,0 | 1.586 | 33,3 | **Đạt** (5/5 lượt) |
| FashionIQ `shirt` (6.182 ảnh) | `cir_upload` | 63,0 [61,4–64,9] | **84,9** [73,4–97,2] | 100,1 [80,3–117,1] | 77,3 / 82,0 | 1.597 | 32,6 | **Đạt** (5/5 lượt) |

---

## Đánh giá trên Bộ Benchmark Tự Xây (4.F)

### 4.F.1 Mô tả, kiểm định toàn vẹn và khử trùng bộ benchmark tự xây

Nguồn dữ liệu: `reports/hoan_thien/data/own_bench_inventory.json`; script: `scripts/p4f_own_bench_inventory.py`; thư viện: `src/eval/own_bench.py`.

| Bộ benchmark tự xây | Thời điểm crawl (UTC) | Ảnh gallery / `product_id` | Loại (`articleType`) | Thương hiệu | Có nhãn màu | Truy vấn T2I (template / title; có dấu / không dấu) | Số ảnh đúng T2I (min / p50 / max) | Cặp CIR (đổi màu / đổi giới; modifier duy nhất / lặp) | Số ảnh đúng CIR lưu sẵn (min / p50 / max) |
|---|---|---:|---:|---:|---:|---|---:|---|---:|
| **Bộ crawl đầu tiên — dev** | 2026-11-20 | 3.131 / 3.131 | 49 | 11 | 2.171 (69,34%) | 204 (104 / 100; 173 / 31) | 1 / 15,0 / 393 | 120 (98 / 22; 59 / 61) | 3 / 7,0 / 68 |
| **Bộ crawl đầu tiên — test** | 2026-11-20 | 6.926 / 6.926 | 47 | 11 | 4.731 (68,31%) | 250 (150 / 100; 202 / 48) | 1 / 20,0 / 913 | 120 (97 / 23; 55 / 65) | 3 / 8,0 / 146 |
| **Bộ crawl mới** | 2026-11-26 | 3.587 / 3.587 | 42 | 14 | 2.638 (73,54%) | 209 (109 / 100; 176 / 33) | 1 / 18,0 / 754 | 120 (84 / 36; 51 / 69) | 3 / 10,0 / 78 |

- **Nguồn và cách chia**:
  - Bộ crawl đầu tiên gồm 11 thương hiệu Việt (IVY moda, Aristino, Biti's, Mắt Kính Shady, WatchStore, Rabity, YaMe, Juno, MIA.vn, Leonardo, Coolmate; 10.057 ảnh nhãn `ok`), chia dev (3.131) / test (6.926) theo 7.585 nhóm mẫu sản phẩm (biến thể màu cùng mẫu ở cùng phía), phân tầng `thương hiệu × loại`, seed 42 (`reports/crawl_v2_split/report.md`; 379 ảnh sửa nhãn bằng `TaxonomyMapperV3`).
  - Bộ crawl mới gồm 14 thương hiệu (bổ sung Pantio, Cardina, Old Sailor, Teelab, Dottie, Chautfifth; 3.587 ảnh nhãn `ok`, `reports/crawl_v3/dataset_summary.md`), chỉ gồm sản phẩm chưa xuất hiện theo URL ở bộ crawl đầu tiên.
- **Định nghĩa ảnh đúng (GT)**:
  - Text→Ảnh: ảnh trong gallery thỏa `is_item_relevant(spec, item, policy="hybrid", strict_categories)` theo `eval/gender_gt_policy.json` (bộ crawl đầu tiên test: 104 câu chỉ `articleType`, 22 câu `articleType+baseColour`, 24 câu `articleType+gender`, 100 câu đủ cả 3 thuộc tính).
  - CIR: ảnh trong gallery (loại trừ chính `ref_product_id`) thỏa `target_attrs` theo cùng `is_item_relevant`; ví dụ modifier: *"giống vậy nhưng màu xanh dương"*, *"nhưng cho nam"*, *"đổi sang màu đen"*, *"phiên bản nữ"*.
  - Ảnh→Ảnh: **không áp dụng** (không có bộ truy vấn I2I định nghĩa sẵn trên hai bộ crawl trong repo; không tự đặt định nghĩa mới).
- **Khử trùng và toàn vẹn (tự kiểm lại trực tiếp)**:
  - Hash `.sha256` (có xử lý CRLF): khớp **8/8** tệp eval đã đóng băng (`crawl_v2_dev_{t2i,cir}`, `crawl_v2_test_{t2i,cir}`, `crawl_v3_{t2i,cir}`, `crawl_v2_{dev,test}_split`).
  - Trùng SHA-1 với ảnh huấn luyện trên máy (`141.499` tệp ảnh từ `data/fashion-dataset/images` và `data/Shopping100k/Images`, tương ứng `139.052` giá trị SHA-1 duy nhất): **0** ảnh trùng trên cả 3 gallery (dev / test bộ crawl đầu tiên / bộ crawl mới).
  - Trùng nội bộ & chéo giữa 3 gallery: **0** trùng SHA-1 nội bộ, **0** trùng SHA-1 giữa các gallery, **0** trùng `product_id` giữa dev và test.
  - Khử trùng lịch sử trên bộ crawl mới (`reports/crawl_v3/dataset_summary.md`, chuẩn `SHA-1 + pHash ≤ 4`): đã loại `211` `dup_sha1`, `49` `dup_phash`, `179` trùng bộ crawl đầu tiên, `45` trùng catalog train.
  - Toàn vẹn GT: **0** truy vấn T2I có 0 ảnh đúng; **0** `ref_product_id` thiếu; **0** GT thiếu trong gallery; **0** ca `ref ∈ GT`; **0** ca GT sai thuộc tính `target_attrs`.
- **Giới hạn đã ghi nhận của bộ benchmark tự xây**:
  - Ảnh Tiki dùng lúc huấn luyện không còn lưu trên máy nên không thể đối chiếu SHA-1 trực tiếp.
  - Mỗi bộ T2I có đúng **100 câu `kind="title"`** lấy từ tên sản phẩm (thường chứa mã SKU, vd. *"Mũ Lưỡi Trai Nam Aristino ACP0030H0"*), trong khi GT chấm theo khớp thuộc tính `spec`.
  - Modifier CIR lặp nhiều do sinh theo mẫu cố định (**61 / 65 / 69** câu trùng trên 120 cặp ở dev / test bộ crawl đầu tiên / bộ crawl mới).
  - Nhãn được ánh xạ tự động từ tên và danh mục trang bán nên còn một phần sai nhãn (đã rà soát định lượng trong `reports/crawl_v2/phase5_label_audit_report.md`).

### 4.F.2 Đánh giá B0–B3 Model thuần trên tập test bộ crawl đầu tiên (6.926 ảnh)

Nguồn dữ liệu: `reports/hoan_thien/data/own_bench_results.json`, `reports/hoan_thien/data/own_bench_bootstrap.json`; script: `scripts/p4f_build_own_gallery.py`, `scripts/p4f_encode_own_queries.py`, `scripts/p4f_eval_own_bench.py`.
- Gallery & Hash Guard: B0 (`index/bench_own_crawl_v2_test_B0`) và B3 (`index/bench_own_crawl_v2_test_B3`) được dựng mới trên đúng 6.926 ảnh cùng thứ tự `id_map.json`; B1 (`index/crawl_v2_test_gallery`, `2a67b15f…`) và B2 (`index/_backup_vit2/crawl_v2_test_gallery`, `5ceac018…`) dùng lại vector đã có sau khi kiểm SHA trong `manifest.json`.
- Tiền xử lý văn bản tiếng Việt: chữ thường + pad 64 cho B0/B1 (SigLIP2), giữ nguyên hoa/thường + pad 128 cho B2/B3 (SigLIP) theo `checkpoint_settings()`.
- Đối chiếu chéo B1 & B2 T2I `model_only` với kết quả đã lưu trong `reports/crawl_v2_test_eval/`: B1 R@10 `0,8880` vs `0,8880` (mAP@10 `0,4423` vs `0,4421`); B2 R@10 `0,5560` vs `0,5560` (mAP@10 `0,1727` vs `0,1725`).

#### Bảng 4.F.2a — Kết quả B0–B3 Model thuần trên tập test bộ crawl đầu tiên (6.926 ảnh)

| Cấu hình (Model thuần) | T2I (250) R@1 | T2I (250) R@5 | **T2I (250) R@10** | **T2I (250) mAP@10** | T2I `template` (150) / `title` (100) R@10 | T2I có dấu (202) / không dấu (48) R@10 | CIR `sum` (120) R@1 | CIR `sum` (120) R@5 | **CIR `sum` (120) R@10** | **CIR `sum` (120) mAP@10** | CIR đổi màu (97) / đổi giới (23) R@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0** SigLIP2 gốc (zero-shot) | 0,5720 | 0,8240 | 0,8680 | 0,3986 | 0,8467 / 0,9000 | 0,8861 / 0,7917 | 0,1167 | 0,3250 | 0,4333 | 0,0583 | 0,4948 / 0,1739 |
| **B1** SigLIP2 fine-tune | **0,6160** | **0,8400** | **0,8880** | **0,4423** | 0,8400 / **0,9600** | **0,9109** / 0,7917 | **0,1667** | **0,3833** | **0,5417** | **0,0746** | **0,5876** / **0,3478** |
| **B2** SigLIP fine-tune | 0,2400 | 0,4360 | 0,5560 | 0,1727 | 0,5467 / 0,5700 | 0,6337 / 0,2292 | 0,0833 | 0,1917 | 0,2833 | 0,0420 | 0,2887 / 0,2609 |
| **B3** SigLIP gốc (zero-shot) | 0,3520 | 0,5400 | 0,6640 | 0,2590 | 0,5533 / 0,8300 | 0,7376 / 0,3542 | 0,0417 | 0,2083 | 0,3000 | 0,0301 | 0,3299 / 0,1739 |

- Ảnh→Ảnh trên tập test bộ crawl đầu tiên: **không áp dụng**.

#### Bảng 4.F.2b — Bootstrap 1.000 lần ghép cặp trên tập test bộ crawl đầu tiên (`seed=42`, hiệu `A − B`)

| Tác vụ | So sánh (`A vs B`) | Δ R@10 [95% CI] | Ý nghĩa (95% CI) | Δ mAP@10 [95% CI] | Ý nghĩa (95% CI) |
|---|---|---:|---|---:|---|
| Text→Ảnh (250) | **B1 vs B0** (SigLIP2 FT − gốc) | `+0,0200 [-0,0200; +0,0601]` | Chưa rõ (CI chứa 0) | **`+0,0437 [+0,0079; +0,0747]`** | **Có ý nghĩa (B1 > B0)** |
| Text→Ảnh (250) | **B2 vs B3** (SigLIP FT − gốc) | **`-0,1080 [-0,1760; -0,0359]`** | **Có ý nghĩa (B2 < B3)** | **`-0,0863 [-0,1293; -0,0421]`** | **Có ý nghĩa (B2 < B3)** |
| Text→Ảnh (250) | **B1 vs B2** (SigLIP2 FT − SigLIP FT) | **`+0,3320 [+0,2680; +0,3880]`** | **Có ý nghĩa (B1 > B2)** | **`+0,2696 [+0,2256; +0,3133]`** | **Có ý nghĩa (B1 > B2)** |
| CIR `sum` (120) | **B1 vs B0** (SigLIP2 FT − gốc) | `+0,1083 [+0,0000; +0,2000]` | Sát biên 0 (B1 ≥ B0) | `+0,0162 [-0,0090; +0,0412]` | Chưa rõ (CI chứa 0) |
| CIR `sum` (120) | **B2 vs B3** (SigLIP FT − gốc) | `-0,0167 [-0,1250; +0,0833]` | Chưa rõ (CI chứa 0) | `+0,0119 [-0,0153; +0,0364]` | Chưa rõ (CI chứa 0) |
| CIR `sum` (120) | **B1 vs B2** (SigLIP2 FT − SigLIP FT) | **`+0,2583 [+0,1583; +0,3583]`** | **Có ý nghĩa (B1 > B2)** | **`+0,0325 [+0,0078; +0,0575]`** | **Có ý nghĩa (B1 > B2)** |

- Ghi chú: phần đánh giá bổ sung một lần trên bộ crawl mới cho B0–B3 được trình bày ngay sau bảng tổng hợp (đã có duyệt ngày 05/12/2026).

### 4.F.3 Bảng tổng hợp "Công khai vs Tự xây" (Model thuần B0–B3 & Hệ thống SigLIP2)

- Định nghĩa thống nhất (khớp tuyệt đối các bảng chính từ các tệp JSON nguồn, bản `full`):
  - **Fashion200K T2I (EN, VI v2) & I2I**: bản `full` (`29.786` ảnh, không lọc `dedup`), hiển thị `R@10 / mAP@10` với `mAP@10` dự án chia cho `min(số ảnh đúng, 10)` (nguồn: `bench_fashion200k_{B0..B3}.json`, `bench_f200k_vi_v2_comparison.json`).
  - **FashionIQ CIR `sum` (EN, VI)**: bản `full`, biến thể **bỏ ảnh tham chiếu** (`bo_tham_chieu`), **trung bình không trọng số 3 loại** (`dress`, `shirt`, `toptee`), hiển thị `R@10 / R@50` (nguồn: `bench_fashioniq_{B0..B3}.json`).
  - **Bộ crawl đầu tiên (test) & bộ crawl mới**: hiển thị `R@10 / mAP@10` theo `is_item_relevant(..., policy="hybrid")` (nguồn: `own_bench_results.json`, `own_bench_crawl_v3_results.json`, `reports/crawl_v2_test_eval/*/summary.json`, `reports/crawl_v3_eval/*/summary.json`).

| Nhóm & Bộ dữ liệu | Tác vụ & Ngôn ngữ | n | B0 (SigLIP2 gốc) | **B1 (SigLIP2 FT)** | B2 (SigLIP FT) | B3 (SigLIP gốc) | Hệ thống SigLIP2 (`cfg_v5_11` / `cir_v1_08`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Công khai — Fashion200K (29.786 ảnh, `full`) | T2I EN | 9.853 | **0,5993 / 0,3227** | 0,2144 / 0,0622 | 0,0016 / 0,0001 | 0,6005 / 0,3173 | — (thiếu nhãn thuộc tính) |
| Công khai — Fashion200K (29.786 ảnh, `full`) | T2I VI (v2) | 9.853 | **0,3350 / 0,1420** | 0,1062 / 0,0276 | 0,0105 / 0,0019 | 0,0618 / 0,0187 | — (thiếu nhãn thuộc tính) |
| Công khai — Fashion200K (29.786 ảnh, `full`) | I2I (thay DeepFashion) | 26.741 | **0,9329 / 0,6797** | 0,7512 / 0,4066 | 0,7310 / 0,3991 | 0,9212 / 0,6637 | — (I2I chỉ dùng vector ảnh) |
| Công khai — FashionIQ (14.975 ảnh, `full`, TB 3 loại) | CIR `sum` EN (R@10/R@50) | 5.669 | **0,2777 / 0,4556** | 0,0927 / 0,2203 | 0,0266 / 0,0728 | 0,2603 / 0,4254 | — (thiếu nhãn thuộc tính) |
| Công khai — FashionIQ (14.975 ảnh, `full`, TB 3 loại) | CIR `sum` VI (R@10/R@50) | 5.669 | **0,2338 / 0,3965** | 0,0762 / 0,1894 | 0,0450 / 0,1163 | 0,1397 / 0,2622 | — (thiếu nhãn thuộc tính) |
| **Tự xây — Bộ crawl đầu tiên test (6.926 ảnh)** | **T2I VI** | 250 | 0,8680 / 0,3986 | **0,8880 / 0,4423** | 0,5560 / 0,1727 | 0,6640 / 0,2590 | **0,9000 / 0,7933** (`cfg_v5_11`) |
| **Tự xây — Bộ crawl đầu tiên test (6.926 ảnh)** | **CIR VI** (`sum` / hệ thống) | 120 | 0,4333 / 0,0583 | **0,5417 / 0,0746** | 0,2833 / 0,0420 | 0,3000 / 0,0301 | **0,9250 / 0,8807** (`cir_v1_08`) |
| **Tự xây — Bộ crawl mới (3.587 ảnh, duyệt 05/12)** | **T2I VI** | 209 | 0,8660 / 0,3390 | **0,9426 / 0,3958** | 0,6172 / 0,1703 | 0,6699 / 0,2610 | **0,9378 / 0,7735** (`cfg_v5_11`) |
| **Tự xây — Bộ crawl mới (3.587 ảnh, duyệt 05/12)** | **CIR VI** (`sum` / hệ thống) | 120 | 0,3250 / 0,0381 | **0,3917 / 0,0396** | 0,2583 / 0,0310 | 0,2500 / 0,0230 | **0,9500 / 0,9180** (`cir_v1_08`) |

![So sánh Model thuần B0–B3 giữa benchmark công khai và benchmark tự xây](figures/bench_own_vs_public.png)

- **Nhận xét định lượng (chỉ dựa trên số đo và khoảng tin cậy 95%)**:
  - **Đảo chiều hiệu ứng `B1 − B0` nhất quán trên cả hai bộ tự xây**: trên toàn bộ benchmark công khai (Fashion200K EN/VI v2, I2I, FashionIQ EN/VI), `B1 < B0` rõ rệt (vd. Fashion200K T2I VI v2 Δ R@10 `−0,2289 [−0,2390; −0,2194]`); ngược lại trên cả hai bộ tự xây, `B1 > B0` ở T2I (bộ crawl đầu tiên Δ mAP@10 `+0,0437 [+0,0079; +0,0747]`; bộ crawl mới Δ R@10 `+0,0766 [+0,0287; +0,1244]` và Δ mAP@10 `+0,0568 [+0,0155; +0,1008]`, cả hai có ý nghĩa 95% CI) và dương ở CIR `sum` (`+0,1083` và `+0,0667` R@10).
  - **Chiều hiệu ứng `B2 − B3` trên SigLIP**: trên cả hai bộ tự xây, `B2 < B3` có ý nghĩa ở T2I mAP@10 (`−0,0863` và `−0,0906`); tách theo loại câu cho thấy trên bộ crawl mới B2 tăng mạnh ở câu mẫu tiếng Việt (`kind="template"`: `0,7156` vs `0,5046`) và câu không dấu (`0,4242` vs `0,2424`) nhưng giảm sâu ở câu tiêu đề lẫn tiếng Anh/SKU (`kind="title"`: `0,5100` vs `0,8500`).
  - **Chênh lệch `B1 − B2`**: SigLIP2 fine-tune vượt SigLIP fine-tune có ý nghĩa trên cả hai bộ tự xây ở cả T2I (Δ R@10 `+0,3320` và `+0,3254`) lẫn CIR `sum` (Δ R@10 `+0,2583` và `+0,1333`).
  - **Đóng góp của tầng hệ thống**: trên cả hai bộ tự xây, chuyển từ Model thuần B1 sang Hệ thống SigLIP2 đẩy T2I mAP@10 từ `0,4423 → 0,7933` (bộ crawl đầu tiên) và `0,3958 → 0,7735` (bộ crawl mới), đều vượt ngưỡng đề cương `≥ 0,75`; CIR đạt `0,9250 / 0,8807` và `0,9500 / 0,9180`.

### 4.F.4 Đánh giá B0–B3 Model thuần trên bộ crawl mới (3.587 ảnh — chạy một lần, có duyệt ngày 05/12/2026)

Nguồn dữ liệu: `reports/hoan_thien/data/own_bench_crawl_v3_results.json`, `reports/hoan_thien/data/own_bench_crawl_v3_bootstrap.json`; script: `scripts/p4f_build_own_gallery.py --dataset crawl_v3`, `scripts/p4f_encode_own_queries.py --dataset crawl_v3`, `scripts/p4f_eval_own_bench.py --dataset crawl_v3`.
- **Điều kiện ngoại lệ có duyệt (05/12/2026)**: chạy đúng **một lần** cho B0 (T2I + CIR), B3 (T2I + CIR) và CIR `sum` Model thuần cho B1, B2 trên tập kiểm thử độc lập bộ crawl mới (3.587 ảnh, 14 thương hiệu); không chỉnh sửa gì sau khi xem số.
- **Kiểm định trước chạy & đối chiếu**:
  - SHA-256 của `eval/crawl_v3_t2i_queries.json` và `eval/crawl_v3_cir_pairs.json` khớp tuyệt đối `eval/crawl_v3_eval_set.sha256` (CRLF).
  - Gallery B0 (`index/bench_own_crawl_v3_B0`, RAM trống trước nạp `7,06 GB`) và B3 (`index/bench_own_crawl_v3_B3`, RAM trống trước nạp `7,18 GB`) dựng mới trên đúng 3.587 ảnh cùng thứ tự `id_map.json`; B1 (`index/crawl_v3_gallery`, `2a67b15f…`) và B2 (`index/_backup_vit2/crawl_v3_gallery`, `5ceac018…`) dùng lại vector đã có sau khi kiểm Hash Guard.
  - Đối chiếu chéo T2I `model_only` với kết quả đã lưu: B1 R@10 `0,9426` vs `0,9426` (mAP@10 `0,3958` vs `0,3959`); B2 R@10 `0,6172` vs `0,6172` (mAP@10 `0,1703` vs `0,1699`).

#### Bảng 4.F.4a — Kết quả B0–B3 Model thuần trên bộ crawl mới (3.587 ảnh, chạy một lần, có duyệt ngày 05/12/2026)

| Cấu hình (Model thuần) | T2I (209) R@1 | T2I (209) R@5 | **T2I (209) R@10** | **T2I (209) mAP@10** | T2I `template` (109) / `title` (100) R@10 | T2I có dấu (176) / không dấu (33) R@10 | CIR `sum` (120) R@1 | CIR `sum` (120) R@5 | **CIR `sum` (120) R@10** | **CIR `sum` (120) mAP@10** | CIR đổi màu (84) / đổi giới (36) R@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **B0** SigLIP2 gốc (zero-shot) | **0,5742** | 0,7895 | 0,8660 | 0,3390 | 0,7798 / 0,9600 | 0,9034 / 0,6667 | 0,0917 | 0,2333 | 0,3250 | 0,0381 | 0,4167 / 0,1111 |
| **B1** SigLIP2 fine-tune | 0,5550 | **0,8565** | **0,9426** | **0,3958** | **0,9174** / **0,9700** | **0,9602** / **0,8485** | **0,1083** | **0,2833** | **0,3917** | **0,0396** | **0,4643** / **0,2222** |
| **B2** SigLIP fine-tune | 0,2201 | 0,5215 | 0,6172 | 0,1703 | 0,7156 / 0,5100 | 0,6534 / 0,4242 | 0,0417 | 0,1917 | 0,2583 | 0,0310 | 0,2738 / **0,2222** |
| **B3** SigLIP gốc (zero-shot) | 0,4258 | 0,6077 | 0,6699 | 0,2610 | 0,5046 / 0,8500 | 0,7500 / 0,2424 | 0,0500 | 0,1667 | 0,2500 | 0,0230 | 0,3095 / 0,1111 |

#### Bảng 4.F.4b — Bootstrap 1.000 lần ghép cặp trên bộ crawl mới (`seed=42`, hiệu `A − B`)

| Tác vụ | So sánh (`A vs B`) | Δ R@10 [95% CI] | Ý nghĩa (95% CI) | Δ mAP@10 [95% CI] | Ý nghĩa (95% CI) |
|---|---|---:|---|---:|---|
| Text→Ảnh (209) | **B1 vs B0** (SigLIP2 FT − gốc) | **`+0,0766 [+0,0287; +0,1244]`** | **Có ý nghĩa (B1 > B0)** | **`+0,0568 [+0,0155; +0,1008]`** | **Có ý nghĩa (B1 > B0)** |
| Text→Ảnh (209) | **B2 vs B3** (SigLIP FT − gốc) | `-0,0526 [-0,1435; +0,0432]` | Chưa rõ (CI chứa 0) | **`-0,0906 [-0,1401; -0,0432]`** | **Có ý nghĩa (B2 < B3)** |
| Text→Ảnh (209) | **B1 vs B2** (SigLIP2 FT − SigLIP FT) | **`+0,3254 [+0,2630; +0,4019]`** | **Có ý nghĩa (B1 > B2)** | **`+0,2255 [+0,1790; +0,2753]`** | **Có ý nghĩa (B1 > B2)** |
| CIR `sum` (120) | **B1 vs B0** (SigLIP2 FT − gốc) | `+0,0667 [-0,0250; +0,1500]` | Chưa rõ (CI chứa 0) | `+0,0015 [-0,0219; +0,0203]` | Chưa rõ (CI chứa 0) |
| CIR `sum` (120) | **B2 vs B3** (SigLIP FT − gốc) | `+0,0083 [-0,0750; +0,0917]` | Chưa rõ (CI chứa 0) | `+0,0080 [-0,0088; +0,0264]` | Chưa rõ (CI chứa 0) |
| CIR `sum` (120) | **B1 vs B2** (SigLIP2 FT − SigLIP FT) | **`+0,1333 [+0,0417; +0,2167]`** | **Có ý nghĩa (B1 > B2)** | `+0,0086 [-0,0076; +0,0218]` | Chưa rõ (CI chứa 0) |

### 4.F.5 Phân tích theo nhóm số ảnh đúng `g` và đối chiếu độ khó (thuần CPU)

Nguồn dữ liệu: `reports/hoan_thien/data/own_bench_by_ngt.json`; biểu đồ: `reports/hoan_thien/figures/bench_by_ngt_difficulty.png`; script: `scripts/p4f5_by_ngt.py`.
- Ngưỡng phân nhóm cố định theo số ảnh đúng `g` mỗi truy vấn/cặp: `1–5`, `6–20`, `21–100`, `>100` (không đổi sau khi xem số).
- Mốc tham chiếu xếp hạng ngẫu nhiên (không hoàn lại): `E[R@10_rand | N, g] = 1 − C(N − g, 10) / C(N, 10)` với `N` là cỡ gallery ứng viên hiệu dụng (`N − 1` khi loại ảnh tham chiếu ở CIR / I2I), báo trung bình trên từng nhóm.
- Hệ thống (`cfg_v5_11` cho T2I, `cir_v1_08` cho CIR): đọc trực tiếp từ `per_query.csv` đã lưu (chỉ có `R@10` và `AP@10`, không chạy lại Hệ thống).
- Kiểm chứng nhất quán: trung bình có trọng số theo `n` của 4 nhóm khớp tuyệt đối (`< 1e-4`) với tổng toàn tập ở các bảng B0–B3 bộ tự xây và benchmark công khai.

#### Bộ crawl đầu tiên (test, N=6.926) — Text→Ảnh (n=250, N hiệu dụng=6.926)

| Nhóm `g` | n (%) | `g` TB | Ngẫu nhiên E[R@10] | B0 R@1 / R@5 / R@10 / mAP@10 | **B1 R@1 / R@5 / R@10 / mAP@10** | B2 R@1 / R@5 / R@10 / mAP@10 | B3 R@1 / R@5 / R@10 / mAP@10 | Hệ thống `cfg_v5_11` R@10 / mAP@10 | Bootstrap B1−B0 R@10 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1–5 | 31 (12,4%) | 4,0 | 0,0057 | 0,2903 / 0,4194 / 0,4516 / 0,2227 | **0,4194 / 0,6774 / 0,7097 / 0,3248** | 0,0968 / 0,1613 / 0,1935 / 0,0345 | 0,0645 / 0,2581 / 0,3226 / 0,0998 | 0,8065 / 0,6315 | **`+0,2581 [+0,0968; +0,4194]`** |
| 6–20 | 96 (38,4%) | 10,7 | 0,0153 | 0,4167 / 0,8229 / 0,9062 / 0,2301 | **0,4479 / 0,7917 / 0,8646 / 0,2647** | 0,1667 / 0,3958 / 0,5625 / 0,0968 | 0,1771 / 0,3333 / 0,5104 / 0,0926 | 0,8958 / 0,7685 | `-0,0417 [-0,1042; +0,0208]` |
| 21–100 | 72 (28,8%) | 46,5 | 0,0649 | 0,6944 / 0,8750 / 0,9028 / 0,4426 | **0,7639 / 0,9028 / 0,9444 / 0,5689** | 0,2778 / 0,4722 / 0,6111 / 0,2292 | 0,4583 / 0,6528 / 0,8056 / 0,2995 | 0,9028 / 0,7894 | — |
| >100 | 51 (20,4%) | 373,9 | 0,3905 | 0,8627 / 1,0000 / 1,0000 / 0,7605 | **0,8431 / 0,9412 / 0,9608 / 0,6692** | 0,4118 / 0,6275 / 0,6863 / 0,3200 | 0,7059 / 0,9412 / 0,9608 / 0,6119 | 0,9608 / 0,9437 | — |
| **Tổng** | **250 (100%)** | **94,3** | **0,1049** | 0,5720 / 0,8240 / 0,8680 / 0,3986 | **0,6160 / 0,8400 / 0,8880 / 0,4423** | 0,2400 / 0,4360 / 0,5560 / 0,1727 | 0,3520 / 0,5400 / 0,6640 / 0,2590 | 0,9000 / 0,7933 | — |

#### Bộ crawl đầu tiên (test, N=6.926) — CIR `sum` (n=120, N hiệu dụng=6.925)

| Nhóm `g` | n (%) | `g` TB | Ngẫu nhiên E[R@10] | B0 R@1 / R@5 / R@10 / mAP@10 | **B1 R@1 / R@5 / R@10 / mAP@10** | B2 R@1 / R@5 / R@10 / mAP@10 | B3 R@1 / R@5 / R@10 / mAP@10 | Hệ thống `cir_v1_08` R@10 / mAP@10 | Bootstrap B1−B0 R@10 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1–5 | 29 (24,2%) | 3,6 | 0,0052 | 0,0345 / 0,1379 / 0,2414 / 0,0185 | **0,0690 / 0,2069 / 0,3793 / 0,0478** | 0,0345 / 0,0690 / 0,1724 / 0,0158 | 0,0000 / 0,0000 / 0,0690 / 0,0029 | 0,9310 / 0,8791 | `+0,1379 [-0,1034; +0,3793]` |
| 6–20 | 54 (45,0%) | 10,4 | 0,0150 | 0,0926 / 0,2778 / 0,3333 / 0,0342 | **0,1296 / 0,3519 / 0,5000 / 0,0540** | 0,0556 / 0,2037 / 0,2778 / 0,0270 | 0,0185 / 0,1667 / 0,2407 / 0,0164 | 0,8704 / 0,8016 | **`+0,1667 [+0,0370; +0,2963]`** |
| 21–100 | 31 (25,8%) | 45,7 | 0,0637 | 0,2581 / 0,4839 / 0,6774 / 0,1385 | **0,2903 / 0,5806 / 0,7419 / 0,1110** | 0,1290 / 0,2581 / 0,3871 / 0,0583 | 0,0968 / 0,4194 / 0,5484 / 0,0781 | 1,0000 / 1,0000 | — |
| >100 | 6 (5,0%) | 209,5 | 0,2599 | 0,0000 / 0,8333 / 1,0000 / 0,0542 | **0,3333 / 0,5000 / 0,6667 / 0,2003** | 0,3333 / 0,3333 / 0,3333 / 0,2195 | 0,1667 / 0,5000 / 0,6667 / 0,0379 | 1,0000 / 0,9833 | — |
| **Tổng** | **120 (100%)** | **27,9** | **0,0375** | 0,1167 / 0,3250 / 0,4333 / 0,0583 | **0,1667 / 0,3833 / 0,5417 / 0,0746** | 0,0833 / 0,1917 / 0,2833 / 0,0420 | 0,0417 / 0,2083 / 0,3000 / 0,0301 | 0,9250 / 0,8807 | — |

#### Bộ crawl mới (N=3.587) — Text→Ảnh (n=209, N hiệu dụng=3.587)

| Nhóm `g` | n (%) | `g` TB | Ngẫu nhiên E[R@10] | B0 R@1 / R@5 / R@10 / mAP@10 | **B1 R@1 / R@5 / R@10 / mAP@10** | B2 R@1 / R@5 / R@10 / mAP@10 | B3 R@1 / R@5 / R@10 / mAP@10 | Hệ thống `cfg_v5_11` R@10 / mAP@10 | Bootstrap B1−B0 R@10 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1–5 | 35 (16,8%) | 4,0 | 0,0110 | 0,4571 / 0,7429 / 0,8571 / 0,3037 | **0,6000 / 0,8286 / 0,9143 / 0,4154** | 0,1714 / 0,3429 / 0,5143 / 0,1311 | 0,1714 / 0,3714 / 0,4286 / 0,1164 | 0,9143 / 0,7156 | `+0,0571 [-0,0857; +0,2000]` |
| 6–20 | 77 (36,8%) | 10,9 | 0,0300 | 0,4675 / 0,7143 / 0,8442 / 0,2382 | **0,4545 / 0,8442 / 0,9091 / 0,3347** | 0,1818 / 0,4026 / 0,5065 / 0,1222 | 0,3896 / 0,5195 / 0,5844 / 0,1770 | 0,9481 / 0,7595 | `+0,0649 [-0,0260; +0,1558]` |
| 21–100 | 58 (27,8%) | 43,4 | 0,1132 | 0,7069 / 0,8793 / 0,8793 / 0,3721 | **0,6552 / 0,8793 / 0,9655 / 0,4472** | 0,2069 / 0,5862 / 0,6724 / 0,1644 | 0,4655 / 0,7414 / 0,7586 / 0,3234 | 0,9483 / 0,8072 | — |
| >100 | 39 (18,7%) | 246,8 | 0,4658 | 0,6923 / 0,8462 / 0,8974 / 0,5207 | **0,5641 / 0,8718 / 1,0000 / 0,4224** | 0,3590 / 0,8205 / 0,8462 / 0,3094 | 0,6667 / 0,7949 / 0,9231 / 0,4635 | 0,9231 / 0,8028 | — |
| **Tổng** | **209 (100%)** | **62,8** | **0,1312** | 0,5742 / 0,7895 / 0,8660 / 0,3390 | **0,5550 / 0,8565 / 0,9426 / 0,3958** | 0,2201 / 0,5215 / 0,6172 / 0,1703 | 0,4258 / 0,6077 / 0,6699 / 0,2610 | 0,9378 / 0,7735 | — |

#### Bộ crawl mới (N=3.587) — CIR `sum` (n=120, N hiệu dụng=3.586)

| Nhóm `g` | n (%) | `g` TB | Ngẫu nhiên E[R@10] | B0 R@1 / R@5 / R@10 / mAP@10 | **B1 R@1 / R@5 / R@10 / mAP@10** | B2 R@1 / R@5 / R@10 / mAP@10 | B3 R@1 / R@5 / R@10 / mAP@10 | Hệ thống `cir_v1_08` R@10 / mAP@10 | Bootstrap B1−B0 R@10 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1–5 | 37 (30,8%) | 4,2 | 0,0116 | 0,0811 / 0,2162 / 0,2432 / 0,0580 | **0,0270 / 0,1351 / 0,2162 / 0,0232** | 0,0811 / 0,2162 / 0,2432 / 0,0512 | 0,0541 / 0,1622 / 0,1622 / 0,0292 | 0,9189 / 0,9047 | `-0,0270 [-0,1622; +0,1081]` |
| 6–20 | 50 (41,7%) | 11,8 | 0,0325 | 0,0600 / 0,2000 / 0,3000 / 0,0215 | **0,1200 / 0,3400 / 0,4400 / 0,0418** | 0,0000 / 0,1800 / 0,2400 / 0,0183 | 0,0200 / 0,1400 / 0,2800 / 0,0122 | 0,9400 / 0,9029 | **`+0,1400 [+0,0200; +0,2605]`** |
| 21–100 | 33 (27,5%) | 36,1 | 0,0956 | 0,1515 / 0,3030 / 0,4545 / 0,0409 | **0,1818 / 0,3636 / 0,5152 / 0,0548** | 0,0606 / 0,1818 / 0,3030 / 0,0277 | 0,0909 / 0,2121 / 0,3030 / 0,0326 | 1,0000 / 0,9559 | — |
| >100 | 0 (0,0%) | — | — | — | — | — | — | — | — |
| **Tổng** | **120 (100%)** | **16,1** | **0,0434** | 0,0917 / 0,2333 / 0,3250 / 0,0381 | **0,1083 / 0,2833 / 0,3917 / 0,0396** | 0,0417 / 0,1917 / 0,2583 / 0,0310 | 0,0500 / 0,1667 / 0,2500 / 0,0230 | 0,9500 / 0,9180 | — |

#### Phân bố số ảnh đúng `g` và R@10 trên benchmark công khai (bản `full`)

| Bộ công khai & tác vụ | Nhóm `g` | n (%) | `g` TB | Ngẫu nhiên E[R@10] | B0 R@10 / mAP@10 | B1 R@10 / mAP@10 | B2 R@10 / mAP@10 | B3 R@10 / mAP@10 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Fashion200K T2I EN (N=29.786) | 1–5 | 9.256 (93,9%) | 2,6 | 0,0009 | 0,5975 / 0,3280 | 0,2079 / 0,0629 | 0,0014 / 0,0001 | 0,6006 / 0,3243 |
| Fashion200K T2I EN (N=29.786) | 6–20 | 568 (5,8%) | 7,7 | 0,0026 | 0,6180 / 0,2380 | 0,2975 / 0,0482 | 0,0035 / 0,0001 | 0,5898 / 0,2078 |
| Fashion200K T2I EN (N=29.786) | 21–100 | 27 (0,3%) | 39,9 | 0,0133 | 0,8148 / 0,2865 | 0,6667 / 0,0967 | 0,0370 / 0,0019 | 0,7778 / 0,2223 |
| Fashion200K T2I EN (N=29.786) | >100 | 2 (0,0%) | 124,0 | 0,0409 | 1,0000 / 0,3299 | 0,5000 / 0,0050 | 0,0000 / 0,0000 | 1,0000 / 0,2890 |
| Fashion200K T2I VI v2 (N=29.786) | 1–5 | 9.256 (93,9%) | 2,6 | 0,0009 | 0,3308 / 0,1445 | 0,1019 / 0,0278 | 0,0100 / 0,0020 | 0,0578 / 0,0184 |
| Fashion200K T2I VI v2 (N=29.786) | 6–20 | 568 (5,8%) | 7,7 | 0,0026 | 0,4067 / 0,1066 | 0,1637 / 0,0230 | 0,0158 / 0,0013 | 0,1232 / 0,0237 |
| Fashion200K T2I VI v2 (N=29.786) | 21–100 | 27 (0,3%) | 39,9 | 0,0133 | 0,2963 / 0,0500 | 0,3333 / 0,0361 | 0,0370 / 0,0012 | 0,1481 / 0,0158 |
| Fashion200K T2I VI v2 (N=29.786) | >100 | 2 (0,0%) | 124,0 | 0,0409 | 0,0000 / 0,0000 | 0,5000 / 0,0417 | 0,0000 / 0,0000 | 0,0000 / 0,0000 |
| Fashion200K I2I (N=29.785) | 1–5 | 24.739 (92,5%) | 2,7 | 0,0009 | 0,9295 / 0,6873 | 0,7429 / 0,4128 | 0,7223 / 0,4052 | 0,9177 / 0,6714 |
| Fashion200K I2I (N=29.785) | 6–20 | 1.852 (6,9%) | 8,6 | 0,0029 | 0,9784 / 0,5822 | 0,8558 / 0,3260 | 0,8364 / 0,3147 | 0,9644 / 0,5620 |
| Fashion200K I2I (N=29.785) | 21–100 | 150 (0,6%) | 24,3 | 0,0081 | 0,9400 / 0,6289 | 0,8200 / 0,3809 | 0,8600 / 0,4283 | 0,9667 / 0,6449 |
| FashionIQ CIR `sum` EN (TB 3 loại, g=1) | 1–5 (100% `g=1`) | 5.669 (100,0%) | 1,0 | 0,0021 | 0,2777 / — | 0,0927 / — | 0,0266 / — | 0,2603 / — |
| FashionIQ CIR `sum` VI (TB 3 loại, g=1) | 1–5 (100% `g=1`) | 5.669 (100,0%) | 1,0 | 0,0021 | 0,2338 / — | 0,0762 / — | 0,0450 / — | 0,1397 / — |

#### Bảng đối chiếu độ khó cùng nhóm số ảnh đúng `g` (Model thuần B0 vs B1 — R@10 & mốc ngẫu nhiên)

| Bộ dữ liệu & tác vụ | Nhóm `1–5`: n / rand / B0 / **B1** | Nhóm `6–20`: n / rand / B0 / **B1** | Nhóm `21–100`: n / rand / B0 / **B1** | Nhóm `>100`: n / rand / B0 / **B1** |
|---|---|---|---|---|
| Công khai — Fashion200K T2I EN | 9.256 / 0,0009 / 0,5975 / **0,2079** | 568 / 0,0026 / 0,6180 / **0,2975** | 27 / 0,0133 / 0,8148 / **0,6667** | 2 / 0,0409 / 1,0000 / **0,5000** |
| Công khai — Fashion200K T2I VI v2 | 9.256 / 0,0009 / 0,3308 / **0,1019** | 568 / 0,0026 / 0,4067 / **0,1637** | 27 / 0,0133 / 0,2963 / **0,3333** | 2 / 0,0409 / 0,0000 / **0,5000** |
| Công khai — Fashion200K I2I | 24.739 / 0,0009 / 0,9295 / **0,7429** | 1.852 / 0,0029 / 0,9784 / **0,8558** | 150 / 0,0081 / 0,9400 / **0,8200** | — (`n=0`) |
| Tự xây — Bộ crawl đầu tiên test T2I | 31 / 0,0057 / 0,4516 / **0,7097** | 96 / 0,0153 / 0,9062 / **0,8646** | 72 / 0,0649 / 0,9028 / **0,9444** | 51 / 0,3905 / 1,0000 / **0,9608** |
| Tự xây — Bộ crawl mới T2I | 35 / 0,0110 / 0,8571 / **0,9143** | 77 / 0,0300 / 0,8442 / **0,9091** | 58 / 0,1132 / 0,8793 / **0,9655** | 39 / 0,4658 / 0,8974 / **1,0000** |
| Tự xây — Bộ crawl đầu tiên test CIR `sum` | 29 / 0,0052 / 0,2414 / **0,3793** | 54 / 0,0150 / 0,3333 / **0,5000** | 31 / 0,0637 / 0,6774 / **0,7419** | 6 / 0,2599 / 1,0000 / **0,6667** |
| Tự xây — Bộ crawl mới CIR `sum` | 37 / 0,0116 / 0,2432 / **0,2162** | 50 / 0,0325 / 0,3000 / **0,4400** | 33 / 0,0956 / 0,4545 / **0,5152** | — (`n=0`) |
| Công khai — FashionIQ CIR `sum` EN (`g=1`) | 5.669 / 0,0021 / 0,2777 / **0,0927** | — (`n=0`) | — (`n=0`) | — (`n=0`) |
| Công khai — FashionIQ CIR `sum` VI (`g=1`) | 5.669 / 0,0021 / 0,2338 / **0,0762** | — (`n=0`) | — (`n=0`) | — (`n=0`) |

![Phân tích theo nhóm số ảnh đúng g và đối chiếu độ khó giữa benchmark công khai và tự xây](figures/bench_by_ngt_difficulty.png)

- **Nhận xét định lượng theo nhóm `g` (chỉ dựa trên số đo và 95% CI, không suy diễn nguyên nhân)**:
  - **Phân bố độ khó và mốc ngẫu nhiên chênh lệch mạnh giữa công khai và tự xây**: trên benchmark công khai, `93,9%` truy vấn Fashion200K T2I (`9.256/9.853`), `92,5%` Fashion200K I2I (`24.739/26.741`) và `100,0%` FashionIQ CIR (`5.669`, `g=1`) nằm ở nhóm `1–5` với mốc ngẫu nhiên `E[R@10_rand] = 0,0009–0,0021`. Ngược lại, trên bộ tự xây T2I có `49,2%` (bộ crawl đầu tiên test: `123/250`) và `46,4%` (bộ crawl mới: `97/209`) truy vấn nằm ở `g > 20`; riêng nhóm `>100` (`g` TB `373,9` và `246,8`) có `E[R@10_rand]` đạt `0,3905` và `0,4658` (toàn tập `0,1049` và `0,1312`).
  - **Trong nhóm khó nhất (`1–5`, `E[R@10_rand] = 0,0052–0,0116`)**:
    - T2I bộ tự xây: cả B0 và B1 vẫn vượt rất xa mốc ngẫu nhiên; trên bộ crawl đầu tiên test (`n=31`), `B1 = 0,7097` cao hơn `B0 = 0,4516` có ý nghĩa thống kê (`Δ = +0,2581 [+0,0968; +0,4194]`, CI rộng do `n=31`); trên bộ crawl mới (`n=35`), `B1 = 0,9143` vs `B0 = 0,8571` (`Δ = +0,0571 [-0,0857; +0,2000]`, CI rộng chứa 0).
    - CIR `sum` Model thuần bộ tự xây: R@10 hạ mạnh so với trung bình toàn tập (`B1 = 0,3793` trên `n=29` và `0,2162` trên `n=37`; `B0 = 0,2414` và `0,2432`), cả hai CI của `B1 − B0` đều rộng và chứa 0 (`[-0,1034; +0,3793]` và `[-0,1622; +0,1081]`). Ở nhóm `6–20` (`n=54` và `n=50`), `B1 > B0` có ý nghĩa 95% CI trên cả hai bộ (`+0,1667 [+0,0370; +0,2963]` và `+0,1400 [+0,0200; +0,2605]`).
    - Cùng nhóm `1–5` trên công khai: Fashion200K T2I VI v2 `B0 = 0,3308` / `B1 = 0,1019`, T2I EN `B0 = 0,5975` / `B1 = 0,2079`, FashionIQ CIR VI (`g=1`) `B0 = 0,2338` / `B1 = 0,0762` — chiều `B1 < B0` giữ nguyên ở nhóm `1–5` và `6–20` công khai, trái chiều với phần lớn nhóm tương ứng trên bộ tự xây.
  - **Hệ thống (`cfg_v5_11`, `cir_v1_08`) ở nhóm khó `1–5`**: T2I đạt `0,8065 / 0,6315` (bộ crawl đầu tiên) và `0,9143 / 0,7156` (bộ crawl mới); CIR đạt `0,9310 / 0,8791` và `0,9189 / 0,9047` (cần đọc kèm giới hạn định nghĩa ground truth theo thuộc tính đã nêu).

---

## Tệp và mã nguồn Pha 4

- Mã thư viện: `src/eval/benchmarks/{download.py,encoders.py,leakage.py,protocols.py,translate.py,query_cache.py}`, `src/eval/own_bench.py`.
- Script: `scripts/p4_encode_queries.py`, `scripts/p4_eval_from_cache.py`, `scripts/p4_verify_decoupled.py`, `scripts/p4_diagnose_b2.py`, `scripts/p4_fix_f200k_vi.py`, `scripts/p4_encode_f200k_vi_v2.py`, `scripts/p4_eval_f200k_vi_v2.py`, `scripts/p4_bootstrap.py`, `scripts/p4_tables.py`, `scripts/p4_examples.py`, `scripts/p4_latency.py`, `scripts/p4f_own_bench_inventory.py`, `scripts/p4f_build_own_gallery.py`, `scripts/p4f_encode_own_queries.py`, `scripts/p4f_eval_own_bench.py`, `scripts/p4f5_by_ngt.py` (và các script 4.2 trước đó `scripts/p4_build_bench_index.py`, `p4_parity.py`, `p4_lowmem_parity.py`, `p4_ram_load.py`, `p4_sanity_recheck.py`).
- Dữ liệu kết quả: `reports/hoan_thien/data/bench_fashion200k_{B0..B3}.json`, `bench_fashioniq_{B0..B3}.json`, `bench_b2_diagnosis.json`, `bench_translations_fashion200k_v2.json`, `bench_f200k_vi_fix_audit.json`, `bench_f200k_vi_v2_comparison.json`, `bench_perquery/*.npz`, `bench_bootstrap.json`, `bench_breakdowns.json`, `bench_summary.csv`, `bench_tables.md`, `bench_ram_4a.json`, `bench_4a_verify_b1_dress200.json`, `bench_latency_B1_fashion200k.json`, `bench_latency_B1_fashioniq_shirt.json`, `own_bench_inventory.json`, `own_bench_results.json`, `own_bench_bootstrap.json`, `own_bench_crawl_v3_results.json`, `own_bench_crawl_v3_bootstrap.json`, `own_bench_by_ngt.json`.
- Hình ảnh: `reports/hoan_thien/figures/bench_{fashion200k_t2i,fashion200k_i2i,fashioniq_cir}_examples_{good,bad}.png`, `reports/hoan_thien/figures/bench_own_vs_public.png`, `reports/hoan_thien/figures/bench_by_ngt_difficulty.png`.
- Cache vector truy vấn & gallery bổ sung (có `manifest.json` Hash Guard, nằm trong `.gitignore`): `index/bench_query_cache/{B0,B1,B2,B3}/`, `index/bench_own_query_cache/{B0,B1,B2,B3}/`, `index/bench_own_query_cache_crawl_v3/{B0,B1,B2,B3}/`, `index/bench_own_crawl_v2_test_{B0,B3}/`, `index/bench_own_crawl_v3_{B0,B3}/`.
- Test tự động: `tests/test_p4_benchmarks.py`.
