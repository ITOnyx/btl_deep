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

Nguồn số liệu: `reports/hoan_thien/data/bench_fashion200k_{B0..B3}.json`, `bench_fashioniq_{B0..B3}.json`, `bench_bootstrap.json`, `bench_breakdowns.json`, `bench_summary.csv`. Seed 42; FAISS `IndexHNSWFlat` (M=32, efC=200, efS=128, cosine).

### 1. Fashion200K — Text→Ảnh (giao thức của dự án, không so trực tiếp với bài báo)

- Gallery: 29.786 ảnh test tải được; truy vấn: **9.853** mô tả duy nhất (gộp mô tả trùng khít chữ thường).
- Chỉ số dự án (`src/eval/metrics.py`): `R@K` = binary hit@K; `mAP@10` = AP@10 chia cho `min(số ảnh đúng, 10)` (cột `mAP@10 không cắt` chia cho tổng số ảnh đúng để đối chứng — chênh lệch ≤ 0,0009).

| Cấu hình | Ngôn ngữ | R@1 | R@5 | R@10 | R@50 | mAP@10 (dự án) | mAP@10 (không cắt) | Số truy vấn |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0 SigLIP2 gốc (zero-shot) | EN | 0,3167 | 0,5042 | **0,5993** | 0,7865 | **0,3227** | 0,3218 | 9.853 |
| B0 SigLIP2 gốc (zero-shot) | VI | 0,1199 | 0,2361 | **0,2982** | 0,4841 | **0,1231** | 0,1229 | 9.853 |
| B1 SigLIP2 fine-tune | EN | 0,0574 | 0,1509 | **0,2144** | 0,4072 | **0,0622** | 0,0619 | 9.853 |
| B1 SigLIP2 fine-tune | VI | 0,0245 | 0,0672 | **0,0962** | 0,2212 | **0,0241** | 0,0240 | 9.853 |
| B2 SigLIP fine-tune | EN | 0,0001 | 0,0006 | **0,0016** | 0,0077 | **0,0001** | 0,0001 | 9.853 |
| B2 SigLIP fine-tune | VI (gốc v1) | 0,0012 | 0,0048 | **0,0082** | 0,0324 | **0,0014** | 0,0014 | 9.853 |
| B3 SigLIP gốc (zero-shot) | EN | 0,3156 | 0,5051 | **0,6005** | 0,7853 | **0,3173** | 0,3165 | 9.853 |
| B3 SigLIP gốc (zero-shot) | VI | 0,0183 | 0,0432 | **0,0611** | 0,1393 | **0,0181** | 0,0181 | 9.853 |

- Bản `dedup` (loại 6 ảnh trùng pHash với train): R@10 và mAP@10 chênh ≤ 0,0001 ở cả B0–B3 (vd. B1 EN `0,2144 → 0,2145`, B1 VI `0,0962 → 0,0962`).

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

Do B2 đạt kết quả rất thấp trên Fashion200K T2I (EN `0,0016`, VI gốc `0,0082`) trong khi Ảnh→Ảnh đạt `0,7310`, đã kiểm tra toàn diện pipeline văn bản và đối chứng trực tiếp trên bộ crawl đầu tiên (nguồn: `reports/hoan_thien/data/bench_b2_diagnosis.json`, script `scripts/p4_diagnose_b2.py`):

| Hạng mục kiểm tra | Kết quả đo thực tế | Kết luận |
|---|---|---|
| Tokenizer & tiền xử lý | `SiglipTokenizer`, `pad_token_id=1`, `eos_token_id=1`, `max_length=128`, `padding="max_length"`, `AutoTokenizer == AutoProcessor.tokenizer` (`true`) | Khớp lúc huấn luyện |
| Bảng nhúng vị trí & checkpoint | `position_embedding` `[128, 1152]`, `position_ids` `[1, 128]`; SHA-256 `5ceac018…` khớp `config.yaml.bak_vit2` và index đối chứng | Khớp |
| Chuẩn hóa L2 & giá trị vector cache | Không có NaN/inf; chuẩn L2 `0,9995–1,0005` trên cả EN và VI | Hợp lệ |
| Đường nạp ít RAM vs `load_siglip_model` cũ | Sai khác tuyệt đối lớn nhất trên 5 câu thử `max_abs_diff = 0,0` (cosine min `0,999591`) | Trùng khít từng bit |
| **Đối chứng 250 truy vấn bộ crawl đầu tiên** (đường `p4_encode_queries.py` trên `index/_backup_vit2/crawl_v2_test_gallery`) | **R@1 = 0,2400, R@5 = 0,4360, R@10 = 0,5560**, mAP@10 = 0,1727 (số đã lưu `reports/crawl_v2_test_eval/vit2_app/summary.json`: R@1 0,2400, R@5 0,4360, R@10 0,5560, mAP@10 0,1725) | **Không có lỗi pipeline** |
| Phân bố cosine nội bộ của vector chữ B2 (500 câu đầu Fashion200K) | **EN**: `text-text cos TB = 0,6524` (độ lệch `0,0999`), `text-img cos max = 0,6584`; **VI**: `text-text cos TB = 0,3798` (`0,1917`), `text-img cos max = 0,8330` | Vector EN bị co cụm mạnh |

- Kết luận kiểm tra: pipeline văn bản của B2 hoạt động chính xác (tái lập trùng khít bộ crawl đầu tiên); điểm thấp trên Fashion200K EN/VI không phải do lỗi mã nguồn mà đi kèm hiện tượng co cụm biểu diễn văn bản tiếng Anh (`text-text cos TB = 0,6524` khi mở rộng `position_embedding` 16 → 128 và fine-tune thuần tiếng Việt).

### 3. Fashion200K T2I — Tách kết quả theo nhóm số ảnh đúng, lỗi dịch `"top"` → `"đầu"` và đánh giá lại sau sửa thuật ngữ VI

Phân bố số ảnh đúng trên 9.853 truy vấn: `1`: 2.858 (29,0%), `2`: 1.862 (18,9%), `3–5`: 4.536 (46,0%), `6–10`: 508 (5,2%), `>10`: 89 (0,9%); trung bình 3,023, lớn nhất 141.

| Cấu hình | Ngôn ngữ | 1 ảnh (n=2.858) R@10 / mAP@10 | 2 ảnh (n=1.862) R@10 / mAP@10 | 3–5 ảnh (n=4.536) R@10 / mAP@10 | 6–10 ảnh (n=508) R@10 / mAP@10 | >10 ảnh (n=89) R@10 / mAP@10 |
|---|---|---:|---:|---:|---:|---:|
| B0 | EN | 0,5584 / 0,3525 | 0,6042 / 0,3355 | 0,6193 / 0,3095 | 0,6043 / 0,2384 | 0,7640 / 0,2530 |
| B0 | VI (v1) | 0,2299 / 0,1294 | 0,2556 / 0,1121 | 0,3474 / 0,1271 | 0,3799 / 0,0993 | 0,4045 / 0,0893 |
| B1 | EN | 0,1641 / 0,0729 | 0,2137 / 0,0648 | 0,2330 / 0,0559 | 0,2835 / 0,0463 | 0,4944 / 0,0733 |
| B1 | VI (v1) | 0,0626 / 0,0259 | 0,0832 / 0,0205 | 0,1138 / 0,0251 | 0,1437 / 0,0184 | 0,2809 / 0,0249 |
| B2 | EN | 0,0007 / 0,0001 | 0,0005 / 0,0000 | 0,0022 / 0,0001 | 0,0020 / 0,0001 | 0,0225 / 0,0012 |
| B2 | VI (v1) | 0,0059 / 0,0014 | 0,0075 / 0,0017 | 0,0093 / 0,0014 | 0,0039 / 0,0001 | 0,0674 / 0,0034 |
| B3 | EN | 0,5689 / 0,3670 | 0,6176 / 0,3378 | 0,6135 / 0,2918 | 0,5807 / 0,2101 | 0,7079 / 0,2006 |
| B3 | VI (v1) | 0,0343 / 0,0168 | 0,0564 / 0,0190 | 0,0721 / 0,0181 | 0,1181 / 0,0216 | 0,1348 / 0,0251 |

Giải thích cặp số **`0,1221` vs `0,0608`** trên bản dịch VI gốc (v1):
- Cả hai giá trị đều là **Recall@10** của cấu hình **B1 (SigLIP2 fine-tune)** trên **tập con 1.085 truy vấn Fashion200K mà câu EN gốc chứa từ `"top"`**:
  - `0,1221` (mAP@10 `0,0391`) là R@10 trên **213** truy vấn có `"top"` mà `vinai-translate-en2vi-v2` **không** dịch sai thành `"đầu"`.
  - `0,0608` (mAP@10 `0,0111`) là R@10 trên **872** truy vấn có `"top"` bị dịch sai thành `"đầu"` (80,4% số câu có `"top"`).

Sửa bản dịch VI Fashion200K bằng bộ **27 quy tắc thuật ngữ thời trang** có điều kiện trên cả EN nguồn và VI dịch (`scripts/p4_fix_f200k_vi.py` → `bench_translations_fashion200k_v2.json`, giữ nguyên bản gốc `bench_translations_fashion200k.json`; chi tiết tại `bench_f200k_vi_fix_audit.json`), làm thay đổi **2.597/9.853 câu (26,36%)**:
- Các nhóm sửa lớn nhất: `top → đầu` → `áo kiểu` (862 câu), `crop top` → `áo crop top` (3), `tank top` → `áo tank top` (7), `gown → áo choàng` → `đầm dạ hội` (285), `legging → xà cạp` → `quần legging` (272), `cropped → cắt` → `dáng lửng` (254), `skinny → gầy` → `skinny ôm` (137), `slim → mỏng` → `dáng ôm` (116), `tank → bể/xe tăng` → `áo ba lỗ` (112), `plus size → cộng với kích thước` → `cỡ lớn` (109), `sheath → vỏ` → `dáng ôm` (84), `bomber → máy bay ném bom` → `áo khoác bomber` (78), `shift → thay đổi` → `dáng suông` (61), `cold/off-shoulder → vai lạnh/tắt vai` → `trễ vai` (84), `crop → cây trồng` → `dáng lửng` (37), `navy → hải quân` → `xanh navy` (36), `wrap → bọc` → `quấn eo` (34), `cargo → hàng hóa` → `túi hộp` (32), `flare → pháo sáng` → `dáng xòe` (29), `dress → ăn mặc` → `đầm` (29), `shell → vỏ` → `áo kiểu` (27), `skater → trượt băng` → `skater dáng xòe` (26), `slip → trượt` → `hai dây` (23), `track → theo dõi` → `thể thao` (21), `distressed → đau khổ` → `mài rách` (17), `trench → rãnh/chiến hào` → `măng tô` (3).

Chỉ mã hóa lại 2.597 câu đã đổi (`scripts/p4_encode_f200k_vi_v2.py`) và đánh giá từ cache (`scripts/p4_eval_f200k_vi_v2.py`, nguồn: `reports/hoan_thien/data/bench_f200k_vi_v2_comparison.json`):

| Cấu hình | Tập đánh giá | R@10 trước (v1) → sau (v2) | Δ R@10 [CI 95%] | mAP@10 trước (v1) → sau (v2) | Δ mAP@10 [CI 95%] |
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

- Trên bản VI sau sửa (v2), thứ hạng giữa các cấu hình không đổi: B1 vẫn thấp hơn B0 (`Δ R@10 = −0,2289` [−0,2390; −0,2194]) và cao hơn B2 (`Δ R@10 = +0,0957` [+0,0892; +0,1018]). Bản `dedup` của v2 chênh ≤ 0,0001 so với `full`.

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
| Fashion200K T2I VI gốc (v1): **B1 vs B0** | 9.853 | **−0,2020** [−0,2118; −0,1923] | mAP −0,0990 [−0,1044; −0,0935] | Có (B1 thấp hơn) |
| Fashion200K T2I VI gốc (v1): **B1 vs B2** | 9.853 | **+0,0880** [+0,0819; +0,0942] | mAP +0,0227 [+0,0206; +0,0249] | Có (B1 cao hơn) |
| Fashion200K T2I VI sau sửa (v2): **B1 vs B0** | 9.853 | **−0,2289** [−0,2390; −0,2194] | mAP −0,1145 [−0,1202; −0,1090] | Có (B1 thấp hơn) |
| Fashion200K T2I VI sau sửa (v2): **B1 vs B2** | 9.853 | **+0,0957** [+0,0892; +0,1018] | mAP +0,0256 [+0,0232; +0,0280] | Có (B1 cao hơn) |
| Fashion200K T2I B1: **VI (v1) vs EN** | 9.853 | **−0,1181** [−0,1262; −0,1105] | mAP −0,0380 [−0,0414; −0,0350] | Có (VI thấp hơn EN) |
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
| Fashion200K T2I | VI gốc (v1) | Không đạt (0,298 / 0,123) | Không đạt (0,096 / 0,024) | Không đạt (0,008 / 0,001) | Không đạt (0,061 / 0,018) |
| Fashion200K T2I | VI sau sửa (v2) | Không đạt (0,335 / 0,142) | Không đạt (0,106 / 0,028) | Không đạt (0,011 / 0,002) | Không đạt (0,062 / 0,019) |
| Fashion200K I2I | — | **Chỉ đạt R@10 (0,933)**; **mAP@10 (0,680) KHÔNG đạt ≥ 0,75** | Không đạt (0,751 / 0,407) | Không đạt (0,731 / 0,399) | **Chỉ đạt R@10 (0,921)**; **mAP@10 (0,664) KHÔNG đạt ≥ 0,75** |
| FashionIQ CIR (`sum`) | EN | Không đạt (0,278) | Không đạt (0,093) | Không đạt (0,027) | Không đạt (0,260) |
| FashionIQ CIR (`sum`) | VI | Không đạt (0,234) | Không đạt (0,076) | Không đạt (0,045) | Không đạt (0,140) |

- **Kết luận chỉ tiêu**: không có cấu hình Model thuần nào đạt đồng thời cả hai chỉ tiêu (`R@10 ≥ 0,85` và `mAP ≥ 0,75`) trên các benchmark công khai; ngay cả B0 và B3 trên Fashion200K Ảnh→Ảnh cũng chỉ đạt R@10 (`0,9329` / `0,9212`), còn mAP@10 (`0,6797` / `0,6637`) vẫn không đạt ngưỡng `0,75`.

Giả thuyết và các nguyên nhân khả dĩ giải thích mức điểm thấp của các bản fine-tune (B1, B2) trên benchmark công khai:
- **Giả thuyết lệch miền và quên tổng quát sau fine-tune sâu**: B1 và B2 đều mở 8 khối Transformer cuối mỗi nhánh (21,47% tham số SigLIP2, 27,79% tham số SigLIP) và huấn luyện dài (SigLIP2 giữ epoch 33) thuần trên **caption dày tiếng Việt** ghép với ảnh studio thương mại điện tử. Sự khác biệt lớn giữa phong cách văn bản lúc huấn luyện (caption dày tiếng Việt giàu thuộc tính) với phong cách truy vấn benchmark (tiêu đề ngắn 5 từ tiếng Anh kèm tên thương hiệu phương Tây, hoặc câu chỉnh sửa so sánh trong FashionIQ) là nguyên nhân khả dĩ khiến điểm T2I và I2I của B1, B2 giảm so với bản gốc B0, B3. Các yếu tố đi kèm phù hợp với giả thuyết này: (1) trên Ảnh→Ảnh thuần thị giác, B1/B2 giảm từ ~0,93 xuống 0,73–0,75, gợi ý không gian ảnh có thể bị co cụm theo thuộc tính thô thay vì giữ phân biệt chi tiết cấp từng sản phẩm; (2) riêng B2 (SigLIP cũ) còn mở rộng `position_embedding` 16 → 128 và học hoàn toàn trên tiếng Việt, đi kèm hiện tượng co cụm vector EN (`text-text cos TB = 0,6524` vs VI `0,3798`); (3) chưa có thí nghiệm kiểm soát tách riêng từng yếu tố (số khối mở, số epoch, tỉ lệ trộn EN/VI), nên đây là giả thuyết cần kiểm chứng thêm chứ chưa khẳng định nhân quả tuyệt đối.
- **Khác biệt giao thức đánh giá (tìm đúng sản phẩm vs tìm đúng thuộc tính)**: Fashion200K có 29% câu chỉ có 1 ảnh đúng (trung bình 3,02 ảnh đúng / 29.786 ảnh), FashionIQ chỉ có đúng 1 ảnh đích duy nhất trong 3.653–6.182 ảnh cùng loại — nghiêm ngặt hơn nhiều so với đánh giá khớp thuộc tính trên các bộ dữ liệu thương hiệu Việt.
- **Nhiễu dịch máy EN→VI**: 48% câu mẫu Fashion200K và 40% câu mẫu FashionIQ sai thuộc tính ở bản dịch gốc; sau khi sửa 27 quy tắc thuật ngữ thời trang cho Fashion200K, R@10 tăng có ý nghĩa ở B0 (+0,0368), B1 (+0,0099) và B2 (+0,0022), cho thấy dịch máy là một phần nguyên nhân nhưng không phải nguyên nhân chính.
- **Thiếu tầng Hệ thống**: không áp dụng được parser/lexicon/rerank vì gallery benchmark không có nhãn thuộc tính có cấu trúc.

### 6b. Phụ lục — Ghi chú về `cir_combiner` chưa được huấn luyện

- Trong checkpoint B1 (SigLIP2 fine-tune) và B2 (SigLIP fine-tune) có mô-đun `UpgradedAttentionCIRCombiner` (9,84 triệu tham số), nhưng trọng số bộ kết hợp này **chưa được huấn luyện hiệu quả** với câu chỉnh sửa CIR (ứng dụng chính thức `cir_v1_07`/`cir_v1_08` không dùng bộ kết hợp này).
- Số đo ghi nhận chỉ để hoàn chỉnh kiểm kê kỹ thuật, **không dùng để so sánh giữa các cấu hình**: trên FashionIQ val (bỏ ảnh tham chiếu), B1 `combiner` đạt TB R@10 / R@50 `0,0184 / 0,0677` (EN) và `0,0153 / 0,0641` (VI); B2 `combiner` đạt `0,0058 / 0,0274` (EN) và `0,0113 / 0,0438` (VI) — thấp hơn cả phương án chỉ dùng ảnh tham chiếu (`img`: B1 `0,0305`, B2 `0,0294`).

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
| Fashion200K test (29.786 ảnh, giao thức dự án) | Text→Ảnh | Model thuần | B0 / **B1** / B2 / B3 | VI gốc (v1) | 9.853 | 0,120 / **0,025** / 0,001 / 0,018 | 0,298 / **0,096** / 0,008 / 0,061 | 0,123 / **0,024** / 0,001 / 0,018 | `reports/hoan_thien/data/bench_fashion200k_*.json` (04/12/2026) |
| Fashion200K test (29.786 ảnh, giao thức dự án) | Text→Ảnh | Model thuần | B0 / **B1** / B2 / B3 | VI sau sửa (v2) | 9.853 | 0,137 / **0,028** / 0,002 / 0,019 | 0,335 / **0,106** / 0,011 / 0,062 | 0,142 / **0,028** / 0,002 / 0,019 | `reports/hoan_thien/data/bench_f200k_vi_v2_comparison.json` (05/12/2026) |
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

## Tệp và mã nguồn Pha 4

- Mã thư viện: `src/eval/benchmarks/{download.py,encoders.py,leakage.py,protocols.py,translate.py,query_cache.py}`.
- Script: `scripts/p4_encode_queries.py`, `scripts/p4_eval_from_cache.py`, `scripts/p4_verify_decoupled.py`, `scripts/p4_diagnose_b2.py`, `scripts/p4_fix_f200k_vi.py`, `scripts/p4_encode_f200k_vi_v2.py`, `scripts/p4_eval_f200k_vi_v2.py`, `scripts/p4_bootstrap.py`, `scripts/p4_tables.py`, `scripts/p4_examples.py`, `scripts/p4_latency.py` (và các script 4.2 trước đó `scripts/p4_build_bench_index.py`, `p4_parity.py`, `p4_lowmem_parity.py`, `p4_ram_load.py`, `p4_sanity_recheck.py`).
- Dữ liệu kết quả: `reports/hoan_thien/data/bench_fashion200k_{B0..B3}.json`, `bench_fashioniq_{B0..B3}.json`, `bench_b2_diagnosis.json`, `bench_translations_fashion200k_v2.json`, `bench_f200k_vi_fix_audit.json`, `bench_f200k_vi_v2_comparison.json`, `bench_perquery/*.npz`, `bench_bootstrap.json`, `bench_breakdowns.json`, `bench_summary.csv`, `bench_tables.md`, `bench_ram_4a.json`, `bench_4a_verify_b1_dress200.json`, `bench_latency_B1_fashion200k.json`, `bench_latency_B1_fashioniq_shirt.json`.
- Hình ảnh ví dụ: `reports/hoan_thien/figures/bench_{fashion200k_t2i,fashion200k_i2i,fashioniq_cir}_examples_{good,bad}.png`.
- Cache vector truy vấn (có `manifest.json` Hash Guard): `index/bench_query_cache/{B0,B1,B2,B3}/`.
- Test tự động: `tests/test_p4_benchmarks.py`.
