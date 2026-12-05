# Pha 5 — Phân tích độ dài token, lượng token huấn luyện, tham số, VRAM và đề xuất giảm quên

- Commit mã nguồn: `5348690` (trước commit Pha 5); seed cố định: `42`.
- Môi trường chạy: SigLIP2 trên `.venv_siglip2` (`transformers 5.25.0`, `torch 2.6.0+cu124`), SigLIP trên Python 3.12 hệ thống (`transformers 4.46.3`).
- Phần cứng đo VRAM: NVIDIA GeForce RTX 2050 4 GB (cắm sạc, `BatteryStatus=2`), RAM 15,7 GB.
- Lưu ý tên gọi: "bộ crawl đầu tiên" là tập đánh giá ngoài miền gồm 10.057 ảnh (tách dev 30% và test 70%); "bộ crawl mới" là tập kiểm thử độc lập gồm 3.587 ảnh; "SigLIP" là mô hình đối chứng kiến trúc 224×224, độ dài văn bản mở rộng 128 token.

---

## 1. Pha 5.1 — Thống kê độ dài token theo tokenizer

Nguồn dữ liệu: `reports/hoan_thien/data/p5_token_stats.json`; biểu đồ: `reports/hoan_thien/figures/p5_token_length_dist.png`; script: `scripts/p5_token_stats.py`.

### Bảng 1a — SigLIP2 (tokenizer Gemma, chữ thường, `max_length = 64`)

| Tập dữ liệu | Số mẫu | Trung bình | p50 | p90 | p95 | p99 | Max | Tỉ lệ > 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Caption huấn luyện (định dạng `train.py`) | 111.311 | 22,1 | 21,0 | 36,0 | 40,0 | 44,0 | 54 | 0,00% |
| Caption huấn luyện chi tiết (`detail`) | 111.311 | 25,9 | 27,0 | 33,0 | 34,0 | 37,0 | 43 | 0,00% |
| Caption huấn luyện ngắn (`query`) | 111.311 | 11,3 | 11,0 | 15,0 | 16,0 | 17,0 | 23 | 0,00% |
| Tập val cùng nguồn (định dạng đánh giá) | 13.914 | 34,8 | 35,0 | 40,0 | 41,0 | 44,0 | 51 | 0,00% |
| Tập test cùng nguồn (định dạng đánh giá) | 13.914 | 34,7 | 35,0 | 40,0 | 41,0 | 44,0 | 53 | 0,00% |
| Truy vấn tập dev bộ crawl đầu tiên | 204 | 11,4 | 8,0 | 21,7 | 25,0 | 31,0 | 37 | 0,00% |
| Fashion200K EN (9.853 câu duy nhất) | 9.853 | 7,1 | 7,0 | 10,0 | 11,0 | 14,0 | 20 | 0,00% |
| Fashion200K VI (bản dịch v2) | 9.853 | 9,6 | 9,0 | 13,0 | 15,0 | 18,0 | 27 | 0,00% |
| FashionIQ EN | 5.975 | 13,1 | 13,0 | 17,0 | 18,0 | 21,0 | 32 | 0,00% |
| FashionIQ VI | 5.975 | 16,7 | 17,0 | 22,0 | 24,0 | 28,0 | 35 | 0,00% |

### Bảng 1b — SigLIP (tokenizer SentencePiece 32k, giữ nguyên hoa/thường, `max_length = 128`)

| Tập dữ liệu | Số mẫu | Trung bình | p50 | p90 | p95 | p99 | Max | Tỉ lệ > 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Caption huấn luyện (định dạng `train.py`) | 111.311 | 65,1 | 59,0 | 105,0 | 112,0 | 123,0 | 160 | 0,36% |
| Caption huấn luyện chi tiết (`detail`) | 111.311 | 87,8 | 90,0 | 110,0 | 115,0 | 123,0 | 155 | 0,30% |
| Caption huấn luyện ngắn (`query`) | 111.311 | 43,4 | 43,0 | 59,0 | 63,0 | 69,0 | 84 | 0,00% |
| Tập val cùng nguồn (định dạng đánh giá) | 13.914 | 92,5 | 92,0 | 111,0 | 118,0 | 128,0 | 153 | 0,97% |
| Tập test cùng nguồn (định dạng đánh giá) | 13.914 | 91,7 | 92,0 | 110,0 | 117,0 | 127,0 | 149 | 0,91% |
| Truy vấn tập dev bộ crawl đầu tiên | 204 | 25,4 | 24,0 | 40,0 | 49,0 | 69,9 | 77 | 0,00% |
| Fashion200K EN (9.853 câu duy nhất) | 9.853 | 8,2 | 8,0 | 12,0 | 13,0 | 16,0 | 22 | 0,00% |
| Fashion200K VI (bản dịch v2) | 9.853 | 31,8 | 30,0 | 46,0 | 52,0 | 62,0 | 111 | 0,00% |
| FashionIQ EN | 5.975 | 14,2 | 14,0 | 19,0 | 21,0 | 25,0 | 38 | 0,00% |
| FashionIQ VI | 5.975 | 70,1 | 69,0 | 96,0 | 105,0 | 123,0 | 148 | 0,45% |

- Nhận xét định lượng:
  - Tokenizer Gemma của SigLIP2 không cắt bất kỳ mẫu nào ở giới hạn `64` token (`0,00%` trên cả 10 tập); tiếng Việt chỉ dài hơn tiếng Anh `1,27–1,35×` (`9,6` so với `7,1` trên Fashion200K; `16,7` so với `13,1` trên FashionIQ).
  - Tokenizer SentencePiece 32k của SigLIP tách ký tự có dấu tiếng Việt thành chuỗi byte, khiến tiếng Việt dài gấp `3,88×` trên Fashion200K (`31,8` so với `8,2`), `4,94×` trên FashionIQ (`70,1` so với `14,2`) và `3,39×` so với SigLIP2 trên caption chi tiết (`87,8` so với `25,9`).

![Phân vị độ dài token theo tập dữ liệu và tokenizer](figures/p5_token_length_dist.png)

---

## 2. Pha 5.1 — Thí nghiệm cắt nội dung văn bản giữ nguyên độ dài đệm (`pad`)

Nguồn dữ liệu: `reports/hoan_thien/data/p5_trunc_eval.json`; biểu đồ: `reports/hoan_thien/figures/p5_trunc_curves.png`; script: `scripts/p5_encode_trunc.py` + `scripts/p5_eval_trunc.py`.
- Phạm vi chọn `N`: chỉ dùng tập dev bộ crawl đầu tiên (`204` truy vấn, gallery `3.131` ảnh) và tập con ngẫu nhiên `2.000` câu của Fashion200K (`seed=42`). Không dùng tập test bộ crawl đầu tiên hay bộ crawl mới để chọn `N`.
- Cơ chế cắt: cắt nội dung tối đa `N` token (có special/EOS) rồi đệm phải bằng `pad_token_id` tới đúng `pad_length` lúc huấn luyện (`64` cho B1, `128` cho B2).
- Kiểm chứng bắt buộc tại `N = pad_length`:
  - `input_ids` trùng khít `100%` (`ids_exact = True`), `max_abs_diff_vs_standard = 0,00e+00`, `min_cosine = 0,99999988` trên mọi tập của B1 và B2.
  - Đối chiếu chéo với tệp kết quả từng truy vấn Pha 4 trên tập con `2.000` câu Fashion200K: độ lệch tuyệt đối lớn nhất `max_abs_diff` của `R@10` và `AP@10` đều bằng `0,000000`.

### Bảng 2a — B1 (SigLIP2 fine-tune, `pad_length = 64`): R@10 và mAP@10 theo `N`

| N | Dev crawl đầu (`model_only`) R@10 / mAP@10 | Dev crawl đầu (`cfg_v5_11`) R@10 / mAP@10 | F200K EN (2.000) R@10 / mAP@10 | F200K VI v2 (2.000) R@10 / mAP@10 | Δ R@10 so với N=64 (Dev `model_only`, 95% CI) |
|---:|---:|---:|---:|---:|---|
| 8 | 0,8873 / 0,4681 | 0,9118 / 0,7895 | 0,1905 / 0,0515 | 0,0605 / 0,0138 | `-0,0343 [-0,0637, -0,0146]` |
| **16** | **0,9216 / 0,4910** | **0,9167 / 0,7927** | **0,2145 / 0,0580** | **0,0995 / 0,0251** | `0,0000 [0,0000, 0,0000]` |
| 24 | 0,9216 / 0,4923 | 0,9167 / 0,7925 | 0,2145 / 0,0580 | 0,1000 / 0,0252 | `0,0000 [0,0000, 0,0000]` |
| 32 | 0,9216 / 0,4920 | 0,9167 / 0,7926 | 0,2145 / 0,0580 | 0,1000 / 0,0252 | `0,0000 [0,0000, 0,0000]` |
| 48 | 0,9216 / 0,4920 | 0,9167 / 0,7926 | 0,2145 / 0,0580 | 0,1000 / 0,0252 | `0,0000 [0,0000, 0,0000]` |
| 64 | 0,9216 / 0,4920 | 0,9167 / 0,7926 | 0,2145 / 0,0580 | 0,1000 / 0,0252 | mốc đối chiếu |

### Bảng 2b — B2 (SigLIP fine-tune, `pad_length = 128`): R@10 và mAP@10 theo `N`

| N | Dev crawl đầu (`model_only`) R@10 / mAP@10 | F200K EN (2.000) R@10 / mAP@10 | F200K VI v2 (2.000) R@10 / mAP@10 | Δ R@10 so với N=128 (Dev `model_only`, 95% CI) |
|---:|---:|---:|---:|---|
| 16 | 0,4706 / 0,1582 | 0,0015 / 0,0001 | 0,0050 / 0,0012 | `-0,0980 [-0,1618, -0,0294]` |
| **32** | **0,5784 / 0,2309** | **0,0015 / 0,0001** | **0,0130 / 0,0023** | `+0,0098 [-0,0147, +0,0343]` |
| 64 | 0,5686 / 0,2282 | 0,0015 / 0,0001 | 0,0120 / 0,0023 | `0,0000 [0,0000, 0,0000]` |
| 96 | 0,5686 / 0,2282 | 0,0015 / 0,0001 | 0,0120 / 0,0023 | `0,0000 [0,0000, 0,0000]` |
| 128 | 0,5686 / 0,2282 | 0,0015 / 0,0001 | 0,0120 / 0,0023 | mốc đối chiếu |

- Ngưỡng `N_min` đề xuất (tiêu chí: độ giảm `R@10` và `mAP@10` không vượt quá `0,005` trên mọi tập dev):
  - **SigLIP2 (B1)**: `N_min = 16` cho truy vấn tìm kiếm ngắn (mọi tập chỉ giảm tối đa `0,0009`); từ `N = 32` trở lên trùng khít tuyệt đối `0,0000` trên cả 4 tác vụ. Với caption dày lúc huấn luyện (`max = 54`, `p99 = 44`), vẫn giữ `pad_length = 64` cố định để khớp tuyệt đối `position_embedding` của checkpoint.
  - **SigLIP (B2)**: `N_min = 32` cho truy vấn ngắn; tại `N = 16` (giới hạn vị trí gốc của SigLIP), `R@10` trên tập dev tụt `-0,0980` và `mAP@10` tụt `-0,0700`, chứng minh việc mở rộng độ dài vượt quá 16 là bắt buộc với tiếng Việt trên tokenizer 32k.
  - Trên `cfg_v5_11`, ngay cả khi `N = 8`, độ giảm chỉ `-0,0049` R@10 do bộ phân tích `parser_v3` vẫn đọc toàn văn truy vấn trước khi xếp hạng lại.

![Ảnh hưởng cắt nội dung N giữ nguyên độ dài đệm](figures/p5_trunc_curves.png)

---

## 3. Pha 5.2 — Phân tích lượng token đã dùng khi fine-tune

Nguồn dữ liệu: `reports/hoan_thien/data/p5_train_tokens.json`; biểu đồ: `reports/hoan_thien/figures/p5_train_curves_tokens.png`; script: `scripts/p5_train_tokens.py`.
- Nguồn số liệu trực tiếp:
  - `data/checkpoints_siglip2/train_history.json`: ghi nhận thực tế `43` epoch (`epoch 1..43`), tổng thời gian `6,12` giờ.
  - `D:\Download\Hoc_sau_ver4\train.py`: cấu hình mặc định `--batch 256`, `--epochs 70`, `--unfreeze 8`, `--lr 1e-4`, `--backbone-lr-mult 0.2`, `--llrd 0.85`, `--warmup 800`, `--patience 10`, `--select-by map`.
  - `D:\Download\Hoc_sau_ver4\data\merged_dataset\annotations\train_clean_v2.jsonl`: `111.311` mẫu (`106.883` `label_group` duy nhất).
  - Kiểm chứng toán học lịch học từ chuỗi `lr` trong `train_history.json`: `430` bước/epoch (`110.080` ảnh/epoch với `batch_size = 256`), tổng lịch cosine `70` epoch (`30.100` bước), sai số khớp lớn nhất trên toàn bộ 43 epoch là `0,00e+00`.
  - Độ dài trung bình thực đo của caption huấn luyện SigLIP2 (`train_rich_sampled`): `22,06` token nội dung/mẫu (`64` vị trí sau đệm). Số tham số backbone mở khóa: `243.832.064`.
- **Cảnh báo nguồn dữ liệu**: tập `val` (`13.914` ảnh) thuộc cùng nguồn với tập `train`, do đó mọi chỉ số `val` dưới đây **chỉ để tham khảo diễn biến huấn luyện**, không thay thế đánh giá ngoài miền.
- Checkpoint SigLIP cũ: không có tệp lịch sử huấn luyện trong kho mã nguồn (`không xác minh được`).

### Bảng 3 — Các mốc huấn luyện SigLIP2 theo số ảnh và lượng token tích lũy

| Mốc huấn luyện (từ `train_history.json`) | Epoch | Bước tích lũy | Ảnh tích lũy | Token nội dung (×22,06) | Token/tham số mở khóa (nội dung / có đệm) | Train loss | Val loss (tham khảo) | Val R@10 (tham khảo) | Val mAP (tham khảo) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Đạt ≥ 90% đỉnh Val R@10 | 4 | 1.720 | 0,44 M | 9,71 M | 0,040 / 0,116 | 2,9789 | 20,2056 | 50,47% | 0,2350 |
| Đạt ≥ 95% đỉnh Val R@10 | **8** | 3.440 | 0,88 M | **19,43 M** | 0,080 / 0,231 | 2,2700 | 17,3113 | 53,08% | 0,2516 |
| Đạt ≥ 95% đỉnh Val mAP | **9** | 3.870 | 0,99 M | **21,86 M** | 0,090 / 0,260 | 2,1633 | 16,2229 | 54,11% | 0,2551 |
| Đạt ≥ 98% đỉnh Val R@10 | 19 | 8.170 | 2,09 M | 46,14 M | 0,189 / 0,549 | 1,5854 | 15,1894 | 54,53% | 0,2614 |
| Đỉnh Val R@10 | 29 | 12.470 | 3,19 M | 70,42 M | 0,289 / 0,838 | 1,3142 | 14,4949 | **55,58%** | 0,2670 |
| **Checkpoint giữ lại** (đỉnh Val mAP & đáy Val loss) | **33** | 14.190 | 3,63 M | **80,14 M** | 0,329 / 0,954 | 1,2439 | **14,3271** | 55,11% | **0,2676** |
| Epoch cuối (dừng sớm `patience=10`) | 43 | 18.490 | 4,73 M | 104,42 M | 0,428 / 1,242 | 1,1142 | 14,7850 | 54,95% | 0,2659 |

- Nhận xét định lượng:
  - Từ epoch 9 đến epoch 33, mô hình tiêu thụ thêm gấp `3,67×` lượng token nội dung (`21,86 M → 80,14 M`) để tăng thêm chỉ `+0,0125` Val mAP (`+1,00%` Val R@10) trên tập val cùng nguồn, trong khi `train_loss` giảm sâu từ `2,1633 → 1,2439`.
  - Tỉ lệ token nội dung / tham số mở khóa tại epoch 33 là `0,329` (`0,954` nếu tính đủ 64 vị trí đệm) trên tập từ vựng hẹp hoàn toàn tiếng Việt; kết hợp lịch cosine 70 epoch khiến LR vẫn giữ ở mức rất cao (`> 9,0e-5`) trong suốt 15 epoch đầu.

![Đường cong học của SigLIP2 theo lượng token tích lũy](figures/p5_train_curves_tokens.png)

---

## 4. Pha 5.3 — Đếm tham số, ước tính VRAM giải tích và đo VRAM thật trên RTX 2050 4 GB

Nguồn dữ liệu: `reports/hoan_thien/data/p5_params_vram.json`, `reports/hoan_thien/data/p5_vram_probe.json`; biểu đồ: `reports/hoan_thien/figures/p5_params_vram.png`; script: `scripts/p5_params_memory.py` + `scripts/p5_vram_probe.py`.

### 4.1 Đối chiếu khớp tuyệt đối với Pha 1
- **SigLIP2**: tổng backbone `1.135.670.962` (`vision 427.888.064`, `text 707.782.896`, `logit_scale/bias 2`); `8` khối cuối mỗi nhánh = `243.832.064` (`21,47%`), khớp tuyệt đối với `checkpoint_check_siglip2.json` (`243.832.064`). Nếu cộng `cir_combiner` (`9.844.097`): tổng `1.145.515.059`, tỉ lệ `22,15%`.
- **SigLIP**: tổng backbone `877.360.306` (`vision 427.680.704`, `text 449.679.600`, `logit_scale/bias 2`); `8` khối cuối (`243.832.064`) + `16` hàng `position_embedding` gốc (`18.432`) = `243.850.496` (`27,79%`), khớp tuyệt đối với `checkpoint_check_vit2.json`. Phần tham số thêm ngoài base gồm `112` hàng `position_embedding` mở rộng (`129.024`) + `cir_combiner` (`9.844.097`) = `9.973.121`.

### Bảng 4a — Số tham số mở khóa và ước tính VRAM giải tích cho SigLIP2 (`batch_size = 256`, `bf16` + `grad_ckpt`)

| Phương án fine-tune | Tham số trainable (không gồm CIR) | % backbone | Weights (GB) | Grad + AdamW (GB) | Activations + OH (GB) | Tổng VRAM B=256 (GB) | Max batch (4 GB / 16 GB / 40 GB) |
|---|---:|---:|---:|---:|---:|---:|---|
| Toàn bộ backbone (27+27 khối) | 1.135.670.962 | 100,00% | 6,35 | 12,69 | 8,32 | **27,36** | 0 / 0 / 512 |
| 16 khối cuối mỗi nhánh | 487.664.128 | 42,94% | 3,93 | 5,45 | 6,38 | **15,77** | 0 / 128 / 512 |
| **8 khối cuối mỗi nhánh (đang dùng)** | **243.832.064** | **21,47%** | 3,02 | 2,73 | 4,98 | **10,73** | 0 / 256 / 512 |
| **4 khối cuối mỗi nhánh (đề xuất)** | **121.916.032** | **10,74%** | 2,57 | 1,36 | 4,28 | **8,21** | 0 / 512 / 512 |
| 2 khối cuối mỗi nhánh | 60.958.016 | 5,37% | 2,34 | 0,68 | 3,92 | **6,95** | 16 / 512 / 512 |
| Chỉ lớp đầu ra (`head` + `norm`) | 16.571.216 | 1,46% | 2,18 | 0,18 | 0,50 | **2,86** | 512 / 512 / 512 |
| LoRA `r=8` trên `q,v` (108 Linear) | 1.990.656 | 0,18% | 2,12 | 0,02 | 8,32 | **10,46** | 32 / 256 / 512 |
| LoRA `r=16` trên `q,k,v,o` (216 Linear) | 7.962.624 | 0,70% | 2,15 | 0,09 | 8,32 | **10,55** | 32 / 256 / 512 |
| LoRA `r=16` trên `q,k,v,o,mlp` (324 Linear) | 17.390.592 | 1,53% | 2,18 | 0,19 | 8,32 | **10,69** | 16 / 256 / 512 |

- Tắt `grad_ckpt` ở `B=256` làm VRAM tăng vọt lên `30,82 GB` (8 khối) và `102,46 GB` (toàn bộ backbone), cho thấy `grad_ckpt` là bắt buộc trên Colab T4 16 GB.
- Với SigLIP (`txt_seq_len = 128`), tổng VRAM `B=256 bf16+ckpt` tương ứng: toàn bộ `24,59 GB`, 8 khối `11,14 GB`, 4 khối `8,48 GB`, 2 khối `7,15 GB`, LoRA `qv r=8` `11,55 GB`.

### Bảng 4b — Kết quả đo VRAM thật trên RTX 2050 4 GB (SigLIP2, AMP fp16 + `grad_ckpt`, dữ liệu tổng hợp)

Điều kiện đo (ngoại lệ Luật 1 đã duyệt): chỉ chạy 1 bước `forward + backward`, **không tạo optimizer, không gọi `step()`, không lưu trọng số**, mỗi tổ hợp một tiến trình độc lập chạy tuần tự, cắm sạc (`BatteryStatus=2`), dừng an toàn nếu GPU > 85 °C. Kiểm tra `nvidia-smi` sau khi xong: `152 MiB / 4.096 MiB`, nhiệt độ `64 °C`, **0 tiến trình Python giữ VRAM**.

| Phương án | Batch | Tham số trainable | Trạng thái | Grad flow | Peak allocated (MB / GB) | Peak reserved (MB / GB) | Ước tính thêm AdamW (GB) | Tổng ước tính khi train thật (GB) | Nhiệt độ GPU (°C) |
|---|---:|---:|---|---|---:|---:|---:|---:|---|
| `lora_qv_r8` | 4 | 1.990.656 | OK | Có | 2.335,9 / 2,281 | 2.412,0 / 2,355 | +0,015 | **2,37** (vừa 4 GB) | 65 → 70 |
| `lora_qv_r8` | 8 | 1.990.656 | OK | Có | 2.449,5 / 2,392 | 2.522,0 / 2,463 | +0,015 | **2,48** (vừa 4 GB) | 65 → 71 |
| `last_2` | 4 | 60.958.016 | OK | Có | 2.664,3 / 2,602 | 2.766,0 / 2,701 | +0,454 | **3,16** (vừa sát 4 GB) | 62 → 68 |
| `last_2` | 8 | 60.958.016 | OK | Có | 2.774,5 / 2,709 | 2.878,0 / 2,811 | +0,454 | **3,27** (vừa sát 4 GB) | 62 → 69 |
| `last_4` | 4 | 121.916.032 | OK | Có | 3.006,1 / 2,936 | 3.140,0 / 3,066 | +0,908 | **3,97** (sát ngưỡng OOM) | 63 → 69 |
| `last_4` | 8 | 121.916.032 | OK | Có | 3.111,9 / 3,039 | 3.270,0 / 3,193 | +0,908 | **4,10** (vượt 4 GB) | 64 → 70 |
| `last_8` | 4 | 243.832.064 | OK | Có | 3.692,2 / 3,606 | 3.928,0 / 3,836 | +1,817 | **5,65** (vượt 4 GB) | 64 → 69 |
| `last_8` | 8 | 243.832.064 | OK | Có | 3.790,3 / 3,701 | 4.028,0 / 3,934 | +1,817 | **5,75** (vượt 4 GB) | 65 → 70 |

- Nhận xét định lượng từ phép đo thật:
  - Khi chưa có AdamW, `last_8` ở `B=8` đã chạm `4.028 MB / 4.096 MB` (`98,3%` VRAM vật lý); khi cộng trạng thái AdamW (`1,82 GB`), cấu hình `8` khối cần tối thiểu `~5,65–5,75 GB` ngay cả ở `B=4–8`, chứng minh thực nghiệm rằng không thể fine-tune `8` khối trên RTX 2050 4 GB và cần huấn luyện trên Colab (T4 16 GB / A100 40 GB).
  - Mỗi lần tăng gấp đôi số khối mở (`last_2 → last_4 → last_8`), VRAM đo thật tăng `~5,6 MB` trên mỗi triệu tham số mở khóa (khớp `98%` với lý thuyết `6 B/tham số` = `2 B` phần chênh fp32 vs fp16 + `4 B` gradient fp32).

![Tỉ lệ tham số mở khóa và VRAM đo thật trên RTX 2050 4 GB](figures/p5_params_vram.png)

---

## 5. Pha 5.4 — Đề xuất kịch bản Colab giảm quên tổng quát (ĐỀ XUẤT, CHƯA KIỂM CHỨNG)

Tệp đề xuất (chỉ viết, **không chạy** trên máy cục bộ theo Luật 1):
- Mã nguồn: `scripts/proposals/finetune_siglip2_anti_forget.py`
- Cấu hình: `scripts/proposals/finetune_siglip2_anti_forget.yaml`
- Cơ sở: kế thừa `D:\Download\Hoc_sau_ver4\train.py`, giữ nguyên `batch_size = 256`, ảnh `256×256 BILINEAR`, văn bản chữ thường `64` token (tokenizer Gemma), `seed = 42`, nguồn caption tiếng Việt chính là `InternVL2-2B` (Luật 5).

### Bảng 5 — Các thay đổi đề xuất so với lần huấn luyện hiện tại (tất cả gắn nhãn: ĐỀ XUẤT, CHƯA KIỂM CHỨNG)

| Hạng mục | Hiện tại (`train.py` / SigLIP2) | Đề xuất (chưa kiểm chứng) | Lý do định lượng từ Pha 4 & Pha 5 |
|---|---|---|---|
| Số khối mở khóa | 8 khối cuối/nhánh (`243,83 M`, `21,47%`) | **4 khối cuối/nhánh** (`121,92 M`, `10,74%`) hoặc **LoRA `r=16` `q,k,v,o`** (`7,96 M`, `0,70%`) | Pha 4: 8 khối qua 43 epoch làm Fashion200K EN R@10 giảm `0,5067 → 0,2144` (`-0,2923`); Pha 5.3: hạ còn 4 khối giảm 50% tham số và giảm VRAM `B=256` từ `10,73 → 8,21 GB` |
| Lịch cosine & dừng sớm | `epochs=70` (thực chạy 43, giữ ep 33), `warmup=800`, `patience=10` | **`epochs=15`**, `warmup=400`, `patience=4` | Pha 5.2: ≥ 95% đỉnh Val R@10 đạt ở epoch 8 (`19,43 M` token) và ≥ 95% đỉnh Val mAP ở epoch 9 (`21,86 M` token); kéo dài tới ep 33 tốn gấp `3,67×` token chỉ thêm `+0,0125` Val mAP |
| Learning rate | `lr=1e-4`, `backbone_lr_mult=0,2` (top `2e-5`), `llrd=0,85` | **`lr=5e-5`**, `backbone_lr_mult=0,1` (top `5e-6`), `llrd=0,85` | Hạn chế trôi trọng số zero-shot khi lịch cosine ngắn lại |
| Trộn ngôn ngữ & độ dài câu | 100% caption tiếng Việt dày (`mean=22,1` token) | **75% caption tiếng Việt InternVL2-2B + 25% tiêu đề/thuộc tính ngắn tiếng Anh** | Pha 4 & 5.1: truy vấn Fashion200K EN dài `7,1` token, VI v2 dài `9,6` token; trộn 25% EN giúp neo không gian EN–VI trong khi vẫn giữ InternVL2-2B làm nguồn chính |
| `cir_combiner` | Khởi tạo ngẫu nhiên (`9,84 M`), không được huấn luyện T2I | **Đóng băng trong giai đoạn T2I** (`freeze_cir_combiner=true`) | Pha 1 & 4: `cir_combiner` không có nhãn giám sát T2I (FashionIQ R@10 = `0,0020`) |
| Nội suy trọng số sau huấn luyện | Không dùng | **WiSE-FT** `θ = α·θ_ft + (1-α)·θ_0` (`α ∈ {0,3; 0,5; 0,7}`) | Pha 4: B0 mạnh ngoài miền (`0,5067` EN / `0,3350` VI v2), B1 mạnh trong miền thương hiệu Việt (`0,9216` dev); chọn `α` chỉ trên tập dev bộ crawl đầu tiên + tập con Fashion200K |
| Chính sách dữ liệu mở rộng | `merged_dataset` (`111.311` ảnh) | Tuyệt đối **cấm** ảnh/sản phẩm của bộ crawl đầu tiên (cả dev lẫn test) và bộ crawl mới; nếu bật mở rộng chỉ dùng `crawl_v4` kèm lọc **SHA-1 + pHash 64-bit (`Hamming ≤ 4`, chuẩn dự án)** | Bảo đảm không rò rỉ dữ liệu đánh giá ngoài miền (Quy tắc C.1) |
