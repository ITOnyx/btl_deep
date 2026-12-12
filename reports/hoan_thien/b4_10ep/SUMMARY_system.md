# Đánh giá mức HỆ THỐNG và độ trễ: `B4` (SigLIP2 10 epoch) vs `B1` (SigLIP2 epoch 33)

- **B4**: `data/checkpoints_siglip2_10ep/best_model.pt` (SHA-256 `4d2dd9a8d66d438e424cce03db6a228710800dc1a4c79b67899d8f1d75cdc11e`).
- **B1**: `data/checkpoints_siglip2/best_model.pt` (SHA-256 `2a67b15f…`); toàn bộ số B1 đọc lại từ file kết quả gốc (`reports/crawl_v2_test_eval/siglip2_app/`, `reports/crawl_v3_eval/siglip2/`, `reports/siglip2_report/crawl_v2.json`, `reports/siglip2_report/crawl_v3.json`), không chạy lại B1.
- **Kiểm tra parity 200 ảnh trên `crawl_v2_gallery` (Luật 4)**: `min_cos = 0.999674`, `mean_cos = 0.999991` (`pass = True`).
- **Bootstrap**: ghép cặp 1.000 lần, `seed=42`, KTC 95%; dấu `*` chỉ KTC 95% không chứa 0.
- **Lưu ý `crawl_v3`**: người dùng đã cho phép chạy `crawl_v3` cho B4 ngày 06/12/2026.
- **Commit**: `2f9f065315441030371d144983e5c5a763747a63` | **Thời điểm**: `2026-12-06T15:54:56`.

## 1. Hệ thống trên phần test bộ crawl đầu tiên (`crawl_v2_test`, 6.926 ảnh — bố cục Bảng 3.6)

| Chỉ số | n | B1 | B4 | B4−B1 | KTC 95% |
|---|---:|---:|---:|---:|---:|
| **A. Text→Ảnh, baseline (`model_only`)** | | | | | |
| Recall@1 | 250 | 0.6160 | 0.7560 | +0.1400* | [+0.0880, +0.1920] |
| Recall@10 | 250 | 0.8880 | 0.9040 | +0.0160 | [-0.0160, +0.0560] |
| mAP@10 | 250 | 0.4421 | 0.5386 | +0.0965* | [+0.0737, +0.1217] |
| Sai lĩnh vực@10 | 250 | 0.0488 | 0.0324 | -0.0164* | [-0.0316, -0.0040] |
| Recall@10, tên sản phẩm thật | 100 | 0.9600 | 0.9600 | +0.0000 | [-0.0400, +0.0400] |
| Recall@10, câu ghép từ nhãn | 150 | 0.8400 | 0.8667 | +0.0267 | [-0.0200, +0.0733] |
| Recall@10, câu không dấu | 48 | 0.7917 | 0.8542 | +0.0625 | [-0.0417, +0.1667] |
| **B. Text→Ảnh, `cfg_v5_11` (hiện tại)** | | | | | |
| Recall@1 | 250 | 0.8360 | 0.8640 | +0.0280* | [+0.0080, +0.0520] |
| Recall@10 | 250 | 0.9000 | 0.9120 | +0.0120 | [-0.0040, +0.0320] |
| mAP@10 | 250 | 0.7933 | 0.8092 | +0.0159* | [+0.0011, +0.0313] |
| Sai lĩnh vực@10 | 250 | 0.0184 | 0.0168 | -0.0016 | [-0.0048, +0.0004] |
| Recall@10, tên sản phẩm thật | 100 | 0.8000 | 0.8100 | +0.0100 | [+0.0000, +0.0400] |
| Recall@10, câu ghép từ nhãn | 150 | 0.9667 | 0.9800 | +0.0133 | [-0.0133, +0.0400] |
| Recall@10, câu không dấu | 48 | 0.9583 | 0.9583 | +0.0000 | [-0.0625, +0.0625] |
| **C. CIR, baseline (`cir_v1_01`)** | | | | | |
| Recall@1 | 120 | 0.0250 | 0.0417 | +0.0167 | [-0.0250, +0.0667] |
| Recall@10 | 120 | 0.0833 | 0.2000 | +0.1167* | [+0.0500, +0.1917] |
| mAP@10 | 120 | 0.0076 | 0.0172 | +0.0096* | [+0.0031, +0.0178] |
| Sai lĩnh vực@10 | 120 | 0.3492 | 0.2633 | -0.0858* | [-0.1584, -0.0142] |
| **D. CIR, `cir_v1_08` (hiện tại)** | | | | | |
| Recall@1 | 120 | 0.9083 | 0.9083 | +0.0000 | [-0.0250, +0.0250] |
| Recall@10 | 120 | 0.9250 | 0.9333 | +0.0083 | [+0.0000, +0.0250] |
| mAP@10 | 120 | 0.8807 | 0.8933 | +0.0126* | [+0.0018, +0.0251] |
| Sai lĩnh vực@10 | 120 | 0.0000 | 0.0000 | +0.0000 | [+0.0000, +0.0000] |

## 2. Bộ crawl mới (`crawl_v3`, 3.587 ảnh) theo từng cấu hình (bố cục Bảng 3.8 và Bảng 3.9)

### 2.1. Text→Ảnh (`crawl_v3`, 209 truy vấn — bố cục Bảng 3.8)

#### Bảng 3.8 (dạng ma trận B1 vs B4 theo từng cấu hình)

| Chỉ số | Mô hình | baseline | cfg_v5_01 | cfg_v5_09 | cfg_v5_10 | cfg_v5_11 |
|---|---|---:|---:|---:|---:|---:|
| Recall@1 (n=209) | B1 | 0.5550 | 0.8134 | 0.8230 | 0.8182 | 0.8565 |
| Recall@1 (n=209) | B4 | 0.5933 | 0.8421 | 0.8421 | 0.8182 | 0.8565 |
| Recall@10 (n=209) | B1 | 0.9426 | 0.9761 | 0.9761 | 0.9043 | 0.9378 |
| Recall@10 (n=209) | B4 | 0.9330 | 0.9282 | 0.9282 | 0.8756 | 0.9234 |
| mAP@10 (n=209) | B1 | 0.3959 | 0.6732 | 0.6745 | 0.7312 | 0.7735 |
| mAP@10 (n=209) | B4 | 0.4538 | 0.7412 | 0.7411 | 0.7674 | 0.7996 |
| Recall@10, câu ghép từ nhãn (109) | B1 | 0.9174 | 0.9817 | 0.9817 | 0.9725 | 0.9817 |
| Recall@10, câu ghép từ nhãn (109) | B4 | 0.8899 | 0.9633 | 0.9633 | 0.9541 | 0.9633 |
| Recall@10, tên sản phẩm thật (100) | B1 | 0.9700 | 0.9700 | 0.9700 | 0.8300 | 0.8900 |
| Recall@10, tên sản phẩm thật (100) | B4 | 0.9800 | 0.8900 | 0.8900 | 0.7900 | 0.8800 |
| Recall@10, câu không dấu (33) | B1 | 0.8485 | 0.9697 | 0.9697 | 1.0000 | 0.9697 |
| Recall@10, câu không dấu (33) | B4 | 0.8182 | 0.9697 | 0.9697 | 0.9697 | 0.9394 |
| Tỉ lệ sai lĩnh vực@10 (209) | B1 | 0.0455 | 0.0502 | 0.0502 | 0.0000 | 0.0000 |
| Tỉ lệ sai lĩnh vực@10 (209) | B4 | 0.0225 | 0.0254 | 0.0254 | 0.0000 | 0.0000 |
| Độ trễ p95 (ms) | B1 | 28.1 | 33.6 | 31.0 | 34.4 | 51.3 |
| Độ trễ p95 (ms) | B4 | 29.9 | 38.1 | 35.7 | 37.3 | 45.6 |

#### Bootstrap ghép cặp `B4−B1` cho Text→Ảnh `crawl_v3` (1.000 lần, seed=42)

| Chỉ số | Cấu hình | B1 | B4 | B4−B1 | KTC 95% |
|---|---|---:|---:|---:|---:|
| Recall@1 (n=209) | baseline (`model_only`) | 0.5550 | 0.5933 | +0.0383 | [-0.0287, +0.1053] |
| Recall@10 (n=209) | baseline (`model_only`) | 0.9426 | 0.9330 | -0.0096 | [-0.0431, +0.0239] |
| mAP@10 (n=209) | baseline (`model_only`) | 0.3959 | 0.4538 | +0.0579* | [+0.0278, +0.0865] |
| Recall@10, câu ghép từ nhãn (109) | baseline (`model_only`) | 0.9174 | 0.8899 | -0.0275 | [-0.0826, +0.0367] |
| Recall@10, tên sản phẩm thật (100) | baseline (`model_only`) | 0.9700 | 0.9800 | +0.0100 | [-0.0200, +0.0400] |
| Recall@10, câu không dấu (33) | baseline (`model_only`) | 0.8485 | 0.8182 | -0.0303 | [-0.1515, +0.0909] |
| Tỉ lệ sai lĩnh vực@10 (209) | baseline (`model_only`) | 0.0455 | 0.0225 | -0.0230* | [-0.0388, -0.0105] |
| Recall@1 (n=209) | `cfg_v5_01` | 0.8134 | 0.8421 | +0.0287 | [-0.0048, +0.0622] |
| Recall@10 (n=209) | `cfg_v5_01` | 0.9761 | 0.9282 | -0.0478* | [-0.0861, -0.0144] |
| mAP@10 (n=209) | `cfg_v5_01` | 0.6732 | 0.7412 | +0.0680* | [+0.0445, +0.0934] |
| Tỉ lệ sai lĩnh vực@10 (209) | `cfg_v5_01` | 0.0502 | 0.0254 | -0.0249* | [-0.0407, -0.0124] |
| Recall@1 (n=209) | `cfg_v5_09` | 0.8230 | 0.8421 | +0.0191 | [-0.0191, +0.0574] |
| Recall@10 (n=209) | `cfg_v5_09` | 0.9761 | 0.9282 | -0.0478* | [-0.0861, -0.0144] |
| mAP@10 (n=209) | `cfg_v5_09` | 0.6745 | 0.7411 | +0.0666* | [+0.0429, +0.0918] |
| Tỉ lệ sai lĩnh vực@10 (209) | `cfg_v5_09` | 0.0502 | 0.0254 | -0.0249* | [-0.0407, -0.0124] |
| Recall@1 (n=209) | `cfg_v5_10` | 0.8182 | 0.8182 | +0.0000 | [-0.0287, +0.0239] |
| Recall@10 (n=209) | `cfg_v5_10` | 0.9043 | 0.8756 | -0.0287* | [-0.0526, -0.0096] |
| mAP@10 (n=209) | `cfg_v5_10` | 0.7312 | 0.7674 | +0.0362* | [+0.0170, +0.0558] |
| Tỉ lệ sai lĩnh vực@10 (209) | `cfg_v5_10` | 0.0000 | 0.0000 | +0.0000 | [+0.0000, +0.0000] |
| Recall@1 (n=209) | `cfg_v5_11` | 0.8565 | 0.8565 | +0.0000 | [-0.0335, +0.0287] |
| Recall@10 (n=209) | `cfg_v5_11` | 0.9378 | 0.9234 | -0.0144 | [-0.0383, +0.0048] |
| mAP@10 (n=209) | `cfg_v5_11` | 0.7735 | 0.7996 | +0.0261* | [+0.0087, +0.0434] |
| Recall@10, câu ghép từ nhãn (109) | `cfg_v5_11` | 0.9817 | 0.9633 | -0.0183 | [-0.0459, +0.0000] |
| Recall@10, tên sản phẩm thật (100) | `cfg_v5_11` | 0.8900 | 0.8800 | -0.0100 | [-0.0400, +0.0200] |
| Recall@10, câu không dấu (33) | `cfg_v5_11` | 0.9697 | 0.9394 | -0.0303 | [-0.0909, +0.0000] |
| Tỉ lệ sai lĩnh vực@10 (209) | `cfg_v5_11` | 0.0000 | 0.0000 | +0.0000 | [+0.0000, +0.0000] |

### 2.2. CIR (`crawl_v3`, 120 cặp — bố cục Bảng 3.9)

| Cấu hình | Mô hình | Recall@1 | Recall@10 | mAP@10 | R@10 đổi màu (84) | R@10 đổi giới (36) | Sai lĩnh vực@10 | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline (`cir_v1_01`) | B1 | 0.0083 | 0.1833 | 0.0098 | 0.1667 | 0.2222 | 0.0592 | 31.5 |
| baseline (`cir_v1_01`) | B4 | 0.0417 | 0.1750 | 0.0181 | 0.1786 | 0.1667 | 0.1083 | 34.6 |
| `cir_v1_05` | B1 | 0.1667 | 0.4583 | 0.0604 | 0.5357 | 0.2778 | 0.0658 | 35.6 |
| `cir_v1_05` | B4 | 0.1417 | 0.4083 | 0.0875 | 0.4881 | 0.2222 | 0.1283 | 38.5 |
| `cir_v1_06` | B1 | 0.4500 | 0.5750 | 0.1915 | 0.5595 | 0.6111 | 0.0250 | 39.2 |
| `cir_v1_06` | B4 | 0.4583 | 0.5833 | 0.2217 | 0.5952 | 0.5556 | 0.0250 | 41.6 |
| `cir_v1_07` | B1 | 0.9333 | 0.9500 | 0.9129 | 0.9286 | 1.0000 | 0.0000 | 21.5 |
| `cir_v1_07` | B4 | 0.9417 | 0.9417 | 0.9209 | 0.9167 | 1.0000 | 0.0000 | 15.6 |
| `cir_v1_08` | B1 | 0.9417 | 0.9500 | 0.9180 | 0.9286 | 1.0000 | 0.0000 | 19.6 |
| `cir_v1_08` | B4 | 0.9417 | 0.9500 | 0.9234 | 0.9286 | 1.0000 | 0.0000 | 16.8 |

#### Bootstrap ghép cặp `B4−B1` cho CIR `crawl_v3` (n=120, 1.000 lần, seed=42)

| Cấu hình | ΔR@10 [KTC 95%] | ΔmAP@10 [KTC 95%] | ΔR@1 [KTC 95%] | ΔSai lĩnh vực@10 [KTC 95%] |
|---|---:|---:|---:|---:|
| baseline (`cir_v1_01`) | -0.0083 [-0.0917, +0.0750] | +0.0083 [-0.0014, +0.0195] | +0.0333 [-0.0083, +0.0750] | +0.0492* [+0.0108, +0.0884] |
| `cir_v1_05` | -0.0500 [-0.1419, +0.0502] | +0.0272 [-0.0011, +0.0574] | -0.0250 [-0.1002, +0.0417] | +0.0625* [+0.0183, +0.1083] |
| `cir_v1_06` | +0.0083 [-0.0750, +0.0917] | +0.0302 [-0.0095, +0.0722] | +0.0083 [-0.0500, +0.0750] | +0.0000 [+0.0000, +0.0000] |
| `cir_v1_07` | -0.0083 [-0.0333, +0.0000] | +0.0080 [-0.0012, +0.0177] | +0.0083 [+0.0000, +0.0250] | +0.0000 [+0.0000, +0.0000] |
| `cir_v1_08` | +0.0000 [-0.0250, +0.0250] | +0.0054 [-0.0044, +0.0176] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] |

## 3. Độ trễ bốn luồng trên gallery bộ crawl đầu tiên (`crawl_v2`, 10.057 ảnh, `efSearch=128`, 20 warmup + 3 lượt — bố cục Bảng 3.11)

| Luồng | n | B1 p50 / p95 / p99 (ms) | B4 p50 / p95 / p99 (ms) | Δp95 (B4−B1, ms) | SLA p95 < 200 ms (B4) |
|---|---:|---:|---:|---:|---|
| Text→Ảnh (`cfg_v5_11`) | 750 | 28.43 / 48.45 / 62.93 | 28.10 / 44.34 / 60.44 | -4.11 | Đạt |
| Ảnh→Ảnh, ảnh trong bộ nhớ | 600 | 62.47 / 82.59 / 93.29 | 69.31 / 95.29 / 108.77 | +12.70 | Đạt |
| Ảnh→Ảnh, đọc từ đĩa | 600 | 82.25 / 134.88 / 154.86 | 91.19 / 147.31 / 167.46 | +12.43 | Đạt |
| CIR Catalog (`cir_v1_08`) | 360 | 15.36 / 27.42 / 32.63 | 10.43 / 17.33 / 20.84 | -10.09 | Đạt |
| CIR Upload (`cir_v1_08`) | 360 | 86.48 / 114.22 / 127.30 | 79.89 / 110.37 / 130.36 | -3.85 | Đạt |

## 4. Tìm kiếm Ảnh→Ảnh (200 ảnh ngẫu nhiên có đủ nhãn, `seed=42` — mục 3.3.4)

| Bộ dữ liệu | Chỉ số | n | B1 | B4 | B4−B1 | KTC 95% |
|---|---|---:|---:|---:|---:|---:|
| Bộ crawl đầu tiên (`crawl_v2`, 10.057 ảnh) | Recall@1 | 192 | 0.4531 | 0.4635 | +0.0104 | [-0.0522, +0.0781] |
| Bộ crawl đầu tiên (`crawl_v2`, 10.057 ảnh) | Recall@5 | 192 | 0.7344 | 0.7188 | -0.0156 | — (B1 per_query không lưu r5) |
| Bộ crawl đầu tiên (`crawl_v2`, 10.057 ảnh) | Recall@10 | 192 | 0.8021 | 0.7969 | -0.0052 | [-0.0469, +0.0365] |
| Bộ crawl đầu tiên (`crawl_v2`, 10.057 ảnh) | mAP@10 | 192 | 0.3281 | 0.3117 | -0.0164 | [-0.0389, +0.0047] |
| Bộ crawl mới (`crawl_v3`, 3.587 ảnh) | Recall@1 | 184 | 0.2880 | 0.3152 | +0.0272 | [-0.0326, +0.0817] |
| Bộ crawl mới (`crawl_v3`, 3.587 ảnh) | Recall@5 | 184 | 0.5435 | 0.5761 | +0.0326 | — (B1 per_query không lưu r5) |
| Bộ crawl mới (`crawl_v3`, 3.587 ảnh) | Recall@10 | 184 | 0.6630 | 0.6793 | +0.0163 | [-0.0380, +0.0707] |
| Bộ crawl mới (`crawl_v3`, 3.587 ảnh) | mAP@10 | 184 | 0.1625 | 0.1755 | +0.0130 | [-0.0051, +0.0321] |

## 5. File thêm/sửa, lệnh đã chạy, kiểm tra bất biến và pytest

- **File sửa**: không sửa `config.yaml`, `app/`, `src/`, `index/`, `bao_cao/`, `data/checkpoints_*` cho nhiệm vụ hệ thống này.
- **File thêm mới**:
  - `scripts/b4_system_prepare.py` (tạo config tạm `data/bench_b4_tmp/system/config_b4.yaml` và 3 gallery tạm trong `data/bench_b4_tmp/system/` kèm `colour_profile.npy`).
  - `scripts/b4_system_eval.py` (chạy pipeline `AppSearchService` cho B4 trên `crawl_v2_test`, `crawl_v3`, đo độ trễ 4 luồng + I2I trên `crawl_v2`, tổng hợp & bootstrap).
- **Lệnh đã chạy (tuần tự từng tiến trình để giữ RAM an toàn)**:
```powershell
.venv_siglip2\Scripts\python.exe scripts/b4_system_prepare.py
.venv_siglip2\Scripts\python.exe scripts/b4_system_eval.py --task crawl_v2_test
.venv_siglip2\Scripts\python.exe scripts/b4_system_eval.py --task crawl_v3
.venv_siglip2\Scripts\python.exe scripts/b4_system_eval.py --task crawl_v2_lat_i2i
.venv_siglip2\Scripts\python.exe scripts/b4_system_eval.py --task summarize
```
- **Bước lỗi / bỏ qua**:
  - Không có bước nào lỗi; riêng `Recall@5` của I2I không tính được KTC 95% ghép cặp vì file gốc `reports/siglip2_report/crawl_v2.json` và `crawl_v3.json` chỉ lưu `id, r1, r10, ap10` trong `per_query.i2i` (vẫn báo đủ `mean` B1, B4 và hiệu số).
- **Xác nhận bất biến `config.yaml` và `index/`**:
  - `config.yaml` SHA-256 trước: `637bc620374744c354d3ed3c1c20be7fbc22a2f8fb2a108220ba832ad782e0ab`
  - `config.yaml` SHA-256 sau  : `637bc620374744c354d3ed3c1c20be7fbc22a2f8fb2a108220ba832ad782e0ab` (trùng khớp 100%).
  - `index/`: không tạo, sửa hay ghi đè bất kỳ tệp/thư mục nào (mọi gallery tạm của B4 nằm ở `data/bench_b4_tmp/system/`).
- **Kết quả `pytest`**: `.venv_siglip2\Scripts\python.exe -m pytest tests -q` -> **332 passed, 2 skipped** (`336.60s`, 0 failed).
