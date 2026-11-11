# GĐ0 — Báo cáo Preflight & Đóng băng Baseline (Pha 6)

## 1. Trạng thái Git, Backup & Môi trường

- **Nhánh làm việc:** `phase6` (tách từ `cir-cleanup`)
- **Commit gốc (HEAD khi bắt đầu GĐ0):** `ce8a4e9c143e99328b98439e2c264db2abf7f54d` (`feat(cir): Phase C - dynamic category anchor locking, upload kNN threshold fallback, and lambda interpolation slider`)
- **Trạng thái git trước khi chạy benchmark:** Sạch trên các file theo dõi; sau khi chạy `benchmark_e2e_latency_v3.py --tag 6_baseline` chỉ có thay đổi `reports/phase4/phase4_latency_e2e_v3.json` và thư mục mới `reports/phase6/`.
- **Backup UI trước chỉnh sửa:** `_backup_ui/20261111_121110/`
  - `main.py` (48.751 bytes)
  - `engine.py` (39.945 bytes)
- **Phần cứng & Phần mềm (ghi từ `6_baseline`):**
  - GPU: `NVIDIA GeForce RTX 2050` (4095 MiB VRAM, driver `560.76`)
  - Python `3.12.0`, PyTorch `2.6.0+cu124`, CUDA `12.4`, NumPy `2.5.3`
  - Seed: `42`
  - `config.yaml` SHA-256: `858a0163c765860a8838be69413a95868ba83325f6312d8af87756b60d9e4bd0`
  - Checkpoint hash (Luật 7): `e2f82fee26c786c2ea9e521d8341e7bbfc29c0980cebac46688c5522ff64215d`

> Ghi chú worktree: Workspace hiện tại là git worktree dùng chung `.git` với `D:\Kì 7\Hoc_sau_ver4`. Các thư mục dữ liệu gitignored (`data/`, `index/`, `index_v2/shards/`, `scripts/`) được gắn junction và các file `index_v2/*.npy|json|bin` được chép vào worktree để kiểm thử độc lập, không chạm bản gốc. Lưu ý chạy `pytest tests/` (không chạy `pytest` trần vì `pytest` không có `testpaths` sẽ quét sâu vào `data/`).

---

## 2. Kết quả kiểm thử Preflight

| Lệnh kiểm thử | Kết quả | Thời gian / Chi tiết quan sát |
|---|---|---|
| `python -u -m pytest tests/ -v` | **7 passed, 2 warnings** | `115.92s (0:01:55)` — gồm `test_app_service.py::test_app_service_all_flows`, `test_keychain_masking_and_alignment.py::test_keychain_masking_and_row_alignment`, 4 test trong `test_manifest_verification.py`, `test_q6_independent_filter.py::test_usage_season_independence`. |
| `python -u tests/test_app_service.py` | **PASSED (exit code 0)** | Gallery `38644` items; Luật 7 hash `e2f82fee26c786c2...` khớp; C5 top=`Puma Men puma shield tee Yellow Tshirts` (`41.35 ms`); Image Fast `206.69 ms` (cold 1-shot); Image Accurate `196.1 ms`; CIR Catalog `97.02 ms`; CIR Upload `158.1 ms`. |

---

## 3. Đóng băng Baseline độ trễ E2E (`tag = 6_baseline`)

Dữ liệu được lưu tại [phase4_latency_e2e_v3.json](../phase4/phase4_latency_e2e_v3.json) (`phases["6_baseline"]`) và bản trích xuất đóng băng tại [gd0_latency_6_baseline.json](./gd0_latency_6_baseline.json).

- **Giao thức:** 5 runs độc lập × 200 queries/cấu hình, warm-up 20 queries/cấu hình, thứ tự Latin-square giữa các run, nghỉ 3s giữa cấu hình & 5s giữa run, `torch.cuda.synchronize()` quanh từng query, FP16 GPU `torch.matmul` (`serving.i2i_mode=fast`, `use_flip_aug=false`, `gpu_preprocess=false`). SLA kiểm tra trên **p95 < 200 ms** theo từng luồng riêng.

### 3.1 Tổng hợp theo luồng (so với `5a_baseline`)

| Cấu hình / Luồng | `6_baseline` p50 TB (ms) | `6_baseline` p95 TB [min–max] (ms) | `6_baseline` p99 TB (ms) | Đạt SLA (<200 ms) | `5a_baseline` p95 TB (ms) | Ghi chú |
|---|---:|---:|---:|---:|---:|---|
| `text_to_image` | 35.72 | **69.34** [62.96–79.02] | 99.70 | **5/5** | 67.71 | Tương đương 5a |
| `image_to_image_fast` (mặc định) | 95.08 | **155.29** [142.82–181.89] | 199.85 | **5/5** | 143.38 | Run 1 decode cold làm tăng p95 |
| `image_to_image_accurate` (tùy chọn 2-view flip) | 150.79 | **228.05** [223.23–232.83] | 262.34 | **0/5 (KHÔNG ĐẠT)** | 211.45 (1/5) | Chế độ chính xác tùy chọn vượt SLA 200 ms |
| `cir_catalog` | 35.06 | **74.24** [63.77–85.46] | 90.34 | **5/5** | 66.50 | 0/1000 query vượt 200 ms |
| `cir_upload` | 119.86 | **194.44** [179.49–236.16] | 238.74 | **4/5 (Run 1 KHÔNG ĐẠT)** | 176.08 (5/5) | Run 1 p95=236.16 ms; Run 2–5 đạt 179.49–187.89 ms |

### 3.2 Chi tiết từng Run & Nhiệt độ GPU (`6_baseline`)

#### `text_to_image` (SLA 200 ms)
| Run | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) | >200 ms | Pass | GPU temp TB / max (°C) | Clock TB (MHz) | Power TB (W) |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|
| 1 | 34.76 | 79.02 | 131.86 | 210.04 | 1/200 | Đạt | 74.6 / 77.0 | 1569.2 | 23.9 |
| 2 | 35.80 | 62.96 | 88.28 | 92.28 | 0/200 | Đạt | 85.4 / 87.0 | 1404.1 | 24.0 |
| 3 | 35.23 | 66.26 | 90.56 | 124.86 | 0/200 | Đạt | 85.8 / 87.0 | 1495.1 | 24.8 |
| 4 | 35.94 | 73.60 | 103.46 | 126.11 | 0/200 | Đạt | 85.6 / 87.0 | 1376.0 | 24.1 |
| 5 | 36.87 | 64.84 | 84.35 | 100.41 | 0/200 | Đạt | 85.4 / 86.0 | 1435.0 | 24.2 |

#### `image_to_image_fast` (SLA 200 ms)
| Run | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) | >200 ms | Pass | GPU temp TB / max (°C) | Clock TB (MHz) | Power TB (W) | Stage mean/p95: decode / prep / vit / gal / rerank |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---|
| 1 | 117.10 | 181.89 | 232.53 | 241.71 | 7/200 | Đạt | 77.8 / 80.0 | 1620.7 | 22.7 | 52.4/89.3 \| 17.3/32.9 \| 42.2/68.9 \| 4.1/5.0 \| 1.9/3.2 |
| 2 | 88.08 | 154.28 | 211.50 | 286.52 | 3/200 | Đạt | 83.8 / 86.0 | 1582.1 | 26.7 | 25.1/59.1 \| 15.3/29.6 \| 41.5/60.9 \| 4.1/4.8 \| 1.7/3.0 |
| 3 | 91.55 | 142.82 | 177.97 | 224.78 | 1/200 | Đạt | 85.6 / 87.0 | 1443.0 | 24.4 | 25.1/52.8 \| 15.3/30.2 \| 43.0/61.2 \| 4.4/5.5 \| 1.8/3.2 |
| 4 | 89.79 | 146.03 | 195.95 | 226.00 | 1/200 | Đạt | 85.8 / 87.0 | 1479.6 | 25.3 | 25.6/52.0 \| 15.5/29.6 \| 42.5/60.4 \| 4.3/5.5 \| 1.8/3.1 |
| 5 | 88.86 | 151.45 | 181.31 | 189.27 | 0/200 | Đạt | 85.6 / 87.0 | 1475.0 | 25.7 | 25.4/55.2 \| 15.8/31.7 \| 42.1/65.0 \| 4.3/5.3 \| 1.8/3.1 |

#### `image_to_image_accurate` (SLA 200 ms — chế độ tùy chọn 2-view flip)
| Run | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) | >200 ms | Pass | GPU temp TB / max (°C) | Clock TB (MHz) | Power TB (W) | Stage mean/p95: decode / prep / vit / gal / rerank |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---|
| 1 | 144.92 | 227.97 | 269.22 | 291.68 | 24/200 | Không đạt | 81.8 / 84.0 | 1607.2 | 26.5 | 27.9/56.6 \| 39.2/74.5 \| 72.2/75.0 \| 4.4/5.4 \| 2.2/3.4 |
| 2 | 154.48 | 226.99 | 265.28 | 327.39 | 26/200 | Không đạt | 85.3 / 87.0 | 1531.9 | 26.1 | 28.8/57.5 \| 39.1/72.4 \| 75.3/85.3 \| 4.5/5.6 \| 2.2/3.7 |
| 3 | 149.59 | 223.23 | 251.06 | 350.53 | 22/200 | Không đạt | 85.2 / 87.0 | 1503.8 | 26.1 | 27.5/57.7 \| 37.0/69.8 \| 75.6/84.0 \| 4.6/5.9 \| 2.0/3.4 |
| 4 | 152.68 | 232.83 | 248.64 | 282.12 | 31/200 | Không đạt | 85.7 / 87.0 | 1465.4 | 25.1 | 28.0/59.2 \| 38.0/76.7 \| 78.3/97.6 \| 4.6/6.0 \| 2.1/3.8 |
| 5 | 152.27 | 229.25 | 277.51 | 310.71 | 24/200 | Không đạt | 85.8 / 87.0 | 1430.2 | 25.0 | 27.7/56.5 \| 37.2/70.7 \| 78.3/99.9 \| 4.6/5.6 \| 2.1/3.3 |

#### `cir_catalog` (SLA 200 ms)
| Run | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) | >200 ms | Pass | GPU temp TB / max (°C) | Clock TB (MHz) | Power TB (W) | Stage mean/p95: decode / prep / vit / gal / rerank |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---|
| 1 | 35.49 | 80.98 | 100.60 | 107.43 | 0/200 | Đạt | 82.1 / 84.0 | 1524.1 | 21.8 | 0.0/0.0 \| 5.1/10.0 \| 19.2/56.9 \| 7.5/12.8 \| 0.0/0.0 |
| 2 | 34.60 | 66.29 | 74.07 | 85.81 | 0/200 | Đạt | 84.3 / 86.0 | 1535.0 | 23.4 | 0.0/0.0 \| 5.1/9.0 \| 17.5/43.3 \| 7.2/11.1 \| 0.0/0.0 |
| 3 | 35.04 | 63.77 | 87.53 | 105.90 | 0/200 | Đạt | 85.0 / 86.0 | 1456.7 | 22.4 | 0.0/0.0 \| 4.6/8.0 \| 17.2/43.5 \| 7.0/11.8 \| 0.0/0.0 |
| 4 | 35.20 | 85.46 | 102.12 | 187.20 | 0/200 | Đạt | 83.9 / 85.0 | 1545.6 | 23.3 | 0.0/0.0 \| 5.2/8.6 \| 19.4/56.0 \| 7.6/12.9 \| 0.0/0.0 |
| 5 | 34.97 | 74.70 | 87.39 | 107.41 | 0/200 | Đạt | 84.9 / 86.0 | 1512.4 | 23.2 | 0.0/0.0 \| 4.9/8.9 \| 18.2/50.2 \| 7.2/11.3 \| 0.0/0.0 |

#### `cir_upload` (SLA 200 ms)
| Run | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) | >200 ms | Pass | GPU temp TB / max (°C) | Clock TB (MHz) | Power TB (W) | Stage mean/p95: decode / prep / vit / gal / rerank |
|---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---|
| 1 | 147.38 | 236.16 | 257.43 | 294.64 | 24/200 | **Không đạt** | 83.1 / 85.0 | 1619.5 | 23.9 | 55.9/96.8 \| 63.7/90.8 \| 18.0/39.2 \| 8.1/14.6 \| 0.0/0.0 |
| 2 | 111.15 | 181.72 | 259.73 | 306.08 | 7/200 | Đạt | 85.5 / 87.0 | 1542.3 | 25.2 | 27.1/63.6 \| 61.1/87.5 \| 18.4/40.4 \| 7.6/13.1 \| 0.0/0.0 |
| 3 | 114.50 | 179.49 | 206.36 | 249.43 | 3/200 | Đạt | 85.7 / 87.0 | 1462.5 | 24.6 | 28.2/59.9 \| 61.1/80.3 \| 17.9/38.5 \| 8.1/12.8 \| 0.0/0.0 |
| 4 | 113.24 | 186.94 | 240.22 | 256.09 | 9/200 | Đạt | 85.4 / 87.0 | 1583.5 | 24.7 | 26.5/54.7 \| 62.1/92.0 \| 18.3/43.0 \| 7.7/12.6 \| 0.0/0.0 |
| 5 | 113.04 | 187.89 | 229.97 | 283.65 | 5/200 | Đạt | 85.4 / 87.0 | 1479.4 | 25.4 | 26.9/54.4 \| 61.6/84.6 \| 18.5/50.5 \| 7.8/14.7 \| 0.0/0.0 |

---

## 4. Ghi nhận hiện trạng trước GĐ1–GĐ4

- **Luồng ổn định dưới SLA 200 ms:** `text_to_image` (p95 TB 69.34 ms), `cir_catalog` (p95 TB 74.24 ms), `image_to_image_fast` (p95 TB 155.29 ms — đạt 5/5 runs nhưng Run 1 chạm 181.89 ms).
- **Điểm nóng độ trễ cho GĐ4:**
  - `cir_upload` đạt 4/5 runs (Run 1: 236.16 ms vượt SLA do cold disk decode 55.93 ms vs ~27 ms ở Run 2–5; `preprocess_ms` trung bình ~61–64 ms trên CPU/tạo input). Ngoài ra GPU hoạt động ở ~85°C (max 87°C) nên clock tụt về ~1430–1583 MHz.
  - `image_to_image_accurate` (2-view flip) không đạt SLA cả 5/5 runs (p95 TB 228.05 ms); giữ mặc định `i2i_mode: fast` như hiện tại là hợp lý.
