# Đánh giá checkpoint SigLIP2 10 epoch (`B4`) so với `B0` và `B1` (Mô hình thuần)

- **Checkpoint B4**: `data/checkpoints_siglip2_10ep/best_model.pt` (SHA-256 `4d2dd9a8d66d438e424cce03db6a228710800dc1a4c79b67899d8f1d75cdc11e`).
- **B0**: `google/siglip2-so400m-patch16-256` (zero-shot); **B1**: `data/checkpoints_siglip2/best_model.pt` (epoch 33, SHA-256 `2a67b15f…`).
- **Tiền xử lý**: `SigLIPPreprocessor`, ảnh 256×256 BILINEAR, chữ thường, `max_length=64`, fp16 trên GPU (`.venv_siglip2`), `seed=42`.
- **Bootstrap**: ghép cặp 1.000 lần, `seed=42`, khoảng tin cậy 95%; dấu `*` chỉ khoảng tin cậy không chứa 0.
- **Lưu ý FashionIQ**: cột B0/B1/B4 là trung bình không trọng số 3 loại (`dress` 1.861, `shirt` 1.941, `toptee` 1.867); bootstrap ghép cặp tính trên toàn bộ 5.669 cặp gộp (giống `scripts/p4_bootstrap.py`).
- **Lưu ý `crawl_v3`**: người dùng đã xác nhận ngày 06/12/2026 cho phép chạy `crawl_v3` cho `B4`.
- **Commit**: `2f9f065315441030371d144983e5c5a763747a63` | **Thời điểm tổng hợp**: `2026-12-06T15:19:30`.

## 1. Bảng kết quả chính (Mô hình thuần)

| Tác vụ | Độ đo | B0 | B1 | B4 | B4−B1 [CI 95%] | B4−B0 [CI 95%] |
|---|---|---:|---:|---:|---:|---:|
| Fashion200K T2I EN (full, n=9.853) | Recall@10 | 0.5993 | 0.2144 | 0.3529 | +0.1385 [+0.1288, +0.1477]* | -0.2464 [-0.2566, -0.2364]* |
| Fashion200K T2I EN (full, n=9.853) | mAP@10 | 0.3227 | 0.0622 | 0.1489 | +0.0867 [+0.0816, +0.0921]* | -0.1738 [-0.1804, -0.1674]* |
| Fashion200K T2I VI v2 (full, n=9.853) | Recall@10 | 0.3350 | 0.1062 | 0.2108 | +0.1046 [+0.0965, +0.1127]* | -0.1242 [-0.1339, -0.1146]* |
| Fashion200K T2I VI v2 (full, n=9.853) | mAP@10 | 0.1420 | 0.0276 | 0.0740 | +0.0465 [+0.0428, +0.0500]* | -0.0680 [-0.0734, -0.0630]* |
| Fashion200K I2I (full, n=26.741) | Recall@10 | 0.9329 | 0.7512 | 0.8487 | +0.0975 [+0.0929, +0.1018]* | -0.0843 [-0.0887, -0.0804]* |
| Fashion200K I2I (full, n=26.741) | mAP@10 | 0.6797 | 0.4066 | 0.5555 | +0.1489 [+0.1449, +0.1521]* | -0.1242 [-0.1279, -0.1207]* |
| FashionIQ CIR sum EN (bỏ tham chiếu, TB 3 loại) | Recall@10 | 0.2777 | 0.0927 | 0.1667 | +0.0743 [+0.0661, +0.0831]* | -0.1113 [-0.1226, -0.1002]* |
| FashionIQ CIR sum EN (bỏ tham chiếu, TB 3 loại) | Recall@50 | 0.4556 | 0.2203 | 0.3085 | +0.0886 [+0.0771, +0.0990]* | -0.1473 [-0.1609, -0.1342]* |
| FashionIQ CIR sum EN (bỏ tham chiếu, TB 3 loại) | mAP@10 | 0.1404 | 0.0403 | 0.0820 | +0.0419 [+0.0366, +0.0473]* | -0.0585 [-0.0665, -0.0513]* |
| FashionIQ CIR sum VI (bỏ tham chiếu, TB 3 loại) | Recall@10 | 0.2338 | 0.0762 | 0.1485 | +0.0727 [+0.0640, +0.0815]* | -0.0856 [-0.0967, -0.0748]* |
| FashionIQ CIR sum VI (bỏ tham chiếu, TB 3 loại) | Recall@50 | 0.3965 | 0.1894 | 0.2888 | +0.0997 [+0.0886, +0.1097]* | -0.1080 [-0.1215, -0.0953]* |
| FashionIQ CIR sum VI (bỏ tham chiếu, TB 3 loại) | mAP@10 | 0.1107 | 0.0326 | 0.0746 | +0.0422 [+0.0372, +0.0473]* | -0.0362 [-0.0434, -0.0295]* |
| FashionIQ CIR sum EN (không bỏ tham chiếu / CLIP4Cir) | Recall@10 | 0.2679 | 0.0870 | 0.1591 | +0.0723 [+0.0639, +0.0811]* | -0.1090 [-0.1203, -0.0979]* |
| FashionIQ CIR sum EN (không bỏ tham chiếu / CLIP4Cir) | Recall@50 | 0.4534 | 0.2184 | 0.3067 | +0.0887 [+0.0774, +0.0990]* | -0.1469 [-0.1605, -0.1339]* |
| FashionIQ CIR sum EN (không bỏ tham chiếu / CLIP4Cir) | mAP@10 | 0.0839 | 0.0283 | 0.0553 | +0.0271 [+0.0236, +0.0309]* | -0.0286 [-0.0333, -0.0244]* |
| FashionIQ CIR sum VI (không bỏ tham chiếu / CLIP4Cir) | Recall@10 | 0.2236 | 0.0712 | 0.1411 | +0.0702 [+0.0621, +0.0783]* | -0.0827 [-0.0942, -0.0720]* |
| FashionIQ CIR sum VI (không bỏ tham chiếu / CLIP4Cir) | Recall@50 | 0.3950 | 0.1869 | 0.2863 | +0.0997 [+0.0891, +0.1096]* | -0.1090 [-0.1230, -0.0963]* |
| FashionIQ CIR sum VI (không bỏ tham chiếu / CLIP4Cir) | mAP@10 | 0.0665 | 0.0233 | 0.0513 | +0.0280 [+0.0244, +0.0315]* | -0.0154 [-0.0197, -0.0113]* |
| Bộ tự xây crawl_v2_test T2I (n=250) | Recall@10 | 0.8680 | 0.8880 | 0.9040 | +0.0160 [-0.0160, +0.0560] | +0.0360 [-0.0040, +0.0760] |
| Bộ tự xây crawl_v2_test T2I (n=250) | mAP@10 | 0.3986 | 0.4423 | 0.5383 | +0.0960 [+0.0732, +0.1208]* | +0.1397 [+0.1066, +0.1702]* |
| Bộ tự xây crawl_v2_test CIR sum (n=120) | Recall@10 | 0.4333 | 0.5417 | 0.5833 | +0.0417 [-0.0333, +0.1252] | +0.1500 [+0.0667, +0.2333]* |
| Bộ tự xây crawl_v2_test CIR sum (n=120) | mAP@10 | 0.0583 | 0.0746 | 0.1379 | +0.0633 [+0.0375, +0.0925]* | +0.0796 [+0.0497, +0.1104]* |
| Bộ tự xây crawl_v3 T2I (n=209) | Recall@10 | 0.8660 | 0.9426 | 0.9330 | -0.0096 [-0.0431, +0.0239] | +0.0670 [+0.0191, +0.1196]* |
| Bộ tự xây crawl_v3 T2I (n=209) | mAP@10 | 0.3390 | 0.3958 | 0.4538 | +0.0580 [+0.0278, +0.0865]* | +0.1148 [+0.0756, +0.1577]* |
| Bộ tự xây crawl_v3 CIR sum (n=120) | Recall@10 | 0.3250 | 0.3917 | 0.4750 | +0.0833 [+0.0167, +0.1500]* | +0.1500 [+0.0667, +0.2333]* |
| Bộ tự xây crawl_v3 CIR sum (n=120) | mAP@10 | 0.0381 | 0.0396 | 0.0706 | +0.0309 [+0.0081, +0.0598]* | +0.0325 [+0.0170, +0.0486]* |

## 2. Chi tiết FashionIQ CIR sum theo 3 loại (full)

| Biến thể & Ngôn ngữ | Cấu hình | Dress R@10 / R@50 | Shirt R@10 / R@50 | Toptee R@10 / R@50 | TB R@10 | TB R@50 | TB mAP@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| EN — bỏ tham chiếu | B0 | 0.2294 / 0.4121 | 0.3060 / 0.4699 | 0.2978 / 0.4847 | 0.2777 | 0.4556 | 0.1404 |
| EN — bỏ tham chiếu | B1 | 0.0876 / 0.2101 | 0.0886 / 0.1942 | 0.1018 / 0.2566 | 0.0927 | 0.2203 | 0.0403 |
| EN — bỏ tham chiếu | B4 | 0.1537 / 0.2886 | 0.1777 / 0.3112 | 0.1687 / 0.3257 | 0.1667 | 0.3085 | 0.0820 |
| VI — bỏ tham chiếu | B0 | 0.1773 / 0.3450 | 0.2746 / 0.4261 | 0.2496 / 0.4183 | 0.2338 | 0.3965 | 0.1107 |
| VI — bỏ tham chiếu | B1 | 0.0715 / 0.1795 | 0.0752 / 0.1824 | 0.0819 / 0.2062 | 0.0762 | 0.1894 | 0.0326 |
| VI — bỏ tham chiếu | B4 | 0.1236 / 0.2628 | 0.1772 / 0.3004 | 0.1446 / 0.3032 | 0.1485 | 0.2888 | 0.0746 |
| EN — CLIP4Cir | B0 | 0.2203 / 0.4084 | 0.2973 / 0.4688 | 0.2860 / 0.4831 | 0.2679 | 0.4534 | 0.0839 |
| EN — CLIP4Cir | B1 | 0.0833 / 0.2080 | 0.0824 / 0.1927 | 0.0953 / 0.2544 | 0.0870 | 0.2184 | 0.0283 |
| EN — CLIP4Cir | B4 | 0.1451 / 0.2859 | 0.1716 / 0.3096 | 0.1607 / 0.3246 | 0.1591 | 0.3067 | 0.0553 |
| VI — CLIP4Cir | B0 | 0.1682 / 0.3434 | 0.2643 / 0.4250 | 0.2384 / 0.4167 | 0.2236 | 0.3950 | 0.0665 |
| VI — CLIP4Cir | B1 | 0.0650 / 0.1773 | 0.0716 / 0.1808 | 0.0771 / 0.2025 | 0.0712 | 0.1869 | 0.0233 |
| VI — CLIP4Cir | B4 | 0.1166 / 0.2606 | 0.1669 / 0.2978 | 0.1398 / 0.3005 | 0.1411 | 0.2863 | 0.0513 |

## 3. Lát cắt bộ tự xây (`crawl_v2_test` và `crawl_v3`, Mô hình thuần)

| Tập & Tác vụ | Lát cắt | n | Độ đo | B0 | B1 | B4 | B4−B1 [CI 95%] | B4−B0 [CI 95%] |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `crawl_v2_test` T2I | Câu ghép từ nhãn (`template`) | 150 | R@10 | 0.8467 | 0.8400 | 0.8667 | +0.0267 [-0.0200, +0.0733] | +0.0200 [-0.0400, +0.0800] |
| `crawl_v2_test` T2I | Câu ghép từ nhãn (`template`) | 150 | mAP@10 | 0.3326 | 0.3489 | 0.4342 | +0.0853 [+0.0548, +0.1168]* | +0.1016 [+0.0668, +0.1407]* |
| `crawl_v2_test` T2I | Câu từ tiêu đề (`title`) | 100 | R@10 | 0.9000 | 0.9600 | 0.9600 | +0.0000 [-0.0400, +0.0400] | +0.0600 [+0.0100, +0.1200]* |
| `crawl_v2_test` T2I | Câu từ tiêu đề (`title`) | 100 | mAP@10 | 0.4976 | 0.5823 | 0.6945 | +0.1122 [+0.0745, +0.1563]* | +0.1968 [+0.1449, +0.2470]* |
| `crawl_v2_test` T2I | Có dấu (`accented`) | 202 | R@10 | 0.8861 | 0.9109 | 0.9158 | +0.0050 [-0.0297, +0.0348] | +0.0297 [-0.0149, +0.0792] |
| `crawl_v2_test` T2I | Có dấu (`accented`) | 202 | mAP@10 | 0.4263 | 0.4774 | 0.5740 | +0.0966 [+0.0690, +0.1250]* | +0.1477 [+0.1118, +0.1842]* |
| `crawl_v2_test` T2I | Không dấu (`unaccented`) | 48 | R@10 | 0.7917 | 0.7917 | 0.8542 | +0.0625 [-0.0417, +0.1667] | +0.0625 [-0.0417, +0.1667] |
| `crawl_v2_test` T2I | Không dấu (`unaccented`) | 48 | mAP@10 | 0.2819 | 0.2947 | 0.3883 | +0.0936 [+0.0442, +0.1445]* | +0.1064 [+0.0319, +0.1759]* |
| `crawl_v2_test` CIR sum | Đổi màu (`baseColour`) | 97 | R@10 | 0.4948 | 0.5876 | 0.6392 | +0.0515 [-0.0515, +0.1546] | +0.1443 [+0.0412, +0.2474]* |
| `crawl_v2_test` CIR sum | Đổi màu (`baseColour`) | 97 | mAP@10 | 0.0706 | 0.0782 | 0.1545 | +0.0763 [+0.0465, +0.1100]* | +0.0840 [+0.0492, +0.1195]* |
| `crawl_v2_test` CIR sum | Đổi giới tính (`gender`) | 23 | R@10 | 0.1739 | 0.3478 | 0.3478 | +0.0000 [-0.1739, +0.1739] | +0.1739 [+0.0435, +0.3478]* |
| `crawl_v2_test` CIR sum | Đổi giới tính (`gender`) | 23 | mAP@10 | 0.0068 | 0.0593 | 0.0677 | +0.0085 [-0.0355, +0.0615] | +0.0610 [+0.0178, +0.1169]* |
| `crawl_v3` T2I | Câu ghép từ nhãn (`template`) | 109 | R@10 | 0.7798 | 0.9174 | 0.8899 | -0.0275 [-0.0826, +0.0367] | +0.1101 [+0.0275, +0.2110]* |
| `crawl_v3` T2I | Câu ghép từ nhãn (`template`) | 109 | mAP@10 | 0.1888 | 0.2548 | 0.2679 | +0.0131 [-0.0281, +0.0538] | +0.0791 [+0.0332, +0.1267]* |
| `crawl_v3` T2I | Câu từ tiêu đề (`title`) | 100 | R@10 | 0.9600 | 0.9700 | 0.9800 | +0.0100 [-0.0200, +0.0400] | +0.0200 [-0.0200, +0.0600] |
| `crawl_v3` T2I | Câu từ tiêu đề (`title`) | 100 | mAP@10 | 0.5027 | 0.5496 | 0.6564 | +0.1068 [+0.0708, +0.1456]* | +0.1537 [+0.0938, +0.2190]* |
| `crawl_v3` T2I | Có dấu (`accented`) | 176 | R@10 | 0.9034 | 0.9602 | 0.9545 | -0.0057 [-0.0398, +0.0284] | +0.0511 [+0.0000, +0.1023] |
| `crawl_v3` T2I | Có dấu (`accented`) | 176 | mAP@10 | 0.3756 | 0.4318 | 0.4988 | +0.0670 [+0.0351, +0.0992]* | +0.1232 [+0.0735, +0.1678]* |
| `crawl_v3` T2I | Không dấu (`unaccented`) | 33 | R@10 | 0.6667 | 0.8485 | 0.8182 | -0.0303 [-0.1515, +0.0909] | +0.1515 [-0.0303, +0.3333] |
| `crawl_v3` T2I | Không dấu (`unaccented`) | 33 | mAP@10 | 0.1439 | 0.2038 | 0.2136 | +0.0098 [-0.0719, +0.0841] | +0.0697 [-0.0029, +0.1444] |
| `crawl_v3` CIR sum | Đổi màu (`baseColour`) | 84 | R@10 | 0.4167 | 0.4643 | 0.5476 | +0.0833 [+0.0000, +0.1786] | +0.1310 [+0.0357, +0.2381]* |
| `crawl_v3` CIR sum | Đổi màu (`baseColour`) | 84 | mAP@10 | 0.0521 | 0.0433 | 0.0876 | +0.0443 [+0.0159, +0.0812]* | +0.0355 [+0.0143, +0.0593]* |
| `crawl_v3` CIR sum | Đổi giới tính (`gender`) | 36 | R@10 | 0.1111 | 0.2222 | 0.3056 | +0.0833 [-0.0556, +0.2222] | +0.1944 [+0.0556, +0.3333]* |
| `crawl_v3` CIR sum | Đổi giới tính (`gender`) | 36 | mAP@10 | 0.0054 | 0.0311 | 0.0308 | -0.0003 [-0.0251, +0.0239] | +0.0254 [+0.0083, +0.0455]* |

## 4. Phân nhóm theo số ảnh đúng `g` trên bộ tự xây (`1-5`, `6-20`, `21-100`, `>100`)

| Tập & Tác vụ | Nhóm `g` | n | TB `g` | E[R@10] ngẫu nhiên | B0 R@10 / mAP@10 | B1 R@10 / mAP@10 | B4 R@10 / mAP@10 | B4−B1 R@10 [CI 95%] | B4−B0 R@10 [CI 95%] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `crawl_v2_test` T2I | `1-5` | 31 | 4.0 | 0.0057 | 0.4516 / 0.2227 | 0.7097 / 0.3248 | 0.8065 / 0.4211 | +0.0968 [-0.0323, +0.2258] | +0.3548 [+0.1613, +0.5484]* |
| `crawl_v2_test` T2I | `6-20` | 96 | 10.7 | 0.0153 | 0.9062 / 0.2301 | 0.8646 / 0.2647 | 0.8750 / 0.3505 | +0.0104 [-0.0521, +0.0729] | -0.0312 [-0.0938, +0.0312] |
| `crawl_v2_test` T2I | `21-100` | 72 | 46.5 | 0.0649 | 0.9028 / 0.4426 | 0.9444 / 0.5689 | 0.9167 / 0.6338 | -0.0278 [-0.0694, +0.0000] | +0.0139 [-0.0417, +0.0694] |
| `crawl_v2_test` T2I | `>100` | 51 | 373.9 | 0.3905 | 1.0000 / 0.7605 | 0.9608 / 0.6692 | 1.0000 / 0.8282 | +0.0392 [+0.0000, +0.0980] | +0.0000 [+0.0000, +0.0000] |
| `crawl_v2_test` CIR sum | `1-5` | 29 | 3.6 | 0.0052 | 0.2414 / 0.0185 | 0.3793 / 0.0478 | 0.2414 / 0.0571 | -0.1379 [-0.3448, +0.0345] | +0.0000 [-0.2069, +0.1724] |
| `crawl_v2_test` CIR sum | `6-20` | 54 | 10.4 | 0.0150 | 0.3333 / 0.0342 | 0.5000 / 0.0540 | 0.5370 / 0.0971 | +0.0370 [-0.0741, +0.1481] | +0.2037 [+0.0926, +0.3333]* |
| `crawl_v2_test` CIR sum | `21-100` | 31 | 45.7 | 0.0637 | 0.6774 / 0.1385 | 0.7419 / 0.1110 | 0.9032 / 0.2395 | +0.1613 [+0.0000, +0.3226] | +0.2258 [+0.0645, +0.3871]* |
| `crawl_v2_test` CIR sum | `>100` | 6 | 209.5 | 0.2599 | 1.0000 / 0.0542 | 0.6667 / 0.2003 | 1.0000 / 0.3702 | +0.3333 [+0.0000, +0.6667] | +0.0000 [+0.0000, +0.0000] |
| `crawl_v3` T2I | `1-5` | 35 | 4.0 | 0.0110 | 0.8571 / 0.3037 | 0.9143 / 0.4154 | 0.8857 / 0.4634 | -0.0286 [-0.1143, +0.0571] | +0.0286 [-0.1143, +0.1429] |
| `crawl_v3` T2I | `6-20` | 77 | 10.9 | 0.0300 | 0.8442 / 0.2382 | 0.9091 / 0.3347 | 0.9091 / 0.4147 | +0.0000 [-0.0649, +0.0779] | +0.0649 [-0.0260, +0.1558] |
| `crawl_v3` T2I | `21-100` | 58 | 43.4 | 0.1132 | 0.8793 / 0.3721 | 0.9655 / 0.4472 | 0.9655 / 0.4477 | +0.0000 [-0.0517, +0.0517] | +0.0862 [+0.0000, +0.1897] |
| `crawl_v3` T2I | `>100` | 39 | 246.8 | 0.4658 | 0.8974 / 0.5207 | 1.0000 / 0.4224 | 0.9744 / 0.5315 | -0.0256 [-0.0769, +0.0000] | +0.0769 [-0.0256, +0.1795] |
| `crawl_v3` CIR sum | `1-5` | 37 | 4.2 | 0.0116 | 0.2432 / 0.0580 | 0.2162 / 0.0232 | 0.2703 / 0.0598 | +0.0541 [-0.0811, +0.2162] | +0.0270 [-0.0541, +0.1081] |
| `crawl_v3` CIR sum | `6-20` | 50 | 11.8 | 0.0325 | 0.3000 / 0.0215 | 0.4400 / 0.0418 | 0.5000 / 0.0465 | +0.0600 [-0.0200, +0.1400] | +0.2000 [+0.0600, +0.3400]* |
| `crawl_v3` CIR sum | `21-100` | 33 | 36.1 | 0.0956 | 0.4545 / 0.0409 | 0.5152 / 0.0548 | 0.6667 / 0.1190 | +0.1515 [+0.0000, +0.3030] | +0.2121 [+0.0303, +0.3939]* |

## 5. Nhận xét ngắn từ số liệu

- **Trên bộ công khai (Fashion200K & FashionIQ)**: so với `B1`, `B4` thay đổi R@10 lần lượt là +0.1385 (F200K T2I EN), +0.1046 (F200K T2I VI v2), +0.0975 (F200K I2I), +0.0743 (FashionIQ CIR sum EN, bỏ tham chiếu) và +0.0727 (FashionIQ CIR sum VI, bỏ tham chiếu); so với `B0` zero-shot, xem cột `B4−B0 [CI 95%]` ở Bảng 1.
- **Trên bộ tự xây (`crawl_v2_test` & `crawl_v3`)**: so với `B1`, `B4` thay đổi T2I R@10 là +0.0160 (`mAP@10` +0.0960) trên `crawl_v2_test` và -0.0096 (`mAP@10` +0.0580) trên `crawl_v3`; CIR sum R@10 thay đổi +0.0417 trên `crawl_v2_test` và +0.0833 trên `crawl_v3`.

## 6. File code đã sửa / thêm mới và lệnh đã chạy

### File code đã sửa (chỉ thêm `B4` và tham số đường dẫn đầu ra riêng, không đổi hành vi `B0`–`B3`)
- `src/eval/benchmarks/encoders.py` (thêm `B4` vào `SPECS`)
- `scripts/p4_build_bench_index.py` (thêm `B4` vào `ENV_FOR_CODE`/`choices`, thêm `--out-root`)
- `scripts/p4_encode_queries.py` (thêm `B4`, thêm `--index-root`, `--cache-root`, `--ram-out`)
- `scripts/p4_encode_f200k_vi_v2.py` (thêm `B4`, thêm `--index-root`, `--cache-root`)
- `scripts/p4_eval_from_cache.py` (thêm `B4` vào `EXPECTED_CHECKPOINT_HASH`/`choices`, thêm `--index-root`, `--cache-root`, `--out-dir`, `--perq-dir`, `--ram-out`)
- `scripts/p4_eval_f200k_vi_v2.py` (thêm CLI `--codes`, `--index-root`, `--cache-root`, `--perq-dir`, `--out`)
- `scripts/p4f_build_own_gallery.py` (thêm `B4`, thêm `--out-root`, giữ `checkpoint_hash` thực cho checkpoint fine-tune)
- `scripts/p4f_encode_own_queries.py` (thêm `B4`, thêm `--cache-root`)
- `scripts/p4f_eval_own_bench.py` (thêm `B4` vào `EXPECTED_CKPT`/`LABELS`, thêm `--codes`, `--gallery-root`, `--qcache-root`, `--out-res`, `--out-boot`, `--perq-dir`, `--no-plot`)

### File code thêm mới
- `scripts/p4_b4_summarize.py` (tổng hợp số liệu, bootstrap ghép cặp `B4−B1` / `B4−B0`, phân nhóm `g`, xuất `b4_results.json` và `SUMMARY.md`)

### Các lệnh đã chạy (tuần tự từng bước bằng `.venv_siglip2`, lưu tạm ở `data/bench_b4_tmp/`, xuất kết quả vào `reports/hoan_thien/b4_10ep/`)
```powershell
# 1. Bộ tự xây (crawl_v3 & crawl_v2_test)
.venv_siglip2\Scripts\python.exe scripts/p4f_build_own_gallery.py --code B4 --dataset crawl_v3 --out-root data/bench_b4_tmp
.venv_siglip2\Scripts\python.exe scripts/p4f_encode_own_queries.py --code B4 --dataset crawl_v3 --cache-root data/bench_b4_tmp/bench_own_query_cache_crawl_v3
.venv_siglip2\Scripts\python.exe scripts/p4f_build_own_gallery.py --code B4 --dataset crawl_v2_test --out-root data/bench_b4_tmp
.venv_siglip2\Scripts\python.exe scripts/p4f_encode_own_queries.py --code B4 --dataset crawl_v2_test --cache-root data/bench_b4_tmp/bench_own_query_cache
.venv_siglip2\Scripts\python.exe scripts/p4f_eval_own_bench.py --dataset crawl_v3 --codes B4 --gallery-root data/bench_b4_tmp --qcache-root data/bench_b4_tmp/bench_own_query_cache_crawl_v3 --out-res reports/hoan_thien/b4_10ep/own_bench_crawl_v3_B4.json --perq-dir reports/hoan_thien/b4_10ep/perquery --no-plot
.venv_siglip2\Scripts\python.exe scripts/p4f_eval_own_bench.py --dataset crawl_v2_test --codes B4 --gallery-root data/bench_b4_tmp --qcache-root data/bench_b4_tmp/bench_own_query_cache --out-res reports/hoan_thien/b4_10ep/own_bench_crawl_v2_test_B4.json --perq-dir reports/hoan_thien/b4_10ep/perquery --no-plot

# 2. Bộ công khai (FashionIQ & Fashion200K)
.venv_siglip2\Scripts\python.exe scripts/p4_build_bench_index.py --code B4 --dataset fashioniq --out-root data/bench_b4_tmp
.venv_siglip2\Scripts\python.exe scripts/p4_build_bench_index.py --code B4 --dataset fashion200k --out-root data/bench_b4_tmp
.venv_siglip2\Scripts\python.exe scripts/p4_encode_queries.py --code B4 --index-root data/bench_b4_tmp --cache-root data/bench_b4_tmp/bench_query_cache --ram-out reports/hoan_thien/b4_10ep/ram_4a.json
.venv_siglip2\Scripts\python.exe scripts/p4_encode_f200k_vi_v2.py --code B4 --index-root data/bench_b4_tmp --cache-root data/bench_b4_tmp/bench_query_cache
.venv_siglip2\Scripts\python.exe scripts/p4_eval_from_cache.py --codes B4 --index-root data/bench_b4_tmp --cache-root data/bench_b4_tmp/bench_query_cache --out-dir reports/hoan_thien/b4_10ep --perq-dir reports/hoan_thien/b4_10ep/perquery --ram-out reports/hoan_thien/b4_10ep/ram_4a.json
.venv_siglip2\Scripts\python.exe scripts/p4_eval_f200k_vi_v2.py --codes B4 --index-root data/bench_b4_tmp --cache-root data/bench_b4_tmp/bench_query_cache --perq-dir reports/hoan_thien/b4_10ep/perquery --out reports/hoan_thien/b4_10ep/bench_f200k_vi_v2_B4.json

# 3. Tổng hợp & bootstrap
.venv_siglip2\Scripts\python.exe scripts/p4_b4_summarize.py
```

## 7. Bước lỗi / bỏ qua

- Không có bước nào trong phạm vi yêu cầu bị lỗi hay bỏ qua.
- Theo yêu cầu `SPEC.md`: không đo độ trễ, không chạy cấu hình hệ thống (`rerank`), không tính lại kết quả `B0`/`B1` trên bộ công khai, không ghi đè bất kỳ tệp nào ngoài `reports/hoan_thien/b4_10ep/` và `data/bench_b4_tmp/`.
