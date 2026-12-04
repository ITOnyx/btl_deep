### Fashion200K Text→Ảnh (giao thức của dự án, không so trực tiếp với bài báo; Model thuần)

| Cấu hình | Ngôn ngữ | R@1 | R@5 | R@10 | R@50 | mAP@10 (dự án) | mAP@10 (không cắt) | Số truy vấn |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| B0 SigLIP2 gốc (zero-shot) | EN | 0,3167 | 0,5042 | 0,5993 | 0,7865 | 0,3227 | 0,3218 | 9853 |
| B0 SigLIP2 gốc (zero-shot) | VI | 0,1199 | 0,2361 | 0,2982 | 0,4841 | 0,1231 | 0,1229 | 9853 |
| B1 SigLIP2 fine-tune | EN | 0,0574 | 0,1509 | 0,2144 | 0,4072 | 0,0622 | 0,0619 | 9853 |
| B1 SigLIP2 fine-tune | VI | 0,0245 | 0,0672 | 0,0962 | 0,2212 | 0,0241 | 0,0240 | 9853 |
| B2 SigLIP (vit-2) fine-tune | EN | 0,0001 | 0,0006 | 0,0016 | 0,0077 | 0,0001 | 0,0001 | 9853 |
| B2 SigLIP (vit-2) fine-tune | VI | 0,0012 | 0,0048 | 0,0082 | 0,0324 | 0,0014 | 0,0014 | 9853 |
| B3 SigLIP gốc (zero-shot) | EN | 0,3156 | 0,5051 | 0,6005 | 0,7853 | 0,3173 | 0,3165 | 9853 |
| B3 SigLIP gốc (zero-shot) | VI | 0,0183 | 0,0432 | 0,0611 | 0,1393 | 0,0181 | 0,0181 | 9853 |

### Fashion200K Ảnh→Ảnh cùng sản phẩm (dự phòng cho DeepFashion, giao thức dự án; Model thuần)

| Cấu hình | R@1 | R@5 | R@10 | R@20 | R@50 | mAP@10 | Số truy vấn | Số sản phẩm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 SigLIP2 gốc (zero-shot) | 0,8064 | 0,9076 | 0,9329 | 0,9508 | 0,9686 | 0,6797 | 26741 | 7620 |
| B1 SigLIP2 fine-tune | 0,5550 | 0,7005 | 0,7512 | 0,7960 | 0,8494 | 0,4066 | 26741 | 7620 |
| B2 SigLIP (vit-2) fine-tune | 0,5564 | 0,6839 | 0,7310 | 0,7765 | 0,8301 | 0,3991 | 26741 | 7620 |
| B3 SigLIP gốc (zero-shot) | 0,7989 | 0,8969 | 0,9212 | 0,9400 | 0,9591 | 0,6637 | 26741 | 7620 |

### Fashion200K — so sánh bản đầy đủ (full) và bản đã loại 6 ảnh trùng pHash với train (dedup)

| Cấu hình | Tác vụ | full R@10 | dedup R@10 | full mAP@10 | dedup mAP@10 |
|---|---|---:|---:|---:|---:|
| B0 | t2i__en | 0,5993 | 0,5993 | 0,3227 | 0,3227 |
| B0 | t2i__vi | 0,2982 | 0,2982 | 0,1231 | 0,1231 |
| B0 | i2i | 0,9329 | 0,9329 | 0,6797 | 0,6796 |
| B1 | t2i__en | 0,2144 | 0,2145 | 0,0622 | 0,0622 |
| B1 | t2i__vi | 0,0962 | 0,0962 | 0,0241 | 0,0241 |
| B1 | i2i | 0,7512 | 0,7511 | 0,4066 | 0,4066 |
| B2 | t2i__en | 0,0016 | 0,0016 | 0,0001 | 0,0001 |
| B2 | t2i__vi | 0,0082 | 0,0082 | 0,0014 | 0,0014 |
| B2 | i2i | 0,7310 | 0,7309 | 0,3991 | 0,3991 |
| B3 | t2i__en | 0,6005 | 0,6005 | 0,3173 | 0,3172 |
| B3 | t2i__vi | 0,0611 | 0,0612 | 0,0181 | 0,0182 |
| B3 | i2i | 0,9212 | 0,9212 | 0,6637 | 0,6636 |

### Fashion200K T2I — tách kết quả theo nhóm số ảnh đúng (Model thuần)

Phân bố số ảnh đúng trên 9853 truy vấn duy nhất: 1: 2858, 2: 1862, 3–5: 4536, 6–10: 508, >10: 89 (TB 3.023, max 141).

| Cấu hình | Ngôn ngữ | Nhóm số ảnh đúng | n | R@1 | R@10 | R@50 | mAP@10 |
|---|---|---|---:|---:|---:|---:|---:|
| B0 | EN | 1 | 2858 | 0,2712 | 0,5584 | 0,7614 | 0,3525 |
| B0 | EN | 2 | 1862 | 0,3142 | 0,6042 | 0,8029 | 0,3355 |
| B0 | EN | 3–5 | 4536 | 0,3422 | 0,6193 | 0,7925 | 0,3095 |
| B0 | EN | 6–10 | 508 | 0,3327 | 0,6043 | 0,7894 | 0,2384 |
| B0 | EN | >10 | 89 | 0,4382 | 0,7640 | 0,9213 | 0,2530 |
| B0 | VI | 1 | 2858 | 0,0903 | 0,2299 | 0,4055 | 0,1294 |
| B0 | VI | 2 | 1862 | 0,0929 | 0,2556 | 0,4377 | 0,1121 |
| B0 | VI | 3–5 | 4536 | 0,1466 | 0,3474 | 0,5353 | 0,1271 |
| B0 | VI | 6–10 | 508 | 0,1378 | 0,3799 | 0,6142 | 0,0993 |
| B0 | VI | >10 | 89 | 0,1685 | 0,4045 | 0,6292 | 0,0893 |
| B1 | EN | 1 | 2858 | 0,0420 | 0,1641 | 0,3555 | 0,0729 |
| B1 | EN | 2 | 1862 | 0,0478 | 0,2137 | 0,4259 | 0,0648 |
| B1 | EN | 3–5 | 4536 | 0,0675 | 0,2330 | 0,4173 | 0,0559 |
| B1 | EN | 6–10 | 508 | 0,0787 | 0,2835 | 0,4705 | 0,0463 |
| B1 | EN | >10 | 89 | 0,1236 | 0,4944 | 0,7978 | 0,0733 |
| B1 | VI | 1 | 2858 | 0,0143 | 0,0626 | 0,1568 | 0,0259 |
| B1 | VI | 2 | 1862 | 0,0145 | 0,0832 | 0,2121 | 0,0205 |
| B1 | VI | 3–5 | 4536 | 0,0328 | 0,1138 | 0,2487 | 0,0251 |
| B1 | VI | 6–10 | 508 | 0,0354 | 0,1437 | 0,3051 | 0,0184 |
| B1 | VI | >10 | 89 | 0,0674 | 0,2809 | 0,5955 | 0,0249 |
| B2 | EN | 1 | 2858 | 0,0000 | 0,0007 | 0,0035 | 0,0001 |
| B2 | EN | 2 | 1862 | 0,0000 | 0,0005 | 0,0064 | 0,0000 |
| B2 | EN | 3–5 | 4536 | 0,0002 | 0,0022 | 0,0101 | 0,0001 |
| B2 | EN | 6–10 | 508 | 0,0000 | 0,0020 | 0,0118 | 0,0001 |
| B2 | EN | >10 | 89 | 0,0000 | 0,0225 | 0,0225 | 0,0012 |
| B2 | VI | 1 | 2858 | 0,0000 | 0,0059 | 0,0259 | 0,0014 |
| B2 | VI | 2 | 1862 | 0,0016 | 0,0075 | 0,0274 | 0,0017 |
| B2 | VI | 3–5 | 4536 | 0,0018 | 0,0093 | 0,0353 | 0,0014 |
| B2 | VI | 6–10 | 508 | 0,0000 | 0,0039 | 0,0453 | 0,0001 |
| B2 | VI | >10 | 89 | 0,0112 | 0,0674 | 0,1236 | 0,0034 |
| B3 | EN | 1 | 2858 | 0,2866 | 0,5689 | 0,7530 | 0,3670 |
| B3 | EN | 2 | 1862 | 0,3212 | 0,6176 | 0,8142 | 0,3378 |
| B3 | EN | 3–5 | 4536 | 0,3327 | 0,6135 | 0,7961 | 0,2918 |
| B3 | EN | 6–10 | 508 | 0,3051 | 0,5807 | 0,7461 | 0,2101 |
| B3 | EN | >10 | 89 | 0,3258 | 0,7079 | 0,8989 | 0,2006 |
| B3 | VI | 1 | 2858 | 0,0108 | 0,0343 | 0,0812 | 0,0168 |
| B3 | VI | 2 | 1862 | 0,0177 | 0,0564 | 0,1267 | 0,0190 |
| B3 | VI | 3–5 | 4536 | 0,0216 | 0,0721 | 0,1658 | 0,0181 |
| B3 | VI | 6–10 | 508 | 0,0276 | 0,1181 | 0,2343 | 0,0216 |
| B3 | VI | >10 | 89 | 0,0449 | 0,1348 | 0,3820 | 0,0251 |

### Fashion200K T2I — tách theo câu có từ "top" (80,4% bị vinai-translate dịch thành "đầu")

| Cấu hình | Nhóm | n | R@10 EN | R@10 VI | mAP@10 EN | mAP@10 VI |
|---|---|---:|---:|---:|---:|---:|
| B0 | có 'top', VI chứa 'đầu' | 872 | 0,5218 | 0,2122 | 0,3027 | 0,0926 |
| B0 | có 'top', VI không chứa 'đầu' | 213 | 0,6573 | 0,3521 | 0,3423 | 0,1624 |
| B0 | không có 'top' | 8768 | 0,6056 | 0,3054 | 0,3242 | 0,1252 |
| B1 | có 'top', VI chứa 'đầu' | 872 | 0,1743 | 0,0608 | 0,0554 | 0,0111 |
| B1 | có 'top', VI không chứa 'đầu' | 213 | 0,2207 | 0,1221 | 0,0737 | 0,0391 |
| B1 | không có 'top' | 8768 | 0,2182 | 0,0991 | 0,0626 | 0,0251 |
| B2 | có 'top', VI chứa 'đầu' | 872 | 0,0000 | 0,0023 | 0,0000 | 0,0001 |
| B2 | có 'top', VI không chứa 'đầu' | 213 | 0,0094 | 0,0141 | 0,0003 | 0,0042 |
| B2 | không có 'top' | 8768 | 0,0016 | 0,0087 | 0,0001 | 0,0015 |
| B3 | có 'top', VI chứa 'đầu' | 872 | 0,5596 | 0,0562 | 0,3186 | 0,0151 |
| B3 | có 'top', VI không chứa 'đầu' | 213 | 0,6479 | 0,0657 | 0,3375 | 0,0277 |
| B3 | không có 'top' | 8768 | 0,6034 | 0,0615 | 0,3167 | 0,0182 |

### FashionIQ val CIR — gallery bỏ ảnh tham chiếu (chính)

| Cấu hình | Cách ghép | Ngôn ngữ | Dress R@10 | Dress R@50 | Shirt R@10 | Shirt R@50 | Toptee R@10 | Toptee R@50 | TB R@10 | TB R@50 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | img | — | 0,0849 | 0,1945 | 0,1628 | 0,3035 | 0,1146 | 0,2501 | 0,1208 | 0,2494 |
| B0 | text | EN | 0,2692 | 0,4664 | 0,2741 | 0,4307 | 0,3299 | 0,5340 | 0,2911 | 0,4770 |
| B0 | text | VI | 0,1488 | 0,3176 | 0,2020 | 0,3318 | 0,2030 | 0,3680 | 0,1846 | 0,3391 |
| B0 | sum | EN | 0,2294 | 0,4121 | 0,3060 | 0,4699 | 0,2978 | 0,4847 | 0,2777 | 0,4556 |
| B0 | sum | VI | 0,1773 | 0,3450 | 0,2746 | 0,4261 | 0,2496 | 0,4183 | 0,2338 | 0,3965 |
| B1 | img | — | 0,0242 | 0,0666 | 0,0412 | 0,0871 | 0,0262 | 0,0819 | 0,0305 | 0,0785 |
| B1 | text | EN | 0,1016 | 0,2628 | 0,0907 | 0,2107 | 0,1296 | 0,3166 | 0,1073 | 0,2634 |
| B1 | text | VI | 0,0785 | 0,2053 | 0,0582 | 0,1510 | 0,0728 | 0,2175 | 0,0698 | 0,1913 |
| B1 | sum | EN | 0,0876 | 0,2101 | 0,0886 | 0,1942 | 0,1018 | 0,2566 | 0,0927 | 0,2203 |
| B1 | sum | VI | 0,0715 | 0,1795 | 0,0752 | 0,1824 | 0,0819 | 0,2062 | 0,0762 | 0,1894 |
| B1 | combiner | EN | 0,0183 | 0,0623 | 0,0191 | 0,0670 | 0,0177 | 0,0739 | 0,0184 | 0,0677 |
| B1 | combiner | VI | 0,0134 | 0,0613 | 0,0180 | 0,0639 | 0,0145 | 0,0670 | 0,0153 | 0,0641 |
| B2 | img | — | 0,0210 | 0,0645 | 0,0325 | 0,0886 | 0,0348 | 0,0836 | 0,0294 | 0,0789 |
| B2 | text | EN | 0,0038 | 0,0177 | 0,0036 | 0,0103 | 0,0037 | 0,0129 | 0,0037 | 0,0136 |
| B2 | text | VI | 0,0215 | 0,0677 | 0,0134 | 0,0500 | 0,0273 | 0,0830 | 0,0207 | 0,0669 |
| B2 | sum | EN | 0,0199 | 0,0575 | 0,0309 | 0,0778 | 0,0289 | 0,0830 | 0,0266 | 0,0728 |
| B2 | sum | VI | 0,0312 | 0,0924 | 0,0459 | 0,1221 | 0,0578 | 0,1344 | 0,0450 | 0,1163 |
| B2 | combiner | EN | 0,0048 | 0,0290 | 0,0062 | 0,0211 | 0,0064 | 0,0321 | 0,0058 | 0,0274 |
| B2 | combiner | VI | 0,0081 | 0,0451 | 0,0118 | 0,0376 | 0,0139 | 0,0487 | 0,0113 | 0,0438 |
| B3 | img | — | 0,0892 | 0,2037 | 0,1535 | 0,2942 | 0,1152 | 0,2421 | 0,1193 | 0,2467 |
| B3 | text | EN | 0,2337 | 0,4283 | 0,2324 | 0,3653 | 0,2732 | 0,4697 | 0,2464 | 0,4211 |
| B3 | text | VI | 0,0161 | 0,0548 | 0,0216 | 0,0541 | 0,0161 | 0,0439 | 0,0179 | 0,0509 |
| B3 | sum | EN | 0,2117 | 0,3928 | 0,2849 | 0,4281 | 0,2844 | 0,4553 | 0,2603 | 0,4254 |
| B3 | sum | VI | 0,1080 | 0,2300 | 0,1772 | 0,2978 | 0,1339 | 0,2587 | 0,1397 | 0,2622 |

### FashionIQ val CIR — gallery không bỏ ảnh tham chiếu (như CLIP4Cir)

| Cấu hình | Cách ghép | Ngôn ngữ | Dress R@10 | Dress R@50 | Shirt R@10 | Shirt R@50 | Toptee R@10 | Toptee R@50 | TB R@10 | TB R@50 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 | img | — | 0,0795 | 0,1924 | 0,1494 | 0,3009 | 0,1119 | 0,2501 | 0,1136 | 0,2478 |
| B0 | text | EN | 0,2692 | 0,4664 | 0,2741 | 0,4307 | 0,3294 | 0,5340 | 0,2909 | 0,4770 |
| B0 | text | VI | 0,1483 | 0,3176 | 0,2020 | 0,3318 | 0,2030 | 0,3680 | 0,1844 | 0,3391 |
| B0 | sum | EN | 0,2203 | 0,4084 | 0,2973 | 0,4688 | 0,2860 | 0,4831 | 0,2679 | 0,4534 |
| B0 | sum | VI | 0,1682 | 0,3434 | 0,2643 | 0,4250 | 0,2384 | 0,4167 | 0,2236 | 0,3950 |
| B1 | img | — | 0,0226 | 0,0656 | 0,0386 | 0,0871 | 0,0236 | 0,0798 | 0,0283 | 0,0775 |
| B1 | text | EN | 0,1016 | 0,2628 | 0,0907 | 0,2107 | 0,1296 | 0,3166 | 0,1073 | 0,2634 |
| B1 | text | VI | 0,0785 | 0,2053 | 0,0582 | 0,1510 | 0,0728 | 0,2175 | 0,0698 | 0,1913 |
| B1 | sum | EN | 0,0833 | 0,2080 | 0,0824 | 0,1927 | 0,0953 | 0,2544 | 0,0870 | 0,2184 |
| B1 | sum | VI | 0,0650 | 0,1773 | 0,0716 | 0,1808 | 0,0771 | 0,2025 | 0,0712 | 0,1869 |
| B1 | combiner | EN | 0,0183 | 0,0613 | 0,0175 | 0,0659 | 0,0161 | 0,0728 | 0,0173 | 0,0667 |
| B1 | combiner | VI | 0,0134 | 0,0613 | 0,0175 | 0,0634 | 0,0145 | 0,0659 | 0,0151 | 0,0635 |
| B2 | img | — | 0,0199 | 0,0639 | 0,0304 | 0,0866 | 0,0316 | 0,0830 | 0,0273 | 0,0778 |
| B2 | text | EN | 0,0038 | 0,0177 | 0,0036 | 0,0103 | 0,0037 | 0,0129 | 0,0037 | 0,0136 |
| B2 | text | VI | 0,0215 | 0,0682 | 0,0134 | 0,0500 | 0,0273 | 0,0830 | 0,0207 | 0,0671 |
| B2 | sum | EN | 0,0183 | 0,0575 | 0,0289 | 0,0768 | 0,0273 | 0,0830 | 0,0248 | 0,0724 |
| B2 | sum | VI | 0,0279 | 0,0919 | 0,0428 | 0,1200 | 0,0541 | 0,1339 | 0,0416 | 0,1153 |
| B2 | combiner | EN | 0,0048 | 0,0285 | 0,0057 | 0,0211 | 0,0064 | 0,0316 | 0,0056 | 0,0271 |
| B2 | combiner | VI | 0,0081 | 0,0451 | 0,0118 | 0,0371 | 0,0134 | 0,0477 | 0,0111 | 0,0433 |
| B3 | img | — | 0,0870 | 0,2015 | 0,1458 | 0,2931 | 0,1109 | 0,2410 | 0,1146 | 0,2452 |
| B3 | text | EN | 0,2332 | 0,4277 | 0,2324 | 0,3653 | 0,2726 | 0,4697 | 0,2461 | 0,4209 |
| B3 | text | VI | 0,0161 | 0,0548 | 0,0216 | 0,0541 | 0,0161 | 0,0439 | 0,0179 | 0,0509 |
| B3 | sum | EN | 0,2026 | 0,3917 | 0,2772 | 0,4256 | 0,2758 | 0,4531 | 0,2519 | 0,4235 |
| B3 | sum | VI | 0,1053 | 0,2278 | 0,1705 | 0,2968 | 0,1280 | 0,2582 | 0,1346 | 0,2609 |

Số cặp FashionIQ val còn lại: dress 1861/2017 (bỏ {'thieu_tham_chieu': 57, 'thieu_dich': 86, 'thieu_ca_hai': 13}), shirt 1941/2038 (bỏ {'thieu_tham_chieu': 55, 'thieu_dich': 39, 'thieu_ca_hai': 3}), toptee 1867/1961 (bỏ {'thieu_dich': 36, 'thieu_ca_hai': 2, 'thieu_tham_chieu': 56})

### Bảng Đạt / Không đạt theo chỉ tiêu đề cương (R@10 ≥ 0,85, mAP ≥ 0,75) — Model thuần

| Bộ dữ liệu & tác vụ | Ngôn ngữ | Cấu hình | R@10 | mAP@10 | Kết luận |
|---|---|---|---:|---:|---|
| Fashion200K Text→Ảnh | EN | B0 | 0,5993 | 0,3227 | Không đạt |
| Fashion200K Text→Ảnh | VI | B0 | 0,2982 | 0,1231 | Không đạt |
| Fashion200K Ảnh→Ảnh | — | B0 | 0,9329 | 0,6797 | Đạt R@10 / Không đạt mAP |
| FashionIQ CIR (sum, bỏ tham chiếu) | EN | B0 | 0,2777 | — | Không đạt (R@10) |
| FashionIQ CIR (sum, bỏ tham chiếu) | VI | B0 | 0,2338 | — | Không đạt (R@10) |
| Fashion200K Text→Ảnh | EN | B1 | 0,2144 | 0,0622 | Không đạt |
| Fashion200K Text→Ảnh | VI | B1 | 0,0962 | 0,0241 | Không đạt |
| Fashion200K Ảnh→Ảnh | — | B1 | 0,7512 | 0,4066 | Không đạt |
| FashionIQ CIR (sum, bỏ tham chiếu) | EN | B1 | 0,0927 | — | Không đạt (R@10) |
| FashionIQ CIR (sum, bỏ tham chiếu) | VI | B1 | 0,0762 | — | Không đạt (R@10) |
| Fashion200K Text→Ảnh | EN | B2 | 0,0016 | 0,0001 | Không đạt |
| Fashion200K Text→Ảnh | VI | B2 | 0,0082 | 0,0014 | Không đạt |
| Fashion200K Ảnh→Ảnh | — | B2 | 0,7310 | 0,3991 | Không đạt |
| FashionIQ CIR (sum, bỏ tham chiếu) | EN | B2 | 0,0266 | — | Không đạt (R@10) |
| FashionIQ CIR (sum, bỏ tham chiếu) | VI | B2 | 0,0450 | — | Không đạt (R@10) |
| Fashion200K Text→Ảnh | EN | B3 | 0,6005 | 0,3173 | Không đạt |
| Fashion200K Text→Ảnh | VI | B3 | 0,0611 | 0,0181 | Không đạt |
| Fashion200K Ảnh→Ảnh | — | B3 | 0,9212 | 0,6637 | Đạt R@10 / Không đạt mAP |
| FashionIQ CIR (sum, bỏ tham chiếu) | EN | B3 | 0,2603 | — | Không đạt (R@10) |
| FashionIQ CIR (sum, bỏ tham chiếu) | VI | B3 | 0,1397 | — | Không đạt (R@10) |

### Bảng gộp Chương 3 (4.D) — Bộ crawl đầu tiên, Bộ crawl mới, Fashion200K, FashionIQ

| Bộ dữ liệu | Tác vụ | Tầng | Mô hình / Cấu hình | Ngôn ngữ | n | R@1 | R@10 | mAP@10 | Nguồn & ngày đo |
|---|---|---|---|---|---:|---:|---:|---:|---|
| Bộ crawl đầu tiên (6.926 ảnh) | Text→Ảnh | Model thuần | SigLIP2 (`model_only`) | VI | 250 | 0,6160 | 0,8880 | 0,4421 | `reports/crawl_v2_test_eval/siglip2_app/summary.json` (02/12/2026) |
| Bộ crawl đầu tiên (6.926 ảnh) | Text→Ảnh | Hệ thống | SigLIP2 (`cfg_v5_11`) | VI | 250 | 0,8360 | 0,9000 | 0,7933 | `reports/crawl_v2_test_eval/siglip2_app/summary.json` (02/12/2026) |
| Bộ crawl đầu tiên (6.926 ảnh) | Text→Ảnh | Model thuần | SigLIP (`model_only`) | VI | 250 | 0,2400 | 0,5560 | 0,1725 | `reports/crawl_v2_test_eval/vit2_app/summary.json` (02/12/2026) |
| Bộ crawl đầu tiên (6.926 ảnh) | Text→Ảnh | Hệ thống | SigLIP (`cfg_v5_11`) | VI | 250 | 0,8240 | 0,8840 | 0,7561 | `reports/crawl_v2_test_eval/vit2_app/summary.json` (02/12/2026) |
| Bộ crawl đầu tiên (6.926 ảnh) | CIR Catalog | Hệ thống | SigLIP2 (`cir_v1_07` / `cir_v1_08`) | VI | 120 | 0,9083 | 0,9250 | 0,8807 | `reports/crawl_v2_test_eval/siglip2_app/summary.json` (02/12/2026) |
| Bộ crawl đầu tiên (6.926 ảnh) | CIR Catalog | Hệ thống | SigLIP (`cir_v1_08`) | VI | 120 | 0,8917 | 0,9250 | 0,8825 | `reports/crawl_v2_test_eval/vit2_app/summary.json` (02/12/2026) |
| Bộ crawl mới (3.587 ảnh, lần 2 cho SigLIP2) | Text→Ảnh | Model thuần | SigLIP2 (`model_only`) | VI | 209 | 0,5550 | 0,9426 | 0,3959 | `reports/crawl_v3_eval/siglip2/summary.json` (02/12/2026) |
| Bộ crawl mới (3.587 ảnh, lần 2 cho SigLIP2) | Text→Ảnh | Hệ thống | SigLIP2 (`cfg_v5_11`) | VI | 209 | 0,8565 | 0,9378 | 0,7735 | `reports/crawl_v3_eval/siglip2/summary.json` (02/12/2026) |
| Bộ crawl mới (3.587 ảnh) | Text→Ảnh | Model thuần | SigLIP (`model_only`) | VI | 209 | 0,2153 | 0,6172 | 0,1699 | `reports/crawl_v3_eval/summary.json` (26/11/2026) |
| Bộ crawl mới (3.587 ảnh) | Text→Ảnh | Hệ thống | SigLIP (`cfg_v5_11`) | VI | 209 | 0,8660 | 0,8995 | 0,7694 | `reports/crawl_v3_eval/summary.json` (26/11/2026) |
| Bộ crawl mới (3.587 ảnh, lần 2 cho SigLIP2) | CIR Catalog | Hệ thống | SigLIP2 (`cir_v1_08`) | VI | 120 | 0,9417 | 0,9500 | 0,9180 | `reports/crawl_v3_eval/siglip2/summary.json` (02/12/2026) |
| Bộ crawl mới (3.587 ảnh) | CIR Catalog | Hệ thống | SigLIP (`cir_v1_08`) | VI | 120 | 0,9333 | 0,9583 | 0,9115 | `reports/crawl_v3_eval/bo_sung_v08/summary.json` (27/11/2026) |
| Fashion200K test (29.786 ảnh, giao thức dự án) | Text→Ảnh | Model thuần | B0 SigLIP2 gốc (zero-shot) | EN | 9853 | 0,3167 | 0,5993 | 0,3227 | `reports/hoan_thien/data/bench_fashion200k_B0.json` (04/12/2026) |
| Fashion200K test (29.786 ảnh, giao thức dự án) | Text→Ảnh | Model thuần | B0 SigLIP2 gốc (zero-shot) | VI | 9853 | 0,1199 | 0,2982 | 0,1231 | `reports/hoan_thien/data/bench_fashion200k_B0.json` (04/12/2026) |
| Fashion200K test (29.786 ảnh, thay DeepFashion) | Ảnh→Ảnh | Model thuần | B0 SigLIP2 gốc (zero-shot) | — | 26741 | 0,8064 | 0,9329 | 0,6797 | `reports/hoan_thien/data/bench_fashion200k_B0.json` (04/12/2026) |
| Fashion200K test (29.786 ảnh, giao thức dự án) | Text→Ảnh | Model thuần | B1 SigLIP2 fine-tune | EN | 9853 | 0,0574 | 0,2144 | 0,0622 | `reports/hoan_thien/data/bench_fashion200k_B1.json` (04/12/2026) |
| Fashion200K test (29.786 ảnh, giao thức dự án) | Text→Ảnh | Model thuần | B1 SigLIP2 fine-tune | VI | 9853 | 0,0245 | 0,0962 | 0,0241 | `reports/hoan_thien/data/bench_fashion200k_B1.json` (04/12/2026) |
| Fashion200K test (29.786 ảnh, thay DeepFashion) | Ảnh→Ảnh | Model thuần | B1 SigLIP2 fine-tune | — | 26741 | 0,5550 | 0,7512 | 0,4066 | `reports/hoan_thien/data/bench_fashion200k_B1.json` (04/12/2026) |
| Fashion200K test (29.786 ảnh, giao thức dự án) | Text→Ảnh | Model thuần | B2 SigLIP (vit-2) fine-tune | EN | 9853 | 0,0001 | 0,0016 | 0,0001 | `reports/hoan_thien/data/bench_fashion200k_B2.json` (04/12/2026) |
| Fashion200K test (29.786 ảnh, giao thức dự án) | Text→Ảnh | Model thuần | B2 SigLIP (vit-2) fine-tune | VI | 9853 | 0,0012 | 0,0082 | 0,0014 | `reports/hoan_thien/data/bench_fashion200k_B2.json` (04/12/2026) |
| Fashion200K test (29.786 ảnh, thay DeepFashion) | Ảnh→Ảnh | Model thuần | B2 SigLIP (vit-2) fine-tune | — | 26741 | 0,5564 | 0,7310 | 0,3991 | `reports/hoan_thien/data/bench_fashion200k_B2.json` (04/12/2026) |
| Fashion200K test (29.786 ảnh, giao thức dự án) | Text→Ảnh | Model thuần | B3 SigLIP gốc (zero-shot) | EN | 9853 | 0,3156 | 0,6005 | 0,3173 | `reports/hoan_thien/data/bench_fashion200k_B3.json` (04/12/2026) |
| Fashion200K test (29.786 ảnh, giao thức dự án) | Text→Ảnh | Model thuần | B3 SigLIP gốc (zero-shot) | VI | 9853 | 0,0183 | 0,0611 | 0,0181 | `reports/hoan_thien/data/bench_fashion200k_B3.json` (04/12/2026) |
| Fashion200K test (29.786 ảnh, thay DeepFashion) | Ảnh→Ảnh | Model thuần | B3 SigLIP gốc (zero-shot) | — | 26741 | 0,7989 | 0,9212 | 0,6637 | `reports/hoan_thien/data/bench_fashion200k_B3.json` (04/12/2026) |
| Fashion200K test | Text→Ảnh / CIR | Hệ thống (`cfg_v5_11`, `cir_v1_08`) | Không áp dụng: thiếu nhãn thuộc tính | — | — | — | — | — | Thiếu nhãn giới tính & màu cấu trúc |
| FashionIQ val (14.975 ảnh tải được, bỏ tham chiếu) | CIR (tổng vector) | Model thuần | B0 SigLIP2 gốc (zero-shot) | EN | 5669 | — | 0,2777 | — | `reports/hoan_thien/data/bench_fashioniq_B0.json` (04/12/2026) |
| FashionIQ val (14.975 ảnh tải được, bỏ tham chiếu) | CIR (tổng vector) | Model thuần | B0 SigLIP2 gốc (zero-shot) | VI | 5669 | — | 0,2338 | — | `reports/hoan_thien/data/bench_fashioniq_B0.json` (04/12/2026) |
| FashionIQ val (14.975 ảnh tải được, bỏ tham chiếu) | CIR (tổng vector) | Model thuần | B1 SigLIP2 fine-tune | EN | 5669 | — | 0,0927 | — | `reports/hoan_thien/data/bench_fashioniq_B1.json` (04/12/2026) |
| FashionIQ val (14.975 ảnh tải được, bỏ tham chiếu) | CIR (tổng vector) | Model thuần | B1 SigLIP2 fine-tune | VI | 5669 | — | 0,0762 | — | `reports/hoan_thien/data/bench_fashioniq_B1.json` (04/12/2026) |
| FashionIQ val (14.975 ảnh tải được, bỏ tham chiếu) | CIR (tổng vector) | Model thuần | B2 SigLIP (vit-2) fine-tune | EN | 5669 | — | 0,0266 | — | `reports/hoan_thien/data/bench_fashioniq_B2.json` (04/12/2026) |
| FashionIQ val (14.975 ảnh tải được, bỏ tham chiếu) | CIR (tổng vector) | Model thuần | B2 SigLIP (vit-2) fine-tune | VI | 5669 | — | 0,0450 | — | `reports/hoan_thien/data/bench_fashioniq_B2.json` (04/12/2026) |
| FashionIQ val (14.975 ảnh tải được, bỏ tham chiếu) | CIR (tổng vector) | Model thuần | B3 SigLIP gốc (zero-shot) | EN | 5669 | — | 0,2603 | — | `reports/hoan_thien/data/bench_fashioniq_B3.json` (04/12/2026) |
| FashionIQ val (14.975 ảnh tải được, bỏ tham chiếu) | CIR (tổng vector) | Model thuần | B3 SigLIP gốc (zero-shot) | VI | 5669 | — | 0,1397 | — | `reports/hoan_thien/data/bench_fashioniq_B3.json` (04/12/2026) |
| FashionIQ val | CIR | Hệ thống (`cir_v1_08`) | Không áp dụng: thiếu nhãn thuộc tính | — | — | — | — | — | Chỉ có 3 loại lớn, không có giới/màu/tiêu đề |
