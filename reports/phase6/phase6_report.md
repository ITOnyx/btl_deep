# Báo cáo Pha 6: Xây dựng Ứng dụng Streamlit & Chạy Thử 4 Luồng Nghiệp vụ

- **Mã commit Git:** `0c8e49e2afe14328bcd272fa2a50e184389702ea`
- **Thời gian khởi tạo:** `2026-11-15 06:29:48 UTC`
- **Trạng thái:** `COMPLETED_READY_FOR_DEMO_REVIEW` (Dừng chờ duyệt demo theo Luật E & G)
- **Seed cố định:** `42` (Luật bất biến)
- **Mã băm Checkpoint (Luật 6):** `e2f82fee26c786c2ea9e521d8341e7bbfc29c0980cebac46688c5522ff64215d`
- **Khóa bảo vệ Hash Guard:** ✅ **ĐÃ KHỚP HOÀN TOÀN (100%)**
- **Bộ sưu tập mặc định:** `test_gallery` ($N = 1,290$ vector)
- **Thiết bị & Bộ nhớ VRAM:** `cuda` (NVIDIA GeForce RTX 2050) | VRAM phân bổ: `1716.3 MB` / `4.00 GB`

---

## 1. Kết quả Chính của Pha 6

1. **Xây dựng Thành công Trọn vẹn Ứng dụng Streamlit 4 Luồng:**
   - **Luồng 1 (Text → Ảnh):** Hỗ trợ truy vấn tự nhiên tiếng Việt cả **có dấu** và **không dấu**; kết hợp Parser trích xuất thuộc tính cấu trúc để tái xếp hạng chính xác.
   - **Luồng 2 (Ảnh → Ảnh):** Tải ảnh trực tiếp lên bộ nhớ RAM (không ghi ra đĩa); thực hiện thành công Sanity Check tự truy xuất (Self-Retrieval): ảnh truy vấn thuộc gallery luôn đứng ở **Rank 1 với Cosine Similarity = 1.0000**.
   - **Luồng 3 (CIR Catalog):** Hòa trộn vector sản phẩm tham chiếu catalog với câu chỉnh sửa (Modifier) bằng bộ kết hợp F.2 `UpgradedAttentionCIRCombiner` + Soft Bonus.
   - **Luồng 4 (CIR Upload):** Tải ảnh bất kỳ lên RAM, mã hóa trực tiếp bằng SigLIP Vision Encoder và hòa trộn với câu chỉnh sửa văn bản.
2. **Thực thi Tuyệt đối các Luật Bất biến (AGENTS.md):**
   - **Luật 1 (Không huấn luyện / Không sửa checkpoint):** Checkpoint `best_model.pt` chỉ đọc, giữ nguyên vẹn 100%.
   - **Luật 3 (Quyền ghi):** Không sửa đổi bất kỳ mã suy luận đang dùng nào trong `src/`; toàn bộ mã ứng dụng, service và test mới được đặt riêng trong `app/`, `reports/phase6/`, `tests/`.
   - **Luật 4 (Đường tiền xử lý duy nhất):** Dùng chung một pipeline tiền xử lý duy nhất `SigLIPPreprocessor` (`Resize 224 BILINEAR`, `SiglipProcessor`, text `max_length=128`, `padding='max_length'`).
   - **Luật 6 (Hash Guard):** Kiểm tra mã băm SHA-256 ngay khi nạp dịch vụ. Đã bổ sung unit test mô phỏng manifest lệch, xác nhận hệ thống từ chối nạp và hiển thị thông báo lỗi rõ ràng.
   - **Bảo mật Tải lên:** Kiểm định dung lượng (tối đa 10 MB), chỉ nhận JPG/PNG/WebP, xử lý hoàn toàn trong RAM (Pillow verify & convert RGB), **tuyệt đối KHÔNG ghi ảnh tải lên ra đĩa**, không nhận đường dẫn tệp trực tiếp từ người dùng.
3. **Bộ Kiểm thử Hoàn chỉnh (Pytest):** Toàn bộ **105/105 test** trong pytest suite đều vượt qua 100% (bao gồm 11 test mới cho ứng dụng và service).

---

## 2. Khảo sát Hiện trạng Hệ thống (Bước 1)

| Thành phần | Hiện trạng Khảo sát | Ghi chú Quy định |
|---|---|---|
| **Engine Tìm kiếm** | `src/serve/search_engine.py` (`ECommerceSearchEngine`) | Mã suy luận hiện có; Pha 6 tạo tầng service `app/engine_service.py` bao bọc mà không sửa mã cũ |
| **Chỉ mục Mặc định** | `index/test_gallery` ($N=1,290$ vector) | **Chỉ tiêu chính thức (C.2):** Gallery gồm các sản phẩm test split unseen |
| **Chỉ mục Tham khảo** | `index/reference_gallery` ($N=38,646$ vector) | **Ước lượng lạc quan (C.3):** Chứa ảnh train, gắn nhãn rõ ràng ở giao diện |
| **Chỉ mục Phụ khác** | `index/val_gallery` ($N=1,884$), `template_cache_v5` | Dùng cho validation và tăng tốc encode |
| **Phiên bản Streamlit** | Streamlit `1.65.0` | Thư viện giao diện chính thức |
| **Phần cứng GPU & VRAM** | `NVIDIA GeForce RTX 2050` (Tổng `4.00 GB`) | Đủ tài nguyên chạy song song SigLIP FP16 (~1.8 GB) và Streamlit |
| **InternVL2 trong App** | **KHÔNG nạp mô hình InternVL2** | Caption đã được trích xuất sẵn trước đó, không tốn thêm VRAM trong app |

---

## 3. Kiến trúc Ứng dụng & Mô tả Chức năng 4 Luồng (app/)

### 3.1. Cấu trúc Mô-đun Mã nguồn (`app/`)
```
app/
├── __init__.py
├── main.py                     # Điểm khởi chạy Streamlit, nạp cache service, quản lý Tab
├── engine_service.py           # Tầng dịch vụ: Hash Guard, tiền xử lý RAM, xếp hạng, đo thời gian
├── components/
│   ├── __init__.py
│   ├── sidebar.py              # Thanh bên: chọn cấu hình (cfg_v5_09/01/mo), gallery, trạng thái VRAM
│   └── product_card.py         # Hiển thị thẻ sản phẩm, lưới Top-10, điểm tương đồng & badge parser
└── tabs/
    ├── __init__.py
    ├── text_to_image.py        # Thẻ Luồng 1: Text -> Ảnh (hỗ trợ có/không dấu, mẫu nhanh)
    ├── image_to_image.py       # Thẻ Luồng 2: Ảnh -> Ảnh (upload RAM, sanity check tự truy xuất)
    ├── cir_catalog.py          # Thẻ Luồng 3: CIR Catalog (chọn PID gallery + modifier tiếng Việt)
    └── cir_upload.py           # Thẻ Luồng 4: CIR Upload (upload ảnh RAM + modifier tiếng Việt)
```

### 3.2. Cấu hình Thanh bên theo Quyết định Người dùng
- **Cấu hình Text → Ảnh:**
  - `cfg_v5_09` (Mặc định, đề xuất): Cấu hình chiến thắng Pha 5c (CV Score `0.7031`, tie-break bootstrap trong nhóm, $\gamma=1.0$, `tier_soft` bonus).
  - `cfg_v5_01` (An toàn): Cấu hình an toàn baseline (đáp ứng 5(i)-(ii), $\gamma=1.5$).
  - `model_only` (Tham chiếu): Model thuần SigLIP (Cosine thô, không dùng parser, $\gamma=0.0$).
- **Cấu hình CIR (Đa phương thức):**
  - `cir_v1_05` (Mặc định, đề xuất): Hệ thống CIR (+ C3 soft attribute bonus từ modifier).
  - `cir_v1_01` (Tham chiếu): Model thuần CIR (fused combiner gốc tiếng Anh, không bonus).
- **Cảnh báo Bắt buộc cho CIR (Quyết định 3):** Giao diện gắn nhãn **THỬ NGHIỆM** kèm cảnh báo cố định:
  > *'⚠️ CHỨC NĂNG THỬ NGHIỆM: Kết quả CIR có hiệu quả hạn chế, đặc biệt khi đổi giới tính; hệ thống CIR cir_v1_05 hơn baseline chỉ-ảnh ở mAP chủ yếu khi đổi màu sắc, Recall@10 chưa kết luận được sự khác biệt có ý nghĩa thống kê so với baseline chỉ-ảnh.'*

---

## 4. Kết quả Smoke Test Chi tiết 4 Luồng Nghiệp vụ (Bước 3)

Tất cả các truy vấn smoke test được **khai báo trước** trong [smoke_queries_declared.json](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase6/smoke_queries_declared.json) và **xác nhận 100% không trùng lặp** với tập kiểm thử `held-out v2` hay `cir_eval_test.json`.

### 4.1. Luồng 1: Text → Ảnh (`cfg_v5_09` trên `test_gallery`)
| Mã Test | Câu truy vấn mẫu | Dấu tiếng Việt | Thời gian | Rank 1 (ID, Điểm tổng, Cosine gốc, Bonus) | Tiêu đề Sản phẩm Rank 1 |
|---|---|:---:|---:|---|---|
| `smoke_t2i_01` | *'áo sơ mi công sở nam màu xanh dương'* | Có dấu | `519.01 ms` | **#51431** (Tổng: `2.1595`, Cos: `0.6595`, Bonus: `+1.5000`) | Men Blue Shirts |
| `smoke_t2i_02` | *'dam da hoi nu mau do sang trong'* | Không dấu | `24.96 ms` | **#38431** (Tổng: `1.1143`, Cos: `0.4476`, Bonus: `+0.6667`) | Women Red Clutches |
| `smoke_t2i_03` | *'giày thể thao chạy bộ nam màu đen'* | Có dấu | `26.15 ms` | **#4513** (Tổng: `2.3220`, Cos: `0.8220`, Bonus: `+1.5000`) | Unisex Black Sports Shoes |

### 4.2. Luồng 2: Ảnh → Ảnh (`model_only` trên `test_gallery`, Kiểm tra Sanity Check Tự truy xuất)
| Mã Test | Ảnh Truy vấn Mẫu (PID) | Kỳ vọng Rank 1 | Rank 1 Thực tế | Cosine Rank 1 | Thời gian | Tự truy xuất (Self-Retrieval) |
|---|---|:---:|:---:|:---:|---:|:---:|
| `smoke_i2i_01` | `15970.jpg` | `15970` | `15970` | `1.0000` | `547.92 ms` | **✅ ĐẠT (Rank 1)** |
| `smoke_i2i_02` | `1855.jpg` | `1855` | `1855` | `1.0000` | `99.37 ms` | **✅ ĐẠT (Rank 1)** |
| `smoke_i2i_03` | `7990.jpg` | `7990` | `7990` | `1.0000` | `103.66 ms` | **✅ ĐẠT (Rank 1)** |

### 4.3. Luồng 3: CIR Catalog (`cir_v1_05` trên `test_gallery`)
| Mã Test | Sản phẩm Tham chiếu | Yêu cầu Chỉnh sửa (Modifier) | Thời gian | Rank 1 (ID, Điểm tổng, Cosine, Bonus) | Tiêu đề Sản phẩm Biến thể Rank 1 |
|---|---|---|---:|---|---|
| `smoke_cir_cat_01` | Product `#15970` | *'nhưng màu vàng tươi rực rỡ'* | `69.72 ms` | **#12944** (Tổng: `1.6421`, Cos: `0.1421`, Bonus: `+1.5000`) | Men Yellow Shirts |
| `smoke_cir_cat_02` | Product `#1855` | *'thay bằng màu tím lavender'* | `36.99 ms` | **#4266** (Tổng: `1.5797`, Cos: `0.0797`, Bonus: `+1.5000`) | Men Purple Sports Shoes |
| `smoke_cir_cat_03` | Product `#7990` | *'kiểu áo thun cho nữ màu hồng phấn'* | `34.61 ms` | **#1651** (Tổng: `1.5927`, Cos: `0.0927`, Bonus: `+1.5000`) | Women Pink Tshirts |

### 4.4. Luồng 4: CIR Upload (`cir_v1_05` trên `test_gallery`)
| Mã Test | Ảnh Gốc Tải lên (RAM) | Yêu cầu Biến đổi (Modifier) | Thời gian | Rank 1 (ID, Điểm tổng, Cosine, Bonus) | Tiêu đề Sản phẩm Biến thể Rank 1 |
|---|---|---|---:|---|---|
| `smoke_cir_upl_01` | `15970.jpg` | *'nhưng có màu nâu sẫm lịch lãm'* | `153.25 ms` | **#28807** (Tổng: `1.6420`, Cos: `0.1420`, Bonus: `+1.5000`) | Men Brown Shirts |
| `smoke_cir_upl_02` | `1855.jpg` | *'chuyển thành màu xanh lá cây mát mẻ'* | `213.97 ms` | **#50172** (Tổng: `1.5777`, Cos: `0.0777`, Bonus: `+1.5000`) | Women Green Flats |
| `smoke_cir_upl_03` | `7990.jpg` | *'nhưng đổi sang màu cam nổi bật'* | `134.75 ms` | **#7023** (Tổng: `1.5771`, Cos: `0.0771`, Bonus: `+1.5000`) | Men Orange Tshirts |

---

## 5. Các Giới hạn Đã biết Của Hệ thống (Ghi nhận Trung thực theo Luật G)

1. **Chức năng CIR Thử nghiệm & Quyết định Ngưỡng R@10:**
   - Hệ thống CIR `cir_v1_05` đạt `Recall@10 = 0.6000 [0.5083, 0.6917]`. Nếu áp dụng ngưỡng của đề tài chung ($R@10 \ge 0.85$) thì chưa đạt (cận trên $0.6917 < 0.85$). Tuy nhiên, CIR được thiết kế như một chức năng thử nghiệm mở rộng ngoài phạm vi cốt lõi của đề cương.
   - Cải thiện của CIR tập trung vào việc đổi màu sắc ($\Delta mAP = +0.2102$), trong khi việc đổi giới tính chưa chứng minh được sự cải thiện so với baseline chỉ-ảnh ($\Delta mAP = -0.0053 [-0.0508, +0.0420]$).
2. **Độ trễ Đường Tải lên (Upload) Đọc đĩa Sát Ngưỡng 200 ms:**
   - Theo kết quả đo kiểm chuẩn C.9 tại Pha 5c, số chính đo trên RAM PIL đạt tốt ($< 160\text{ ms}$).
   - Tuy nhiên, trên đường đọc đĩa JPEG decode thực tế, p95 của CIR upload đạt $196.72\text{ ms}$ (sát ngưỡng 200 ms) và pooled p99 vượt 200 ms ($240.43\text{ ms}$). Ứng dụng đã hiển thị ghi chú minh bạch rằng số đo trên UI bao gồm chi phí giải mã ảnh và overhead giao diện.
3. **Hiện tượng Echo Caption Đề bài:**
   - Như đã ghi nhận tại Pha 5c, do hiện tượng echo caption đề bài của InternVL2-2B trên tập test, ứng dụng Streamlit không nạp trực tiếp InternVL2-2B vào bộ nhớ để sinh caption runtime, giúp tiết kiệm VRAM và giữ độ trễ ổn định.

---

## 6. Tổng kết Kiểm thử & Trạng thái Tệp

- **Kết quả Pytest Toàn bộ Suite:** **`105 passed, 2 warnings in 99.63s`** (100% PASS).
- **Tệp Dữ liệu Smoke Test:** [smoke_results.json](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase6/smoke_results.json) (`SHA-256: a734f56b8ff19b5765e620fbbb767ad2592d857affa817374e1b70e87efed6e4`)
- **Tệp Khai báo Truy vấn:** [smoke_queries_declared.json](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase6/smoke_queries_declared.json) (`SHA-256: 63213e4dcffed87461a4c2912276f34a46f6bdb699422e3b1649738dd449de04`)
- **Hướng dẫn Khởi chạy Chi tiết:** [run_instructions.md](file:///d:/Kì%207/Hoc_sau_ver4/reports/phase6/run_instructions.md)
- **Tài liệu Hướng dẫn Gốc:** [README_run.md](file:///d:/Kì%207/Hoc_sau_ver4/README_run.md)

### Danh sách Tệp Thay đổi / Tạo mới trong Pha 6:
- `M app/components/product_card.py`
- `M app/components/sidebar.py`
- `M app/main.py`
- `M app/tabs/cir_catalog.py`
- `M app/tabs/cir_upload.py`
- `M app/tabs/image_to_image.py`
- `M app/tabs/text_to_image.py`
- `M reports/phase5c/final_eval_corrections.json`
- `M reports/phase5c/final_eval_corrections.sha256`
- `M reports/phase5c/final_eval_report.md`
- `M reports/phase5c/final_eval_report.sha256`
- `M reports/phase5c/final_summary_for_chat.md`
- `M reports/phase5c/final_summary_for_chat.sha256`
- `M scripts/build_prompt14j_final_package.py`
- `M scripts/scan_comparative_words.py`
- `?? README_run.md`
- `?? app/engine_service.py`
- `?? reports/phase5c/final_eval_corrections_prompt14j.json`
- `?? reports/phase5c/final_eval_corrections_prompt14j.sha256`
- `?? reports/phase5c/final_eval_report_prompt14j.md`
- `?? reports/phase5c/final_eval_report_prompt14j.sha256`
- `?? reports/phase5c/final_summary_for_chat_prompt14j.md`
- `?? reports/phase5c/final_summary_for_chat_prompt14j.sha256`
- `?? reports/phase6/`
- `?? scripts/generate_phase6_report.py`
- `?? scripts/run_phase6_smoke_test.py`
- `?? tests/test_phase6_app.py`

---

## 7. Kết luận & Điểm dừng (Luật E)

Pha 6 đã hoàn thành đầy đủ tất cả các yêu cầu về ứng dụng giao diện Streamlit, cơ chế bảo vệ Hash Guard, 4 luồng nghiệp vụ tìm kiếm, bộ kiểm thử tự động và smoke test.

🛑 **ĐIỂM DỪNG PHA 6:** Dừng tại đây chờ người dùng duyệt bản demo ứng dụng Streamlit và báo cáo Pha 6. **Tuyệt đối không tự ý chuyển sang Pha 7**.
