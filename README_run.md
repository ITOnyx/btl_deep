# Hướng dẫn Chạy Ứng dụng Streamlit (Pha 6)

> *Ghi chú:* Đây là tài liệu hướng dẫn nhanh cho phần khởi chạy ứng dụng (Pha 6). Tài liệu đầy đủ toàn diện của toàn bộ dự án sẽ được tổng hợp ở Pha 7 theo đề cương.

---

## 0. Cài đặt và kiểm tra bằng một lệnh

```powershell
# Tại thư mục gốc repo (cần Python 3.12 và checkpoint đã chép vào data/checkpoints_siglip2/):
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -Run
```

- Tạo `.venv_siglip2` nếu chưa có, cài torch 2.6.0 CUDA 12.4 + `requirements_siglip2.txt` (đóng băng 03/12/2026).
- Kiểm tra: SHA-256 checkpoint khớp `config.yaml`, gallery mặc định có `manifest.json` khớp hash (Hash Guard), base model đã có trong cache HuggingFace. Thiếu gì thì in `[THIẾU]`/`[LỖI]` và dừng.
- `-CheckOnly`: chỉ kiểm tra, không cài. Bỏ `-Run`: cài/kiểm tra xong không mở app.
- Chạy test trong cùng môi trường SigLIP2: `.venv_siglip2\Scripts\python -m pytest`.

- `-Lan`: kiểm tra rồi mở app cho máy khác cùng mạng (điện thoại cùng Wi-Fi) tại `http://<IPv4 LAN>:8501`.
  Mọi máy trong mạng đều mở được (không có đăng nhập), chỉ dùng ở mạng tin cậy; tường lửa Windows có thể hỏi quyền lần đầu.

### Giao diện người dùng (Pha 3b, 04/12/2026)

- **Trang chính** (`/` hay `/tim-kiem`, `app/user_app.py`) dành cho người mua: một ô tìm kiếm + nút "📷 Tìm bằng ảnh",
  8 ô danh mục, "Tìm gần đây" (5 mục, chỉ trong phiên), lưới 20 thẻ + "Xem thêm", chip lọc, hộp chi tiết,
  "Tìm mẫu tương tự", "Mẫu này nhưng…". Không có thanh bên, điểm số, mã sản phẩm hay tên gallery.
  Router (`app/search_router.py`) chọn luồng theo đầu vào và luôn dùng cấu hình mặc định (`cfg_v5_11`, `cir_v1_08`).
- **Chế độ kỹ thuật** (`/ky-thuat`): thanh bên cũ, 4 tab cũ, bảng độ trễ, thông tin hệ thống. Liên kết chỉ hiện
  khi mở trang chính với `?dev=1` (vd. `http://127.0.0.1:8501/?dev=1`). Trang này ẩn chứ không được bảo vệ.
- Log của trang chính không lưu câu tìm và ảnh. Công tắc lưu câu chỉ có ở trang kỹ thuật (mặc định tắt).
- Ô danh mục: `scripts/build_category_tiles.py` → `app/assets/category_tiles.json`; tên hiển thị:
  `scripts/build_display_meta.py` → `index/display_meta/<gallery>.json`. Đổi gallery mặc định thì chạy lại cả hai
  (lệch hash `id_map` thì app ẩn ô danh mục / dùng tên cũ).

### Chức năng giao diện thêm ngày 03/12/2026 (nay nằm trong chế độ kỹ thuật)

- **Bộ lọc** (giới tính / loại / màu / thương hiệu) và **phân trang** 10 sản phẩm/trang trên kết quả của cả 4 luồng. Lọc trên N kết quả đầu (N = "Số lượng kết quả", 1–100); không đổi thứ hạng hay cấu hình.
- **Xem chi tiết & tìm tương tự**: nút trong ô "Chi tiết" của mỗi thẻ → hộp thoại ảnh lớn, tên gốc, thương hiệu, thuộc tính, và 10 sản phẩm tương tự theo cosine ảnh (`AppSearchService.search_similar_by_item`, dùng vector đã lưu, không encode lại).
- **Log độ trễ từng truy vấn**: `%LOCALAPPDATA%\FashionSearch\logs\queries.jsonl` (đổi bằng biến `FASHIONSEARCH_QUERY_LOG`). Tổng hợp: `python scripts/summarize_query_log.py`. Công tắc ở thanh bên để không lưu nội dung câu; ảnh tải lên không bao giờ được lưu. Đây là độ trễ sử dụng thật, không thay phép đo chuẩn (warmup 20, đo riêng 4 luồng).

## 1. Lệnh Khởi chạy Nhanh

> **Mô hình hiện dùng: SigLIP2** (`google/siglip2-so400m-patch16-256`, checkpoint `data/checkpoints_siglip2/best_model.pt`, từ 02/12/2026).
> SigLIP2 cần `transformers` >= 4.49 nên app chạy bằng môi trường riêng **`.venv_siglip2`** (Python hệ thống giữ transformers 4.46 cho vit-2).
> `Chay_ung_dung.bat` và shortcut (tạo lại bằng `scripts/create_desktop_shortcut.ps1`) tự dùng `.venv_siglip2` nếu có.
> Index 5 gallery của app đã dựng lại bằng SigLIP2 (`scripts/rebuild_indexes_for_checkpoint.py --backup-tag vit2`); bản vit-2 ở `index/_backup_vit2/`.
> Quay về vit-2: chép `config.yaml.bak_vit2` đè `config.yaml`, chép các gallery trong `index/_backup_vit2/` về `index/`, chạy bằng Python hệ thống.
> Các gallery đánh giá khác (crawl_v2*, crawl_v3, val, merged_test…) vẫn là vector vit-2 -> Hash Guard sẽ từ chối nạp chúng với config SigLIP2.


Khởi chạy ứng dụng Streamlit cục bộ tại máy chủ nội bộ:

```bash
# Đứng tại thư mục gốc của dự án:
.venv_siglip2\Scripts\python -m streamlit run app/main.py --server.port 8501 --server.address 127.0.0.1
```

Mở trình duyệt: `http://127.0.0.1:8501`

### Chạy như app Windows (cửa sổ riêng, không cần trình duyệt)

Cần thêm `pywebview` (đã thử với 5.4) và Microsoft Edge WebView2 Runtime (có sẵn trên Windows 10/11):

```powershell
pip install pywebview==5.4
# Tạo shortcut "Tra cứu thời trang" trên Desktop và Start Menu (chạy một lần):
powershell -ExecutionPolicy Bypass -File scripts\create_desktop_shortcut.ps1
```

- Bấm đúp shortcut để mở app. Server Streamlit chạy ẩn trên một cổng trống của `127.0.0.1`
  và tự tắt khi đóng cửa sổ. Mỗi lúc chỉ chạy được một phiên.
- Không có shortcut, hoặc cần xem lỗi trong console: chạy `Chay_ung_dung.bat` ở thư mục gốc.
- Log nằm ở `%LOCALAPPDATA%\FashionSearch\logs\` (`desktop.log` của trình khởi chạy, `streamlit.log` của server).
- Đổi icon: sửa `scripts/make_app_icon.py`, chạy lại nó, rồi chạy lại script tạo shortcut.

---

## 2. Các Luồng Nghiệp vụ Chính

1. **Luồng 1 (Text → Ảnh):** Hỗ trợ truy vấn tự nhiên tiếng Việt có dấu và không dấu (ví dụ: `áo sơ mi nam màu xanh`, `ao so mi nam mau xanh`, `váy hoa nữ`, `giay the thao nam`).
2. **Luồng 2 (Ảnh → Ảnh):** Tải ảnh trực tiếp lên bộ nhớ RAM để tìm sản phẩm tương đồng; hỗ trợ kiểm tra Sanity Check tự truy xuất (Self-Retrieval) đạt Rank 1 với Cosine ≈ 1.0000.
3. **Luồng 3 (CIR Catalog):** Hòa trộn vector sản phẩm catalog có sẵn với câu chỉnh sửa văn bản (Modifier).
4. **Luồng 4 (CIR Upload):** Hòa trộn ảnh người dùng tải lên với câu chỉnh sửa văn bản.

---

## 3. Cấu hình Mặc định & Lựa chọn Thanh bên

- **Gallery mặc định:** `reference_gallery` ($N=38,646$, `DEFAULT_GALLERY` trong `app/main.py`) để demo; kết quả trên gallery này là *ƯỚC LƯỢNG LẠC QUAN* do chứa ảnh tập train. Lựa chọn phụ `test_gallery` ($N=1,290$ sản phẩm test split chuẩn) là gallery dùng để đánh giá. Hai gallery dùng chung một bản mô hình trong bộ nhớ, nên đổi gallery không nạp thêm mô hình.
- *Số crawl_v2 ghi trong ngoặc ở các dòng dưới là lần chạy đóng băng với checkpoint vit-1 (`reports/crawl_v2_eval/report.md`). Số với checkpoint vit-2 đang dùng nằm ở `reports/crawl_v2_eval/vit2_sau_sua2/summary.json`.*
- **Thanh bên chỉ dùng cấu hình tốt nhất** (`cfg_v5_11` cho Text → Ảnh, `cir_v1_07` cho CIR), không còn menu chọn cấu hình. Các cấu hình dưới đây vẫn có trong `app/engine_service.py` để script đánh giá truyền `config_id` tường minh.
- **Cấu hình Text → Ảnh** (mặc định `cfg_v5_11`, khai báo ở `DEFAULT_T2I_CONFIG` trong `app/engine_service.py`):
  - `cfg_v5_11` (**Mặc định — tốt nhất**): cfg_v5_10 + (1) khôi phục dấu trước khi encode, (2) parser v3 (`src/serve/parser_v3.py`: từ vựng bổ sung, khớp lại trên chuỗi bỏ dấu, khớp mờ sai 1 ký tự, "ví cầm tay" → Clutches), (3) bổ sung 30 ứng viên cùng loại theo cosine khi truy vấn nêu rõ loại, (4) trọng số giới tính ×3 khi truy vấn nêu nam/nữ. Trên bộ ngoài miền `crawl_v2` (10,057 ảnh thương hiệu Việt, truy vấn đóng băng — `reports/crawl_v2_eval/report.md`): R@10 **0.844** so với 0.676 của `cfg_v5_09` (ΔR@10 +0.168 [+0.124, +0.220]); tên sản phẩm thật 0.740 so với 0.580; câu không dấu 0.900 so với 0.500. Với checkpoint vit-2: crawl_v2 R@10 0.872 (so với 0.644 của `cfg_v5_09`); `held-out v2` (chạy một lần sau khi đã chọn cấu hình, `reports/best_config_eval/summary.json`) R@10 0.9868, mAP 0.9188.
  - `cfg_v5_10`: Phân loại 3 tầng + chặn lệch lĩnh vực (crawl_v2: R@10 0.720).
  - `cfg_v5_09` (Chính thức Pha 5c, số liệu `held-out v2`): $\gamma=1.0$, tier_soft bonus (crawl_v2: R@10 0.676).
  - `cfg_v5_01` (An toàn): $\gamma=1.5$ (trên crawl_v2 cho kết quả trùng `cfg_v5_09`).
  - `model_only` (Tham chiếu): cosine thuần SigLIP (crawl_v2: R@10 0.512).
- **Cấu hình CIR** (mặc định `cir_v1_07`, khai báo ở `DEFAULT_CIR_CONFIG`):
  - `cir_v1_07` (**Mặc định — tốt nhất**): dùng vector ảnh tham chiếu (bỏ qua combiner chưa huấn luyện hiệu quả) + giữ loại/màu/giới tính gốc, đổi theo modifier (giới tính tường minh ×5), loại ảnh gốc khỏi kết quả, parser v3. crawl_v2: R@10 **0.717** ở lần chạy đóng băng (0.950 sau khi sửa lỗi 'giống vậy' → 'váy', không còn là số chưa thấy) so với 0.358 của `cir_v1_05`. Với checkpoint vit-2: crawl_v2 R@10 0.950; `cir_eval_test` R@10 0.9833, mAP 0.9825. Ground truth CIR dựa trên thuộc tính nên có tính vòng tròn (lợi cho cấu hình ràng buộc thuộc tính).
  - `cir_v1_06`: Phân loại 3 tầng + giữ lĩnh vực/loại ảnh tham chiếu (crawl_v2: R@10 0.425).
  - `cir_v1_05` (Chính thức Pha 5c, số liệu `cir_eval_test`): bộ nối + C3 Attribute Bonus (crawl_v2: R@10 0.358).
  - `cir_v1_01` (Tham chiếu): bộ nối thuần tiếng Anh (crawl_v2: R@10 0.158).
- **Số liệu chính thức** trong báo cáo Pha 7 vẫn là `cfg_v5_09` / `cir_v1_05` (đo một lần trên tập đóng băng). Các script đánh giá truyền `config_id` tường minh nên không bị ảnh hưởng bởi mặc định mới.
- **Bảo mật Hash Guard (Luật 6):** Tự động đối chiếu SHA-256 của checkpoint trong `config.yaml` (`5ceac018...`, checkpoint vit-ver2 ở `data/checkpoints_siglip-vit-2`; bản cũ `e2f82fee...` còn trong `config.yaml.bak_vit1`, chỉ mục cũ ở `index/_backup_vit1`) với `manifest.json`. Lệch sẽ từ chối nạp và hiển thị thông báo lỗi.
