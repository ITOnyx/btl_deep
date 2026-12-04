# 03 — Chức năng ứng dụng sau hoàn thiện (P1)

Pha 3 · 03/12/2026 · commit gốc `98639e5` (thay đổi chưa commit) · seed 42 · chạy bằng `.venv_siglip2` (SigLIP2, `2a67b15f…`).
Phạm vi đã duyệt: P1 = G3, G4, G5, G6, G7, G8, G10. G9 (thêm sản phẩm vào index) chuyển sang P2, **chưa làm**.

Ràng buộc đã giữ: không đổi hành vi của `config_id` nào (`cfg_v5_11`, `cir_v1_07/08`, `model_only`…); không thêm cấu hình xếp hạng; bộ lọc/phân trang chỉ là lớp giao diện trên danh sách engine trả về; Hash Guard giữ nguyên.

## 1. Chức năng đã cài

| # | Chức năng | Cách làm | Tệp |
|---|---|---|---|
| G3 | **Trang chi tiết + "Tìm tương tự"** | Nút "Xem chi tiết & tìm tương tự" trong ô "Chi tiết" của mỗi thẻ → hộp thoại: ảnh lớn, tên tiếng Việt, mã, tên gốc, thương hiệu, loại/màu/giới, nguồn; dưới là 10 sản phẩm tương tự theo cosine ảnh. Dùng vector ảnh **đã lưu** trong gallery (không encode lại, không cần GPU), bỏ chính sản phẩm đó. Có ở cả 4 luồng. | `app/engine_service.py` (`search_similar_by_item`, `item_details`), `app/components/results_view.py`, `app/components/product_card.py` |
| G4 | **Bộ lọc thuộc tính** | Ô "Bộ lọc" phía trên lưới: giới tính / loại / màu / thương hiệu, mỗi lựa chọn kèm số lượng. AND giữa các trường, OR trong một trường; giữ nguyên thứ tự xếp hạng. Lọc trên N kết quả đầu (N = "Số lượng kết quả"). Thương hiệu, tên gốc được gắn vào kết quả chỉ để hiển thị/lọc. | `results_view.py` (`filter_options`, `apply_filters`), `engine_service.py` (`DISPLAY_META_KEYS`) |
| G5 | **Phân trang** | "Số lượng kết quả" 1–100 (trước: 1–20, mặc định vẫn 10), 10 sản phẩm/trang, nút trang trước/sau; đổi kết quả hoặc bộ lọc thì về trang 1. | `results_view.py` (`paginate`), `app/components/sidebar.py` |
| G6 | **Thông báo lỗi thân thiện** | (a) Mã sản phẩm không có trong gallery (CIR Catalog): trước hiện "Lỗi tìm kiếm: ValueError: …", nay là cảnh báo kèm gợi ý; dùng `SearchInputError` (lớp con của `ValueError`, mã gọi cũ vẫn đúng). (b) Câu không chứa loại/nhóm thời trang nào parser nhận ra → khung gợi ý "thêm loại sản phẩm vào câu" (chỉ hiện gợi ý, kết quả không đổi; không hiện với baseline `model_only`). (c) Lỗi không lường trước: câu thông báo ngắn, chi tiết kỹ thuật để trong ô thu gọn. Các thông báo đã có giữ nguyên: truy vấn rỗng, câu > 500 ký tự, ảnh hỏng/> 10 MB, không có kết quả, Hash Guard lệch. | `engine_service.py`, `app/tabs/text_to_image.py` (`_out_of_domain`), `app/components/errors.py` |
| G7 | **Log độ trễ từng truy vấn** | Mỗi truy vấn (4 luồng + "tìm tương tự") ghi 1 dòng JSONL: thời điểm, luồng, config_id, gallery, top_k, số kết quả, ms, ok/lỗi; câu truy vấn chỉ ghi khi bật công tắc ở thanh bên (mặc định bật); ảnh tải lên không bao giờ ghi. Mặc định `%LOCALAPPDATA%\FashionSearch\logs\queries.jsonl`, đổi bằng `FASHIONSEARCH_QUERY_LOG`. Lỗi ghi log không làm hỏng truy vấn. Tổng hợp p50/p95/p99 theo luồng: `scripts/summarize_query_log.py`. | `app/query_log.py`, `scripts/summarize_query_log.py`, 4 tab, `sidebar.py` |
| G8 | **Cài đặt / chạy một lệnh** | `powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -Run`: tạo `.venv_siglip2` nếu thiếu, cài torch 2.6.0 cu124 + `requirements_siglip2.txt` (đóng băng từ `.venv_siglip2`), kiểm tra SHA-256 checkpoint, Hash Guard của gallery mặc định, cache base model, rồi mở app. `-CheckOnly` chỉ kiểm tra. README có mục 0 mới. | `scripts/setup_env.ps1`, `requirements_siglip2.txt`, `README_run.md` |
| G10 | **Sửa 4 test hỏng** | `tests/test_phase3_parity.py` đọc checkpoint/hash/max_length/kích thước ảnh từ `config.yaml` thay cho đường dẫn vit-1 đã mất; parity so với `index/test_gallery` (manifest khớp hash); tự bỏ qua (có lý do) khi transformers < 4.49. Nội dung kiểm tra giữ nguyên (Hash Guard đúng/sai, shape tiền xử lý, parity cosine ≥ 0,999). | `tests/test_phase3_parity.py` |

Kết quả `-CheckOnly` trên máy (03/12/2026): torch 2.6.0+cu124, CUDA RTX 2050, transformers 5.25.0; checkpoint khớp `2a67b15f4f0d…`; `index/reference_plus_crawl_v4_s100k_gallery` Hash Guard khớp; base model có trong cache.

## 2. Kiểm thử

| Môi trường | Lệnh | Kết quả |
|---|---|---|
| `.venv_siglip2` (transformers 5.25, đã cài thêm pytest 9.2.0) | `.venv_siglip2\Scripts\python -m pytest` | **271 passed, 2 skipped** (189,7 s) |
| Python hệ thống (transformers 4.46) | `python -m pytest tests/test_hoan_thien_app.py tests/test_phase3_parity.py` | 16 passed, 2 skipped (2 test parity cần SigLIP2 → bỏ qua có lý do) |

- Trước Pha 3: 254 passed, **4 failed**, 2 skipped (Python hệ thống).
- 2 test bị skip trên `.venv_siglip2` là chỉ mục nghiên cứu Pha 5c dựng bằng checkpoint cũ (`test_build_test_text_index_v5.py:70`, `test_phase5c_v5.py:75`), không liên quan phần mới.
- Test mới `tests/test_hoan_thien_app.py` (13 test, không nạp mô hình): phân trang (trang cuối, kẹp ngoài phạm vi, danh sách rỗng, page_size sai); bộ lọc (đếm, bỏ giá trị thiếu/'N/A', AND/OR, giữ thứ tự); log (ghi JSONL, công tắc không lưu câu, bỏ dòng hỏng, p50/p95, không ném lỗi khi không ghi được); `search_similar_by_item` (bỏ chính nó, thứ tự cosine, input sai); `item_details`; lỗi mã CIR là `SearchInputError` thân thiện; gợi ý câu ngoài lĩnh vực.
- Parity (Luật 4) chạy thật trên `.venv_siglip2`: 5 ảnh của `index/test_gallery`, cosine ≥ 0,999 — đạt (nằm trong 271 passed).

## 3. Ảnh chụp màn hình

Chụp bằng `scripts/screenshot_app.mjs` (puppeteer + Chrome, app chạy cổng 8511, gallery demo mặc định, cấu hình "Tốt nhất" `cfg_v5_11`/`cir_v1_08`). Gallery demo chứa ảnh train nên ảnh chỉ minh họa chức năng, **không** dùng làm số liệu.

| Hình | Tệp | Nội dung |
|---|---|---|
| Hình 2.x | `figures/app_t2i.png` | Text→Ảnh, câu không dấu "ao so mi nam mau xanh" |
| Hình 2.x | `figures/app_filter.png` | Bộ lọc mở, lọc màu "Xanh dương (10)" |
| Hình 2.x | `figures/app_pagination.png` | 58 kết quả, trang 2/6 |
| Hình 2.x | `figures/app_detail_similar.png` | Hộp thoại chi tiết + sản phẩm tương tự |
| Hình 2.x | `figures/app_out_of_domain.png` | Gợi ý khi câu không thuộc lĩnh vực thời trang |
| Hình 2.x | `figures/app_i2i.png` | Ảnh→Ảnh với ảnh mẫu |
| Hình 2.x | `figures/app_cir_catalog.png` | CIR Catalog (áo sơ mi 15970 "nhưng màu đỏ") |
| Hình 2.x | `figures/app_error_cir_id.png` | Thông báo thân thiện khi mã sản phẩm không có |
| Hình 2.x | `figures/app_cir_upload.png` | CIR Upload với ảnh mẫu |
| Hình 2.x | `figures/app_sidebar.png` | Thanh bên: gallery, cấu hình, số lượng kết quả, công tắc log |

Log của phiên chụp ghi riêng vào `reports/hoan_thien/data/query_log_demo.jsonl` (không ghi vào log thật của người dùng), tổng hợp ở `query_log_demo_summary.json`. **Chỉ minh họa chức năng log**: 11 truy vấn trên gallery demo, lẫn truy vấn đầu tiên lúc mô hình vừa nạp, không warmup — không phải số đo độ trễ (phép đo chuẩn ở Pha 4).

## 4. Chưa làm / giới hạn

- G9 (thêm sản phẩm vào index mới) và các mục P2 khác: chưa làm.
- Bộ lọc chỉ lọc trên N ≤ 100 kết quả đầu, không lọc toàn kho; ghi rõ trên giao diện.
- Thương hiệu chỉ có ở một phần sản phẩm (kho demo: 72.411 / 110.677); sản phẩm thiếu thì hiện "Không xác định" và không xuất hiện khi lọc theo thương hiệu.
- Khi tăng "Số lượng kết quả", engine được gọi với top_k lớn hơn (cùng config_id); với cấu hình 3 tầng, tập ứng viên có thể mở rộng nên thứ tự đầu danh sách có thể khác chút so với top_k = 10. Số liệu đánh giá luôn dùng top_k cố định trong script, không qua giao diện.
- Streamlit 1.65 báo `use_container_width` sắp bỏ (sau 31/12/2025, vẫn chạy); mã cũ và mới đều dùng tham số này — chưa đổi.
- Nhãn ô tải ảnh của Streamlit ghi "200MB per file" trong khi engine giới hạn 10 MB (ảnh lớn hơn bị từ chối kèm thông báo) — có từ trước, chưa sửa.

## 5. Tệp thay đổi trong Pha 3

- Mới: `app/components/results_view.py`, `app/query_log.py`, `scripts/summarize_query_log.py`, `scripts/setup_env.ps1`, `scripts/screenshot_app.mjs`, `requirements_siglip2.txt`, `tests/test_hoan_thien_app.py`, `reports/hoan_thien/03_chuc_nang_app.md`, `reports/hoan_thien/figures/app_*.png`, `reports/hoan_thien/data/query_log_demo*.json*`.
- Sửa: `app/engine_service.py`, `app/components/product_card.py`, `app/components/sidebar.py`, `app/components/errors.py`, `app/tabs/text_to_image.py`, `app/tabs/image_to_image.py`, `app/tabs/cir_catalog.py`, `app/tabs/cir_upload.py`, `tests/test_phase3_parity.py`, `README_run.md`.
- Môi trường: cài thêm `pytest 9.2.0` vào `.venv_siglip2`.
