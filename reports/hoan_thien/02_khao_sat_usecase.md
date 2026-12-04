# 02 — Khảo sát: đối tượng, use case, chức năng cho bản hoàn chỉnh

Pha 2 · tạo 03/12/2026 · commit `98639e5` · tư liệu cho Chương 1 (agent chỉ lập bảng/gạch đầu dòng, không viết văn xuôi báo cáo).

## 1. Đối tượng sử dụng

| Nhóm | Vai trò | Nhu cầu chính | Kênh tiếp cận |
|---|---|---|---|
| **Người mua trên sàn TMĐT thời trang Việt Nam** (chính) | tìm và chọn sản phẩm | mô tả bằng lời tự nhiên tiếng Việt (gõ vội, không dấu), tìm theo ảnh chụp/ảnh mạng xã hội, "giống cái này nhưng màu khác" | ô tìm kiếm của sàn/app, nút camera |
| **Shop / người bán** (phụ) | đăng và quản lý sản phẩm | gợi ý sản phẩm tương tự trên trang sản phẩm, phát hiện tin đăng trùng ảnh, gắn thuộc tính (loại/màu/giới) tự động khi đăng | trang quản lý shop |
| **Nhà vận hành sàn / quản trị hệ thống** (phụ) | vận hành chỉ mục và mô hình | thêm sản phẩm mới mà không dựng lại toàn bộ, kiểm soát phiên bản mô hình–chỉ mục (Hash Guard), theo dõi độ trễ | trang quản trị, log |

## 2. Hạn chế của tìm kiếm từ khóa mà hệ thống nhắm tới

| Hạn chế của tìm kiếm từ khóa | Ví dụ | Cách hệ thống xử lý |
|---|---|---|
| Phụ thuộc chữ người bán viết trong tiêu đề | tiêu đề "Áo SM nam form rộng", người mua gõ "áo sơ mi nam" → không khớp chữ | so trong không gian vector chung ảnh–văn bản; ảnh mô tả sản phẩm, không cần trùng từ |
| Tiêu đề thiếu thuộc tính nhìn thấy được | tiêu đề không ghi màu, người mua gõ "váy hoa màu vàng" | màu/hoa văn lấy từ chính ảnh (vector ảnh + màu đo trên ảnh) và caption sinh từ ảnh |
| Gõ không dấu, sai dấu, từ đồng âm | "ao khoac nu mau be" | khôi phục dấu + parser tiếng Việt (cfg_v5_11) |
| Không diễn đạt được bằng lời | thấy cái túi trên mạng, không biết gọi là gì | tìm bằng ảnh (Ảnh→Ảnh, CIR Upload) |
| Không sửa được một thuộc tính trên sản phẩm đã thấy | "mẫu này nhưng màu đỏ" | CIR: ảnh tham chiếu + câu chỉnh sửa |
| Từ khóa nhiều nghĩa / tiêu đề nhồi từ khóa (SEO spam) | tiêu đề chứa "áo, váy, quần" cùng lúc | xếp hạng theo nội dung ảnh, luật loại sản phẩm theo taxonomy |
| Không phân biệt phủ định | "áo không phải màu đen" | parser bắt phủ định màu/giới (`neg_baseColour`, `neg_gender`) |

## 3. Bảng use case

Bảng 1.x — Use case theo luồng (ở đâu / việc gì / cho ai / như thế nào)

| # | Use case | Dùng ở đâu | Dùng vào việc gì | Cho ai | Dùng như thế nào (luồng chính) | Hiện trạng |
|---|---|---|---|---|---|---|
| UC1 | **Text→Ảnh** | ô tìm kiếm trang chủ / danh mục | tìm sản phẩm theo mô tả tự nhiên | người mua | gõ câu tiếng Việt (có/không dấu) → Enter → lưới Top-K ảnh kèm điểm tương đồng; bấm "Chi tiết" xem loại/màu/giới và điểm thành phần | Có (tab "Văn bản") |
| UC2 | **Ảnh→Ảnh** | nút camera / dán ảnh | tìm sản phẩm giống ảnh có sẵn | người mua | tải ảnh JPG/PNG/WebP ≤ 10 MB hoặc chọn ảnh mẫu → "Tìm kiếm" → Top-K giống về hình | Có (tab "Hình ảnh") |
| UC3 | **CIR Catalog** | trang sản phẩm ("tìm mẫu này nhưng…") | đổi một thuộc tính của sản phẩm đang xem | người mua | chọn/nhập mã sản phẩm + câu chỉnh sửa ("nhưng màu đỏ") → Top-K giữ kiểu dáng, đổi thuộc tính | Có (tab "Kết hợp (Catalog)", ghi "thử nghiệm") |
| UC4 | **CIR Upload** | nút camera + ô chỉnh sửa | như UC3 nhưng ảnh tham chiếu từ ngoài sàn | người mua | tải ảnh + câu chỉnh sửa → hệ thống đoán loại/màu/giới của ảnh, áp câu chỉnh sửa → Top-K; báo khi kho không có màu yêu cầu | Có (tab "Kết hợp (Tải lên)") |
| UC5 | Chi tiết sản phẩm + "tìm tương tự" | thẻ kết quả | xem thông tin và mở rộng tìm kiếm từ một kết quả | người mua | bấm thẻ → xem ảnh lớn, thuộc tính, thương hiệu → nút "Tìm tương tự" chạy Ảnh→Ảnh với sản phẩm đó | Thiếu một phần (có popover điểm + loại/màu/giới; không có ảnh lớn, thương hiệu, nút tìm tương tự) |
| UC6 | Lọc thuộc tính + phân trang | trên lưới kết quả | thu hẹp kết quả | người mua | chọn giới tính / loại / màu / thương hiệu → lưới cập nhật; "Trang sau" | Thiếu |
| UC7 | Gợi ý sản phẩm tương tự | trang sản phẩm của shop | tăng xem chéo | shop | dùng lại UC5 theo mã sản phẩm, lọc bỏ chính nó | Thiếu (có thể dựng từ UC2/UC5) |
| UC8 | Phát hiện sản phẩm trùng | lúc shop đăng sản phẩm | chặn đăng trùng, gộp tin | shop, nhà vận hành | ảnh mới → tìm láng giềng; cosine ≥ ngưỡng → cảnh báo "có thể trùng mã X" | Thiếu (chỉ có khử trùng pHash ngoại tuyến trong `src/crawl/clean_and_dedup.py`) |
| UC9 | Gắn thuộc tính tự động | lúc shop đăng sản phẩm | điền sẵn loại/màu/giới | shop | ảnh mới → dự đoán loại/màu/giới (đã có cho CIR Upload: `_predict_image_taxonomy`) → shop xác nhận | Thiếu giao diện (logic dự đoán đã có trong engine) |
| UC10 | Thêm sản phẩm mới vào chỉ mục | trang quản trị / script | đưa sản phẩm mới lên tìm kiếm không phải dựng lại toàn bộ | nhà vận hành | chọn thư mục ảnh + metadata → embed qua `SigLIPPreprocessor` → ghi chỉ mục **mới** (copy + add) kèm `manifest.json` mới (Hash Guard) | Thiếu |
| UC11 | Chọn gallery / cấu hình, xem trạng thái | thanh bên | demo, so baseline với cấu hình tốt nhất | nhà vận hành, người chấm | chọn gallery, chế độ "Tốt nhất"/"Gốc", Top-K; mở "Thông tin hệ thống" xem thiết bị, VRAM, hash, Hash Guard | Có |
| UC12 | Log độ trễ từng truy vấn | tệp log / trang quản trị | theo dõi p95 < 200 ms khi vận hành | nhà vận hành | mỗi truy vấn ghi 1 dòng (thời điểm, luồng, config_id, gallery, top_k, ms) → xem thống kê p50/p95 | Thiếu (UI chỉ hiện "trong x giây", không lưu) |
| UC13 | Cài đặt / chạy một lệnh | máy người chấm | chạy được app trên máy mới | người chấm, nhà vận hành | một script tạo môi trường, cài gói, kiểm tra checkpoint/index, mở app | Thiếu một phần (có `Chay_ung_dung.bat` để chạy; không có `requirements*.txt`, README chỉ ghi `pip install pywebview`) |

Hình 1.x — Sơ đồ use case. Tệp: `reports/hoan_thien/figures/uc_usecase.png`, nguồn `reports/hoan_thien/figures/src/usecase.mmd` (viền liền xanh = đã có, viền đứt cam = đề xuất).

![](figures/uc_usecase.png)

Hình 1.x — Sơ đồ luồng dữ liệu (ngoại tuyến dựng chỉ mục, trực tuyến xử lý truy vấn). Tệp: `reports/hoan_thien/figures/uc_dataflow.png`, nguồn `reports/hoan_thien/figures/src/dataflow.mmd`.

![](figures/uc_dataflow.png)

Cách sinh hình: `mmdc -i <nguồn>.mmd -o <ảnh>.png -s 2|3 -b white` (mermaid-cli 11, dùng Chrome có sẵn, cài tạm ngoài repo).

## 4. Gap analysis

Bằng chứng hiện trạng: đọc mã `app/` (main.py, tabs/, components/, engine_service.py) và chạy `pytest` toàn bộ bằng Python hệ thống: **254 passed, 4 failed, 2 skipped** (95,6 s).

Bảng 1.x — Chức năng cần có × hiện trạng (Có / Thiếu / Lỗi) và ưu tiên đề xuất

| # | Chức năng | Hiện trạng | Bằng chứng | Ưu tiên | Ghi chú phạm vi |
|---|---|---|---|---|---|
| G1 | 4 luồng tìm kiếm, Top-K kèm độ tương đồng | Có | `app/tabs/*.py` | — | giữ nguyên hành vi `cfg_v5_11`, `cir_v1_07/08` |
| G2 | Truy vấn không dấu | Có | `restore_diacritics_for_query_v3` trong `cfg_v5_11` | — | |
| G3 | **Trang chi tiết sản phẩm + nút "Tìm tương tự"** | Thiếu một phần | `product_card.py`: popover chỉ có điểm + loại/màu/giới | **P1** | thêm ảnh lớn, tên, thương hiệu (có ở 72.411/110.677 sản phẩm của kho demo), nút chạy Ảnh→Ảnh bằng vector đã lưu (không encode lại) |
| G4 | **Bộ lọc thuộc tính** (giới tính / loại / màu / thương hiệu) | Thiếu | không có widget lọc | **P1** | lọc sau xếp hạng trên tập ứng viên lớn hơn (vd. lấy 100 rồi lọc), ghi rõ là lọc giao diện, không đổi config_id |
| G5 | **Phân trang** | Thiếu | Top-K slider 1–20; engine cho tới `MAX_TOP_K = 100` | **P1** | trang 10 kết quả, tối đa 100 |
| G6 | **Thông báo lỗi thân thiện** | Có phần lớn, **1 lỗi** | Có: truy vấn rỗng, câu > 500 ký tự, ảnh hỏng/quá 10 MB, không có kết quả, Hash Guard lệch (có nút chuyển gallery). **Lỗi**: mã sản phẩm không có trong gallery ở CIR Catalog ném `ValueError` thường → hiện "Lỗi tìm kiếm: ValueError: …" (`engine_service.py` ~dòng 899) | **P1** | đổi sang `SearchInputError` + gợi ý; thêm thông báo khi câu không thuộc lĩnh vực thời trang |
| G7 | **Log độ trễ từng truy vấn** | Thiếu | thời gian chỉ hiện trên UI, không lưu | **P1** | ghi CSV/JSONL vào `%LOCALAPPDATA%\FashionSearch\logs\queries.jsonl` (không lưu nội dung ảnh; câu truy vấn có thể tắt) + script tổng hợp p50/p95/p99 |
| G8 | **Hướng dẫn cài/chạy một lệnh** | Thiếu một phần | không có `requirements*.txt`; `.venv_siglip2` không có pytest | **P1** | `requirements_siglip2.txt` (đóng băng từ `.venv_siglip2`) + `scripts/setup_env.ps1` + mục README |
| G9 | **Thêm sản phẩm mới vào chỉ mục không dựng lại toàn bộ** | Thiếu | `src/index/faiss_index.py` có `index.add` nhưng không có quy trình | **P1/P2** | script tạo thư mục index **mới** = index cũ + vector mới, `manifest.json` mới (parent manifest, checkpoint_hash, catalog_hash, n_vectors, commit, seed), parity check trước khi embed; không ghi đè index cũ |
| G10 | Test cũ gắn với vit-1 | **Lỗi** | 4 test hỏng ở `tests/test_phase3_parity.py`: trỏ `data/checkpoints_siglip-vit/best_model.pt` (đã không còn) | **P1** | sửa test đọc checkpoint/hash từ `config.yaml` (đúng Luật 4/6), không đổi nội dung kiểm tra |
| G11 | Gợi ý sản phẩm tương tự cho shop | Thiếu | | P2 | dùng lại G3 |
| G12 | Gắn thuộc tính tự động khi đăng | Thiếu giao diện | `_predict_image_taxonomy` đã có | P2 | tab/expander "Cho người bán" |
| G13 | Phát hiện sản phẩm trùng | Thiếu | | P2 | ngưỡng cosine chỉnh trên `crawl_v2_dev`, báo precision trên một mẫu gán tay; không dùng `crawl_v3` |
| G14 | Lịch sử truy vấn trong phiên, chip gợi ý động | Thiếu (chip cố định) | `text_to_image.py` | P3 | |
| G15 | Giao diện quản trị xem log độ trễ (biểu đồ) | Thiếu | | P3 | sau G7 |
| G16 | Đăng nhập / phân quyền shop–quản trị | Thiếu | | P3 | ngoài phạm vi đồ án, chỉ ghi hướng phát triển |

Ràng buộc chung khi cài (Pha 3): không đổi hành vi các `config_id` đã có số liệu; bộ lọc/phân trang là lớp giao diện trên kết quả, không tạo config mới; nếu cần logic xếp hạng mới thì thêm id mới. Index mới (G9) đặt ở thư mục riêng trong `index/`, có `manifest.json` riêng, Hash Guard giữ bật.

## 5. Đề xuất phạm vi cho Pha 3 (chờ duyệt)

- **P1 (làm trước):** G3 chi tiết + tìm tương tự · G4 bộ lọc · G5 phân trang · G6 sửa thông báo lỗi CIR + truy vấn ngoài lĩnh vực · G7 log độ trễ · G8 cài đặt một lệnh · G10 sửa 4 test hỏng.
- **P2 (nếu còn thời gian):** G9 thêm sản phẩm vào index mới · G11 gợi ý cho shop · G12 gắn thuộc tính tự động · G13 phát hiện trùng.
- **P3:** chỉ ghi vào hướng phát triển.

G9 được xếp ranh giới P1/P2 vì đề bài nêu trong danh sách tối thiểu nhưng tốn thời gian nhất (cần parity check và thử trên một index nhỏ). Đề xuất làm với gallery nhỏ (`test_gallery`) để chứng minh quy trình.
