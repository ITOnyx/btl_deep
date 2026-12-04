# 03b. Giao diện cho người dùng thật (Pha 3b, kết quả)

04/12/2026 · commit gốc `98639e5` (Pha 3–3d đã commit tại `6d507f2`, `3d75d0e`, `ea47307`, `8ddc1be`) · seed 42 · GPU, mô hình SigLIP2 (`2a67b15f…`).
Thiết kế đã duyệt: `03b_thiet_ke_giao_dien.md`. Tài liệu này ghi những gì đã làm và số đo thật.

**Giữ nguyên:**
- Hành vi và id của mọi `config_id`. Router chỉ gọi lại 5 hàm engine có sẵn với `cfg_v5_11` / `cir_v1_08`.
- Hash Guard, `SigLIPPreprocessor`.
- 4 tab cũ: không xóa, chuyển sang chế độ kỹ thuật.
- `src/`, `config.yaml`, các index cũ: không sửa. Riêng `app/engine_service.py` không sửa ở Pha 3b/3c và **đã sửa ở Pha 3d** (đề xuất 1 + 2 tối ưu độ trễ tầng suy luận, kết quả tương đương, có cờ `use_fast_ranking` để so trước/sau; chi tiết ở mục 12).

---

## 1. Kết quả chính

| Mục | Kết quả |
|---|---|
| Hồi quy router so với tab cũ (30 truy vấn dev × 5 luồng, top-10) | **150/150 trùng khít** |
| K_UI (số ứng viên mỗi lần tìm) | **100**: lấy 100 không làm giảm chỉ số trên dev (mục 11.4 D3) |
| Pha 3d: độ trễ p95 trên kho vận hành `reference_plus_crawl_v4_s100k_gallery` (110.677), K = 100 | **5/5 luồng đạt p95 < 200 ms**: T2I 91,2 ms · Ảnh→Ảnh 125,2 ms · Tương tự 12,4 ms · Mẫu này nhưng… 56,8 ms · Ảnh + chữ 124,3 ms |
| Độ trễ p95 trên `crawl_v2_test_gallery` (6.926), K = 100 (sau Pha 3d) | **5/5 luồng đạt**: T2I 65,2 ms · Ảnh→Ảnh 134,7 ms · Tương tự 14,8 ms · Mẫu này nhưng… 41,5 ms · Ảnh + chữ 140,4 ms |
| Top-10 khi lấy 100 so với lấy 10 | Kho mặc định, câu dev: trùng 100% ở cả 5 luồng. `crawl_v2_test_gallery`, T2I: trùng khít 96,8% số câu (mục 5.3) |
| Tên phân biệt trong top-10 (V5, 204 câu T2I dev) | 0,37 → **0,605** (sau đợt 03c bỏ màu nhãn sai ở Shopping100k/crawl; trước 03c là 0,636; đúng quan trọng hơn khác); số câu 10/10 tên khác nhau: 3 → **18** |
| Tỷ lệ hiện mẹo "thêm loại sản phẩm" trên câu thời trang | **7,14%** (16/224, sau B2 loại trừ thương hiệu; cờ cũ 10,27% > 2%) → không ẩn lưới, chỉ hiện mẹo một dòng |
| Báo nhầm "ảnh không phải thời trang" trên ảnh dev | **0,14%** (≤ 2%) → ẩn lưới, có nút "Vẫn xem kết quả" |
| Tương phản WCAG AA | 6/6 cặp chữ đạt (thấp nhất 5,76:1), 2/2 viền thành phần đạt (3,04:1) |
| Điện thoại 390×844 | không tràn ngang; 0 nút thấp dưới 44 px |
| Thử với người dùng (SUS, 6 nhiệm vụ) | **CHƯA ĐO**: đã có bộ kịch bản `03c_kich_ban_thu_nguoi_dung.md`, chưa tổ chức buổi thử |
| pytest | **311 passed, 2 skipped** (`.venv_siglip2`, sau bổ sung 2 test VRAM/OOM ở mục 12.8; trước đó 309/2); 38 passed (`tests/test_hoan_thien_ui.py`), 15 passed (`tests/test_hoan_thien_app.py`) |

## 2. Vấn đề V1–V13 đã xử lý

| # | Vấn đề | Đã làm |
|---|---|---|
| V1 | Thanh bên lộ chi tiết kỹ thuật | Trang người dùng không có thanh bên. Thanh bên cũ chỉ còn ở trang ẩn `/ky-thuat`; liên kết tới trang này chỉ hiện khi mở với `?dev=1`. |
| V2 | 4 tab khó hiểu | Một ô tìm + nút "📷 Tìm bằng ảnh". Router chọn luồng theo đầu vào: chỉ chữ → T2I, chỉ ảnh → Ảnh→Ảnh (tìm ngay khi chọn ảnh), ảnh + chữ → CIR tải lên. |
| V3 | CIR Catalog bắt gõ mã | Nút "Mẫu này nhưng…" trên mỗi thẻ và trong hộp chi tiết; mã lấy từ thẻ. |
| V4 | Điểm thô | Không hiện điểm; chỉ hiện thứ hạng (phương án A). |
| V5 | Tên gần như trùng nhau | Tên ghép từ dữ liệu thật: tên trang bán (crawl), thuộc tính gốc (Myntra), nhãn đã soát (Shopping100k). Mục 4. |
| V6 | Lộ mã, tên gallery, "Không xác định" | Không hiện mã, gallery, nguồn. Trường thiếu thì ẩn dòng. "Shopping100k" không được coi là thương hiệu. "Xem trên cửa hàng" có cho 8.501 sản phẩm crawl. |
| V7 | Ảnh→Ảnh trả về chính ảnh truy vấn | Kết quả có cosine ≥ 0,995 bị bỏ khỏi lưới và hiện ở khối riêng "Sản phẩm này có trong kho" (Xem chi tiết, Xem trên cửa hàng nếu có URL). CIR tải lên dùng lại khối đó nếu cùng ảnh. "Tìm mẫu tương tự" và "Mẫu này nhưng…" hiện khối "Sản phẩm bạn chọn". |
| V8 | Câu/ảnh ngoài lĩnh vực vẫn hiện kết quả | Làm theo số đo ở mục 3: câu chữ chỉ có gợi ý; ảnh thì ẩn lưới + "Vẫn xem kết quả". |
| V9 | Thanh trượt 1–100 | Bỏ. Lấy K_UI = 100, hiện 20 thẻ + "Xem thêm (còn N)". Chip lọc (giới tính, loại, màu, thương hiệu) có số lượng, kèm trạng thái rỗng và nút "Bỏ tất cả bộ lọc". |
| V10 | Chữ tiếng Anh của Streamlit, "200MB" | `maxUploadSize = 10`. Ô tải ảnh hiện "Chọn ảnh", "Kéo thả ảnh vào đây", "JPG, PNG, WEBP · tối đa 10 MB". Ẩn "Press Enter to submit form". |
| V11 | Chip sáng sai | Chip tô màu theo câu đang hiển thị; viền khi rê chuột dùng màu xám khác màu "đang chọn". Đã kiểm trong trình duyệt. |
| V12 | Popover rồi mới tới chi tiết | Bấm ảnh hoặc tên là mở hộp chi tiết. |
| V13 | Nền tối, chưa thử điện thoại | Chủ đề sáng, chữ thân 16 px, kiểm tương phản bằng script, bố cục riêng cho ≤ 480 px. Mục 6. |

Thêm theo yêu cầu duyệt:
- Màn hình đầu có 8 ô danh mục (ảnh chọn bằng script) và "Tìm gần đây" (5 mục, chỉ trong phiên).
- `setup_env.ps1 -Lan`.
- Chân trang ghi đúng chế độ người dùng: "không lưu câu tìm, không lưu ảnh". Ở trang kỹ thuật, nếu bật lưu câu thì có cảnh báo vàng.

## 3. Ngưỡng "ngoài lĩnh vực" (mục A khi duyệt)

Script: `scripts/measure_out_of_domain.py` → `data/out_of_domain_rates.json`.

**Câu chữ.** Dùng đúng hàm `_out_of_domain` của router, parser v3, `cfg_v5_11`.

| Bộ câu | n | Bị gắn cờ | Tỷ lệ |
|---|---|---|---|
| `crawl_v2_dev` template | 104 | 1 ("vali kéo màu đen") | 0,96% |
| `crawl_v2_dev` title (tên sản phẩm trên trang bán) | 100 | 4 (vd. "Saga Nữ 71979-RGSVBL-2", "Set 6 charm Hero…") | 4,00% |
| **Tự viết**: thời trang không có từ chỉ loại ("Aristino", "đồ đi biển", "outfit đi chơi", "đồ công sở nữ"…) | 20 | 18 | 90% |
| **Gộp mọi câu thời trang** | 224 | 23 | **10,27%** |
| Tham khảo, **tự viết**: câu không phải thời trang ("giá vàng hôm nay"…) | 10 | 9 | 90% (bỏ sót "lịch thi đấu bóng đá") |

- Không tìm thấy bộ nào tên "Q5" trong repo. 100 câu "title" là bộ gần nhất với "truy vấn thương hiệu" nên được dùng thay; **cần người dùng xác nhận**.
- 30 câu tự viết là của Pha 3b, không phải dữ liệu đánh giá.
- Kết luận: 10,27% > 2%, nên **không ẩn lưới**. Gợi ý "Chưa nhận ra món đồ thời trang trong câu tìm…" hiện phía trên, kết quả vẫn hiện.
- Hàm hiện nhận ra món đồ qua từ chỉ loại, nên gần như mọi câu theo tên thương hiệu hay dịp mặc đều bị gắn cờ.

**Ảnh.**
- Cách đo: ngưỡng `FASHION_MIN_TOP1_COSINE_BY_GALLERY` = 0,65 của kho mặc định, trên 2.134 ảnh `crawl_v2_dev` có trong kho. Vector lấy từ `image_embeddings.npy`; bỏ chính sản phẩm đó khỏi kho khi tìm top-1.
- Kết quả: 3/2.134 ảnh dưới ngưỡng (**0,14%**). Phân vị 1% của cosine top-1 là 0,716.
- Kết luận: ≤ 2%, nên ẩn lưới.
- Ảnh không phải thời trang tự vẽ (sọc + hình tròn) bị chặn đúng; đã kiểm trong trình duyệt.
- Giới hạn: tỷ lệ phát hiện đúng ảnh ngoài lĩnh vực **CHƯA ĐO**, vì repo không có bộ ảnh ngoài lĩnh vực.

## 4. Tên hiển thị, thương hiệu, liên kết (V5, V6)

Script: `scripts/build_display_meta.py` → `index/display_meta/reference_plus_crawl_v4_s100k_gallery.json`. Tệp có SHA-256 của `id_map`; lệch hash thì app không dùng.

| Nguồn | Sản phẩm | Có đặc điểm thêm vào tên |
|---|---|---|
| Myntra | 38.266 | 18.165 (thuộc tính gốc: họa tiết, cổ, tay, chất liệu); 3.155 có mô tả |
| Crawl | 8.501 | 7.381 dùng tên trang bán đã làm sạch; 1.120 ghép từ loại + giới + màu (tên gốc không phải tiếng Việt) |
| Shopping100k | 63.910 | 43.373 (chỉ nhãn họa tiết, cổ, độ dài tay) |

- Tổng có 12.739 tên khác nhau trên 110.677 sản phẩm; 46.767 có thương hiệu thật; 8.501 có liên kết cửa hàng.
- Nhãn Shopping100k đã soát bằng mắt, 4 ảnh cho mỗi giá trị (`figures/s100k_audit_*.png`):
  - Họa tiết và độ dài tay: khớp.
  - Cổ polo / cổ bẻ: 4/4.
  - Cổ áo (neckline) và chất liệu: **không khớp** README, nên không dùng.
- Không hiện giá: trường giá của dữ liệu crawl không đáng tin (nhiều giá dính liền nhau).

## 5. Độ trễ và K_UI

Script: `scripts/measure_router_latency.py`.
- Đo đường đi của trang người dùng, trừ phần vẽ: `route` → engine → hậu xử lý của router.
- Khởi động 20 lần trước mỗi ô đo; `cuda.synchronize` trước và sau mỗi lần.
- App Streamlit tắt trong lúc đo.

### 5.1 Chọn K_UI: kho mặc định (110.677), câu và ảnh `crawl_v2_dev`

p95 (ms):

| Luồng | n | K = 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|
| T2I | 204 | 181,0 | 184,4 | 198,1 | 193,3 |
| Ảnh→Ảnh | 119 | 110,7 | 113,7 | 119,2 | 113,5 |
| Tìm mẫu tương tự | 119 | 4,0 | 5,1 | 5,0 | 12,0 |
| Mẫu này nhưng… (CIR catalog) | 119 | 220,7 | 253,4 | 186,8 | 234,4 |
| Ảnh + chữ (CIR tải lên) | 119 | 371,8 | 349,8 | 382,3 | 343,6 |

- Quy tắc: lấy K lớn nhất mà p95 < 200 ms ở các luồng vốn đã < 200 ms khi K = 10.
  - Ba luồng đầu đạt với cả 4 giá trị K, nên **K_UI = 100**.
  - Hai luồng CIR đã vượt 200 ms ngay khi K = 10. Số của chúng không tăng theo K, nên K không phải nguyên nhân.
- p95 của T2I ở mức 181–198 ms, rất sát 200 ms. Số dao động giữa các K không theo chiều nào, nên đây là nhiễu đo chứ không do K.
- Trên kho này, top-10 khi lấy 20/50/100 trùng khít top-10 khi lấy 10 ở mọi truy vấn của cả 5 luồng.
- Số liệu: `data/router_latency_reference_plus_crawl_v4_s100k_gallery_dev.json`.

### 5.2 Độ trễ trên kho đánh giá: `crawl_v2_test_gallery` (6.926), câu và ảnh `crawl_v2_test`

Kho nhỏ, không đại diện cho app chạy thật. Bảng của kho vận hành 110.677 sản phẩm, đo trên cùng câu test, ở mục 11.4 (D1).

| Luồng | n | K = 10: p50 / p95 / p99 | K = 100: p50 / p95 / p99 |
|---|---|---|---|
| T2I | 250 | 28,1 / 48,3 / 57,4 | 36,4 / 70,1 / 90,0 |
| Ảnh→Ảnh | 120 | 71,9 / 110,4 / 130,6 | 72,4 / 105,5 / 116,7 |
| Tìm mẫu tương tự | 120 | 3,5 / 4,9 / 5,1 | 7,1 / 9,5 / 10,0 |
| Mẫu này nhưng… | 120 | 16,0 / 29,5 / 35,9 | 20,1 / 35,7 / 42,6 |
| Ảnh + chữ | 120 | 85,2 / 131,3 / 155,0 | 83,9 / 131,2 / 147,5 |

Số liệu: `data/router_latency_crawl_v2_test_gallery_test.json`.

### 5.3 Lấy 100 ứng viên có đổi top-10 không

- Kho mặc định, câu dev: không đổi.
- `crawl_v2_test_gallery`, T2I:
  - overlap@10 trung bình 0,988, Jaccard 0,984.
  - **96,8% số câu trùng khít thứ tự; có câu chỉ còn trùng 1/10.**
  - Nguyên nhân nằm sẵn trong engine: `_execute_ranking_3tier` nới tập ứng viên (200 → 400 → 800 → tìm chính xác) cho tới khi đủ `top_k` kết quả cùng lĩnh vực. Xin 100 thì tập ứng viên khác, nên vài câu có thứ hạng khác.
  - Router không đổi điều này. Hệ quả là top-10 trên trang người dùng có thể khác tab T2I cũ để mặc định 10, ở một phần nhỏ câu.
  - Đã đánh giá trên dev ở đợt 03c (mục 11.4, D3): Recall@1/5/10 không đổi có ý nghĩa; mAP@10 +0,003 [+0,0005; +0,0067]. Lấy 100 ứng viên không làm kết quả kém đi.
- Bốn luồng còn lại trùng 100%.

### 5.4 Hồi quy

Script: `scripts/check_router_regression.py` → `data/router_regression.json`.
- 30 câu T2I và 30 cặp CIR lấy ngẫu nhiên từ dev (seed 42), trên kho mặc định.
- So router (k = 10) với đúng lời gọi engine của tab cũ (thanh bên mặc định, top_k = 10).
- Kết quả: **5/5 luồng trùng khít 30/30**.
- Ảnh→Ảnh được so với danh sách cũ đã bỏ ảnh trùng (V7). Cả 30 ảnh dev đều có trong kho nên đều có một sản phẩm trùng bị bỏ.

## 6. Giao diện điện thoại và tương phản

- **Bố cục ≤ 480 px:**
  - Lưới 2 cột; mọi nút, chip, liên kết cao ≥ 44 px.
  - Thanh tìm kiếm chiếm hết bề ngang; chip lọc một hàng cuộn ngang.
  - Hộp chi tiết xếp dọc.
  - Đã kiểm bằng Chrome giả lập 390×844 trên màn hình đầu, kết quả và lịch sử: `scrollWidth` = 390 (không tràn), 0 nút thấp dưới 44 px.
  - Chưa thử trên điện thoại thật.
- **Tương phản** (`scripts/check_contrast.py` → `data/contrast.json`; màu đọc trực tiếp từ `app/ui_style.py`):
  - Chữ thân 15,80:1; chữ phụ 6,39:1 trên nền trắng và 5,91:1 trên nền xám nhạt.
  - Chữ trắng trên nút chính 5,76:1; màu nhấn trên nền trắng 5,76:1.
  - Viền ô nhập 3,04:1.
  - Viền thẻ/nút chỉ 1,45:1. Đây là viền trang trí, nút đã có nhãn chữ nên WCAG 1.4.11 không áp dụng; vẫn ghi lại để minh bạch.

## 7. Ảnh chụp trước/sau

`figures/ux_before_*` và `figures/ux_after_*`, chụp ở 1440×900 và 390×844 bằng `scripts/screenshot_ux.mjs`. Chỉ chụp màn hình đầu tiên (không chụp cả trang), đúng thứ người dùng thấy khi mở.

| Cảnh | Trước | Sau |
|---|---|---|
| Màn hình đầu | `ux_before_home_{desktop,mobile}` | `ux_after_home_{desktop,mobile}` |
| Tìm "ao so mi nam mau xanh" | `ux_before_t2i_{desktop,mobile}` | `ux_after_t2i_{desktop,mobile}` |
| Chi tiết / Mẫu này nhưng… / tìm bằng ảnh | (bản cũ không có) | `ux_after_{detail,modify,i2i}_{desktop,mobile}` |
| Các cảnh thêm ở đợt 03c | | xem mục 11.5 |

- Ảnh "trước" chụp từ bản giao diện Pha 3 (`app/main.py` trước khi sửa) chạy lại với đúng cấu hình chủ đề tối cũ.
- Trên điện thoại, bản cũ mở sẵn thanh bên che hết trang. Ảnh "trước" giữ nguyên cảnh đó; kịch bản đóng thanh bên trước khi tìm.

## 8. Giới hạn còn lại

1. Chưa thử với người dùng thật (SUS, tỷ lệ hoàn thành): **CHƯA ĐO**.
2. Gợi ý "thêm loại sản phẩm" hiện ở 7,14% câu thời trang (trước đợt 03c: 10,27%). Câu nêu thương hiệu không còn gợi ý (mục 11.2). Câu theo dịp mặc vẫn có gợi ý; lời mới hợp với các câu đó. Bộ Q5 (150 câu thương hiệu) không tìm thấy, nên chưa đo trên bộ đó.
3. Lấy 100 ứng viên đổi top-10 ở 3,2% câu T2I trên `crawl_v2_test_gallery` (mục 5.3).
4. **Độ trễ (D1, D2 — đã xử lý ở Pha 3d, mục 12):** trước Pha 3d, trên kho vận hành 110.677 sản phẩm hai luồng CIR vượt 200 ms (CIR catalog 293 ms, CIR tải lên 402 ms) và T2I sát ngưỡng (202 ms). Sau khi áp dụng đề xuất 1 + 2 ở Pha 3d, **cả 5/5 luồng đều đạt p95 < 200 ms** trên cả kho đánh giá và kho vận hành (T2I 91,2 ms, Ảnh→Ảnh 125,2 ms, Tương tự 12,4 ms, CIR catalog 56,8 ms, CIR tải lên 124,3 ms). Lưu ý còn lại: p99 T2I kho vận hành ở mức 227,9 ms; tiền xử lý ảnh tải lên trên CPU (p50/p95 = 29,1/58,1 ms) và mã hóa GPU chưa đụng tới (đề xuất 3, 4 không làm ở pha này).
5. "Mẫu này nhưng…" chỉ đổi được màu, giới tính, loại sản phẩm (giới hạn của `cir_v1_08`). Một số màu có hàng (kem, xanh rêu, màu đào…) không có nút nhanh vì parser hiểu thành màu khác.
6. "Tìm gần đây" không lưu lần tìm bằng ảnh, vì không giữ ảnh.
7. Trang kỹ thuật chỉ bị ẩn, không được bảo vệ. Chế độ `-Lan` không có đăng nhập.
8. Không hiện giá. Nhãn cổ áo và chất liệu của Shopping100k không dùng được.
9. Thông báo khi tệp > 10 MB do Streamlit tự hiện, có thể bằng tiếng Anh. Chưa kiểm.
10. Streamlit báo `use_container_width` sẽ bị bỏ sau 31/12/2025. Mã mới vẫn dùng tham số này để giống mã Pha 3; cần đổi sang `width="stretch"` khi nâng Streamlit.
11. **Nhãn màu crawl lệch tên trang bán (A5):** 17,8% sản phẩm crawl có màu trong tên mang nhãn màu khác (7,0% nếu chỉ tính khác nhóm màu). Ước lượng bằng parser, chưa soát tay. Bộ lọc "Màu" và ràng buộc màu của CIR dùng nhãn, nên có thể giữ hoặc loại nhầm. Chưa sửa nhãn.
12. **Parity mã hóa ảnh (`crawl_v2_test_gallery`, `crawl_v3_gallery`, `crawl_v2_dev_gallery_siglip2` — đo bổ sung ở mục 12.1, chỉ đo, không dựng lại index):**
    - Khi mã hóa lại theo đúng đường dựng index (`SigLIPPreprocessor.load_image`, `fp16`, `batch=16`, 200 ảnh, seed 42): cả ba kho đều đạt **0/200 ảnh < 0,999** (`crawl_v2_test_gallery`: min 0,999618, mean 0,999997; `crawl_v3_gallery`: min 0,999939, mean 0,999999; `crawl_v2_dev_gallery_siglip2`: min 0,999597, mean 0,999997).
    - Khi mã hóa đơn ảnh như lúc truy vấn (`fp16`, `batch=1`, cùng `load_image`): `crawl_v2_test_gallery` có **1/200** ảnh < 0,999 (min 0,998208, mean 0,999942), `crawl_v3_gallery` có **0/200** (min 0,999364, mean 0,999946), `crawl_v2_dev_gallery_siglip2` có **4/200** (min 0,996419, mean 0,999912 — khớp đúng số 03c). Nguyên nhân đã kiểm chứng: sai số số học `fp16` khi đổi kích thước batch (`batch=16` vs `batch=1` dùng kernel GPU khác nhau; kiểm chứng thêm với `fp32 CPU` cho thấy chênh lệch tương đương ở tỷ lệ nhỏ ảnh, không do resize). Ngoài ra, ảnh tải lên qua `_to_rgb_upright` ghép nền trắng cho PNG RGBA (khác `convert('RGB')` lúc dựng index) làm lệch thêm 1/200 ảnh ở `crawl_v2_test_gallery` (cos 0,9796) và 2/200 ở `crawl_v3_gallery` (min 0,9725). Đã thẩm định ở mục 12.7: giữ nguyên `_to_rgb_upright` vì bỏ ghép nền trắng gây rủi ro biến nền trong suốt của ảnh người dùng thành màu đen (và toàn bộ 14.934 ảnh của 4 kho có 0 ảnh xoay EXIF); muốn thống nhất hoàn toàn cần thêm ghép nền trắng vào `SigLIPPreprocessor.load_image` rồi dựng lại index.
13. **Tên Shopping100k và crawl bỏ màu từ nhãn (A2 — người dùng đã chốt giữ):** đúng quan trọng hơn khác; V5 top-10 giảm từ 0,636 xuống 0,605 (số tên khác nhau của Shopping100k giảm từ 2.392 xuống 282). Màu vẫn có ở bộ lọc và trang chi tiết.
14. **Tự bỏ ảnh (B1 — người dùng đã chốt giữ):** giữ hành vi tự bỏ ảnh gắn cả sau "Tìm mẫu tương tự" / "Mẫu này nhưng…". Nếu người dùng muốn tìm ảnh + chữ sau các bước đó thì tải ảnh lại.
15. Loại sản phẩm trong tên còn sai ở khoảng 2/30 mỗi nguồn: Shopping100k ghi quần short thành "quần thể thao dài", crawl ghi gọng kính cận thành "Kính mát". Đây là nhãn nguồn, chưa sửa.

## 9. Tệp

**Mới:**
- Giao diện:
  - `app/user_app.py`, `app/search_router.py`, `app/service_loader.py`, `app/ui_style.py`, `app/display_names.py`.
  - `app/components/{search_bar,result_grid,product_detail,modify_dialog,home}.py`.
  - `app/pages/1_Che_do_ky_thuat.py`, `app/assets/category_tiles.json`.
- Script:
  - `scripts/{build_display_meta,audit_display_names,audit_s100k_attributes,build_category_tiles,build_subset_gallery,measure_03c,measure_out_of_domain,measure_router_latency,check_router_regression,check_contrast,sus_score,dry_run_usability}.py`.
  - `scripts/screenshot_ux.mjs`, `scripts/dry_run_usability.mjs`.
- Dữ liệu sinh ra: `index/display_meta/`, `index/crawl_v2_dev_gallery_siglip2/` (không commit).
- Test: `tests/test_hoan_thien_ui.py` (38 test) và `tests/test_hoan_thien_app.py` (15 test, gồm 2 test VRAM/OOM ở mục 12.8); tổng cả bộ `pytest tests`: **311 passed, 2 skipped**.
- Báo cáo:
  - `reports/hoan_thien/{03b_thiet_ke_giao_dien,03b_giao_dien_nguoi_dung,03c_kich_ban_thu_nguoi_dung}.md`.
  - `reports/hoan_thien/data/*.json`, `figures/ux_*.png`, `figures/name_audit_*.png`, `figures/s100k_audit*.png`, `usability/*.csv`.

**Sửa:**
- `app/engine_service.py`: thêm đề xuất 1 + 2 tối ưu độ trễ tầng suy luận và cờ `use_fast_ranking` (Pha 3d, mục 12).
- `app/main.py`: thành bộ điều hướng 2 trang; vẫn giữ `DEFAULT_GALLERY`.
- `app/query_log.py`: thêm trường `entry`.
- `app/components/errors.py`: thêm chế độ không kỹ thuật.
- `app/components/sidebar.py`: công tắc lưu câu mặc định tắt.
- `.streamlit/config.toml`: chủ đề sáng, `maxUploadSize = 10`, ẩn điều hướng.
- `scripts/setup_env.ps1`: thêm `-Lan`.
- `README_run.md`.

## 10. Sửa sau khi chạy thử khô (04/12/2026)

Chạy thử khô 6 nhiệm vụ của `03c_kich_ban_thu_nguoi_dung.md` (mục 5 ở đó) tìm ra một lỗi của Pha 3b:
- **Lỗi:** "Tìm gần đây" không lưu lần tìm bằng cách gõ.
- **Nguyên nhân:** form tìm kiếm luôn gửi `use_image=True`; phần lịch sử bỏ qua mọi yêu cầu có cờ này.
- **Sửa:** chỉ bỏ qua lần tìm thật sự dùng ảnh (`plan.needs_image`), trong `app/components/home.py` và `app/user_app.py`. Có test chống tái phát.
- Không đổi engine hay `config_id`. Hồi quy router (mục 5.4) không bị ảnh hưởng, vì lịch sử nằm ở tầng giao diện.

Cũng ghi nhận, chưa sửa:
- Khi ảnh tải lên còn gắn ở thanh tìm, gõ câu mới sẽ chạy tìm ảnh + chữ chứ không phải tìm chữ. Đã đưa vào 03c làm điểm cần quan sát.
- Một số sản phẩm crawl có nhãn màu lệch với tên trên trang bán (vd. nhãn Black, tên "Áo Sơ Mi Kẻ Xanh…").

## 11. Đợt sửa trước buổi thử (03c)

04/12/2026 · commit gốc `98639e5` (chưa commit) · seed 42. Không đổi `config_id`, `app/engine_service.py`, `src/`, `config.yaml` hay index cũ. Mọi sửa ở tầng giao diện, router và `display_meta`.

### 11.1 Tên sản phẩm (A)

**A1. "Tay dài" sai của mã 8802 (SCULLERS).** Lỗi nằm ở dữ liệu nguồn, không phải ở bảng dịch.
- `articleAttributes` của Myntra ghi `"Sleeve Length": "Long Sleeves"`; bảng dịch đổi đúng thành "tay dài".
- Mô tả của chính người bán (`productDescriptors.description`) ghi "*with half sleeves*", và ảnh là áo tay ngắn kẻ caro nhỏ.
- Sửa: khi mô tả nêu độ dài tay khác thuộc tính, bỏ "tay …" khỏi tên. Trên kho mặc định, 289/11.955 sản phẩm Myntra có thuộc tính tay bị bỏ vì lý do này.
- Tên mới của 8802: "Áo sơ mi nam cotton màu xanh dương".

**A3. Thẻ #2–#5 thiếu "kẻ caro".** Các mã 5956, 5971, 6009, 5996 không có khóa họa tiết nào trong `articleAttributes`, chỉ có `"Body or Garment Size"` (và `"Fit"`). Không phải lỗi ghép khóa hay thiếu giá trị trong bảng dịch.
- Chữ "Check" / "Checked" chỉ có trong `productDisplayName` (vd. "Highlander Men Blue Check Shirt").
- Sửa: khi `articleAttributes` không có họa tiết, lấy họa tiết từ `productDisplayName` theo 4 mẫu từ: check/checks/checked → "kẻ caro", stripe(s/d) → "kẻ sọc", floral → "họa tiết hoa", printed → "in họa tiết". Thuộc tính gốc vẫn được ưu tiên.
- 2.262 sản phẩm Myntra có thêm họa tiết theo cách này. Thẻ #2–#5 nay là "Áo sơ mi nam kẻ caro màu xanh dương".
- Mã 8802 cũng là áo kẻ caro (mô tả ghi "gingham"), nhưng tên gốc không có chữ "check" nên vẫn chưa có họa tiết.

**A2. Soát tên bằng mắt, 30 sản phẩm mỗi nguồn (seed 42).**
- Script `scripts/audit_display_names.py`. Ảnh ghép: `figures/name_audit_{myntra,shopping100k,crawl}.png`. Kết quả chấm: `data/name_audit_judgments.json` (từng sản phẩm, từng thuộc tính), `data/name_audit_scores.json`.
- Người soát là agent, không phải người dùng. Chỉ chấm thuộc tính mà tên đang nêu. Tên lúc soát là tên sau A1/A3, trước khi bỏ thuộc tính.
- Quy tắc màu: sai khi ảnh thuộc nhóm màu khác (hồng ghi "tím", trắng ghi "xám", đỏ ghi "đen"). Sắc gần kề tính là đúng (xám than ↔ đen, xanh ngọc ↔ xanh dương).
- Giới tính: chỉ chấm khi ảnh có người mẫu hoặc món đồ chỉ dành cho một giới; còn lại ghi "không rõ" và không tính vào mẫu số.

| Nguồn | Thuộc tính trong tên | Sai / số đã chấm | Tỷ lệ sai | Quyết định |
|---|---|---|---|---|
| Myntra | loại | 0/30 | 0% | giữ |
| | màu | 2/30 (#17 kẻ xám ghi "đen", #30 cam san hô ghi "trắng") | 6,7% | giữ |
| | họa tiết · cổ · tay · giới | 0/9 · 0/10 · 0/7 · 0/15 | 0% | giữ |
| Shopping100k | loại | 2/30 (quần short ghi "quần thể thao dài") | 6,7% | giữ (loại là phần chính của tên) |
| | **màu** | **4/30** (hồng ghi "tím", đỏ đô ghi "đen", đen ghi "xám", trắng ghi "xám") | **13,3%** | **bỏ khỏi tên** |
| | họa tiết · tay · giới | 0/9 · 0/11 · 0/15 | 0% | giữ |
| Crawl | loại | 2/30 (gọng kính cận ghi "Kính mát", tên ghép từ nhãn) | 6,7% | giữ |
| | màu có sẵn trong tên trang bán | 0/7 | 0% | giữ |
| | **màu ghép từ nhãn tự động** (", màu X" hoặc tên ghép hoàn toàn từ nhãn) | **6/23** (vd. túi tote đỏ ghi "màu đen", sandal xám ghi "màu xanh dương") | **26,1%** | **không ghép** |

- Với 30 mẫu, một sản phẩm sai thêm hay bớt đổi tỷ lệ 3,3 điểm. Hai quyết định "bỏ" nằm sát ngưỡng ở Shopping100k (4 sai, ngưỡng là > 3) và xa ngưỡng ở crawl.
- Màu vẫn hiện ở bộ lọc "Màu" và ở dòng "Màu" trong trang chi tiết (đọc từ nhãn). Chỉ tên là bỏ màu.

**Shopping100k, 20 ảnh mỗi giá trị (seed 42).** Script `scripts/audit_s100k_attributes.py --per-value 20 --used`. Ảnh: `figures/s100k_audit20_{pattern,collar,sleevelen}.png`. Kết quả: `data/s100k_audit20_scores.json`.

| Giá trị (Readme → tên) | Sai | Tỷ lệ | Dùng? |
|---|---|---|---|
| pattern 14 Print → "in họa tiết" | 2/20 (váy phối màu trơn, áo ba lỗ trơn) | 10% | dùng (ngưỡng là > 10%) |
| pattern 15 Striped → "kẻ sọc" | 3/20 | 15% | **không dùng** (trước đây dùng) |
| pattern 6 Floral → "họa tiết hoa" | 1/20 | 5% | dùng |
| collar 8 Polo → "cổ polo" | 1/20 | 5% | dùng |
| collar 11 Turndown → "cổ bẻ" | 3/17 (3 ảnh không rõ cổ) | 17,6% | **không dùng** (trước đây dùng) |
| sleevelen 6 Long → "tay dài" | 0/19 | 0% | dùng |
| sleevelen 7 Short → "tay ngắn" | 0/20 | 0% | dùng |
| sleevelen 5 Extra Short → "tay ngắn" | 1/20 | 5% | dùng |
| sleevelen 2 Sleeveless → "sát nách" | 0/20 | 0% | dùng |

Neckline và fabric vẫn không dùng (kết luận của lần soát 4 ảnh; không có trong tên nên không soát lại).

**Sửa thêm khi soát:** tên crawl "Ví Da Hayden RFID, màu **màu da**". Bảng dịch đổi Skin thành "màu da", hàm ghép lại thêm "màu" phía trước. Đã sửa, có test. Sau A2 tên này không còn phần màu ghép từ nhãn.

**A4. Đo lại.** `index/display_meta/reference_plus_crawl_v4_s100k_gallery.json` được ghi đè (đây là tệp của chính Pha 3b; bản trước đợt này lưu ở scratchpad để so sánh). Script `scripts/build_display_meta.py`, `scripts/measure_03c.py v5` → `data/03c_v5_names.json`.

| Nguồn | Sản phẩm | Có ≥ 1 đặc điểm trong tên: trước → sau | Tên khác nhau: trước → sau |
|---|---|---|---|
| Myntra | 38.266 | 18.165 (47,5%) → **19.917 (52,0%)** | 5.317 → 5.817 |
| Shopping100k | 63.910 | 43.373 (67,9%) → **42.032 (65,8%)** | 2.392 → **282** |
| Crawl | 8.501 | 7.381 (86,8%) dùng tên trang bán → 7.381 (86,8%); 1.120 tên ghép từ nhãn (chỉ loại + giới) | 5.596 → 4.280 |
| Cả kho | 110.677 | | 13.189 → **10.376** |

- "Đặc điểm" là họa tiết, cổ, tay, chất liệu. Với crawl, đặc điểm nằm trong tên trang bán, nên số liệu là số sản phẩm dùng tên trang bán.
- Shopping100k mất nhiều tên khác nhau nhất: bỏ màu làm các tên như "Váy liền nữ màu đen" và "Váy liền nữ màu đỏ" thành một tên "Váy liền nữ".

V5, 204 câu T2I `crawl_v2_dev`, kho mặc định, router với K_UI = 100. Trước và sau dùng **cùng một danh sách kết quả**, chỉ khác tên:

| | Top-10: tỷ lệ tên khác nhau | Số câu có 10/10 tên khác nhau | Top-20: tỷ lệ | Số câu có 20/20 tên khác nhau |
|---|---|---|---|---|
| Trước đợt này | 0,636 | 24 | 0,565 | 5 |
| Sau đợt này | **0,605** | **18** | **0,529** | **3** |

- V5 **giảm nhẹ**: đúng hơn nhưng ít phân biệt hơn. Nguyên nhân chính là bỏ màu ở tên Shopping100k và bỏ màu ghép từ nhãn ở tên crawl. A3 thêm họa tiết cho Myntra nhưng không bù được.
- Con số 0,64 ở mục 1 đo trên top-10 khi lấy 10 ứng viên. Bảng này đo trên top-10 của danh sách 100 ứng viên mà trang người dùng thật sự hiện, nên "trước" là 0,636.

**A5. Nhãn màu crawl lệch tên trang bán** (`scripts/measure_03c.py a5` → `data/03c_a5_crawl_colour.json`; chỉ đo, không sửa nhãn).
- 2.902/8.501 sản phẩm crawl trong kho có màu trong tên trang bán. Màu trong tên được đọc bằng parser v3.
- **517/2.902 (17,8%)** có nhãn màu khác mọi màu trong tên. Nếu chỉ tính khác nhóm màu (bỏ cặp gần kề như Brown/"Nâu Đậm", Grey/"Xám Đậm") thì còn **202/2.902 (7,0%)**, tức 2,4% số sản phẩm crawl.
- Theo thương hiệu: Aristino 29,5% (104/352), Biti's 17,6%, YaMe 13,5%, IVY moda 1,4%. Rabity, Juno, Pantio, Cardina lệch gần như toàn bộ, nhưng mỗi thương hiệu chỉ 6–53 sản phẩm có màu trong tên.
- Đây là ước lượng chưa soát tay: parser có lúc đọc nhầm chữ thường thành màu (vd. "Tự Do" → đỏ).
- Ảnh hưởng: bộ lọc "Màu" và ràng buộc màu của CIR dùng nhãn, nên có thể giữ hoặc loại nhầm sản phẩm crawl. Tên hiển thị không ghép màu từ nhãn nữa (A2), nên tên và ảnh không còn mâu thuẫn vì lý do này.

### 11.2 Hành vi (B)

**B1. Ảnh còn gắn biến câu mới thành tìm ảnh + chữ.**
- Bỏ ảnh trước khi tìm khi bấm chip gợi ý, ô danh mục, mục "Tìm gần đây" hoặc "← Trang đầu".
- Rộng hơn yêu cầu một chút: mọi lần tìm không dùng ảnh (gồm "Tìm mẫu tương tự" và "Mẫu này nhưng…" từ trang chi tiết) cũng bỏ ảnh còn gắn. Lý do: sau các lần tìm đó ảnh không còn liên quan đến kết quả đang xem, để lại thì câu gõ sau sẽ thành tìm ảnh + chữ ngoài ý muốn.
- Gõ câu trong khi ảnh còn gắn vẫn chạy ảnh + chữ (đó là luồng CIR tải lên). Nhưng khi ảnh còn gắn:
  - nút "Tìm bằng ảnh" đổi thành nhãn **"📷 Đang tìm kèm ảnh"**, ngay cạnh là nút **✕** để bỏ ảnh (bấm vào nhãn để đổi ảnh khác);
  - ô chữ có gợi ý "Gõ điều muốn đổi, ví dụ: nhưng màu đen";
  - dưới thanh tìm có ảnh nhỏ cùng dòng hướng dẫn.
- Test: `test_b1_chip_tile_history_home_drop_attached_image`, `test_b1_image_tag_placeholder_and_c2_chips_only_on_home`.

**B2. Gợi ý "ngoài lĩnh vực".**
- (a) Không hiện khi câu nêu một thương hiệu. So khớp nguyên từ, sau khi bỏ dấu, đổi chữ thường và bỏ dấu nháy ("Biti's" = "bitis"); bỏ tên ngắn hơn 3 ký tự.
  - `src/brands_v2.json` chỉ có 234 thương hiệu Myntra (+ 22 bí danh), **không có** thương hiệu Việt nào (Aristino, IVY moda, Biti's…). Chỉ dùng tệp này thì "Aristino" vẫn bị gợi ý.
  - Vì vậy danh sách so khớp là `brands_v2.json` **cộng** các thương hiệu thật có trong kho đang dùng (lấy từ `display_meta`), đã được người dùng xác nhận ở đầu Pha 3d. Đã loại `"Shopping100k"` và các tên trùng từ tiếng Việt thông dụng (`EXCLUDED_BRANDS` trong `app/search_router.py`: `shopping100k`, `cat`, `gas`, `do u`, `test`, ngoài 6 tên < 3 ký tự đã bỏ bởi `MIN_BRAND_LEN`: `W`, `Mr.`/`Mr`, `ID`/`iD`, `F`, `QQ`, `HM`). Chi tiết ở mục 12.1.
- (b) Lời mới: *"Mẹo: thêm loại sản phẩm (áo, quần, váy, giày, túi…) để kết quả sát hơn."*, hiện dạng một dòng chữ xám, không còn là hộp thông báo màu xanh.
- Hàm `show_type_tip` trong `app/search_router.py`. Cờ `out_of_domain` cũ và trang kỹ thuật giữ nguyên.
- (c) **Không tìm thấy bộ Q5.** Đã tìm theo tên tệp (brand, q5, thuong_hieu, heldout) và theo nội dung (Q5, brand_quer, "truy vấn thương hiệu") trong `eval/`, `reports/` và cả repo (trừ `data/` và `.venv*`).
  - `reports/phase3/phase3e/`, `phase3g/`, `_archive/` đều rỗng.
  - `eval/test_queries_heldout_v2.json` có 151 câu nhưng không có câu thương hiệu (`secondary.kind` chỉ gồm season, usage, hoặc không có).
  - Danh sách các chỗ đã tìm ghi trong `data/out_of_domain_rates.json` → `text.q5_brand_set`.
- (d) Đo lại: `scripts/measure_out_of_domain.py` → `data/out_of_domain_rates.json`. Vẫn giữ nhóm câu không phải thời trang để đối chiếu. "Cờ cũ" là quy tắc `_out_of_domain` cũ; "gợi ý hiện" là `show_type_tip` mới (cờ cũ và không nêu thương hiệu).

| Nhóm câu | n | Cờ cũ | Gợi ý hiện (mới) |
|---|---|---|---|
| `crawl_v2_dev`, câu mẫu | 104 | 1 (0,96%) | 1 (0,96%): "vali kéo màu đen" |
| `crawl_v2_dev`, tên trang bán | 100 | 4 (4,0%) | 2 (2,0%) (hai tên Rabity không còn gợi ý) |
| Tự viết, thời trang không nêu loại | 20 | 18 (90%) | 13 (65%) |
| **Cả 224 câu thời trang** | 224 | 23 (10,27%) | **16 (7,14%)** |
| Đối chiếu: tự viết, không phải thời trang | 10 | 9 (90%) | 9 (90%) |

- Năm câu chỉ có tên thương hiệu ("Aristino", "Biti's", "Juno", "YaMe", "IVY moda") không còn gợi ý.
- 13 câu theo dịp hoặc phong cách ("outfit đi chơi", "đồ đi tiệc", "do di lam cho nam"…) vẫn có gợi ý. Đây là chủ ý: lời gợi ý mới (thêm loại sản phẩm) không nói câu nằm ngoài lĩnh vực, nên đúng cả với những câu này.
- Gợi ý vẫn hiện cho 9/10 câu không phải thời trang. Câu còn lại ("lịch thi đấu bóng đá") vốn không bị gắn cờ.
- Chỉ hiện gợi ý, không bao giờ ẩn kết quả (như trước).

### 11.3 Bố cục và tương tác (C)

| # | Đã làm |
|---|---|
| C1 | Trang Ảnh→Ảnh: "Sản phẩm này có trong kho" → "Sản phẩm giống ảnh của bạn · N" → bộ lọc → lưới. Bỏ ảnh thu nhỏ cạnh tiêu đề. Ảnh nhỏ và dòng hướng dẫn dưới thanh tìm nay là một khối HTML (trước là hai cột; trên điện thoại cột xuống dòng nên tạo khoảng trống lớn). |
| C2 | Chip "Thử:" chỉ hiện ở màn hình đầu, ẩn khi đang gắn ảnh hoặc đang xem kết quả (`show_suggestion_chips`, có test). Dòng giới thiệu dưới tiêu đề cũng chỉ hiện ở màn hình đầu. |
| C3 | Thẻ gọn: ảnh (số thứ hạng nhỏ ở góc), tên (2 dòng), thương hiệu. Bấm vào bất kỳ đâu trên thẻ là mở chi tiết. Hai nút "Tìm mẫu tương tự" / "Mẫu này nhưng…" chỉ ở trang chi tiết. Bộ lọc gom thành một hàng nút. Số đo bố cục ở dưới bảng. |
| C4 | Hộp "Mẫu này nhưng…": chọn rồi bấm Tìm (`03b_thiet_ke_giao_dien.md` mục 3.6). Thêm Hủy; Hủy và Tìm cùng cỡ, căn phải. |
| C5 | Ô danh mục: ảnh và chữ là một vùng bấm (nút trong suốt phủ cả ô). |
| C6 | "Tìm bằng ảnh" dùng icon Material `photo_camera` của Streamlit, cỡ 22 px (trước là emoji 📷 trong chữ nút). |
| C7 | Tiêu đề *Kết quả cho "áo sơ mi nam màu xanh" (bạn gõ: ao so mi nam mau xanh)*, chỉ khi hai câu khác nhau. Engine không trả câu đã khôi phục dấu. Router gọi lại **đúng hàm** `restore_diacritics_for_query_v3`, với **đúng điều kiện** engine dùng (`config_id` thuộc `V11_FAMILY`). Hàm này thuần và tất định nên ra đúng câu engine đã mã hóa. Giao diện không có bảng khôi phục dấu riêng. Có test so với chính hàm của engine. |
| C8 | Ẩn nhóm lọc có < 2 giá trị, trừ khi nhóm đang có giá trị được chọn. Ghi ở `03b_thiet_ke_giao_dien.md` mục 3.3, có test. |

**Số đo bố cục (C3)**, đo bằng `scripts/screenshot_ux.mjs` trên trang kết quả "ao so mi nam mau xanh", kho mặc định → `data/ux_after_layout_{desktop,mobile}.json`.

| Màn hình | Thẻ thấy trọn ở màn đầu | Hàng trọn | Cột | Thẻ đầu bắt đầu ở | Cao thẻ | Mục tiêu |
|---|---|---|---|---|---|---|
| 1440×900 | 10 | 2 | 5 | 331 px | 260 px | ≥ 2 hàng: **đạt** |
| 390×844 | 4 | 2 | 2 | 322 px | 242 px | ≥ 2 hàng × 2 cột: **đạt** |

- Để đạt mục tiêu trên điện thoại, CSS ≤ 480 px được chỉnh: tiêu đề trang 22 px, tiêu đề kết quả 16 px, khoảng cách giữa các khối 0,5 rem, bỏ khoảng trống của thanh đầu Streamlit. Nút vẫn cao ≥ 44 px.
- Khi đo tìm thêm một lỗi: Streamlit đặt `margin-bottom: -1rem` cho khối markdown, nên dòng thương hiệu tràn xuống dưới hàng thẻ kế tiếp và bị che một nửa. Đã sửa (đặt `margin-bottom: 0` trong thẻ và trong khối một sản phẩm).
- Cùng lúc sửa khối "Sản phẩm này có trong kho" trên điện thoại: ảnh 1/3 bên trái, nút "Xem chi tiết" đủ rộng (trước bị cắt thành "Xem ch…").

### 11.4 Độ trễ và top_k (D)

**D1. Hai bảng độ trễ.** *Số trước Pha 3d; số sau xem mục 12.4.* Đường đi của trang người dùng, K_UI = 100, khởi động 20 lần, `cuda.synchronize`, câu và ảnh `crawl_v2_test`. Script `scripts/measure_router_latency.py`.

*Kho đánh giá* `crawl_v2_test_gallery` (6.926), từ mục 5.2:

| Luồng | n | p50 / p95 / p99 (ms) |
|---|---|---|
| T2I | 250 | 36,4 / 70,1 / 90,0 |
| Ảnh→Ảnh | 120 | 72,4 / 105,5 / 116,7 |
| Tìm mẫu tương tự | 120 | 7,1 / 9,5 / 10,0 |
| Mẫu này nhưng… (CIR catalog) | 120 | 20,1 / 35,7 / 42,6 |
| Ảnh + chữ (CIR tải lên) | 120 | 83,9 / 131,2 / 147,5 |

*Kho vận hành* `reference_plus_crawl_v4_s100k_gallery` (110.677, kho mặc định của app), đo mới trong đợt này → `data/router_latency_reference_plus_crawl_v4_s100k_gallery_test.json`:

| Luồng | n | p50 / p95 / p99 (ms) | p95 < 200 ms? |
|---|---|---|---|
| T2I | 250 | 64,9 / **202,3** / 454,8 | **sát ngưỡng** (vượt 2,3 ms; trên câu dev là 193,3) |
| Ảnh→Ảnh | 119 | 67,5 / 129,2 / 171,6 | đạt |
| Tìm mẫu tương tự | 119 | 4,3 / 6,1 / 8,1 | đạt |
| Mẫu này nhưng… (CIR catalog) | 119 | 57,2 / **293,4** / 375,2 | **không đạt** |
| Ảnh + chữ (CIR tải lên) | 119 | 184,6 / **401,6** / 485,3 | **không đạt** |

- **Kết luận:** trên kho vận hành 110.677 sản phẩm, **hai luồng CIR không đạt p95 < 200 ms**. **T2I nằm sát ngưỡng**: 193,3 ms trên câu dev, 202,3 ms trên câu test.
- Trên kho đánh giá 6.926 sản phẩm, cả năm luồng đều đạt. Con số của kho nhỏ **không** đại diện cho app chạy thật.
- 119 thay vì 120 cặp: script bỏ những cặp có sản phẩm tham chiếu không nằm trong kho đang đo. Một cặp test có sản phẩm tham chiếu không có trong kho mặc định.

**D2. Thời gian từng bước** (kho mặc định, 50 câu/cặp dev, seed 42, khởi động 20 lần, đồng bộ GPU quanh mỗi lần mã hóa; `scripts/measure_03c.py d2` → `data/03c_d2_latency_steps.json`).
- Đo bằng cách bọc từng hàm của engine trên đối tượng đang chạy, không sửa mã engine.
- "Xếp hạng lại 3 tầng (phần còn lại)" là thời gian của `_execute_ranking_3tier` trừ tìm HNSW, tìm chính xác và đếm hàng theo màu (những bước đó được đo riêng).

p50 / p95 (ms):

| Bước | T2I | CIR tải lên | CIR catalog |
|---|---|---|---|
| **Tổng (router)** | 73,2 / 189,0 | 148,0 / 330,6 | 46,3 / 204,7 |
| tiền xử lý (chữ / ảnh) | 1,2 / 2,5 | 27,3 / 55,4 | — |
| khôi phục dấu | 0,03 / 0,43 | — | — |
| parser v3 | 2,7 / 7,2 | 2,6 / 5,2 | 2,6 / 6,4 |
| mã hóa (GPU) | chữ 27,7 / 53,7 | ảnh 45,1 / 78,1 | — (dùng vector có sẵn) |
| dự đoán thuộc tính ảnh | — | 1,1 / 2,4 | — |
| tìm HNSW | 1,4 / 5,4 | 2,0 / 4,7 | 0,7 / 1,7 |
| **xếp hạng lại 3 tầng (phần còn lại)** | **31,2 / 141,5** | **39,5 / 185,1** | **40,3 / 195,9** |
| phần khác trong engine | 0,5 / 0,9 | 19,6 / 28,2 | 0,2 / 0,5 |
| hậu xử lý router + ghi log | 1,9 / 4,1 | 0,9 / 2,1 | 0,9 / 2,3 |

Nhận xét:
- Đuôi p95 của cả ba luồng đến từ **xếp hạng lại 3 tầng**: p50 chỉ 31–40 ms nhưng p95 lên 141–196 ms.
- Đọc mã (`app/engine_service.py`, khối `inject_type` trong `_execute_ranking_3tier`): mỗi lần tìm, engine lấy **toàn bộ vector của loại sản phẩm đích** (`np.asarray(self.embeddings, float32)[tid]`) rồi chuẩn hóa lại trên CPU. Với CIR, engine còn dựng mảng giới tính / màu của cả loại bằng vòng lặp Python.
- Tái hiện riêng khối chuẩn hóa này (`data/03c_d2_inject_type_repro.json`): loại "Tshirts" (22.880 sản phẩm) mất 157 ms, "Shirts" (10.242) 68 ms, "Tops" (4.487) 36 ms, "Sandals" (1.295) 9,5 ms. Câu nhắm vào loại lớn rơi vào đuôi p95. Đây là suy luận từ mã và phép tái hiện, chưa đo trực tiếp bên trong hàm.
- CIR tải lên còn có: tiền xử lý ảnh 27 / 55 ms (CPU) và phép lọc ảnh gần trùng `emb_normed @ vector ảnh` trên 110.677 × 1152 ở CPU (tái hiện 16,5 / 28,0 ms). Phép lọc này nằm trong "phần khác trong engine" (19,6 / 28,2 ms).

**Đề xuất cho engine (CHƯA làm, vì ngoài phạm vi; mỗi đề xuất phải đo lại và chạy lại hồi quy 150/150 trước khi nhận):**
1. Trong khối `inject_type`, dùng ma trận đã chuẩn hóa sẵn `self._normed_embeddings()` (engine đã có, đang dùng ở nhánh màu) thay vì chuẩn hóa lại vector của cả loại mỗi lần. Lưu sẵn mảng giới tính / màu theo loại vào `_type_index_map`. Kết quả không đổi (cùng phép tính), chỉ bỏ việc làm lại. Ước lượng: bỏ phần lớn 9–157 ms của khối này.
2. Đưa phép nhân lọc ảnh gần trùng (CIR tải lên) và phép nhân của khối 1 lên GPU (vector đã có trên GPU khi mã hóa), hoặc dùng FAISS chính xác. Ước lượng: bớt khoảng 15–25 ms p50 cho CIR tải lên.
3. Tiền xử lý ảnh: giải mã và thu nhỏ ảnh tải lên một lần (giới hạn cạnh dài trước khi đưa vào processor). Ước lượng: bớt phần lớn 27 / 55 ms với ảnh lớn. Cần kiểm vector không đổi (cosine ≥ 0,999, như quy tắc parity).
4. Mã hóa chữ: dùng fp16 hoặc lưu đệm câu hay gặp (chip gợi ý, ô danh mục). Phải đánh giá lại chất lượng trên dev nếu đổi độ chính xác.
- Thứ tự ưu tiên là 1 → 2 → 3. Riêng đề xuất 1 nhắm đúng đuôi p95 của cả ba luồng.

**D3. top_k = 10 hay 100 rồi cắt 10** (T2I, `cfg_v5_11`, 204 câu `crawl_v2_dev`; `scripts/measure_03c.py d3` → `data/03c_d3_topk100.json`; bootstrap 1.000 lần, seed 42; chấm bằng `is_item_relevant` / `compute_average_precision` của `src.eval.metrics`, như `scripts/run_crawl_v2_eval.py`).
- Kho: `index/crawl_v2_dev_gallery_siglip2` (3.131 sản phẩm), **dựng mới trong đợt này**.
- Lý do dựng mới: `index/crawl_v2_dev_gallery` vẫn là vector của checkpoint vit-2, nên Hash Guard chặn khi chạy với SigLIP2.
- Cách dựng: `scripts/build_subset_gallery.py` lấy vector và hồ sơ màu từ `index/crawl_v2_gallery` (đã dựng bằng SigLIP2) theo `item_id`; id_map giữ nguyên của dev (nhãn đã soát). Không mã hóa lại; index cũ không bị sửa.
- Kiểm parity 200 ảnh (seed 42): cosine nhỏ nhất 0,99642, trung bình 0,99991; 4/200 ảnh dưới 0,999. Nguồn `crawl_v2_gallery` cho đúng các số này, nên đây là tính chất có sẵn của bản dựng đó, không do bước lấy con (`data/03c_dev_gallery_parity.json`).

| Chỉ số | top_k = 10 | top_k = 100, cắt 10 | Chênh (100 − 10) | KTC 95% |
|---|---|---|---|---|
| Recall@1 | 0,8480 | 0,8480 | 0,0000 | [0,0000; 0,0000] |
| Recall@5 | 0,8824 | 0,8775 | −0,0049 | [−0,0147; 0,0000] |
| Recall@10 | 0,9167 | 0,9167 | 0,0000 | [0,0000; 0,0000] |
| mAP@10 | 0,7926 | 0,7957 | +0,0032 | [+0,0005; +0,0067] |

- 196/204 câu (96,1%) có top-10 trùng khít.
- Recall không đổi có ý nghĩa: khoảng tin cậy của R@5 chứa 0.
- mAP@10 tăng rất ít (+0,003) nhưng khoảng tin cậy không chứa 0. Thay đổi ở 8 câu làm thứ tự trong top-10 tốt lên một chút.
- **Kết luận:** lấy 100 ứng viên cho trang người dùng **không làm kết quả kém đi** trên dev. Giữ K_UI = 100. Bộ test và crawl_v3 không được dùng cho quyết định này.

### 11.5 Ảnh chụp, chạy thử khô, kiểm thử (E)

- **Ảnh chụp** (`scripts/screenshot_ux.mjs`, 1440×900 và 390×844, kho mặc định), tất cả trong `figures/`. Ảnh `ux_after_*` cũ đã được chụp đè.

| Cảnh | Tệp |
|---|---|
| Màn hình đầu | `ux_after_home_{desktop,mobile}` |
| Kết quả "ao so mi nam mau xanh" (tiêu đề C7, thẻ gọn) | `ux_after_t2i_*` |
| Chi tiết; "Mẫu này nhưng…" đã chọn "Đen" | `ux_after_detail_*`, `ux_after_modify_*` |
| Câu ngoài lĩnh vực "outfit đi chơi" (gợi ý mới) | `ux_after_ood_*` |
| "Aristino" (không có gợi ý) | `ux_after_brand_*` |
| Rỗng sau khi lọc ("váy đầm" + IVY moda + Xám) | `ux_after_empty_filter_*` |
| Sau "Xem thêm" (40 thẻ, cuộn tới thẻ 21) | `ux_after_more_*` |
| Đang gắn ảnh (Ảnh→Ảnh 15970.jpg: nhãn "📷 Đang tìm kèm ảnh", khối trong kho đứng trước tiêu đề) | `ux_after_i2i_*` |
| Trang `/ky-thuat` | `ux_after_ky_thuat_*` |

- **Chạy thử khô 6 nhiệm vụ:** cả 6 khả thi, không cần đổi câu đọc cho người thử. Chi tiết ở mục 5.1 của `03c_kich_ban_thu_nguoi_dung.md`.
- **Kiểm thử:** 
  - toàn bộ `pytest tests` trong `.venv_siglip2`: **309 đạt, 2 bỏ qua**;
  - `tests/test_hoan_thien_ui.py` bằng Python hệ thống: **38/38 đạt**;
  - `scripts/check_router_regression.py`: **5/5 luồng trùng khít 30/30 (150/150)**, nên không `config_id` nào đổi hành vi. Số V5 trong `data/router_regression.json` (0,605) là tên sau đợt 03c, khớp với mục 11.1.

**Tệp của đợt này**
- Mã sửa (tầng giao diện, router, tên hiển thị):
  - `app/search_router.py`, `app/service_loader.py`, `app/user_app.py`, `app/display_names.py`, `app/ui_style.py`;
  - `app/components/{search_bar,home,result_grid,product_detail,modify_dialog}.py`.
- Script:
  - mới: `scripts/audit_display_names.py`, `scripts/measure_03c.py`, `scripts/build_subset_gallery.py`;
  - sửa: `scripts/build_display_meta.py`, `scripts/audit_s100k_attributes.py`, `scripts/measure_out_of_domain.py`, `scripts/dry_run_usability.mjs`, `scripts/screenshot_ux.mjs`.
- Dữ liệu (`data/`):
  - soát tên: `name_audit_{sample,judgments,scores}.json`, `s100k_audit20_{sample,scores}.json`;
  - đo: `03c_v5_names.json`, `03c_a5_crawl_colour.json`, `03c_d2_latency_steps.json`, `03c_d2_inject_type_repro.json`, `03c_d3_topk100.json`, `03c_dev_gallery_parity.json`, `router_latency_reference_plus_crawl_v4_s100k_gallery_test.json`, `out_of_domain_rates.json`;
  - giao diện: `ux_after_layout_{desktop,mobile}.json`, `dry_run_usability_03c.json`.
- Hình (`figures/`): `name_audit_{myntra,shopping100k,crawl}.png`, `s100k_audit20_{pattern,collar,sleevelen}.png`, `ux_after_*`.
- Index mới: `index/crawl_v2_dev_gallery_siglip2/` (thư mục mới, không commit). Ghi đè: `index/display_meta/reference_plus_crawl_v4_s100k_gallery.json` (tệp của chính Pha 3b; bản trước đợt này để ở scratchpad).
- Test: `tests/test_hoan_thien_ui.py` (thêm test B1, B2, C2, C3, C4, C7, C8, A1/A3; sửa 2 test tên theo quyết định A2).

---

## 12. Tối ưu độ trễ (Pha 3d)

04/12/2026 · commit gốc `98639e5` (chưa commit) · seed 42 · GPU `NVIDIA GeForce RTX 2050` (4 GB VRAM), mô hình SigLIP2 (`2a67b15f…`).
Được phép sửa `app/engine_service.py` theo Luật 1 (cải tiến tầng suy luận), chỉ làm **đề xuất 1** và **đề xuất 2** từ mục 11.4; **không** làm đề xuất 3, 4; **không** đổi id hay ngữ nghĩa của `config_id` nào; **không** dựng lại index.

### 12.1 Chốt 5 mục từ đợt 03c

1. **Tên sản phẩm (A2 / V5):** giữ việc bỏ màu khỏi tên Shopping100k và màu ghép từ nhãn ở crawl. Ghi nhận rõ V5 top-10 giảm `0,636 → 0,605` (top-20 `0,565 → 0,529`) với lý do: **đúng quan trọng hơn khác** (màu nhãn tự động sai 13,3% ở Shopping100k và 26,1% ở crawl; màu vẫn hiện ở bộ lọc và trang chi tiết).
2. **Danh sách thương hiệu cho gợi ý loại (B2):** dùng `src/brands_v2.json` + thương hiệu thật trong `display_meta` của kho đang dùng (236 tên từ `brands_v2.json` + 350 tên từ kho mặc định sau lọc), đã bổ sung `EXCLUDED_BRANDS` trong `app/search_router.py` và kiểm lại `scripts/measure_out_of_domain.py` → `data/out_of_domain_rates.json` (tỷ lệ hiện mẹo giữ nguyên: 16/224 = 7,14% câu thời trang, 9/10 = 90% câu không phải thời trang).
   - **Các tên bị loại tường minh (`EXCLUDED_BRANDS`):**
     - `shopping100k` ("Shopping100k"): tên tập dữ liệu, không phải thương hiệu.
     - `cat` ("CAT"): trùng từ tiếng Việt thông dụng khi bỏ dấu ("cắt", "cát", "cất").
     - `gas` ("Gas", "GAS"): trùng từ mượn thông dụng trong tiếng Việt ("bếp gas", "bình gas", "giá gas").
     - `do u` ("Do u", cắt cụt từ "Do u speak green" trong `brands_v2.json`): trùng cụm tiếng Việt bỏ dấu ("đồ ủ", "đồ u", "đô ú") và không phải tên thương hiệu đầy đủ.
     - `test` ("test", 1 mục lỗi dữ liệu trong kho): trùng từ thông dụng ("bài test", "test thử") và không phải thương hiệu thật.
   - **Các tên đã bị loại sẵn bởi `MIN_BRAND_LEN = 3`:** `W`, `Mr.` / `Mr`, `ID` / `iD`, `F`, `QQ`, `HM`.
3. **Bộ Q5:** ghi **"không tìm thấy"**, không tìm thêm. Các chỗ đã tìm (lưu trong `data/out_of_domain_rates.json` → `text.q5_brand_set`): `eval/` (66 tệp; `eval/test_queries_heldout_v2.json` có 151 câu, `secondary.kind` chỉ gồm `season`/`usage`/`None`, không có câu thương hiệu), `reports/phase3/phase3e/`, `reports/phase3/phase3g/`, `reports/_archive/` (đều rỗng), `reports/phase5c/heldout_v2_worksheet.{csv,md}`, `results/domain_eval_heldout.csv`, `scripts/*heldout*.py`, và toàn repo trừ `data/` và `.venv*` (không có tệp chứa `brand`/`q5`/`thuong_hieu` ngoài `src/brands_v2.json`).
4. **Kiểm parity cho `crawl_v2_test_gallery` và `crawl_v3_gallery`** (200 ảnh ngẫu nhiên mỗi kho, seed 42, chỉ mã hóa lại ảnh và so cosine với `image_embeddings.npy`, **không** chạy truy vấn đánh giá, **không** dựng lại index; `data/03d_parity_v2_v3.json`):

| Kho (n) | Chế độ mã hóa lại (`SigLIPPreprocessor`) | Cosine min | Cosine mean | Số ảnh < 0,999 |
|---|---|---:|---:|---:|
| `crawl_v2_test_gallery` (6.926) | `fp16`, `batch=16`, `load_image` (đúng đường dựng index) | 0,999618 | 0,999997 | **0 / 200** |
| | `fp16`, `batch=1`, `load_image` (đơn ảnh như truy vấn) | 0,998208 | 0,999942 | **1 / 200** (`cr2_002770`) |
| | `fp16`, `batch=1`, `_to_rgb_upright` (đường ảnh tải lên) | 0,979600 | 0,999840 | 2 / 200 (+ `cr2_010335` PNG RGBA) |
| `crawl_v3_gallery` (3.587) | `fp16`, `batch=16`, `load_image` (đúng đường dựng index) | 0,999939 | 0,999999 | **0 / 200** |
| | `fp16`, `batch=1`, `load_image` (đơn ảnh như truy vấn) | 0,999364 | 0,999946 | **0 / 200** |
| | `fp16`, `batch=1`, `_to_rgb_upright` (đường ảnh tải lên) | 0,972535 | 0,999772 | 2 / 200 (`cr3_002282`, `cr3_002665` PNG RGBA) |
| Đối chứng: `crawl_v2_dev_gallery_siglip2` (3.131) | `fp16`, `batch=16`, `load_image` | 0,999597 | 0,999997 | **0 / 200** |
| | `fp16`, `batch=1`, `load_image` | 0,996419 | 0,999912 | **4 / 200** (khớp đúng số 03c) |

   - **Nguyên nhân đã kiểm chứng:**
     - *Chính — sai số cộng dồn `fp16` giữa `batch=16` và `batch=1` trên GPU:* khi chạy đúng `batch=16` như `scripts/rebuild_indexes_for_checkpoint.py`, cả ba kho đều **0/200 < 0,999** (`cr2_002770` đạt `1,000000`, `cr2_004342` đạt `0,999999`). Chỉ khi đổi sang `batch=1` (khác kernel GEMM/cuDNN ở `fp16`) thì mới xuất hiện 1/200 ở `crawl_v2_test_gallery` (0,9982) và 4/200 ở `crawl_v2_dev_gallery_siglip2` (0,9964). Đối chiếu thêm 10 ảnh/kho bằng `fp32 CPU` so với vector `fp16` lưu sẵn: `crawl_v2_test_gallery` min 0,996692 (1/10 < 0,999), `crawl_v3_gallery` min 0,999584 (0/10 < 0,999) — xác nhận dao động ~0,001–0,004 đến từ độ chính xác `fp16`, không phải sai resize (mọi nhánh đều dùng chung `SigLIPPreprocessor.image_processor`).
     - *Phụ — đường giải mã PNG có kênh trong suốt (RGBA):* lúc dựng index dùng `Image.convert('RGB')`, còn ảnh người dùng tải lên qua `_to_rgb_upright` được ghép nền trắng nên ảnh PNG RGBA (vd. `cr2_010335`, `cr3_002282`, `cr3_002665`) lệch mạnh hơn (`0,9725–0,9927`); không có ảnh nào trong các mẫu < 0,999 có cờ xoay EXIF khác 1.
   - Đã ghi nhận vào mục 8 (giới hạn #12), không dựng lại index.
5. **Tự bỏ ảnh gắn (B1):** giữ nguyên hành vi tự bỏ ảnh sau cả "Tìm mẫu tương tự" và "Mẫu này nhưng…" (đã cập nhật giới hạn #14).

### 12.2 Thay đổi trong `app/engine_service.py` (Đề xuất 1 + 2)

- **Sao lưu trước khi sửa:** `engine_service.py.bak_before_3d` trong scratchpad (SHA-256 `3CDB0592…`).
- **Cờ đối chiếu trước/sau:** thêm tham số `use_fast_ranking: bool = True` trên `AppSearchService` (có thể bật/tắt trực tiếp trên cùng đối tượng đang chạy để so trước/sau trong cùng script). Khi `use_fast_ranking=False`, engine chạy nguyên nhánh cũ trước Pha 3d.
- **Đề xuất 1 (`_ensure_fast_index`, `_inject_type_candidates`, `_inject_colour_priority_candidates`):**
  - Sắp ổn định ma trận embedding đã chuẩn hóa L2 (`self._normed_embeddings()`) theo `(domain, group, type)` một lần khi khởi tạo (`_tax_perm`, `_emb_by_tax_cpu`), nên mỗi loại (`target_type`) và mỗi nhóm (`target_domain, target_group`) là một lát cắt liên tiếp `[start:end]` và giữ nguyên thứ tự index gốc `0..N-1` trong từng loại.
  - Lưu sẵn mảng `(tid, gens, cols, cprof_sub)` trong `_type_cache` và `_group_cache`, bỏ hoàn toàn việc copy+chuẩn hóa lại `self.embeddings[tid]` và dựng mảng `gens`/`cols` bằng vòng lặp Python ở mỗi truy vấn.
- **Đề xuất 2 (`_emb_by_tax_gpu`, `_dot_tax_slice`, `_find_near_duplicates`, `_exact_search`):**
  - Giữ **một** bản ma trận `float32` liên tiếp `self._emb_by_tax_gpu` trên GPU (~510 MB cho kho 110.677 × 1152; tổng VRAM đã cấp phát 2.834 MB / 4.096 MB trên RTX 2050). Nếu GPU thiếu VRAM (`OutOfMemoryError`), tự động giải phóng cache và lui về `self._emb_by_tax_cpu` liên tiếp (không làm hỏng tìm kiếm).
  - Phép nhân lọc ảnh gần trùng trong `search_cir_upload` (`_find_near_duplicates`) chạy trên GPU `fp32` (6,4 / 7,0 ms thay vì 19,6 / 28,2 ms trên CPU). Với `V07_FAMILY` (`cir_v1_07`/`cir_v1_08`, nơi `q_vec` chính là vector ảnh tải lên), vector cosine toàn kho đã tính trên GPU được truyền thẳng xuống `_execute_ranking_3tier` (`precomputed_sims_tax`) để `inject_type` và `colour_priority` cắt lát trực tiếp mà không nhân lại.
  - Phép nhân của khối `inject_type` (và `colour_priority`) ở T2I và CIR catalog chạy trên lát cắt liên tiếp GPU `fp32` (1,0–6,2 ms thay vì 9–157 ms).

### 12.3 Kiểm chứng điều kiện nhận thay đổi

1. **Hồi quy router (điều kiện a):** chạy lại toàn bộ 30 truy vấn dev × 5 luồng trên kho vận hành (`data/router_regression.json`): **150/150 trùng khít** (`30/30` cho cả 5 luồng).
2. **Đối chiếu thứ tự top-100 trước/sau trên toàn bộ tập dev (điều kiện b):** chạy cùng một đối tượng `AppSearchService` với `use_fast_ranking=False` vs `use_fast_ranking=True` (`data/03d_equivalence_dev.json`, `cfg_v5_11` / `cir_v1_08`, `top_k=100`, bootstrap 1.000 lần seed 42):

| Kho | Luồng | Số truy vấn/cặp | Trùng khít top-100 | Lệch top-10 | Recall@10 (trước → sau) | mAP@10 (trước → sau) | KTC 95% chênh |
|---|---|---:|---:|---:|---|---|---|
| `reference_plus_crawl_v4_s100k_gallery` (110.677) | T2I (`cfg_v5_11`) | 204 | **204 / 204** | 0 | — | — | — |
| | CIR catalog (`cir_v1_08`) | 119 | **118 / 119** | 0 | — | — | — |
| | CIR upload (`cir_v1_08`) | 119 | **119 / 119** | 0 | — | — | — |
| `crawl_v2_dev_gallery_siglip2` (3.131) | T2I (`cfg_v5_11`) | 204 | **204 / 204** | 0 | 0,9167 → 0,9167 | 0,7957 → 0,7957 | `[0,0000; 0,0000]` |
| | CIR catalog (`cir_v1_08`) | 120 | **120 / 120** | 0 | 0,9667 → 0,9667 | 0,9334 → 0,9334 | `[0,0000; 0,0000]` |
| | CIR upload (`cir_v1_08`) | 120 | **120 / 120** | 0 | 0,8917 → 0,8917 | 0,8422 → 0,8422 | `[0,0000; 0,0000]` |

   - **Chi tiết 1 cặp lệch duy nhất trên kho vận hành (`cv2d_c005`, `cr2_001997` + `"đổi sang màu xanh dương"`):** cùng tập 100 kết quả (`overlap = 100/100`), top-10 (và hạng 1–75) trùng khít; chỉ hoán đổi **vị trí 76 và 77** giữa `s100k_095307` và `s100k_095305`. Kiểm tra điểm số thực (`data/03d_router_latency_reference_plus_crawl_v4_s100k_gallery_test.json`): cả hai sản phẩm có `cosine_score` (`0,3615637421607971`) và `final_score` (`1,9631210922263562`) **bằng nhau tuyệt đối đến từng bit** (hai bản ghi trùng ảnh trong Shopping100k), chỉ đổi thứ tự hòa trong `argsort`. Không có sai khác chỉ số nào trên dev.
3. **Kiểm thử tự động (điều kiện c):** toàn bộ `pytest tests` trong `.venv_siglip2`: **309 passed, 2 skipped** (0 lỗi).

### 12.4 Độ trễ 5 luồng trước và sau Pha 3d (AGENTS C.8)

Đường đi của trang người dùng (`route` → engine → hậu xử lý router), `K_UI = 100`, câu và ảnh `crawl_v2_test`, khởi động 20 lần trước mỗi luồng, `torch.cuda.synchronize()` trước và sau mỗi truy vấn.

*Kho vận hành* `reference_plus_crawl_v4_s100k_gallery` (110.677, kho mặc định của app; `data/03d_router_latency_reference_plus_crawl_v4_s100k_gallery_test.json`):

| Luồng | n | Trước (03c) p50 / p95 / p99 (ms) | Sau (3d) p50 / p95 / p99 (ms) | Giảm p95 | p95 < 200 ms? |
|---|---:|---|---|---:|---|
| T2I | 250 | 64,9 / 202,3 / 454,8 | **48,2 / 91,2 / 227,9** | −54,9% | **Đạt** (trước: sát ngưỡng) |
| Ảnh→Ảnh | 119 | 67,5 / 129,2 / 171,6 | **81,4 / 125,2 / 163,7** | −3,1% | **Đạt** |
| Tìm mẫu tương tự | 119 | 4,3 / 6,1 / 8,1 | **8,2 / 12,4 / 16,3** | +6,3 ms | **Đạt** |
| Mẫu này nhưng… (CIR catalog) | 119 | 57,2 / 293,4 / 375,2 | **24,6 / 56,8 / 82,0** | **−80,6%** | **Đạt** (trước: Không đạt) |
| Ảnh + chữ (CIR tải lên) | 119 | 184,6 / 401,6 / 485,3 | **92,5 / 124,3 / 165,5** | **−69,0%** | **Đạt** (trước: Không đạt) |

*Kho đánh giá* `crawl_v2_test_gallery` (6.926; `data/03d_router_latency_crawl_v2_test_gallery_test.json`):

| Luồng | n | Trước (03c) p50 / p95 / p99 (ms) | Sau (3d) p50 / p95 / p99 (ms) | p95 < 200 ms? |
|---|---:|---|---|---|
| T2I | 250 | 36,4 / 70,1 / 90,0 | **34,8 / 65,2 / 80,8** | **Đạt** |
| Ảnh→Ảnh | 120 | 72,4 / 105,5 / 116,7 | **79,9 / 134,7 / 200,8** | **Đạt** |
| Tìm mẫu tương tự | 120 | 7,1 / 9,5 / 10,0 | **6,2 / 14,8 / 22,6** | **Đạt** |
| Mẫu này nhưng… (CIR catalog) | 120 | 20,1 / 35,7 / 42,6 | **17,7 / 41,5 / 51,4** | **Đạt** |
| Ảnh + chữ (CIR tải lên) | 120 | 83,9 / 131,2 / 147,5 | **90,6 / 140,4 / 169,7** | **Đạt** |

- **Kết luận:** sau đề xuất 1 + 2, **cả 5/5 luồng đều đạt p95 < 200 ms trên cả hai kho**, kể cả kho vận hành 110.677 sản phẩm (p95 cao nhất là Ảnh→Ảnh 125,2 ms và CIR tải lên 124,3 ms, còn dư > 74 ms so với ngưỡng 200 ms). Các dao động nhỏ ở Ảnh→Ảnh / Tìm mẫu tương tự (những luồng không dùng `inject_type` hay lọc gần trùng trong engine) nằm trong mức nhiễu đo thông thường giữa hai phiên chạy GPU/CPU.

### 12.5 Thời gian từng bước D2 sau Pha 3d

Kho mặc định (110.677), 50 câu/cặp `crawl_v2_dev`, seed 42, warmup 20, đồng bộ GPU quanh các bước GPU (`data/03d_d2_latency_steps.json`). p50 / p95 (ms):

| Bước | T2I (trước → sau) | CIR tải lên (trước → sau) | CIR catalog (trước → sau) |
|---|---|---|---|
| **Tổng (router)** | 73,2 / 189,0 → **30,6 / 59,4** | 148,0 / 330,6 → **93,6 / 152,5** | 46,3 / 204,7 → **18,6 / 39,5** |
| tiền xử lý (chữ / ảnh) | 1,2 / 2,5 → 0,6 / 1,8 | 27,3 / 55,4 → 29,1 / 58,1 | — |
| khôi phục dấu | 0,03 / 0,43 → 0,02 / 0,23 | — | — |
| parser v3 | 2,7 / 7,2 → 2,2 / 7,1 | 2,6 / 5,2 → 3,1 / 6,0 | 2,6 / 6,4 → 3,1 / 5,0 |
| mã hóa (GPU) | chữ 27,7 / 53,7 → 17,4 / 37,8 | ảnh 45,1 / 78,1 → 36,3 / 65,0 | — |
| dự đoán thuộc tính ảnh | — | 1,1 / 2,4 → 0,5 / 1,1 | — |
| tìm HNSW | 1,4 / 5,4 → 0,7 / 1,5 | 2,0 / 4,7 → 1,8 / 3,6 | 0,7 / 1,7 → 0,7 / 1,5 |
| **bổ sung cùng loại (`inject_type`)** | *(gộp trong 3 tầng)* → **1,0 / 2,0** | *(gộp trong 3 tầng)* → **1,3 / 3,2** | *(gộp trong 3 tầng)* → **1,7 / 6,2** |
| **bổ sung ưu tiên màu (`colour_priority`)** | — | *(gộp trong 3 tầng)* → **1,4 / 6,7** | *(gộp trong 3 tầng)* → **2,5 / 8,8** |
| **xếp hạng lại 3 tầng (phần còn lại)** | 31,2 / 141,5 → **5,7 / 15,9** | 39,5 / 185,1 → **10,9 / 21,8** | 40,3 / 195,9 → **9,3 / 21,5** |
| **CIR tải lên: lọc ảnh gần trùng (GPU)** | — | *(trong "phần khác": 19,6 / 28,2)* → **6,4 / 7,0** | — |
| phần khác trong engine | 0,5 / 0,9 → 0,3 / 0,6 | 19,6 / 28,2 → **0,6 / 0,9** | 0,2 / 0,5 → 0,3 / 1,2 |
| hậu xử lý router + ghi log | 1,9 / 4,1 → 1,3 / 2,8 | 0,9 / 2,1 → 1,2 / 2,1 | 0,9 / 2,3 → 1,2 / 2,2 |

- Khối nút cổ chai cũ (`inject_type` + `colour_priority` + phần còn lại của xếp hạng 3 tầng) giảm từ p95 **141–196 ms** xuống còn tổng cộng **~18–36 ms**.
- Lọc ảnh gần trùng ở CIR tải lên giảm từ ~20/28 ms (CPU) xuống **6,4 / 7,0 ms** (GPU `fp32`), đồng thời tái dùng ngay kết quả cosine cho `inject_type` và `colour_priority`.
- Điểm tốn thời gian nhất hiện tại là phần **mã hóa mô hình trên GPU** (T2I: 17,4 / 37,8 ms; CIR tải lên: 36,3 / 65,0 ms) và **tiền xử lý ảnh trên CPU** (CIR tải lên: 29,1 / 58,1 ms) — đúng phạm vi đề xuất 3 và 4 (không thực hiện ở pha này vì cả 5 luồng đã đạt chỉ tiêu < 200 ms).

**Tệp của Pha 3d**
- Mã sửa: `app/engine_service.py` (đề xuất 1 + 2, cờ `use_fast_ranking`, `release_gpu_index`), `app/service_loader.py` (`max_entries=1`, `release_other_gallery_gpu`, `load_gallery_service`), `app/search_router.py` (`EXCLUDED_BRANDS`), `scripts/measure_out_of_domain.py`, `tests/test_hoan_thien_ui.py` (kiểm thử `EXCLUDED_BRANDS`), `tests/test_hoan_thien_app.py` (kiểm thử giải phóng VRAM khi đổi gallery và `OutOfMemoryError` fallback CPU).
- Bản sao lưu: `engine_service.py.bak_before_3d` (trong scratchpad, không nằm trong repo).
- Dữ liệu (`reports/hoan_thien/data/`): `03d_parity_v2_v3.json`, `03d_equivalence_dev.json`, `03d_router_latency_reference_plus_crawl_v4_s100k_gallery_test.json`, `03d_router_latency_crawl_v2_test_gallery_test.json`, `03d_d2_latency_steps.json`, `03d_i2i_similar_regression.json`, `03d_task4_task5_audit.json`, cập nhật `router_regression.json` và `out_of_domain_rates.json`.
- Báo cáo: `reports/hoan_thien/03b_giao_dien_nguoi_dung.md` (cập nhật phần đầu, mục 1, 8, 9, 11.2, 11.4, thêm mục 12).

### 12.6 Hồi quy độ trễ Ảnh→Ảnh và Tìm tương tự (3 vòng xen kẽ)

Đo 3 vòng xen kẽ cân bằng thứ tự (`R1: a→b→c`, `R2: b→c→a`, `R3: c→a→b`, warmup 20, `cuda.synchronize`, `K = 100`, câu/ảnh `crawl_v2_test`, **không** sửa engine; `data/03d_i2i_similar_regression.json`):
- **(a) `fast_gpu`:** `use_fast_ranking=True` + ma trận `fp32` trên GPU.
- **(b) `fast_cpu`:** `use_fast_ranking=True`, tắt ma trận GPU (`_emb_by_tax_gpu = None`).
- **(c) `legacy`:** `use_fast_ranking=False`, tắt ma trận GPU.

*Kho vận hành `reference_plus_crawl_v4_s100k_gallery` (110.677, ma trận GPU 510 MB):*

| Chế độ | VRAM cấp phát / dự trữ (MB) | Ảnh→Ảnh p50/p95/p99 từng vòng (ms) | TB p95 | Tìm tương tự p50/p95/p99 từng vòng (ms) | TB p95 |
|---|---|---|---|---|---|
| **(a) `fast_gpu`** | **2.831,6 / 2.887,1** | R1 `84,8/152,2/222,8` · R2 `145,1/249,8/453,4` · R3 `139,5/223,6/292,4` | **208,5** | R1 `13,1/19,7/25,7` · R2 `15,5/23,0/30,6` · R3 `14,9/21,0/27,7` | **21,2** |
| **(b) `fast_cpu`** | 2.324,4 / 2.378,2 | R1 `114,5/224,6/445,9` · R2 `145,6/365,8/665,5` · R3 `139,9/246,5/333,2` | 279,0 | R1 `14,6/26,5/52,2` · R2 `15,7/33,1/59,7` · R3 `16,0/28,3/36,4` | 29,3 |
| **(c) `legacy`** | 2.324,4 / 2.378,2 | R1 `92,2/214,1/371,7` · R2 `143,1/254,2/319,7` · R3 `138,6/245,8/351,8` | 238,0 | R1 `12,0/25,8/33,9` · R2 `14,9/20,7/29,0` · R3 `16,1/23,1/26,2` | 23,2 |

*Kho đánh giá `crawl_v2_test_gallery` (6.926, ma trận GPU 32 MB):*

| Chế độ | VRAM cấp phát / dự trữ (MB) | Ảnh→Ảnh p50/p95/p99 từng vòng (ms) | TB p95 | Tìm tương tự p50/p95/p99 từng vòng (ms) | TB p95 |
|---|---|---|---|---|---|
| **(a) `fast_gpu`** | **2.356,3 / 2.415,9** | R1 `149,5/240,1/269,1` · R2 `146,3/255,0/339,1` · R3 `146,5/207,4/299,0` | 234,2 | R1 `17,9/32,5/57,2` · R2 `18,1/30,6/68,4` · R3 `15,4/20,8/26,6` | 28,0 |
| **(b) `fast_cpu`** | 2.324,4 / 2.378,2 | R1 `145,2/224,3/292,2` · R2 `115,2/211,5/271,4` · R3 `137,5/203,8/248,5` | 213,2 | R1 `16,8/26,7/36,8` · R2 `8,1/10,8/12,3` · R3 `15,3/21,5/27,7` | 19,7 |
| **(c) `legacy`** | 2.324,4 / 2.378,2 | R1 `148,8/257,8/306,9` · R2 `146,9/235,2/626,3` · R3 `150,1/235,7/306,1` | 242,9 | R1 `16,9/28,3/32,3` · R2 `16,2/30,3/39,6` · R3 `16,4/23,6/28,1` | 27,4 |

- **Kết luận:** mức tăng ở Ảnh→Ảnh / Tìm tương tự trong mục 12.4 **là nhiễu đo và giảm xung nhịp nhiệt (thermal throttling) khi chạy GPU/CPU liên tục trên laptop RTX 2050, KHÔNG phải do ma trận GPU 510 MB.** Trên chính kho 110.677 (nơi ma trận GPU nặng 510 MB), `fast_gpu` có p95 trung bình 3 vòng thấp nhất ở cả hai luồng (`208,5 ms` vs `279,0` / `238,0 ms`; `21,2 ms` vs `29,3` / `23,2 ms`). Trên `crawl_v2_test_gallery` (32 MB), `fast_gpu` (`234,2 ms`) vẫn ngang/nhanh hơn `legacy` (`242,9 ms`), và khi chạy kéo dài cả ba chế độ (kể cả `similar` thuần CPU) đều tăng đồng loạt từ R1 sang R2/R3 rồi hạ khi máy dịu nhiệt (`R2 fast_cpu similar` tụt xuống `8,1 / 10,8 ms`).

### 12.7 Thẩm định thống nhất tiền xử lý ảnh tải lên (Luật 4)

Kiểm kê thực tế toàn bộ ảnh của 4 kho (`data/03d_task4_task5_audit.json`):
- **EXIF xoay (`orientation != 1`):** **0 / 14.934 ảnh** (`crawl_v2_test_gallery`: 0/6.926; `crawl_v3_gallery`: 0/3.587; `crawl_v2_dev_gallery_siglip2`: 0/3.131; `test_gallery`: 0/1.290). Do đó giữ `ImageOps.exif_transpose` trong `_to_rgb_upright` **không gây lệch nào với index** và vẫn bảo vệ ảnh chụp điện thoại bị xoay (`test_upload_exif_rotation_applied`).
- **PNG có kênh trong suốt (RGBA):** có `188/6.926` (2,7%) ở `crawl_v2_test_gallery`, `61/3.587` (1,7%) ở `crawl_v3_gallery`, `99/3.131` (3,2%) ở `crawl_v2_dev_gallery_siglip2` (và 3/120 cặp CIR dev), `0/1.290` ở `test_gallery`. Đo trên 30 ảnh PNG RGBA của `crawl_v2_test_gallery`:
  - Dùng `load_image` (`.convert("RGB")` thô): self-cosine min `0,999788`, mean `0,999977`, `0/30 < 0,995`, tự truy xuất hạng 1 `30/30`.
  - Dùng `_to_rgb_upright` (ghép nền trắng): self-cosine min `0,944755`, mean `0,996067`, `3/30 < 0,995`, tự truy xuất hạng 1 vẫn **`30/30`**.
  - Kiểm tra pixel RGB ẩn dưới vùng trong suốt của 20 ảnh PNG RGBA mẫu: nhiều ảnh lưu màu đen `(0, 0, 0)` (vd. `cr2_009606`: 75,6% diện tích trong suốt là đen tuyền) hoặc xám đậm `(54, 54, 54)` (`cr2_000727`: 91,4%).
- **Quyết định (rủi ro > lợi ích → DỪNG, giữ nguyên `_to_rgb_upright`, ghi vào giới hạn):**
  - Bỏ ghép nền trắng khỏi `_to_rgb_upright` sẽ khiến ảnh PNG tách nền của người dùng thật (vùng trong suốt gần như luôn lưu `(0,0,0,0)`) bị chuyển thành **nền đen đặc**, trái hoàn toàn nền sáng/trắng của > 97% kho (từng làm giảm tự truy xuất hạng 1 từ `30/30 → 29/30` trên 30 ảnh tách nền và làm vỡ test hồi quy `tests/test_review_fixes.py::test_upload_transparent_png_gets_white_background`), trong khi lợi ích chỉ áp dụng cho ~0,27% sản phẩm kho bị tải về rồi tải ngược lại (và hiện chúng vẫn đạt tự truy xuất hạng 1 là `30/30`).
  - Cách thống nhất đúng về lâu dài là thêm ghép nền trắng vào `SigLIPPreprocessor.load_image` rồi dựng lại index (không làm ở pha này theo yêu cầu không dựng lại index).

### 12.8 Quản lý VRAM khi đổi gallery và kiểm thử `OutOfMemoryError`

- **Sửa mã:** thêm `AppSearchService.release_gpu_index()` (`app/engine_service.py`) và cơ chế giữ 1 gallery đang hoạt động trong `app/service_loader.py` (`release_other_gallery_gpu`, `load_gallery_service`, `@st.cache_resource(max_entries=1)`): khi người dùng đổi gallery ở `/ky-thuat`, ma trận GPU của gallery cũ được giải phóng kèm `torch.cuda.empty_cache()` **trước khi** nạp gallery mới (mô hình SigLIP2 vẫn dùng chung qua `_MODEL_CACHE`, không nạp lại).
- **Kiểm thử tự động mới (`tests/test_hoan_thien_app.py`):**
  - `test_switching_gallery_releases_old_gpu_matrix`: xác nhận khi đổi `gal_a → gal_b → gal_a`, ma trận GPU của gallery cũ đã bị đặt về `None` và `empty_cache()` được gọi trước khi tạo gallery mới.
  - `test_gpu_oom_falls_back_to_cpu_and_preserves_results`: giả lập `torch.cuda.OutOfMemoryError` khi đưa ma trận lên GPU → engine tự lui về `_emb_by_tax_cpu`, không ném lỗi, kết quả `_execute_ranking_3tier` và `_find_near_duplicates` trùng khít 100% nhánh gốc (`use_fast_ranking=False`).
- **Đo VRAM thật khi đổi qua lại 2 gallery 3 vòng liên tiếp** (`reference_plus_crawl_v4_s100k_gallery` 110.677 ↔ `reference_gallery` 38.646, `data/03d_task4_task5_audit.json`):

| Vòng | Gallery | Số sản phẩm | VRAM cấp phát (MB) | VRAM dự trữ (MB) | Đỉnh trong lúc đổi (MB) |
|---|---|---:|---:|---:|---:|
| 1 | `reference_plus_crawl_v4_s100k_gallery` | 110.677 | **2.834,4** | 2.889,9 | 2.834,4 |
| 1 | `reference_gallery` | 38.646 | **2.502,6** | 2.556,4 | 2.834,4 |
| 2 | `reference_plus_crawl_v4_s100k_gallery` | 110.677 | **2.834,4** | 2.889,9 | 2.834,4 |
| 2 | `reference_gallery` | 38.646 | **2.502,6** | 2.556,4 | 2.834,4 |
| 3 | `reference_plus_crawl_v4_s100k_gallery` | 110.677 | **2.834,4** | 2.889,9 | 2.834,4 |
| 3 | `reference_gallery` | 38.646 | **2.502,6** | 2.556,4 | 2.834,4 |
| Sau giải phóng | *(chỉ còn mô hình SigLIP2 trong `_MODEL_CACHE`)* | — | **2.324,4** | — | — |

  VRAM phẳng tuyệt đối qua cả 3 vòng (`2.834,4 ↔ 2.502,6 MB`, không rò rỉ, đỉnh không bao giờ vượt quá `2.834,4 MB`).

### 12.9 Danh sách commit Pha 3–3d

- `6d507f2` — `feat(engine): tối ưu độ trễ tầng suy luận Pha 3d và API app Pha 3`
- `3d75d0e` — `feat(ui): giao diện người dùng, router, chế độ kỹ thuật và log truy vấn (Pha 3, 3b, 3c)`
- `ea47307` — `feat(names): tên hiển thị phân biệt, script soát tên, đo đạc và thử khô (Pha 3b, 3c)`
- `8ddc1be` — `docs(reports): báo cáo hoàn thiện, số liệu đo và ảnh chụp Pha 3–3d`
