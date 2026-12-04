# 03b — Thiết kế giao diện cho người dùng thật (Bước 1, chờ duyệt)

Pha 3b · 04/12/2026 · commit gốc `98639e5` (Pha 3 chưa commit) · seed 42.
Bước này **chưa sửa code**. Mọi số liệu dưới đây lấy từ dữ liệu trên máy (lệnh kiểm tra ghi ở mục 8). Chưa đo độ trễ hay độ khớp: các mục đó ghi **CHƯA ĐO** và có kế hoạch đo ở Bước 3.

Nguyên tắc giữ nguyên:
- Không đổi hành vi của `config_id` nào. Router chỉ gọi lại các hàm engine đang có: `search_text_to_image`, `search_image_to_image`, `search_cir_catalog`, `search_cir_upload`, `search_similar_by_item`.
- Mọi thay đổi khác nằm ở tầng hiển thị: lọc bỏ, ẩn, đặt tên.
- Hash Guard, `SigLIPPreprocessor` và log độ trễ giữ như Pha 3.

---

## 1. Bảng ánh xạ vấn đề → giải pháp

| # | Vấn đề | Giải pháp | Nơi sửa |
|---|---|---|---|
| V1 | Thanh bên lộ chi tiết kỹ thuật | Chế độ người dùng không có thanh bên (`initial_sidebar_state="collapsed"`, không vẽ gì vào sidebar). Mọi thứ của V1 chuyển sang trang kỹ thuật (mục 6). | `app/main.py`, `app/pages/1_Che_do_ky_thuat.py` |
| V2 | 4 tab khó hiểu, nhãn "Tính năng thử nghiệm" ở đầu | Một thanh tìm kiếm duy nhất, router tự chọn luồng (mục 2). Cảnh báo giới hạn chỉ hiện một dòng nhỏ dưới kết quả đổi thuộc tính: "Kết quả đổi thuộc tính có thể chưa chính xác". | `app/search_router.py`, `app/components/search_bar.py` |
| V3 | CIR Catalog bắt gõ mã sản phẩm | Nút "Mẫu này nhưng…" trên mỗi thẻ và trang chi tiết; mã lấy tự động từ thẻ. Người dùng không bao giờ thấy hay gõ mã. | `app/components/modify_dialog.py` |
| V4 | Điểm thô, thang khác nhau giữa các luồng | Chế độ người dùng không hiện điểm. Nhãn độ phù hợp: **đề xuất chỉ hiện thứ hạng**, vì engine chưa có ngưỡng độ phù hợp nào có cơ sở (mục 5). Điểm thô chỉ có ở chế độ kỹ thuật. | `app/components/result_grid.py` |
| V5 | Tên gần như trùng nhau | Tên phân biệt ghép từ metadata thật theo nguồn: tên trang bán, thuộc tính gốc của Myntra, nhãn thuộc tính của Shopping100k (mục 4). Trường nào không có thì bỏ. | `app/display_names.py`, `scripts/build_display_meta.py` |
| V6 | Lộ mã nội bộ, "Nguồn: reference_gallery", "Không xác định" | Chế độ người dùng không hiện `item_id`, tên gallery hay nguồn. Trường thiếu thì ẩn cả dòng. "Shopping100k" là tên bộ dữ liệu, không phải thương hiệu, nên ẩn. "Xem trên cửa hàng" hiện cho 8.501/8.501 sản phẩm crawl có `product_url`. Không hiện giá (mục 4.4). | `result_grid.py`, `product_detail.py` |
| V7 | Ảnh→Ảnh trả về chính ảnh truy vấn | Ảnh mẫu lấy từ kho: router biết `item_id` nên loại đúng mục đó. Ảnh tải lên: loại các kết quả có cosine ≥ `NEAR_DUPLICATE_COSINE` (0,995, hằng số đã hiệu chỉnh trong `engine_service.py`). Mục bị loại hiện riêng ở khối "Ảnh bạn chọn". Router lấy dư `K_UI + 5` rồi cắt nên vẫn đủ `K_UI`. Áp dụng cho Ảnh→Ảnh và "Tìm mẫu tương tự". | `search_router.py` |
| V8 | Câu ngoài lĩnh vực vẫn hiện 10 sản phẩm | Khi `_out_of_domain` = True: ẩn lưới, hiện thông báo, ô danh mục và nút "Vẫn xem kết quả". Ảnh tải lên có cosine top-1 < `FASHION_MIN_TOP1_COSINE_BY_GALLERY` (ngưỡng đã có, theo gallery và checkpoint) thì hiện "Ảnh có vẻ không phải sản phẩm thời trang" + nút "Vẫn xem kết quả". Engine vẫn được gọi như cũ, chỉ đổi cách hiển thị. | `search_router.py`, `result_grid.py` |
| V9 | Thanh trượt 1–100 ở thanh bên, câu giải thích dài | Bỏ thanh trượt. Router luôn lấy `K_UI` ứng viên (đề xuất 100, chốt sau khi đo), hiện 20 thẻ + nút "Xem thêm" (+20). Bộ lọc dạng chip ngay trên lưới, kèm số lượng. | `search_router.py`, `result_grid.py` |
| V10 | Chữ tiếng Anh của Streamlit, "200MB per file" | Đặt `server.maxUploadSize = 10` trong `.streamlit/config.toml`: Streamlit tự hiện "10MB" và chặn tệp lớn hơn, khớp giới hạn engine. Dùng CSS ẩn chữ mặc định trong ô tải ảnh, thay bằng nhãn tiếng Việt "Kéo thả hoặc chọn ảnh (JPG, PNG, WEBP, tối đa 10 MB)". Ô tìm kiếm không dùng `st.form`, nên dòng "Press Enter to submit form" không còn. Chuỗi nào không thay được sẽ liệt kê trong báo cáo Bước 5. | `.streamlit/config.toml`, `search_bar.py` |
| V11 | Chip "váy hoa nữ" sáng nhưng kết quả là áo sơ mi nam | Xem lại mã: chip **không có trạng thái "đang chọn"**. Màu viền xanh là kiểu `:hover` trong CSS cũ (`border-color: #4C8BF5`). Ở ảnh `app_pagination.png`, script chụp vừa bấm "Trang sau"; trang cuộn lại nên con trỏ chuột nằm đúng trên chip. **Nguyên nhân khả dĩ, chưa xác minh**; sẽ chụp lại để xác minh ở Bước 2. Thiết kế mới: chip tô theo trạng thái (`active_query == chip`), viền hover dùng màu khác màu "đang chọn". | `search_bar.py`, CSS |
| V12 | Popover rồi mới tới nút chi tiết | Bỏ popover. Ảnh và tên của thẻ là một vùng bấm, mở hộp chi tiết ngay (nút trong suốt phủ lên ảnh bằng CSS theo `st.container(key=…)`). | `result_grid.py` |
| V13 | Nền tối, chữ xám nhỏ, chưa thử điện thoại | Chủ đề sáng, một màu nhấn, chữ thân 16 px, kiểm tương phản WCAG AA bằng script. Ở bề rộng ≤ 480 px lưới chuyển 2 cột (CSS media query trên `stHorizontalBlock`). Chụp ở 1440×900 và 390×844. | `.streamlit/config.toml`, `app/ui_style.py` |

---

## 2. Router: đầu vào → hàm engine → config_id

| Người dùng nhập | Hàm engine (giữ nguyên) | config_id | top_k | Hậu xử lý ở router (chỉ hiển thị) |
|---|---|---|---|---|
| Chỉ chữ | `search_text_to_image` | `DEFAULT_T2I_CONFIG` (`cfg_v5_11`) | `K_UI` | Cờ ngoài lĩnh vực (`_out_of_domain`, giữ nguyên hàm Pha 3) |
| Chỉ ảnh (tải lên hoặc ảnh mẫu) | `search_image_to_image` | `model_only` (cố định trong engine) | `K_UI + 5` | Bỏ ảnh truy vấn / ảnh gần trùng (V7), cờ "không phải thời trang" (V8) |
| Ảnh + chữ | `search_cir_upload` | `DEFAULT_CIR_CONFIG` (`cir_v1_08`) | `K_UI` | Engine đã tự loại ảnh gần trùng; dòng "có thể chưa chính xác" |
| "Tìm mẫu tương tự" trên thẻ | `search_similar_by_item` | `model_only` (như Pha 3) | `K_UI` | Engine đã bỏ chính nó; hiện thẻ gốc ở khối "Sản phẩm bạn chọn" |
| "Mẫu này nhưng…" + nút nhanh / câu gõ | `search_cir_catalog(product_id=<từ thẻ>)` | `DEFAULT_CIR_CONFIG` | `K_UI` | Engine đã bỏ sản phẩm gốc; dòng "có thể chưa chính xác" |

- **Router là hàm thuần**: `route(text, image, image_item_id, action) -> SearchPlan(stream, fn_name, config_id, top_k, kwargs)`. Pytest kiểm tra được mà không cần nạp mô hình.
  - Chữ rỗng và không có ảnh: không gọi engine, hiện "Hãy gõ món đồ bạn muốn tìm".
  - Chữ chỉ có khoảng trắng: coi như rỗng.
- **Ảnh + chữ** luôn đi CIR Upload. `search_cir_upload` bắt buộc có câu chỉnh sửa (`_require_text`), nên "chỉ ảnh" không được đi nhánh này.
- **"Mẫu này nhưng…" chỉ hiểu một phần câu.** Với `cir_v1_08` (họ V07), câu chỉnh sửa **chỉ đi qua parser v3**, không qua text encoder (`engine_service.py`, nhánh `V07_FAMILY`). Vì vậy:
  - Thứ có tác dụng: màu, giới tính, loại sản phẩm, phủ định ("không phải màu đen").
  - Parser **không có thuộc tính tay áo** (tìm `tay ngắn|tay dài|sleeve` trong `src/serve/` không thấy). Đề xuất **bỏ nút nhanh "tay ngắn/dài"** mà prompt gợi ý: có nút sẽ khiến người dùng tưởng hệ thống đổi được tay áo trong khi kết quả không đổi.
  - Ô gõ tự do vẫn có, kèm dòng nhỏ "Hiện hệ thống hiểu: màu, giới tính, loại sản phẩm".
- Nút đổi màu chỉ hiện các màu mà kho **có hàng** cho đúng loại + giới của sản phẩm đó. Số lượng đếm từ `id_map` (cùng cách `_colour_supply`), tối đa 8 màu nhiều hàng nhất.
- Log:
  - Router gọi `log_query` với `stream` = luồng thật (`text_to_image`, `image_to_image`, `cir_upload`, `similar`, `cir_catalog`) và thêm trường `entry="router"` để phân biệt với tab cũ.
  - Ở chế độ người dùng `log_text=False`: chỉ ghi luồng, ms, số kết quả, ok/lỗi.

---

## 3. Wireframe

### 3.1 Màn hình đầu (chưa tìm)
```
┌──────────────────────────────────────────────────────────────────────┐
│  Tìm đồ thời trang                                                     │
│  Gõ món đồ bạn muốn tìm, có dấu hay không dấu đều được, hoặc tải ảnh lên│
│ ┌──────────────────────────────────────────────┐ ┌────────┐ ┌───────┐ │
│ │ vd. áo sơ mi nam kẻ caro xanh                 │ │📷 Ảnh  │ │  Tìm  │ │
│ └──────────────────────────────────────────────┘ └────────┘ └───────┘ │
│  Thử:  (áo sơ mi nam) (váy hoa nữ) (giày thể thao nam) (túi xách đỏ)   │
│        (dong ho nu mau den) (quần jean nữ)                              │
│                                                                        │
│  Danh mục                                                              │
│  ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐ ┌─────┐       │
│  │ img │ │ img │ │ img │ │ img │ │ img │ │ img │ │ img │ │ img │       │
│  │ Áo  │ │Quần │ │Váy/ │ │Giày │ │ Túi │ │Đồng │ │Kính │ │Phụ  │       │
│  │     │ │     │ │ Đầm │ │     │ │     │ │ hồ  │ │     │ │kiện │       │
│  └─────┘ └─────┘ └─────┘ └─────┘ └─────┘ └─────┘ └─────┘ └─────┘       │
│  Tìm gần đây:  [áo khoác nữ ✕] [ảnh đã tải 14:05 ✕]   Xóa tất cả        │
│ ────────────────────────────────────────────────────────────────────── │
│  Hệ thống lưu thời gian xử lý mỗi lần tìm (không lưu câu tìm, không lưu ảnh). │
└──────────────────────────────────────────────────────────────────────┘
```
- **Ô danh mục:** bấm vào là chạy truy vấn chữ tương ứng ("áo", "quần"…) qua đúng router (T2I, `cfg_v5_11`).
  - Ảnh đại diện được chọn một lần bằng script, không chọn tay: sản phẩm crawl hoặc Myntra có ảnh tồn tại, gần tâm (trung bình vector) của danh mục nhất.
  - Kết quả ghi `app/assets/category_tiles.json`, chỉ lưu `item_id` + hash `id_map` của gallery; đổi gallery thì tự ẩn ô.
- **Chip:** tô màu khi trùng truy vấn đang hiển thị (V11).
- **Lịch sử:** tối đa 5 mục trong `st.session_state`, mất khi đóng trình duyệt, không ghi đĩa.

### 3.2 Đã chọn ảnh (thanh tìm kiếm)
```
│ ┌────┐ ┌──────────────────────────────────────┐ ┌──────┐ ┌──────┐ │
│ │thumb│✕│ Thêm mô tả nếu muốn đổi màu/kiểu,    │ │📷 Đổi│ │ Tìm  │ │
│ └────┘ │ ví dụ: nhưng màu đỏ                  │ └──────┘ └──────┘ │
```

### 3.3 Kết quả
```
│  [thanh tìm kiếm như trên]                                              │
│  Kết quả cho "áo sơ mi nam kẻ caro" · 100 sản phẩm                      │
│  Giới tính: (Nam 92) (Unisex 8)   Loại: (Áo sơ mi 97) (Áo thun 3)        │
│  Màu: (Xanh dương 41) (Xanh navy 22) (Đỏ 9) …  Thương hiệu: (Turtle 6) … │
│ ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐ ┌────────┐                  │
│ │  ảnh   │ │  ảnh   │ │  ảnh   │ │  ảnh   │ │  ảnh   │   ← bấm ảnh/tên  │
│ │        │ │        │ │        │ │        │ │        │     = chi tiết   │
│ │1 Áo sơ │ │2 Aristi│ │3 …     │ │ …      │ │ …      │                  │
│ │mi nam  │ │no · Áo │ │        │ │        │ │        │                  │
│ │kẻ caro,│ │sơ mi   │ │        │ │        │ │        │                  │
│ │tay dài │ │dài tay │ │        │ │        │ │        │                  │
│ │Turtle  │ │        │ │        │ │        │ │        │                  │
│ │[Tương tự][Mẫu này nhưng…]  …                                         │
│ └────────┘ └────────┘ …  (4 hàng × 5 = 20 thẻ)                          │
│                    [ Xem thêm (còn 80) ]                                 │
│  (luồng đổi thuộc tính) Kết quả đổi thuộc tính có thể chưa chính xác.   │
```
- Số thứ hạng nhỏ ở góc thẻ. Không có điểm, mã hay nguồn.
- Thương hiệu chỉ hiện khi có và không phải tên bộ dữ liệu.
- Ảnh có `alt` = tên phân biệt.
- Điện thoại (≤ 480 px): 2 cột, nút cao ≥ 44 px, chip cuộn ngang.

**Cập nhật đợt sửa trước buổi thử 03c:**
- **Thẻ gọn (C3):** thẻ chỉ còn ảnh (số thứ hạng nhỏ ở góc), tên (tối đa 2 dòng), thương hiệu. Bấm vào bất kỳ đâu trên thẻ là mở chi tiết (một nút trong suốt phủ cả thẻ, có viền khi dùng bàn phím). "Tìm mẫu tương tự" và "Mẫu này nhưng…" chỉ còn ở trang chi tiết.
- **Bộ lọc một hàng:** mỗi nhóm (Giới tính, Loại, Màu, Thương hiệu) là một nút; bấm nút mở danh sách chip kèm số lượng. Nút ghi số giá trị đang chọn, ví dụ "Thương hiệu (1)", và được tô màu khi có chọn. Có nút "Bỏ lọc" khi đang lọc.
- **Quy tắc ẩn nhóm lọc (C8):** một nhóm được hiện khi trong danh sách kết quả nó có **từ 2 giá trị trở lên**, hoặc khi nhóm đó **đang có giá trị được chọn** (để người dùng còn bỏ chọn được). Nhóm chỉ có 1 giá trị bị ẩn, vì lọc theo nó không làm danh sách thay đổi. Hàm `visible_filter_fields` (`app/components/result_grid.py`), có test.
- **Thứ tự trang Ảnh→Ảnh (C1):** khối "Sản phẩm này có trong kho" → tiêu đề "Sản phẩm giống ảnh của bạn · N" → bộ lọc → lưới. Không còn ảnh thu nhỏ lặp lại cạnh tiêu đề. Khối "Sản phẩm bạn chọn" của "Tìm mẫu tương tự" / "Mẫu này nhưng…" cũng đứng trước tiêu đề.
- **Câu đã hiểu (C7):** khi engine khôi phục dấu cho câu gõ không dấu, tiêu đề là *Kết quả cho "áo sơ mi nam màu xanh" (bạn gõ: ao so mi nam mau xanh)*. Câu trong ngoặc kép là đúng câu engine đã mã hóa (mục 11 của `03b_giao_dien_nguoi_dung.md`).

### 3.4 Ảnh→Ảnh / Tìm tương tự (V7)
```
│  Ảnh bạn chọn                                                           │
│  ┌──────┐  Áo sơ mi nam kẻ caro, tay dài — Turtle                       │
│  │ ảnh  │  (sản phẩm này có trong kho: đã bỏ khỏi danh sách bên dưới)   │
│  └──────┘                                                               │
│  Sản phẩm tương tự · 100                                                │
│  [lưới như 3.3]                                                         │
```

### 3.5 Trang chi tiết (hộp thoại `st.dialog`, rộng)
```
┌──────────────────────────────────────────────────────────────────┐
│ ┌──────────────┐  Aristino · Áo sơ mi dài tay nam Regular Fit       │
│ │              │  Loại: Áo sơ mi · Màu: Trắng · Giới tính: Nam      │
│ │   ảnh lớn    │  Mô tả: Áo sơ mi nam màu xanh navy. Ảnh chụp một   │
│ │              │  người đàn ông mặc áo sơ mi kẻ caro…  (chỉ khi có)  │
│ └──────────────┘  [Xem trên cửa hàng ↗] (chỉ khi có URL)            │
│                   [Mẫu này nhưng…]                                  │
│  Sản phẩm tương tự                                                  │
│  ┌───┐┌───┐┌───┐┌───┐┌───┐  (10 sản phẩm, bỏ chính nó; bấm = mở      │
│  └───┘└───┘└───┘└───┘└───┘   chi tiết sản phẩm đó)                  │
└──────────────────────────────────────────────────────────────────┘
```

### 3.6 "Mẫu này nhưng…" (hộp thoại nhỏ)
```
┌───────────────────────────────────────────────────────┐
│ ┌────┐ Áo sơ mi nam kẻ caro màu xanh navy                │
│ │ảnh │ Bạn muốn đổi gì?                                 │
│ └────┘                                                  │
│ Màu khác:  (Đỏ) (Trắng) [Đen] (Xanh lá) (Hồng) …        │
│            ↑ chỉ các màu kho có cho Áo sơ mi · Nam       │
│ Giới tính: (Cho nữ)        ↑ chỉ hiện giới khác giới gốc │
│ Hoặc gõ thêm: [ nhưng màu be, không phải màu đen  ]      │
│ Bấm để chọn (bấm lại để bỏ), rồi bấm Tìm.                │
│ Hiện hệ thống hiểu: màu, giới tính, loại sản phẩm.       │
│                                         [ Hủy ] [ Tìm ]  │
└───────────────────────────────────────────────────────┘
```
**Hành vi đã chọn (đợt sửa trước buổi thử 03c): bấm nút = CHỌN, rồi bấm Tìm.**
- Nút màu và nút giới tính là chip chọn một (`st.pills`, `selection_mode="single"`). Chip được chọn tô màu nhấn; bấm lại chip đó để bỏ chọn. Mỗi nhóm chọn tối đa một giá trị.
- Có thể chọn cả màu và giới tính, và gõ thêm vào ô chữ. Câu gửi engine là các phần nối bằng ", ", ví dụ "nhưng màu đen, nhưng cho nữ". Parser v3 đọc được cả hai thuộc tính (có test).
- **Tìm** chạy `search_cir_catalog` với `DEFAULT_CIR_CONFIG`. Chưa chọn và chưa gõ gì thì Tìm báo "Hãy chọn một màu / giới tính ở trên hoặc gõ điều bạn muốn đổi".
- **Hủy** đóng hộp, không tìm. Hai nút cùng cỡ (110 px), căn phải, Hủy bên trái Tìm.
- Mở lại hộp cho cùng sản phẩm thì bắt đầu từ trạng thái chưa chọn.
- Lý do chọn cách này thay vì "bấm là tìm ngay": người dùng thấy rõ mình đã chọn gì trước khi tìm, và kết hợp được màu với giới tính trong một lần tìm. Đổi lại cần thêm một lần bấm.
- Hộp chỉ mở từ trang chi tiết sản phẩm (thẻ kết quả không còn nút riêng, mục 3.3).

### 3.7 Trạng thái rỗng / ngoài lĩnh vực / lỗi
```
Ngoài lĩnh vực (V8):
│  Chưa nhận ra món đồ thời trang trong "thời tiết hôm nay thế nào".     │
│  Thử gõ tên món đồ (áo, quần, váy, giày, túi, đồng hồ…) hoặc chọn:     │
│  [ô danh mục như 3.1]                                                   │
│  [Vẫn xem kết quả]                                                      │

Rỗng sau lọc:
│  Chưa có sản phẩm phù hợp — thử bỏ bớt bộ lọc.  [Bỏ tất cả bộ lọc]      │

Đang tìm:  spinner "Đang tìm…"
Lỗi: giữ thông báo thân thiện của Pha 3 (show_search_error), chi tiết kỹ thuật chỉ ở chế độ kỹ thuật.
```

### 3.8 Chế độ kỹ thuật
```
URL: http://<máy>:8501/ky-thuat   (liên kết "Chế độ kỹ thuật" chỉ hiện ở chân trang khi mở kèm ?dev=1)
┌ sidebar (y như Pha 3) ─┐ ┌ 4 tab cũ (Văn bản / Hình ảnh / Kết hợp Catalog / Kết hợp Tải lên) ┐
│ Bộ sưu tập (gallery)   │ │ điểm thô, mã sản phẩm, nguồn, cosine/bonus, popover cũ           │
│ Tốt nhất / baseline    │ │                                                                  │
│ config_id              │ ├ tab "Độ trễ": bảng p50/p95/p99 theo luồng từ summarize_query_log │
│ Số lượng kết quả 1–100 │ │ tab "Hệ thống": Hash Guard, checkpoint SHA, số vector, HNSW      │
│ Công tắc lưu câu log   │ └──────────────────────────────────────────────────────────────────┘
└────────────────────────┘
```
- Dùng `st.navigation([...], position="hidden")` (Streamlit 1.65) để thanh điều hướng đa trang không hiện cho người mua.
- Trang kỹ thuật gọi lại nguyên `render_sidebar` và 4 hàm `render_tab_*` cũ. Không xóa tab cũ.
- Việc ẩn này **chỉ để gọn giao diện, không phải bảo mật**. Ai biết URL vẫn mở được; ghi rõ trong báo cáo.

---

## 4. Tên phân biệt, thương hiệu, mô tả, URL (V5, V6)

### 4.1 Dữ liệu có thật trong kho mặc định (`reference_plus_crawl_v4_s100k_gallery`, 110.677 sản phẩm)

| Nguồn | Số SP | Tên / đặc điểm có sẵn | Thương hiệu | URL cửa hàng | Mô tả dense caption |
|---|---:|---|---|---|---|
| Shopping100k | 63.910 | `productDisplayName` chỉ là "Trousers Women". Có nhãn thuộc tính của bộ dữ liệu (`data/Shopping100k/Attributes/*.txt`): họa tiết 53.295, tay áo 45.307, chất liệu 33.859, cổ (`neckline`) 29.540, cổ áo (`collar`) 15.627 | **Không**: trường `brand` = "Shopping100k" là tên bộ dữ liệu → ẩn | Không | Không |
| Myntra | 38.266 | `data/fashion-dataset/styles/<id>.json` có đủ 38.266/38.266: `brandName`, `productDisplayName` tiếng Anh, `articleAttributes` (Pattern, Sleeve Length, Fabric, Collar, Fit…) | Có (`brandName`) | Không (chỉ có đường dẫn tương đối của Myntra, không phải URL đầy đủ → không dùng) | 3.155 SP (shard `data/catalog/captions/*.parquet`, InternVL2-2B + Vintern, `caption_vi`) |
| Bộ crawl đầu tiên (dev + test) + crawl_v4 | 8.501 | `product_name` tiếng Việt thật của trang bán | Có | **8.501/8.501** (`product_url` trong `raw_crawled.jsonl`) | Không |

### 4.2 Quy tắc ghép tên (`app/display_names.py`, hàm thuần)

`tên = [loại tiếng Việt + giới] + [≤ 2 đặc điểm] + [màu]`. Thương hiệu hiện ở **dòng riêng** dưới tên để tên không bị cắt.
- **Sản phẩm crawl:** dùng `product_name` đã làm sạch:
  - bỏ mã SKU dạng `BAK93837 -`, `ALS428S0H2`;
  - bỏ hậu tố " - PANTIO" trùng thương hiệu;
  - thu gọn khoảng trắng;
  - cắt ≤ 60 ký tự ở ranh giới từ.
  - Không thêm màu nếu tên đã chứa màu.
- **Myntra:** loại/giới/màu từ nhãn (`translate_*` đã có); đặc điểm lấy từ `articleAttributes` qua bảng dịch cố định EN→VI:
  - Pattern: Checked → kẻ caro, Striped → kẻ sọc, Printed → in họa tiết, Floral → họa tiết hoa…
  - Sleeve Length: Long Sleeves → tay dài, Short Sleeves → tay ngắn, Sleeveless → sát nách
  - Fabric: Cotton → cotton, Denim → denim…
  - Collar/Neck: Polo → cổ polo, V-Neck → cổ tim, Round Neck → cổ tròn…
  - **Giá trị không có trong bảng dịch thì bỏ**, không dịch máy, không đoán.
- **Shopping100k:** như Myntra nhưng đặc điểm lấy từ nhãn số trong `Attributes/*.txt`, ánh xạ theo `data/Shopping100k/Readme`.
  - Phát hiện lạ: `neckline = 8` ("Square" theo Readme) chiếm 19.130/29.540 → nghi Readme lệch nhãn hoặc 8 là giá trị mặc định.
  - **Trước khi dùng, xem thủ công 20 ảnh cho mỗi thuộc tính** (seed 42). Thuộc tính nào nhãn không khớp ảnh thì không dùng, ghi vào báo cáo.
  - "Plain"/"Regular" (trơn/vừa) không đưa vào tên vì không giúp phân biệt.
- **Không bao giờ** sinh "Không xác định", "N/A", mã nội bộ. Tên ≤ 60 ký tự. Pytest kiểm tra cả ba điều này.
- **Tính trước, không tính lúc tìm:** `scripts/build_display_meta.py` đọc các nguồn trên, ghi `index/display_meta/<gallery>.json` (thư mục mới, không ghi vào thư mục index cũ):
  - Nội dung: `item_id → {name, brand, features, desc, url}` + SHA-256 của `id_map.json`.
  - App nạp tệp này; hash lệch hoặc thiếu tệp thì lùi về `product_name_vi` như Pha 3.
  - Gallery khác (chế độ kỹ thuật) dùng cách cũ.

### 4.3 Thước đo cho V5 (đo ở Bước 3)
Tỉ lệ tên khác nhau trong top-20 của 30 truy vấn `crawl_v2_dev`, trước và sau (**CHƯA ĐO**). Shopping100k nhiều sản phẩm chỉ có "trơn", nên tên vẫn có thể trùng; báo con số thật, không thêm số thứ tự giả để khác tên.

### 4.4 Giá
Crawl có trường `price` nhưng không tin được: ví dụ `cr2_000002` có `price = "3390000461200026"` (nhiều giá dính liền), crawl_v4 thiếu 290/2.246. Prompt cũng đã để giá ngoài phạm vi. **Không hiện giá**; ghi vào hướng phát triển.

---

## 5. Nhãn độ phù hợp (V4) — đề xuất và cơ sở

**Hiện trạng:** `engine_service.py` có hai loại ngưỡng, **không loại nào là ngưỡng độ phù hợp**:
1. `NEAR_DUPLICATE_COSINE = 0,995`: chỉ để phát hiện ảnh trùng.
2. `FASHION_MIN_TOP1_COSINE_BY_GALLERY`: SigLIP2 là 0,45 / 0,60 / 0,65 theo gallery; chỉ để nhận biết ảnh có thuộc lĩnh vực thời trang hay không.

**Vì sao không suy ra được nhãn từ điểm:**
- T2I/CIR: `final_score` = cosine + thưởng/phạt thuộc tính (ảnh chụp có "Điểm 3,16"), thang không cố định giữa các câu.
- Ảnh→Ảnh: cosine thuần, nhưng phân bố phụ thuộc gallery và checkpoint (chú thích trong engine: trung vị top-1 của SigLIP2 là 0,71 ở test_gallery, 0,83 ở reference_gallery).

**Đề xuất A (khuyến nghị): chỉ hiện thứ hạng, không hiện nhãn.** Đúng quy tắc "không có cơ sở thì chỉ hiện thứ hạng". Không phải đo thêm.

**Phương án B (nếu muốn có nhãn):** hiệu chỉnh trên `crawl_v2_dev`, chỉ cho **Ảnh→Ảnh và Tìm tương tự** (cosine thuần, ground truth là `label_group`).
- Cách làm: vẽ precision theo khoảng cosine trên `crawl_v2_dev_gallery`, chọn ngưỡng tại precision ≥ 0,8 ("Rất giống") và ≥ 0,5 ("Giống").
- Hạn chế:
  - gallery hiệu chỉnh khác gallery người dùng chạy;
  - `crawl_v2_dev` chuyển nhãn **DEV SET** cho việc này;
  - T2I/CIR vẫn chỉ hiện thứ hạng.
- Ngưỡng ghi ở `app/relevance.py` (tầng giao diện, không sửa engine), kèm chú thích nguồn và script `scripts/calibrate_relevance.py`.

---

## 6. Phân trang, lọc, `K_UI` (V9)

- Mỗi lần tìm router gọi engine **một lần** với `top_k = K_UI`, giữ danh sách trong session. Hiện 20 thẻ, "Xem thêm" +20. Lọc và "Xem thêm" chỉ thao tác trên danh sách đã có, không gọi lại engine.
- Chip lọc: Giới tính, Loại, Màu, Thương hiệu, kèm số lượng (dùng lại `filter_options` / `apply_filters` của Pha 3). Không còn câu giải thích dài.
- **Rủi ro đã thấy trong mã:** `_execute_ranking_3tier` lấy pool 200 trước. Nếu còn < `top_k` sản phẩm cùng lĩnh vực thì mở rộng 400 → 800 → **tìm chính xác trên toàn gallery** (`_exact_search`, nhân ma trận 110.677 × 1.152). Như vậy `top_k = 100` có thể (a) chậm hơn rõ rệt với các loại hiếm, (b) đổi top-10 so với `top_k = 10`, đúng như Pha 3 đã ghi.
- **Đo trước khi chốt (Bước 2–3, CHƯA ĐO):**
  1. **Độ trễ:**
     - Điều kiện: qua router, với `K_UI` ∈ {10, 20, 50, 100}, từng luồng (T2I, Ảnh→Ảnh, CIR Upload, CIR Catalog, Tìm tương tự).
     - Quy tắc đo theo AGENTS C.8: warmup 20, `torch.cuda.synchronize()` (đã có trong engine), p50/p95/p99.
     - Truy vấn: câu T2I, ảnh và cặp CIR của `crawl_v2_dev`.
     - Chọn `K_UI` lớn nhất có p95 < 200 ms ở **mọi** luồng. Nếu 100 không đạt thì lùi về 50; nếu cả 20 không đạt thì báo và hỏi.
  2. **Độ khớp đầu danh sách:**
     - So top-10 của danh sách `K_UI` với top-10 của `top_k = 10`, cùng `config_id`, trên `crawl_v2_dev` (T2I: các câu dev; CIR: các cặp dev; Ảnh→Ảnh: các ảnh dev).
     - Báo overlap@10 trung bình, Jaccard, % danh sách trùng hoàn toàn.
     - Số liệu đánh giá chính thức vẫn chạy bằng script với `top_k` cố định, không qua router.
  3. **Hồi quy:**
     - Router với `top_k = 10` so với gọi thẳng hàm tab cũ (cùng `config_id`, cùng `top_k`) trên 30 truy vấn `crawl_v2_dev`.
     - Kỳ vọng 100% trùng cho T2I/CIR vì router chỉ chuyển tham số.
     - Ảnh→Ảnh khác ở đúng các mục gần trùng bị loại (V7); báo số mục bị loại.

---

## 7. Hình thức, tiếp cận, chạy trong mạng LAN

- **Chủ đề sáng** (`.streamlit/config.toml`):
  - nền `#FFFFFF`, nền phụ `#F5F6F8`, chữ `#1F2328`, chữ phụ `#57606A`, màu nhấn `#0B5FD8`;
  - tỉ lệ tương phản sẽ tính bằng script (công thức WCAG) và ghi vào báo cáo; ngưỡng AA 4,5:1 cho chữ thân.
  - CSS tách ra `app/ui_style.py`; chữ thân 16 px, tên thẻ 15 px, không dùng chữ < 13 px.
  - Trang kỹ thuật dùng cùng chủ đề sáng: Streamlit chỉ có một chủ đề mỗi app.
- **Bàn phím:**
  - Enter trong ô chữ = Tìm (`text_input` + `on_change`, không dùng form);
  - nút có nhãn chữ; ảnh có `alt`.
- **Điện thoại:**
  - CSS `@media (max-width: 480px)`: `[data-testid="stHorizontalBlock"]` cho phép xuống dòng, mỗi cột `min-width: calc(50% - .5rem)`;
  - nút ≥ 44 px; thanh tìm kiếm xếp dọc (ô chữ trên, 📷 + Tìm dưới).
  - **Rủi ro:** bộ chọn `data-testid` của Streamlit có thể đổi giữa các phiên bản. Đã cố định `streamlit==1.65` trong `requirements_siglip2.txt`; puppeteer sẽ chụp ở 390×844 để kiểm.
- **LAN:**
  - `scripts/setup_env.ps1 -Lan` chạy với `--server.address 0.0.0.0` và in địa chỉ `http://<IPv4 LAN>:8501`; mặc định vẫn `127.0.0.1`.
  - Tường lửa Windows có thể hỏi quyền lần đầu. Hiện cảnh báo rằng mọi máy cùng mạng truy cập được.

---

## 8. Danh sách tệp

**Mới**
- `app/search_router.py`: `route()` thuần + `run_search()` gọi engine, hậu xử lý V7/V8, log.
- `app/display_names.py`: ghép tên, làm sạch tên crawl, bảng dịch thuộc tính.
- `app/components/search_bar.py`: ô chữ, nút ảnh, thumbnail ✕, chip, lịch sử.
- `app/components/result_grid.py`: lưới 20 + Xem thêm, chip lọc, khối "Ảnh bạn chọn", trạng thái rỗng/ngoài lĩnh vực.
- `app/components/product_detail.py`: hộp chi tiết.
- `app/components/modify_dialog.py`: "Mẫu này nhưng…".
- `app/components/home.py`: màn hình đầu, ô danh mục.
- `app/ui_style.py`: CSS chủ đề sáng + responsive.
- `app/user_app.py`: trang người dùng.
- `app/pages/1_Che_do_ky_thuat.py`: gọi lại sidebar + 4 tab cũ + bảng độ trễ + thông tin hệ thống.
- `scripts/build_display_meta.py` → `index/display_meta/<gallery>.json`.
- `scripts/build_category_tiles.py` → `app/assets/category_tiles.json`.
- `scripts/measure_router_latency.py`, `scripts/check_router_regression.py` → `reports/hoan_thien/data/`.
- `scripts/check_contrast.py` (WCAG).
- `scripts/sus_score.py` (Bước 4).
- `tests/test_hoan_thien_ui.py`.
- `scripts/calibrate_relevance.py`, `app/relevance.py`: chỉ khi chọn phương án B.

**Sửa**
- `app/main.py`: thành bộ điều hướng `st.navigation`; giữ `DEFAULT_GALLERY`, `get_cached_search_service`.
- `.streamlit/config.toml`: chủ đề sáng, `maxUploadSize = 10`.
- `app/components/results_view.py`: tách `filter_options` / `apply_filters` / `paginate` cho cả hai chế độ dùng; không đổi hành vi.
- `scripts/setup_env.ps1`: `-Lan`.
- `scripts/screenshot_app.mjs`: kịch bản mới + viewport điện thoại.
- `README_run.md`: chế độ kỹ thuật, `-Lan`.

**Không sửa:** `app/engine_service.py`, `src/`, `config.yaml`, mọi index cũ, 4 tệp `app/tabs/*.py` (chỉ được gọi lại từ trang kỹ thuật).

**Tư liệu:**
- `reports/hoan_thien/03b_giao_dien_nguoi_dung.md`, `03c_kich_ban_thu_nguoi_dung.md`;
- `figures/ux_before_*.png` (dùng ảnh Pha 3 đã chụp), `figures/ux_after_*.png`.

**Kiểm tra dùng để viết tài liệu này** (chỉ đọc, chạy bằng `.venv_siglip2`):
- Đếm trường không rỗng trong `index/reference_plus_crawl_v4_s100k_gallery/id_map.json`.
- Đối chiếu `item_id` với `data/catalog/captions/*.parquet`, `data/crawl_v{2,4}/raw_crawled.jsonl`, `data/fashion-dataset/styles/*.json`.
- Đếm giá trị ≠ −1 trong `data/Shopping100k/Attributes/{pattern,collar,neckline,sleevelen,fabric,fit}.txt` cho các ảnh có trong gallery.

---

## 9. Cần người dùng quyết định trước Bước 2

1. **Nhãn độ phù hợp:** A — chỉ thứ hạng (khuyến nghị), hay B — hiệu chỉnh trên `crawl_v2_dev` cho Ảnh→Ảnh/Tìm tương tự (bộ dev chuyển nhãn DEV SET cho mục này)?
2. **Gallery đo `K_UI`:** đo trên kho mặc định (nơi người dùng thật chạy, khuyến nghị), hay trên `crawl_v2_test_gallery`? Theo AGENTS C.3, số của kho mặc định không đưa vào báo cáo. Đề xuất chỉ dùng nó để chọn `K_UI`, còn báo cáo ghi độ trễ trên `crawl_v2_test_gallery`.
3. **Nút "tay ngắn/dài"** trong "Mẫu này nhưng…": đồng ý bỏ vì parser v3 không hiểu thuộc tính tay áo (thêm vào parser = logic xếp hạng mới = `config_id` mới, ngoài phạm vi Pha 3b)?
4. **Chế độ kỹ thuật:** trang ẩn `/ky-thuat` + liên kết khi `?dev=1` (khuyến nghị), hay công tắc `?dev=1` ngay trên trang chính?
