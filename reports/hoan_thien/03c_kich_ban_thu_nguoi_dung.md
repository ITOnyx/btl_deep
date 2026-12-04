# 03c. Kịch bản thử giao diện với người dùng

Tài liệu này dùng cho buổi thử trang tìm kiếm mới (Pha 3b) với người mua thật. Mục tiêu là xem người lần đầu dùng có tự làm được các việc chính hay không, không cần ai hướng dẫn.

**Trạng thái: CHƯA ĐO.** Chưa có buổi thử nào. Các bảng kết quả ở mục 9 để trống. Đã chạy thử khô cả 6 nhiệm vụ (mục 5): đều khả thi. Khi có dữ liệu, điền vào hai tệp CSV rồi chạy `scripts/sus_score.py`.

---

## 1. Người tham gia

- **Số người:** 5–8. Nielsen (2000) cho rằng 5 người thường đủ để thấy phần lớn lỗi dễ dùng lớn. Từ 8 người trở lên thì khoảng tin cậy của điểm SUS hẹp hơn.
- **Ai:** người đã từng mua quần áo, giày hay túi trên mạng; có điện thoại hoặc máy tính. Không chọn người trong nhóm làm đề tài, cũng không chọn người đã xem bản demo.
- **Nên có cả:** người dùng điện thoại và người dùng máy tính, nam và nữ, người hay gõ không dấu.
- **Mã hóa:** mỗi người một mã P1, P2… Không ghi tên, số điện thoại hay email vào tệp kết quả.

## 2. Chuẩn bị

| Việc | Ghi chú |
|---|---|
| Máy chạy app | `powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1 -Run`, hoặc `-Lan` nếu người thử dùng điện thoại của mình |
| Trang mở sẵn | `http://<máy>:8501/`. **Không** dùng `?dev=1`, để người thử không thấy liên kết chế độ kỹ thuật |
| Ảnh cho nhiệm vụ 3 | `data/fashion-dataset/images/15970.jpg` (áo sơ mi nam kẻ caro), chép sẵn vào máy hoặc điện thoại của người thử |
| Đồng hồ bấm giờ | tính từ lúc đọc xong nhiệm vụ đến lúc người thử nói "xong" |
| Phiếu ghi | bảng ở mục 7, in một tờ cho mỗi người |
| Phiếu SUS | mục 8, đưa sau khi làm xong 6 nhiệm vụ |

Trước mỗi người: tải lại trang (F5) để xóa "Tìm gần đây" và kết quả của người trước.

## 3. Lời dặn đọc cho người thử

> "Chúng tôi đang thử một trang tìm đồ thời trang, không phải thử anh/chị. Không có câu trả lời sai. Anh/chị cứ làm như đang mua sắm thật, và nếu được thì nói to điều mình đang nghĩ. Tôi sẽ không giúp trong lúc làm, trừ khi anh/chị muốn dừng. Trang không lưu câu tìm hay ảnh của anh/chị. Buổi thử khoảng 15–20 phút."

**Quy tắc cho người điều phối:**
- Không chỉ chỗ bấm, không đọc tên nút.
- Người thử bí quá 3 phút, hoặc nói muốn bỏ: ghi **không xong** rồi chuyển sang nhiệm vụ sau.
- Người thử hỏi: đáp "Anh/chị nghĩ nên làm gì?". Nếu phải gợi ý thì ghi **có trợ giúp** (`assist = 1`).

## 4. Sáu nhiệm vụ

Đọc từng nhiệm vụ đúng như chữ in nghiêng. Không đọc trước nhiệm vụ sau.

| # | Đọc cho người thử | Xong khi | Chức năng được thử |
|---|---|---|---|
| 1 | *"Anh/chị cần một chiếc áo sơ mi nam màu xanh. Hãy tìm và mở xem kỹ một chiếc mình thích."* | Hộp "Chi tiết sản phẩm" của một áo sơ mi nam màu xanh đang mở | Ô tìm chữ, lưới, chi tiết |
| 2 | *"Giờ hãy tìm váy đầm, và chỉ xem váy của thương hiệu IVY moda."* | Lưới chỉ còn sản phẩm IVY moda | Ô danh mục hoặc ô tìm, chip lọc |
| 3 | *"Anh/chị có ảnh một chiếc áo [đưa ảnh 15970.jpg]. Hãy tìm những chiếc áo giống như vậy."* | Có kết quả "Sản phẩm giống ảnh của bạn" | Tìm bằng ảnh, khối "Sản phẩm này có trong kho" |
| 4 | *"Anh/chị thích kiểu áo vừa tìm, nhưng muốn màu đen. Hãy tìm."* | Có kết quả với câu sửa nói về màu đen (mở một sản phẩm → "Mẫu này nhưng…" → chọn "Đen" → Tìm; hoặc gõ "nhưng màu đen" khi ảnh còn gắn) | "Mẫu này nhưng…", tìm ảnh + chữ |
| 5 | *"Tìm một chiếc áo polo của Aristino và mở trang của cửa hàng bán nó."* | Mở được trang cửa hàng (tab mới) | Lọc thương hiệu, nút "Xem trên cửa hàng" |
| 6 | *"Quay lại lần tìm áo sơ mi lúc đầu mà không gõ lại."* | Kết quả "ao so mi…"/"áo sơ mi…" của nhiệm vụ 1 hiện lại | "Trang đầu", "Tìm gần đây" |

Câu hỏi sau cùng, trả lời tự do: *"Điều gì làm anh/chị khó chịu nhất? Điều gì dễ nhất?"*

**Người điều phối cần để ý (từ lần chạy thử khô, mục 5):**
- **NV2:** ô danh mục chỉ có ở màn hình đầu. Đang ở trang kết quả của NV1 thì người thử phải bấm "← Trang đầu" hoặc gõ "váy đầm". Cách nào cũng tính là xong.
- **NV4 (đợt sửa 03c):** thẻ kết quả không còn nút riêng. "Mẫu này nhưng…" nằm trong hộp chi tiết, nên người thử phải mở một sản phẩm trước. Trong hộp "Mẫu này nhưng…", bấm "Đen" chỉ **chọn** màu; phải bấm thêm **Tìm**. Nếu người thử bấm "Đen" rồi chờ, không nhắc; ghi vào cột ghi chú.
- **NV5:** sau đợt sửa 03c, mọi lần tìm không dùng ảnh (chip, ô danh mục, "Tìm gần đây", "Trang đầu", "Mẫu này nhưng…", "Tìm mẫu tương tự") đều tự bỏ ảnh. Vì vậy, nếu NV4 làm qua "Mẫu này nhưng…" thì đến NV5 ảnh đã được bỏ và bẫy không xảy ra.
  - Bẫy chỉ còn khi NV4 làm bằng cách **gõ "nhưng màu đen" lúc ảnh còn gắn**. Khi đó gõ "áo polo Aristino" vẫn chạy tìm **ảnh + chữ** (tiêu đề "Giống ảnh của bạn, “áo polo Aristino”").
  - Khác bản trước: lúc này cạnh ô tìm có nhãn **"📷 Đang tìm kèm ảnh"** và nút **✕**, ô chữ ghi "Gõ điều muốn đổi, ví dụ: nhưng màu đen".
  - Không nhắc. Ghi vào cột ghi chú NV4 làm theo cách nào và người thử có nhận ra nhãn không. Ghi số lần gõ lại vào cột "bấm nhầm".
- **NV4:** trong 10 thẻ đầu, theo nhãn thì 10/10 là áo sơ mi nam màu đen. Nhưng nhãn màu của dữ liệu crawl có thể lệch với tên trên trang bán (vd. "Áo Sơ Mi Kẻ Xanh…"; đo ở mục 11.1 A5 của `03b_giao_dien_nguoi_dung.md`). Sau đợt sửa 03c, tên thẻ crawl không còn ghép màu từ nhãn, nên một số thẻ đúng là áo đen nhưng tên không có chữ "đen". Ghi lại nếu người thử thắc mắc.
- **NV6:** "Tìm gần đây" giữ 5 mục. Theo cách làm ngắn nhất, NV1–5 dùng 4 mục: tìm bằng ảnh không được lưu, còn chip lọc và nút "Đen" đều đi qua cùng một lần tìm. Nếu người thử tìm thêm từ 2 lần trở lên (khác nhau) trong NV2–5, mục của NV1 bị đẩy ra. Trước khi đọc NV6, nhìn danh sách:
  - Còn "áo sơ mi nam màu xanh" (hoặc câu người thử đã gõ ở NV1): đọc câu gốc.
  - Không còn: đọc câu thay thế *"Quay lại lần tìm «mục cũ nhất còn trong danh sách» lúc nãy mà không gõ lại."*, rồi ghi "câu thay thế" vào ghi chú.

## 5. Kiểm tra khả thi (chạy thử khô, 04/12/2026)

Chạy cả 6 nhiệm vụ trên đúng kho mặc định `reference_plus_crawl_v4_s100k_gallery` (110.677 sản phẩm), theo cách làm ngắn nhất, trên máy tính 1440×900, bằng hai cách:
- **Dữ liệu:** `scripts/dry_run_usability.py` gọi router như trang người dùng và kiểm nhãn thật (loại, giới, màu, thương hiệu, URL) → `data/usability_dry_run_data.json`.
- **Giao diện:** `scripts/dry_run_usability.mjs` bấm trên trang thật qua puppeteer → `data/usability_dry_run_ui.json`.

Không sửa `config_id`. Không sửa app để nhiệm vụ dễ qua. Có sửa một lỗi thật (xem bảng, NV6).

| NV | Điều kiện | Kết quả | Khả thi |
|---|---|---|---|
| 1 | "áo sơ mi nam màu xanh" có áo sơ mi nam màu xanh trong 20 thẻ đầu | 20/20 thẻ đầu là áo sơ mi nam, nhãn Blue; thẻ đầu tiên đúng; hộp chi tiết mở được | Có |
| 2 | "váy đầm" (gõ hoặc bấm ô danh mục) → chip Thương hiệu có IVY moda, số > 0 | Ô "Váy đầm" gửi đúng câu "váy đầm". Chip "IVY moda (30)" đứng đầu; cả 30 đều là váy đầm. Bấm chip thì 20/20 thẻ hiện ra là IVY moda | Có, giữ nguyên câu nhiệm vụ |
| 3 | Ảnh 15970.jpg → khối "Sản phẩm này có trong kho" | Khối hiện "Áo sơ mi nam kẻ caro tay dài màu xanh navy — Turtle" (đúng mã 15970); lưới còn 99 sản phẩm; không bị coi là ảnh ngoài lĩnh vực | Có |
| 4 | Từ kết quả NV3, "Mẫu này nhưng…" có nút "Đen"; có áo đen trong 10 thẻ đầu | Kho có 621 áo sơ mi nam đen. Nút "Đen" có cả ở thẻ đầu (20159) và ở sản phẩm trùng (15970). Bấm "Đen": 10/10 thẻ đầu là áo sơ mi nam nhãn Black; theo tên trên thẻ thì 8/10 có chữ "đen" (2 tên crawl ghi "Kẻ Xanh"/"Kẻ Nâu", xem lưu ý NV4) | Có |
| 5 | "áo polo Aristino" → thẻ Aristino có "Xem trên cửa hàng"; 5 URL trả HTTP 200 | Chip "Aristino (55)"; thẻ đầu là Aristino; 55/55 có URL, đều là áo polo. Hộp chi tiết có link `aristino.com/products/…`. Kiểm 5 URL đầu (GET, 04/12/2026): **5/5 HTTP 200** | Có. Lưu ý bẫy ảnh còn gắn (mục 4) |
| 6 | Sau F5 "Tìm gần đây" trống; sau NV1–5 mục NV1 còn trong 5 mục | Sau F5: không có "Tìm gần đây". Sau NV1–5: [áo polo Aristino; “Áo sơ mi … xanh navy”, nhưng màu đen; váy đầm; áo sơ mi nam màu xanh], còn 1 chỗ trống. NV1 bị đẩy ra nếu tìm thêm ≥ 2 lần | Có, sau khi sửa lỗi; thêm câu thay thế |

**Lỗi tìm ra khi chạy thử khô và đã sửa:**
- Lần chạy đầu, "Tìm gần đây" **không lưu lần tìm bằng cách gõ** (chỉ lưu khi bấm ô danh mục). Nguyên nhân: form tìm kiếm luôn gửi `use_image=True`, còn phần lịch sử bỏ qua mọi yêu cầu có cờ này.
- Sửa: chỉ bỏ qua lần tìm *thật sự* dùng ảnh (`plan.needs_image`), trong `app/components/home.py` và `app/user_app.py`. Có test chống tái phát trong `tests/test_hoan_thien_ui.py`. Không đổi gì ở engine hay `config_id`.
- Lần chạy lại: NV6 đạt.
- Bộ đếm của puppeteer từng thấy mỗi mục lịch sử hai lần: nút có `help` sinh thêm một bản ẩn trong DOM. Người dùng chỉ thấy một bản; script đã sửa để chỉ đếm nút hiển thị.

Chạy lại:
```powershell
.venv_siglip2\Scripts\python scripts\dry_run_usability.py --check-urls
node scripts\dry_run_usability.mjs <node_modules có puppeteer> http://127.0.0.1:8501/ data\fashion-dataset\images\15970.jpg reports\hoan_thien\data\usability_dry_run_ui.json
```

### 5.1 Chạy lại sau đợt sửa trước buổi thử (03c, 04/12/2026)

Giao diện đổi:
- thẻ gọn: bấm cả thẻ để mở chi tiết, "Mẫu này nhưng…" chỉ ở chi tiết;
- bộ lọc là các nút nhóm mở ra danh sách chip;
- hộp "Mẫu này nhưng…" chọn rồi bấm Tìm;
- tự bỏ ảnh.

Script giao diện đã cập nhật theo các thay đổi này. Chạy lại cả 6 nhiệm vụ trên kho mặc định, 1440×900 → `data/dry_run_usability_03c.json`.

| NV | Cách làm ngắn nhất sau đợt sửa | Kết quả | Khả thi |
|---|---|---|---|
| 1 | Gõ "áo sơ mi nam màu xanh" → bấm thẻ đầu | 18/20 tên thẻ đầu có "sơ mi", "nam", "xanh"; hai tên còn lại là tên trang bán crawl. Bấm vào thẻ mở được chi tiết | Có |
| 2 | "← Trang đầu" → ô "Váy đầm" → nút "Thương hiệu" → "IVY moda (30)" | Chip "IVY moda (30)" đứng đầu; sau khi chọn, 20/20 thẻ là IVY moda | Có. Thêm một lần bấm (mở nút "Thương hiệu"), chấp nhận được |
| 3 | "Tìm bằng ảnh" → tải 15970.jpg | Khối "Sản phẩm này có trong kho" đứng **trước** tiêu đề "Sản phẩm giống ảnh của bạn · 99". Cạnh ô tìm hiện "📷 Đang tìm kèm ảnh" và ✕ | Có |
| 4 | Bấm thẻ đầu → "Mẫu này nhưng…" → chọn "Đen" (chip được tô) → Tìm | Tiêu đề "“Áo sơ mi nam kẻ caro tay dài màu xanh navy”, nhưng màu đen · 100". 6/10 tên thẻ đầu có chữ "đen". Theo nhãn, đây là các áo đen của dữ liệu crawl có tên trang bán không ghi màu (xem lưu ý NV4). Sau lần tìm này ảnh đã được bỏ | Có. **Đổi câu "Xong khi"** ở mục 4 cho đúng cách làm mới; câu đọc cho người thử giữ nguyên |
| 5 | Gõ "áo polo Aristino" → nút "Thương hiệu" → bấm thẻ Aristino → "Xem trên cửa hàng" | Ảnh đã được bỏ ở NV4 nên ra tìm chữ ("Kết quả cho “áo polo Aristino” · 100"). Không hiện gợi ý "thêm loại sản phẩm". Chip "Aristino (55)", thẻ đầu là Aristino, link `aristino.com/products/…` | Có |
| 6 | "← Trang đầu" → "Tìm gần đây" | Sau NV1–5: [áo polo Aristino; “Áo sơ mi … xanh navy”, nhưng màu đen; váy đầm; áo sơ mi nam màu xanh]. Sau F5: trống | Có (như trước) |
| NV3 → NV5, biến thể bẫy | Tải ảnh rồi gõ ngay "áo polo Aristino" | Tiêu đề "Giống ảnh của bạn, “áo polo Aristino”" (ảnh + chữ), nhãn "📷 Đang tìm kèm ảnh" hiện, ô chữ có gợi ý mới. Bấm ✕ thì nhãn mất; gõ lại ra "Kết quả cho “áo polo Aristino”" | Đúng thiết kế; ghi theo lưu ý NV5 |

- Không cần đổi câu đọc cho người thử ở nhiệm vụ nào. Chỉ đổi cột "Xong khi" của NV4 và hai lưu ý NV4, NV5 cho người điều phối.
- Phần kiểm nhãn bằng router (`scripts/dry_run_usability.py`) không phụ thuộc giao diện. Kết quả cũ ở bảng trên vẫn đúng với engine hiện tại, vì đợt này không đổi `config_id` hay engine.

```powershell
node scripts\dry_run_usability.mjs <node_modules có puppeteer hoặc puppeteer-core> http://127.0.0.1:8501/ dataashion-dataset\images970.jpg reports\hoan_thien\data\dry_run_usability_03c.json [thư mục ảnh chụp]
```

## 6. Buổi thử nháp

Trước buổi thử chính, làm một buổi nháp với **1 người** đúng như mục 2–4 và 7–8.
- **Không tính vào kết quả.** Mã `P0`; không chép vào `tasks.csv` / `sus.csv`, hoặc chép rồi xóa trước khi chạy `sus_score.py`.
- **Mục đích:** sửa câu chữ nhiệm vụ và lời dặn. Đáng để ý:
  - người thử có hiểu "mở xem kỹ" (NV1), "trang của cửa hàng" (NV5), "không gõ lại" (NV6) không;
  - có câu nào lộ tên nút không;
  - 15–20 phút có đủ không.
- **Sửa gì thì ghi lại** ở cuối mục này (câu cũ → câu mới, lý do) trước buổi thử chính. Sau buổi thử chính đầu tiên thì không sửa câu nhiệm vụ nữa.

Thay đổi sau buổi nháp: *(chưa làm buổi nháp)*

## 7. Phiếu ghi nhiệm vụ (mỗi người một tờ)

Mã người thử: ____  Ngày: ________  Giờ bắt đầu: ____  Giờ kết thúc: ____ (giờ trên máy chạy app, dùng để trích log)
Thiết bị (`device`): ☐ điện thoại (phone) ☐ máy tính (desktop)  Truy cập (`access`): ☐ trên máy chạy app (local) ☐ qua mạng LAN (lan)
Có học hoặc làm trong ngành CNTT (`it_background`): ☐ có (1) ☐ không (0)

| # | Xong (1/0) | Thời gian (giây) | Số lần bấm nhầm / quay lại | Có trợ giúp (1/0) | Ghi chú (người thử nói gì, bí ở đâu) |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |
| 4 | | | | | |
| 5 | | | | | |
| 6 | | | | | |

Sau buổi thử, chép vào `reports/hoan_thien/usability/tasks.csv`, mỗi nhiệm vụ một dòng:
`participant,task,completed,time_s,errors,assist,it_background,device,access`, ví dụ `P1,1,1,42,0,0,0,phone,lan`.
Ba cột cuối lặp lại giống nhau trên mọi dòng của cùng một người.

## 8. Phiếu SUS (System Usability Scale), bản tiếng Việt

Đánh dấu mỗi câu từ **1 (Hoàn toàn không đồng ý)** đến **5 (Hoàn toàn đồng ý)**. Trả lời theo cảm nhận đầu tiên.

| # | Câu | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| 1 | Tôi nghĩ tôi sẽ muốn dùng trang này thường xuyên. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 2 | Tôi thấy trang này phức tạp không cần thiết. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 3 | Tôi thấy trang này dễ dùng. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 4 | Tôi nghĩ tôi cần người rành kỹ thuật giúp thì mới dùng được trang này. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 5 | Tôi thấy các chức năng của trang này gắn với nhau hợp lý. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 6 | Tôi thấy trang này có quá nhiều chỗ không nhất quán. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 7 | Tôi nghĩ hầu hết mọi người sẽ học dùng trang này rất nhanh. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 8 | Tôi thấy trang này rất rườm rà, khó dùng. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 9 | Tôi thấy rất tự tin khi dùng trang này. | ☐ | ☐ | ☐ | ☐ | ☐ |
| 10 | Tôi phải học nhiều thứ trước khi dùng được trang này. | ☐ | ☐ | ☐ | ☐ | ☐ |

Câu hỏi dịch từ bản gốc của Brooke (1996), giữ thứ tự xen kẽ câu khen và câu chê. Bản dịch này chưa được kiểm định riêng cho tiếng Việt. Đây là một giới hạn khi so điểm với các nghiên cứu khác.

Chép vào `reports/hoan_thien/usability/sus.csv`: `participant,q1,…,q10`, ví dụ `P1,4,2,5,1,4,2,5,1,4,2`.

## 9. Tính và ghi kết quả

```powershell
.venv_siglip2\Scripts\python scripts\sus_score.py --sus reports\hoan_thien\usability\sus.csv --tasks reports\hoan_thien\usability\tasks.csv
```

Script ghi `reports/hoan_thien/data/usability_results.json`:
- Điểm SUS 0–100 của từng người (câu lẻ lấy điểm − 1, câu chẵn lấy 5 − điểm, tổng nhân 2,5).
- Trung bình, trung vị, độ lệch chuẩn, khoảng tin cậy 95% (bootstrap 1000 lần, seed 42).
- Mỗi nhiệm vụ: tỷ lệ hoàn thành, số người xong mà không cần trợ giúp, thời gian trung vị của người xong, số lần nhầm trung bình.
- Các chỉ số trên tách thêm theo `it_background` (có / không có nền CNTT). Nhóm của mỗi người lấy từ `tasks.csv`, hoặc từ cột `it_background` tùy chọn trong `sus.csv`.

**Chỉ số chính là tỷ lệ hoàn thành và điểm SUS.** Thời gian làm nhiệm vụ đo trong lúc người thử vừa làm vừa nói to (think-aloud), nên dài hơn và dao động hơn khi dùng thật. Thời gian **chỉ để tham khảo**: không dùng để kết luận nhanh/chậm, không so với hệ thống khác. Trong JSON, trường này tên là `median_time_s_completed_reference_only`.

**Độ trễ thật của hệ thống trong buổi thử.** Mỗi lần tìm từ trang người dùng ghi một dòng `entry = "router"` (luồng, ms, số kết quả; không có câu tìm, không có ảnh).
- Log nằm ở `%LOCALAPPDATA%\FashionSearch\logs\queries.jsonl`, hoặc tệp đặt bằng biến `FASHIONSEARCH_QUERY_LOG`. Chạy bằng `-Lan` thì log vẫn nằm trên máy chạy app.
- Trích theo khung giờ của từng buổi, dùng giờ bắt đầu/kết thúc ghi trên phiếu:
```powershell
.venv_siglip2\Scripts\python scripts\summarize_query_log.py --entry router --since 2026-12-10T14:00 --until 2026-12-10T16:30 --json reports\hoan_thien\data\usability_latency.json
```
- `--since` / `--until` so với trường `ts` (giờ máy, ISO 8601; `--until` không tính mốc cuối). `--entry router` bỏ các lần tìm ở trang kỹ thuật.
- Không chạy script thử khô hay đo độ trễ trong khung giờ buổi thử, để log không lẫn. Nếu cần, đặt `FASHIONSEARCH_QUERY_LOG` ra một tệp riêng cho buổi thử.
- Số này là độ trễ khi dùng thật: không khởi động trước (lần tìm đầu sau khi mở app chậm hơn), cỡ mẫu nhỏ. Không thay cho phép đo chuẩn trong `03b_giao_dien_nguoi_dung.md`.

Mốc để đọc điểm SUS: 68 là mức trung bình của nhiều nghiên cứu đã công bố (Sauro 2011). Với 5–8 người, khoảng tin cậy sẽ rộng, nên ghi cả khoảng chứ không chỉ một con số.

**Kết quả hiện tại**

| Chỉ số | Giá trị |
|---|---|
| Số người đã thử | 0 |
| Điểm SUS trung bình [KTC 95%] | CHƯA ĐO: chưa tổ chức buổi thử |
| Tỷ lệ hoàn thành, nhiệm vụ 1–6 | CHƯA ĐO |
| Kết quả tách theo nền CNTT | CHƯA ĐO |
| Thời gian trung vị, nhiệm vụ 1–6 (chỉ tham khảo) | CHƯA ĐO |
| Độ trễ thật trong buổi thử (p50/p95, `entry = "router"`) | CHƯA ĐO |
| Lỗi dễ dùng quan sát được | CHƯA ĐO |

## 10. Lưu ý về dữ liệu người thử

- Trang người dùng chỉ ghi thời gian xử lý mỗi lần tìm (`entry = "router"`, không có câu tìm). Không cần tắt gì thêm trước buổi thử.
- Không chụp màn hình có mặt người thử. Ghi chú bằng lời của người thử thì chép đúng nhưng bỏ tên riêng.
- Tệp CSV chỉ chứa mã P1, P2…; giữ trong `reports/hoan_thien/usability/`.

## Tài liệu tham khảo

- Brooke, J. (1996). SUS: A "quick and dirty" usability scale. In *Usability Evaluation in Industry*, 189–194.
- Bangor, A., Kortum, P., & Miller, J. (2009). Determining what individual SUS scores mean. *Journal of Usability Studies*, 4(3), 114–123.
- Nielsen, J. (2000). Why you only need to test with 5 users. Nielsen Norman Group.
- Sauro, J. (2011). *A Practical Guide to the System Usability Scale*. Measuring Usability LLC.
