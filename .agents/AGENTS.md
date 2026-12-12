# AGENTS.md — Quy tắc cho agent (cập nhật 03/12/2026)

Dự án: SigLIP + Dense Captioning cho hệ thống tra cứu sản phẩm thời trang thương mại điện tử tiếng Việt.
Đề cương gốc: `docs/context.md`. Tóm tắt repo: `.context`. Cấu hình: `config.yaml`. Hướng dẫn chạy: `README_run.md`.

Trạng thái hiện tại:
- Mô hình đang dùng: **SigLIP2** `google/siglip2-so400m-patch16-256`, tệp `data/checkpoints_siglip2/best_model.pt`,
  SHA-256 `2a67b15f4f0d8288de652247dbc5da731ef27a33e4d7c859fa584a772183bb5a`
  (người dùng train trên Colab: 43 epoch, giữ epoch 33, batch 256).
- Chạy bằng môi trường `.venv_siglip2` (cần `transformers` ≥ 4.49). Python hệ thống (4.46) chỉ chạy được checkpoint cũ.
- Checkpoint cũ, giữ để so sánh và quay lại:
  - vit-2 (trong báo cáo gọi là **"SigLIP"**): `data/checkpoints_siglip-vit-2/`, `5ceac018…`, `config.yaml.bak_vit2`, `index/_backup_vit2/`.
  - vit-1: `e2f82fee…`, `config.yaml.bak_vit1`, `index/_backup_vit1/`.
- Seed cố định **42** cho mọi phân chia dữ liệu và mọi thao tác ngẫu nhiên.

---

## A. Chỉ tiêu và công nghệ bắt buộc (từ `docs/context.md`)

- Recall@10 ≥ 0.85; Text→Image mAP ≥ 0.75; độ trễ < 200 ms/query (p95, đo riêng từng luồng).
- Backbone: SigLIP ViT-SO400M (nay là SigLIP2), vector 1152 chiều, L2-normalized.
- Dense captioning: **InternVL2-2B** (`OpenGVLab/InternVL2-2B`) là mô hình sinh caption chính.
- Chỉ mục: FAISS HNSW (`IndexHNSWFlat`, M=32, efConstruction=200, efSearch=128, inner product).
- Giao diện: Streamlit, 4 luồng: Text→Ảnh, Ảnh→Ảnh, CIR Catalog, CIR Upload.
- Truy vấn tiếng Việt có dấu và không dấu. Hiển thị Top-10 kèm độ tương đồng.
- Chỉ số báo cáo: Recall@1, Recall@5, Recall@10, mAP.

---

## B. Luật bất biến

**Luật 1 — Agent không huấn luyện.**
Agent không train, fine-tune, đổi trọng số, thêm adapter hay ghi đè bất kỳ `best_model.pt` nào trên máy này.
Huấn luyện lại chỉ do người dùng làm trên Colab. Cải tiến của agent nằm ở tầng suy luận (parser, lexicon, rerank, index).
Ngoại lệ (người dùng duyệt 11/12/2026): agent được train trên máy **riêng** mô hình phụ trợ MobileNetV4
(phân loại ảnh tải lên + cổng chặn ảnh không phải thời trang), lưu ở `data/catalog/mnv4/`. Không áp dụng cho SigLIP/SigLIP2.
Khi người dùng đưa checkpoint mới vào dùng:
1. Lưu `config.yaml` hiện tại thành `config.yaml.bak_<tên_cũ>`.
2. Cập nhật mục `checkpoint` (`model_name`, `checkpoint_hash`, `max_text_length`, `text_lowercase`) và `paths.checkpoint_file`.
3. Dựng lại index: `scripts/rebuild_indexes_for_checkpoint.py --backup-tag <tên_cũ>` (bản cũ chuyển vào `index/_backup_<tên_cũ>/`).
4. Chạy parity check và pytest trước khi báo xong.

**Luật 2 — Không xóa vĩnh viễn dữ liệu.**
Ảnh/tệp dữ liệu bị loại chuyển vào `data/_quarantine/<lý_do>/` và ghi `reports/quarantine_log.csv`.
Xóa mã nguồn: commit trạng thái hiện tại trước, rồi `git rm` trong một commit riêng.

**Luật 3 — Chỉ ghi vào thư mục được phép.**
- Được ghi: `src/`, `app/`, `scripts/`, `tests/`, `reports/`, `eval/` (tệp mới), `index/` (thư mục mới), `data/catalog/`,
  `config.yaml`, `README_run.md`, `.context`.
- Chỉ sửa khi người dùng yêu cầu: `bao_cao/`, `docs/` (trừ `docs/context.md`), `.agents/AGENTS.md`.
- Không sửa: `docs/context.md`, `notebooks/`, mọi checkpoint, `index_v*/`, `data/catalog/catalog.parquet` đã có,
  bộ đánh giá đã khóa trong `eval/` (tệp có `.sha256` đi kèm).
- Index mới dựng ở thư mục riêng; không ghi đè index cũ.
- Bản sao lưu tạm (`.bak`) để ở thư mục scratchpad, không để trong `bao_cao/` hay thư mục đầu ra của báo cáo.

**Luật 4 — Tiền xử lý khớp lúc train, một đường code duy nhất.**
- Chỉ dùng `SigLIPPreprocessor` (`src/preprocess/pipeline.py`) cho embed index, truy vấn và đánh giá.
- Thông số đọc từ `config.yaml` mục `checkpoint` qua `checkpoint_settings()` (`src/model/siglip_model.py`), không hard-code.
- SigLIP2: ảnh `Resize((256,256), BILINEAR)`; text chữ thường, tokenizer Gemma, `max_length=64`, `padding="max_length"`.
  (vit-2: ảnh 224, `max_length=128`.)
- Trước khi embed số lượng lớn: tái encode 200 ảnh mẫu và so với embedding đã lưu; cosine nhỏ nhất < 0.999 thì **dừng**.

**Luật 5 — InternVL2-2B là mô hình caption chính, được kết hợp bổ trợ.**
- Không loại bỏ hay thay thế hoàn toàn InternVL2-2B. Có thể dùng `Vintern-1B-v3_5`, trích xuất thuộc tính, hậu xử lý để bổ trợ.
- Mỗi caption ghi `caption_model`, `model_revision`, `seed`, tham số sinh, phương pháp kết hợp.
- Báo cáo tách riêng số liệu **chỉ InternVL2-2B** và **kết hợp bổ trợ** (bootstrap CI khi so sánh).

**Luật 6 — Hash Guard.**
Engine so SHA-256 checkpoint trong `config.yaml` với `manifest.json` của index trước khi nạp; lệch thì từ chối.
`manifest.json` gồm: `checkpoint_hash`, `catalog_hash`, số vector, tham số HNSW, commit hash, seed.
Gallery còn vector của checkpoint cũ sẽ bị chặn với config SigLIP2 — dựng lại index, không tắt Hash Guard.

**Luật 7 — Số liệu thật, không chỉnh để đạt.**
- Mọi số liệu lấy từ script chạy thật, kèm commit hash và seed.
- Không đổi định nghĩa chỉ số, gallery hay bộ test sau khi xem kết quả để "đạt chỉ tiêu".
- Không đoán khi thiếu bằng chứng; ghi rõ "không xác minh được".
- Chưa đạt chỉ tiêu thì báo trung thực kèm nguyên nhân và đề xuất. Không tự hạ chuẩn.

---

## C. Quy tắc đánh giá

1. **Chỉ đánh giá trên dữ liệu ngoài tập huấn luyện** (các bộ crawl thương hiệu Việt):
   - `crawl_v2` (10.057 ảnh, 11 thương hiệu): bộ đánh giá chính. Chia `crawl_v2_dev` (30%) để chỉnh tham số suy luận,
     `crawl_v2_test` (70%) để báo cáo.
   - `crawl_v3` (3.587 ảnh, 14 thương hiệu): tập kiểm thử độc lập, khóa SHA-256, chạy **một lần** cho mỗi checkpoint.
     Lần chạy SigLIP2 là lần thứ hai trên bộ này (người dùng cho phép một lần) — báo cáo phải ghi rõ.
2. `test_gallery`, `val_gallery`, held-out v2 lấy từ Kaggle/Myntra (cùng nguồn với dữ liệu train) chỉ dùng tham khảo/nhật ký huấn luyện,
   không làm số chính.
3. Gallery có chứa ảnh train (`reference_gallery`, kho lớn `reference_plus_crawl_v4_s100k_gallery`) chỉ để demo;
   không đưa số của chúng vào báo cáo.
4. Báo cáo tách **"Model thuần"** (checkpoint + cosine, `model_only`) và **"Hệ thống"** (parser, lexicon, rerank).
5. Bộ truy vấn chưa thấy chỉ chạy một lần. Chỉnh parser/lexicon sau khi xem kết quả thì bộ đó chuyển nhãn **DEV SET**.
6. Tách số liệu theo slot mỏng, màu, giới tính, câu không dấu; không chỉ báo trung bình chung.
7. Bootstrap (≥ 1.000 lần) khi so sánh hai cấu hình hoặc hai checkpoint.
8. Độ trễ: đo riêng 4 luồng, warmup 20, `torch.cuda.synchronize()` quanh forward, báo p50/p95/p99.
9. Script đánh giá truyền `config_id` tường minh; không phụ thuộc cấu hình mặc định của app.

---

## D. Quy tắc dense caption

1. Caption tiếng Việt, súc tích; thông tin phân biệt (loại, giới, màu, kiểu dáng) đứng **đầu** câu.
2. Đo độ dài bằng đúng tokenizer của checkpoint đang dùng (SigLIP2: 64 token) để phần phân biệt không bị cắt.
3. Trước khi chạy toàn bộ: thử 200 ảnh, đọc thủ công 20 caption (tiếng Việt tự nhiên, không lẫn ngôn ngữ khác, không bịa thuộc tính).
4. Lưu theo shard, có resume; ảnh lỗi ghi log riêng. Caption cũ không xóa, chuyển vào quarantine kèm log.
5. Kiểm tra VRAM thật trước khi chạy (RTX 2050, 4 GB). Không tự hạ lượng tử hóa/chất lượng mà không báo.

---

## E. Ứng dụng và cấu hình suy luận

- Chạy: `Chay_ung_dung.bat`, shortcut desktop (`scripts/create_desktop_shortcut.ps1`), hoặc
  `.venv_siglip2\Scripts\python -m streamlit run app/main.py`.
- Nguồn đúng về mặc định là code: `DEFAULT_GALLERY` (`app/main.py`), `DEFAULT_T2I_CONFIG`, `DEFAULT_CIR_CONFIG`
  (`app/engine_service.py`). Hiện tại: `cfg_v5_11` (T2I), `cir_v1_08` (CIR), gallery demo `reference_plus_crawl_v4_s100k_gallery`.
- Báo cáo trình bày `cfg_v5_11` / `cir_v1_07` là hệ thống chính; `cfg_v5_09` / `cir_v1_05` là cấu hình khóa trước khi đánh giá.
- Thêm cấu hình mới: thêm id mới vào `T2I_CONFIGS` / `CIR_CONFIGS`, không sửa hành vi của id đã có số liệu.
- Ngưỡng cosine của app chọn theo checkpoint trong `app/engine_service.py`.

---

## F. Giới hạn đã biết (ghi trung thực, không che)

1. `UpgradedAttentionCIRCombiner` chưa hiệu quả với modifier tiếng Việt; `cir_v1_07`/`cir_v1_08` dùng vector ảnh tham chiếu
   và ràng buộc thuộc tính thay cho combiner.
2. Ground truth CIR dựa trên thuộc tính nên có tính vòng tròn, lợi cho cấu hình có ràng buộc thuộc tính.
3. Model thuần có thể không đạt chỉ tiêu; báo cáo phải nói rõ phần nào do model, phần nào do hệ thống.
4. Nhãn crawl được ánh xạ tự động từ tên/danh mục trang bán; có sai nhãn (xem `reports/crawl_v2/phase5_label_audit_report.md`).

---

## G. Báo cáo (`bao_cao/`)

Chỉ sửa khi người dùng yêu cầu, và chỉ sửa đúng chương/mục được nêu; thay đổi ở chương khác thì đề xuất, không tự làm.
- Số liệu chính là SigLIP2; checkpoint cũ gọi là **"SigLIP"**, chỉ xuất hiện ở cột so sánh.
- Gọi `crawl_v2` là **"bộ crawl đầu tiên"**, `crawl_v3` là **"bộ crawl mới"**; không viết tên thư mục trong văn bản.
- Không thêm tham chiếu chéo kiểu "như Hình X", "ở Chương Y", "(Mục Z)"; viết câu tự đủ nghĩa.
- Không nhắc "lần huấn luyện trước"; không viết rằng caption train của vit-2 do Vintern sinh.
- Batch size huấn luyện ghi 256.
- Định dạng in của trường: Times New Roman 13, giãn dòng 1.5 (bảng 1.15), lề trên 3.5 / dưới 3 / trái 3.5 / phải 2 cm,
  chú thích hình ở dưới, chú thích bảng ở trên, đánh số theo chương, có bìa chính và bìa phụ.
- Sao lưu trước khi sửa vào scratchpad, không để bản `.bak` cạnh báo cáo.

---

## H. Cách làm việc và báo cáo kết quả

- Mỗi thay đổi lớn kết thúc bằng tóm tắt ngắn: kết quả chính, số liệu thật, vấn đề gặp phải, tệp đã thay đổi,
  số test pytest đã chạy, commit hash (nếu có). Dừng chờ người dùng duyệt trước khi sang bước lớn tiếp theo.
- Chỉ commit khi người dùng yêu cầu. Không commit `data/`, checkpoint, index, `.venv*`.
- Lịch sử các pha 1–7 (thu thập → caption → parity → index → đánh giá → app → báo cáo) nằm trong `reports/phase*/`.
