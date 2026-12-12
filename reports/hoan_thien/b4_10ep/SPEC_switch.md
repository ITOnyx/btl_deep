# SPEC — Chuyển app sang B4 và lập bảng số liệu B4 cho báo cáo

Thư mục gốc dự án = thư mục hiện tại. Python: `.venv_siglip2\Scripts\python.exe`. Người dùng đã quyết định (06/12/2026): app VÀ báo cáo chuyển sang B4.

- B4 = `data/checkpoints_siglip2_10ep/best_model.pt`, SHA-256 `4d2dd9a8d66d438e424cce03db6a228710800dc1a4c79b67899d8f1d75cdc11e` (epoch 9 chọn theo val mAP, 10 epoch, Colab A100).
- B1 = checkpoint cũ `data/checkpoints_siglip2/best_model.pt` (SHA `2a67b15f…`) — sẽ BỎ HẲN khỏi báo cáo.
- Kết quả B4 đã có: `reports/hoan_thien/b4_10ep/SUMMARY.md`, `SUMMARY_system.md`, `b4_results.json`, `system/`.
- Nhật ký huấn luyện B4: `D:\Download\train_history (3).json`, `D:\Download\test_metrics (3).json`, `D:\Download\training_curves (2).png`; mã huấn luyện `D:\Download\Hoc_sau_ver4\train.py` (chạy với tham số mặc định, `--epochs 10`).

## Phần 1 — Chuyển app sang B4
1. Sao lưu `config.yaml` thành `config.yaml.bak_b1_epoch33` (nếu chưa có). Đổi `paths.checkpoint_file` và `checkpoint.checkpoint_hash` (cùng mọi chỗ khác trong config/app tham chiếu checkpoint SigLIP2 cũ) sang B4.
2. Dựng lại MỌI chỉ mục app đang dùng checkpoint cũ bằng `scripts/rebuild_indexes_for_checkpoint.py --backup-tag b1_epoch33 <các gallery, gallery lớn nhất trước>`. Script tự sao lưu sang `index/_backup_b1_epoch33/`. Liệt kê gallery từ `config.yaml`/`index/`. Có thể tái dùng vector B4 đã mã hóa trong `data/bench_b4_tmp/` nếu cùng tiền xử lý và kiểm tra parity cos ≥ 0,999 trên 200 ảnh.
3. Ngưỡng/tham số phụ thuộc checkpoint trong `app/engine_service.py` (vd ngưỡng cosine, nhận diện loại cho CIR Upload): KHÔNG chỉnh theo kết quả đánh giá; chỉ ghi lại trong báo cáo nếu có tham số nào gắn với checkpoint cũ.
4. Kiểm tra: (a) mọi gallery mang đúng `checkpoint_hash` B4; (b) chạy lại số hệ thống trên `crawl_v2_test` bằng chính pipeline app (cfg_v5_11, cir_v1_08) — phải khớp số B4 trong `SUMMARY_system.md` (sai lệch ≤ 0,001); (c) `pytest tests -q` qua hết; (d) khởi động service app một lần (không cần UI) và chạy 4 luồng mỗi luồng 1 truy vấn mẫu.
5. RAM chỉ ~6–9 GB trống: chạy TUẦN TỰ, một tiến trình nặng tại một thời điểm, mã hóa theo shard.

## Phần 2 — Bảng số liệu B4 cho báo cáo (KHÔNG sửa docx)
Đọc `reports/hoan_thien/b4_10ep/report_text_truoc_b4.txt` (toàn văn báo cáo hiện tại, đánh số đoạn `[P..]`, bảng dạng `| ... |`). Mọi con số/khẳng định đang thuộc checkpoint SigLIP2 tinh chỉnh cũ (B1) phải có giá trị B4 tương ứng. Lập file `reports/hoan_thien/b4_10ep/REPORT_NUMBERS_B4.md` gồm:

1. **Bảng thay thế theo đoạn**: cột `Đoạn/Bảng | Câu hoặc ô hiện tại | Giá trị B1 | Giá trị B4 | Nguồn (file + khóa)`. Bao phủ toàn bộ Chương 2 (mục huấn luyện, Bảng 2.3 cột R@10 mô tả→ảnh, Bảng 2.7, Bảng 2.8, các con số test/val, epoch tốt nhất, thời gian), Chương 3 (Bảng 3.3, 3.5, 3.6, 3.8, 3.9, 3.10, 3.11, 3.12, mọi khoảng tin cậy trong văn bản, mục 3.2.3 CLIP4Cir, 3.3.4 Ảnh→Ảnh, 3.6 cắt token, Hình 3.1, Hình 3.2), Kết luận, Phụ lục (SHA checkpoint).
2. Với mỗi khoảng tin cậy trong văn bản (vd "SigLIP2 tinh chỉnh cao hơn bản gốc 0,077 [+0,029; +0,124]", so SigLIP2 tinh chỉnh với SigLIP tinh chỉnh, so giữa các cấu hình cfg_v5_xx trên B4, cir_v1_08 so baseline, mức tăng ở câu không dấu/câu ghép từ nhãn…): tính lại cho B4 bằng bootstrap ghép cặp 1.000 lần seed 42 từ per_query đã có (`reports/hoan_thien/b4_10ep/perquery`, `system/`, và per_query của SigLIP/SigLIP gốc/SigLIP2 gốc trong `reports/`).
3. **Các phép đo chưa có cho B4 — chạy bổ sung** (đúng script/giao thức bản gốc, tìm trong `scripts/` và `reports/`):
   - Mục 3.6 / Hình 3.2: cắt truy vấn còn N token (tập dev bộ crawl đầu tiên + 2.000 câu Fashion200K), mô hình thuần và hệ thống; vẽ lại Hình 3.2 với B4 (giữ SigLIP), lưu PNG vào `reports/hoan_thien/b4_10ep/figures/`.
   - Bảng 2.3 cột "R@10 mô tả→ảnh" (cosine thuần trên 3.587 ảnh bộ crawl mới) với B4, cả bản "bỏ phần nhãn khỏi B".
   - Mục 3.2.2: cosine trung bình giữa các vector câu tiếng Anh/tiếng Việt nếu báo cáo còn nêu cho SigLIP2 (chỉ khi văn bản có).
   - Độ trễ trên Fashion200K và FashionIQ (đoạn cuối mục 3.5) với B4.
   - Recall@10 FAISS HNSW so với vét cạn (99,98%) trên gallery bộ crawl đầu tiên với B4.
   - Hình 3.1: vẽ lại với B4 thay B1, lưu PNG.
   - Hình 2.4: vẽ đường cong huấn luyện B4 từ `train_history (3).json` theo đúng phong cách hình cũ (tìm script vẽ cũ), lưu PNG.
4. Phần "Huấn luyện B4" cho Bảng 2.7/2.8: đọc `train.py` + `train_history (3).json` + `test_metrics (3).json`, liệt kê cấu hình thực tế (epoch, lịch học, warmup, LR từng nhóm, llrd, hard negative từ epoch 6, tiêu chí chọn checkpoint, patience, batch, precision BF16 A100, thời gian mỗi epoch), và bảng diễn biến các epoch 1, 3, 5, 6, 9 (tốt nhất), 10 với train loss, val loss, Recall@1/5/10 (thập phân 3 chữ số), mAP; cùng kết quả test (n=13.914).
5. Chú thích ngắn chỗ nào số B4 làm ĐẢO kết luận của câu hiện tại (vd câu nói tinh chỉnh không tăng Recall@10, câu "mô hình tiếp tục cập nhật lâu sau khi val bão hòa").

## Ràng buộc BẮT BUỘC
- Không sửa bất kỳ file `.docx` nào, không sửa `bao_cao/`.
- Không huấn luyện, không chỉnh tham số cấu hình tìm kiếm (cfg_v5_xx, cir_v1_xx) theo kết quả.
- crawl_v3: được phép dùng lại per_query B4 đã có; chỉ chạy lại khi phép đo bổ sung ở mục 3 bắt buộc cần (ghi rõ).
- Không xóa bản sao lưu nào. Mọi file tạm vào `data/bench_b4_tmp/`.
- Nếu một bước không làm được, ghi rõ lý do vào file kết quả và làm tiếp bước khác; không bịa số.
- Kết thúc: ghi `reports/hoan_thien/b4_10ep/SUMMARY_switch.md` (phần 1: config trước/sau + SHA, danh sách gallery đã dựng lại, kết quả kiểm tra 4a–4d; phần 2: đường dẫn REPORT_NUMBERS_B4.md, danh sách hình mới, bước lỗi/bỏ qua).

## Cập nhật 06/12/2026 (tối) — trạng thái
- PHẦN 1 ĐÃ XONG (Claude làm): mọi gallery app dùng đã mang hash B4 4d2dd9a8; merged_test_gallery bỏ khỏi index/ (ảnh gốc không còn; bản cũ ở index/_backup_b1_epoch33/). Kiểm tra 4a–4d đạt: pytest 332 passed/2 skipped; 4 luồng chạy được trên gallery demo; pipeline app (scripts/run_report_eval_crawl.py) trên crawl_v2_test và crawl_v3 khớp đúng số B4 trong SUMMARY_system.md. KHÔNG làm lại Phần 1.
- LƯU Ý: reports/siglip2_report/crawl_v2.json đã bị ghi đè bằng kết quả B4 (pipeline app, crawl_v2 10.057 ảnh; bản sao: reports/hoan_thien/b4_10ep/system/app_crawl_v2_full_B4.json). Số B1 cũ của file này chỉ còn trong system/b4_system_results.json. Dùng file này làm nguồn B4 cho Hình 3.1 nếu cần.
- PHẦN 2: làm tiếp. Đã có: caption_ab_B4.json, p5_trunc_eval_B4.json, hnsw_vs_exact_B4.json (kiểm tra lại, dùng lại nếu đủ). Còn: độ trễ public, Hình 2.4/3.1/3.2, KTC bootstrap, mục Bảng 2.7/2.8, REPORT_NUMBERS_B4.md, SUMMARY_switch.md.
- Phạm vi: CHỈ những chỗ trong báo cáo đang là số/khẳng định của checkpoint SigLIP2 tinh chỉnh cũ (B1) mới cần giá trị B4. Không đề xuất thay đổi gì khác (cột SigLIP, SigLIP gốc, SigLIP2 gốc giữ nguyên).
