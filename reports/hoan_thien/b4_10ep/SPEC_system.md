# SPEC — Đánh giá mức HỆ THỐNG và độ trễ cho checkpoint B4 (SigLIP2 10 epoch)

Thư mục gốc dự án = thư mục hiện tại. Python: `.venv_siglip2\Scripts\python.exe`.

## Bối cảnh
- B4 = `data/checkpoints_siglip2_10ep/best_model.pt` (SHA-256 `4d2dd9a8d66d438e424cce03db6a228710800dc1a4c79b67899d8f1d75cdc11e`).
- B1 = checkpoint app hiện tại `data/checkpoints_siglip2/best_model.pt` (SHA-256 `2a67b15f…`).
- Mức mô hình thuần của B4 đã xong: `reports/hoan_thien/b4_10ep/SUMMARY.md`. Việc này là bước tiếp theo: chạy CẢ PIPELINE ỨNG DỤNG (phân tích truy vấn + tái xếp hạng) với B4, đúng cách đã tạo số liệu B1 trong báo cáo.

## Nhiệm vụ
Tái tạo cho B4 đúng các phép đo sau (cùng truy vấn, cùng gallery, cùng cách chấm, cùng code), đọc script gốc để biết cách chạy:

1. **Phần test bộ crawl đầu tiên (crawl_v2_test, 6.926 ảnh, 250 câu T2I, 120 cặp CIR)** — như `reports/crawl_v2_test_eval/siglip2_app/summary.json` (script: `scripts/run_report_eval_crawl.py`, bootstrap `reports/crawl_v2_test_eval/bootstrap_ci_1000.py`). Cấu hình: T2I `baseline`, `cfg_v5_11`; CIR `baseline`, `cir_v1_08`.
2. **Bộ crawl mới (crawl_v3, 3.587 ảnh, 209 câu T2I, 120 cặp CIR)** — như `reports/crawl_v3_eval/siglip2/summary.json` và phần `bo_sung_v08` (scripts `scripts/run_report_eval_crawl.py`, `scripts/eval_cir_v1_08_addon.py`). Cấu hình T2I: `baseline`, `cfg_v5_01`, `cfg_v5_09`, `cfg_v5_10`, `cfg_v5_11`; CIR: `baseline`, `cir_v1_05`, `cir_v1_06`, `cir_v1_07`, `cir_v1_08`. Người dùng đã cho phép chạy crawl_v3 cho B4 (06/12/2026).
3. **Độ trễ** bốn luồng (Text→Ảnh cfg_v5_11, Ảnh→Ảnh trong bộ nhớ và đọc từ đĩa, CIR Catalog, CIR Upload) trên gallery bộ crawl đầu tiên 10.057 ảnh, efSearch 128, 20 truy vấn khởi động + 3 lượt — như Bảng 3.11 của báo cáo (tìm script/kết quả gốc trong `scripts/run_latency_best_config.py`, `scripts/p4_latency.py`, `reports/`).
4. **Ảnh→Ảnh** 200 ảnh ngẫu nhiên bộ crawl đầu tiên (seed như bản gốc) và trên crawl_v3 — như mục 3.3.4 báo cáo (B1: R@10 0,802 và 0,663); tìm script gốc trong `scripts/`/`reports/`.

Với mỗi phép đo: in số B1 (đọc lại từ file kết quả gốc, KHÔNG chạy lại B1 trừ khi cần để kiểm tra code tái lập — nếu chạy lại B1 thì số phải khớp file gốc, nếu không khớp thì DỪNG và báo) và số B4, chênh lệch B4−B1 với bootstrap ghép cặp 1.000 lần seed 42 (KTC 95%).

## Ràng buộc BẮT BUỘC
- **Không sửa** `config.yaml`, `app/`, `src/` theo cách làm đổi hành vi app; **không ghi đè** bất kỳ thứ gì trong `index/` hay `data/checkpoints_*`. Ứng dụng sau khi xong phải chạy y như trước với B1.
- Chỉ mục/gallery của B4 dựng vào `data/bench_b4_tmp/system/`; nếu script chỉ đọc checkpoint/chỉ mục từ `config.yaml`, hãy thêm tham số/biến môi trường override (mặc định giữ hành vi cũ) hoặc dùng bản sao config tạm — tuyệt đối không đổi file config thật. Nếu buộc phải đổi tạm thì sao lưu, và khôi phục + kiểm tra SHA-256 trùng bản gốc trước khi kết thúc.
- Kết quả ghi vào `reports/hoan_thien/b4_10ep/system/` (json, per_query csv) và tóm tắt `reports/hoan_thien/b4_10ep/SUMMARY_system.md`.
- **RAM máy chỉ ~6–9 GB trống**: chạy TUẦN TỰ từng bước, một tiến trình Python nặng tại một thời điểm, giải phóng model giữa các bước; mã hóa theo shard như lần trước. Không chạy song song.
- Không huấn luyện, không chỉnh tham số cấu hình nào sau khi xem kết quả, không thêm cấu hình mới.
- Không sửa `bao_cao/` hay bất kỳ file .docx nào.
- Sau khi xong chạy `pytest tests -q` (nếu nặng thì chỉ các test liên quan tới file đã sửa) và ghi kết quả vào SUMMARY_system.md.

## Đầu ra SUMMARY_system.md
1. Bảng hệ thống crawl_v2_test (giống bố cục Bảng 3.6: chỉ số | n | B1 | B4 | B4−B1 | KTC 95%), gồm Recall@1, Recall@10, mAP@10, tỉ lệ sai lĩnh vực@10, các lát cắt (tên sản phẩm thật, câu ghép từ nhãn, câu không dấu) cho T2I; CIR Recall@1/10, mAP@10.
2. Bảng crawl_v3 theo từng cấu hình (giống Bảng 3.8 và 3.9), cột B1 và B4.
3. Bảng độ trễ p50/p95/p99 (giống Bảng 3.11) B1 vs B4.
4. Ảnh→Ảnh B1 vs B4.
5. Danh sách file sửa/thêm, lệnh đã chạy, bước lỗi/bỏ qua, xác nhận config.yaml và index/ không đổi (SHA-256 trước/sau).
Chỉ viết bảng, số và gạch đầu dòng; không viết nhận định dài.
