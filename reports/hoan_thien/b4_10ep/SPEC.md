# Nhiệm vụ: đánh giá checkpoint SigLIP2 mới (10 epoch) — mã B4 — so với B1 và B0

Bối cảnh: dự án đã có pipeline benchmark cho 4 cấu hình B0–B3 (xem src/eval/benchmarks/encoders.py, scripts/p4_*.py, scripts/p4f_*.py).
Người dùng vừa train lại SigLIP2 10 epoch. Cần biết checkpoint mới (B4) có tốt hơn checkpoint SigLIP2 hiện tại (B1) không, ở mức MÔ HÌNH THUẦN.

## B4
- checkpoint: data/checkpoints_siglip2_10ep/best_model.pt
- sha256: 4d2dd9a8d66d438e424cce03db6a228710800dc1a4c79b67899d8f1d75cdc11e
- cùng kiến trúc/tiền xử lý với B1: google/siglip2-so400m-patch16-256, 64 token, chữ thường, config "config.yaml" cho checkpoint_settings; chạy bằng .venv_siglip2 (như B0/B1).
- Thêm B4 vào SPECS trong src/eval/benchmarks/encoders.py và vào choices / ENV_FOR_CODE của các script cần dùng. Chỉ THÊM, không đổi hành vi của B0–B3.

## Cần đo (B4, dùng đúng truy vấn, gallery, cách chấm như B0–B3; kiểm sha256 manifest như script hiện có)
1. Fashion200K: Text→Ảnh tiếng Anh (full), Text→Ảnh tiếng Việt v2, Ảnh→Ảnh.
2. FashionIQ CIR (sum): EN và VI, bỏ ảnh tham chiếu, full, trung bình 3 loại; thêm Recall@10/Recall@50 theo cách KHÔNG loại ảnh tham chiếu (con số dùng để đặt cạnh CLIP4Cir).
3. Bộ tự xây: crawl_v2_test và crawl_v3 (người dùng đã xác nhận ngày 06/12/2026 cho phép chạy crawl_v3 cho B4): Text→Ảnh và CIR sum, mô hình thuần; kèm các lát cắt đã có (câu không dấu, câu ghép từ nhãn) và phân nhóm theo số ảnh đúng g nếu script có sẵn.
4. Bootstrap ghép cặp 1.000 lần, seed 42: hiệu số B4−B1 và B4−B0 cho Recall@10 và mAP@10 trên từng tác vụ (khoảng tin cậy 95%).
5. Không cần đo độ trễ, không cần cấu hình hệ thống (rerank).

## Ràng buộc BẮT BUỘC
- KHÔNG ghi đè bất kỳ file kết quả/hình nào đã có của B0–B3 (reports/hoan_thien/data/*.json, figures, own_bench_results.json, own_bench_crawl_v3_results.json...). Nếu script gộp nhiều mã rồi ghi file chung, thêm tham số để chỉ chạy B4 và ghi ra thư mục riêng.
- Mọi đầu ra của B4 ghi vào reports/hoan_thien/b4_10ep/ (gallery/index tạm của B4 để ở data/bench_b4_tmp/, KHÔNG để trong index/).
- KHÔNG sửa: app/, config.yaml, index/ (chỉ mục ứng dụng), data/checkpoints_siglip2/, bao_cao/, "Claude outputs/", docs/. KHÔNG train. KHÔNG git commit.
- Máy chỉ còn ~7–9 GB RAM trống: mã hóa từng mã một, giải phóng mô hình giữa các bước (dùng đường low_mem như hiện có).

## Kết quả cần nộp
reports/hoan_thien/b4_10ep/SUMMARY.md gồm:
- Bảng: Tác vụ | Độ đo | B0 | B1 | B4 | B4−B1 [CI 95%] | B4−B0 [CI 95%] (Recall@10 và mAP@10; FashionIQ thêm R@50; số B0/B1 lấy từ file kết quả đã có, không tính lại).
- Danh sách file code đã sửa và lệnh đã chạy.
- Ghi rõ bước nào lỗi/bỏ qua nếu có. Chỉ ghi số và nhận xét ngắn, không viết kết luận cho báo cáo.
Kèm b4_results.json chứa số liệu thô. Xong thì dừng.
