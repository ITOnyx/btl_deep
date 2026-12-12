# Hướng dẫn Khởi chạy Ứng dụng Streamlit (Pha 6)

Tài liệu hướng dẫn khởi chạy và vận hành ứng dụng tra cứu sản phẩm thời trang đa phương thức bằng giao diện Streamlit.

---

## 1. Yêu cầu Hệ thống & Môi trường

- **Hệ điều hành:** Windows / Linux (đã kiểm thử trên Windows 11, CUDA 12.x).
- **Python:** `3.12.x`.
- **GPU & VRAM:** NVIDIA GeForce RTX (hoặc tương đương), VRAM tối thiểu 4.0 GB (SigLIP ViT-SO400M FP16 chiếm ~1.8 GB VRAM). Có thể chạy trên CPU (chậm hơn).
- **Thư viện chính:**
  - `streamlit >= 1.40.0` (phiên bản cài đặt: `1.65.0`)
  - `torch >= 2.0.0`
  - `faiss-cpu` / `faiss-gpu`
  - `transformers`, `pillow`, `pyyaml`, `numpy`

---

## 2. Kiểm tra Trước khi Chạy (Pre-flight Check)

Đảm bảo các tệp trọng yếu tồn tại và toàn vẹn:
1. Checkpoint SigLIP: `data/checkpoints_siglip-vit/best_model.pt` (SHA-256: `e2f82fee26c786c2ea9e521d8341e7bbfc29c0980cebac46688c5522ff64215d`).
2. Chỉ mục FAISS Gallery mặc định: `index/test_gallery/` (`faiss_hnsw.bin`, `image_embeddings.npy`, `id_map.json`, `manifest.json`).
3. Khóa Hash Guard (Luật 6): Engine sẽ tự động đối chiếu SHA-256 trong `config.yaml` với `manifest.json`. Nếu lệch, ứng dụng sẽ từ chối nạp và báo lỗi đỏ trên màn hình.

---

## 3. Lệnh Khởi chạy Ứng dụng

Chạy lệnh Streamlit từ thư mục gốc của dự án (`d:\Kì 7\Hoc_sau_ver4`):

```bash
# Khởi chạy trên cổng 8501, giới hạn cục bộ localhost 127.0.0.1 (không mở ra mạng ngoài)
streamlit run app/main.py --server.port 8501 --server.address 127.0.0.1
```

Sau khi chạy lệnh, mở trình duyệt tại địa chỉ:
```
http://127.0.0.1:8501
```

*(Lưu ý: Sau khi hoàn thành kiểm thử demo, nhấn `Ctrl + C` trong terminal để tắt máy chủ Streamlit. Tuyệt đối không để máy chủ tiếp tục chạy ngầm trong nền hoặc mở cổng ra ngoài mạng nội bộ).*

---

## 4. Hướng dẫn Thử nghiệm 4 Luồng Nghiệp vụ

Ứng dụng chia thành 4 thẻ (tabs) nghiệp vụ chính:

### Luồng 1: Text → Ảnh (`🔤 1. Text → Ảnh`)
- **Mô tả:** Nhập mô tả sản phẩm bằng tiếng Việt tự nhiên (hỗ trợ cả **có dấu** và **không dấu**).
- **Thao tác:**
  1. Nhập văn bản hoặc bấm vào các nút gợi ý mẫu nhanh (ví dụ: `áo sơ mi nam màu xanh`, `ao so mi nam mau xanh`, `váy hoa nữ`, `giay the thao nam`).
  2. Bấm nút **"Tìm kiếm 🚀"**.
  3. Xem Top-10 sản phẩm kèm ảnh, thông tin loại/giới/màu và điểm tương đồng.
  4. Mở rộng phần *"Chi tiết điểm"* để xem Cosine gốc, Attribute Bonus từ Parser và Điểm tổng.

### Luồng 2: Ảnh → Ảnh (`🖼️ 2. Ảnh → Ảnh`)
- **Mô tả:** Tìm kiếm sản phẩm có hình thức, kiểu dáng tương tự từ một ảnh truy vấn.
- **Thao tác:**
  1. Tải ảnh lên (hỗ trợ JPG, PNG, WebP, dung lượng tối đa 10 MB). Ảnh được xử lý **hoàn toàn trong bộ nhớ RAM**, không bao giờ ghi ra đĩa.
  2. Hoặc tích chọn *"Dùng ảnh mẫu từ Gallery (Sanity Check)"* để thử nghiệm tính năng tự truy xuất (Self-Retrieval): sản phẩm mẫu từ gallery (ví dụ `15970`, `1855`, `7990`) sẽ xuất hiện chính xác ở Rank 1 với Cosine ≈ `1.0000`.
  3. Bấm **"Tìm kiếm sản phẩm tương tự"** và xem Top-10.

### Luồng 3: CIR Catalog (`🔄 3. CIR (Catalog) [THỬ NGHIỆM]`)
- **Mô tả:** Chọn sản phẩm tham chiếu có sẵn trong catalog và nhập câu chỉnh sửa mong muốn.
- **Thao tác:**
  1. Nhập mã sản phẩm (Product ID, ví dụ `15970`, `1855`, `7990`) hoặc bấm nút mẫu.
  2. Nhập yêu cầu chỉnh sửa (Modifier, ví dụ: `nhưng màu đỏ`, `thay bằng màu tím lavender`).
  3. Bấm **"Tìm kiếm biến thể CIR Catalog 🚀"** để xem kết quả hòa trộn đa phương thức.

### Luồng 4: CIR Upload (`📤 4. CIR (Tải lên) [THỬ NGHIỆM]`)
- **Mô tả:** Tải ảnh bên ngoài lên RAM và kết hợp với câu chỉnh sửa văn bản.
- **Thao tác:**
  1. Tải ảnh lên hoặc chọn ảnh mẫu thử nghiệm.
  2. Nhập yêu cầu biến đổi (Modifier, ví dụ: `nhưng màu vàng tươi`, `chuyển thành màu xanh lá cây`).
  3. Bấm **"Tìm kiếm biến thể sản phẩm 🚀"**.

---

## 5. Thanh Điều khiển Bên (Sidebar Controls)

- **Bộ sưu tập (Gallery):**
  - `test_gallery` (Mặc định, N=1,290): Gallery test split chuẩn, phục vụ đánh giá và nghiệm thu.
  - `reference_gallery` (Tham khảo, N=38,646): Gallery lớn có chứa cả ảnh huấn luyện (có cảnh báo rõ: ƯỚC LƯỢNG LẠC QUAN theo Luật C.3).
- **Cấu hình Text → Ảnh:**
  - `cfg_v5_09` (Mặc định, đề xuất): Cấu hình chiến thắng Pha 5c (γ=1.0, tier_soft bonus).
  - `cfg_v5_01` (An toàn): Cấu hình an toàn baseline (γ=1.5).
  - `model_only` (Tham chiếu): Model thuần SigLIP (γ=0.0, thuần cosine similarity).
- **Cấu hình CIR:**
  - `cir_v1_05` (Mặc định): Hệ thống CIR (+ C3 Attribute Bonus).
  - `cir_v1_01` (Tham chiếu): Baseline bộ nối fused combiner thuần tiếng Anh (chưa bonus).
- **Tùy chọn:** Điều chỉnh Top-K (1-20), bật/tắt hiển thị chi tiết điểm, thuộc tính parser và thời gian phản hồi.
- **Bảng trạng thái:** Hiển thị VRAM thực tế, Seed (42), Checkpoint Hash và trạng thái khóa Hash Guard.
