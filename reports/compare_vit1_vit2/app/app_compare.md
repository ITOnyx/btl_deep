```
SO SÁNH TRÊN APP: vit-1 vs vit-2 — reference_gallery 38.646 sp, top 10, cấu hình mặc định của app
  vit-1: Tra cứu sản phẩm thời trang [vit-1] | Cấu hình Text - Ảnh: cfg_v5_11 | Cấu hình CIR: cir_v1_07 | VRAM: 1716 MB / 4.0 GB | Checkpoint: e2f82fee26c786c2... | Hash Guard: Hợp lệ | Quy mô gallery: 38,646 vector
  vit-2: Tra cứu sản phẩm thời trang | Cấu hình Text - Ảnh: cfg_v5_11 | Cấu hình CIR: cir_v1_07 | VRAM: 1716 MB / 4.0 GB | Checkpoint: 5ceac0189763ea38... | Hash Guard: Hợp lệ | Quy mô gallery: 38,646 vector

=== TEXT → ẢNH (cfg_v5_11) ===
Truy vấn                               đích (loại|giới|màu)           trùng  loại v1→v2 giới v1→v2  màu v1→v2   giây v1→v2
áo sơ mi nam màu xanh dương            Shirts | Men | Blue                0      10→10      10→10      10→10    0.64→0.56   =
ao so mi nam mau xanh                  Shirts | Men | Blue                0      10→10      10→10       5→8     0.24→0.33   ▲
giày thể thao chạy bộ nam màu đen      Sports Shoes | Men | Black         2      10→10      10→10      10→10    0.18→0.38   =
dam da hoi nu mau do sang trong        Dresses | Women | Red              5      10→10      10→10       9→10    0.35→0.26   ▲
túi đeo chéo nam đựng ipad             Handbags/Laptop Bag/Messenger      7      10→10      10→10      10→10    0.27→0.28   =
quan tay nu mau den                    Trousers | Women | Black           6      10→10      10→10      10→10    0.30→0.13   =
đồng hồ nam dây da                     Watches | Men | -                  3      10→10      10→10      10→10    0.15→0.29   =
dep quai hau nam                       Sandals/Sports Sandals | Men |     0      10→10      10→10      10→10    0.24→0.13   =
áo thun nữ màu trắng                   Tshirts | Women | White            0      10→10      10→10      10→10    0.44→0.26   =
quan jean nam xanh                     Jeans | Men | Blue                 1      10→10      10→10      10→10    0.17→0.25   =
balo du lịch màu đen                   Backpacks | - | Black              1       7→10      10→10       7→10    0.40→0.13   ▲
ví da nữ màu nâu                       Wallets | Women | Brown            3      10→10      10→10      10→10    0.34→0.20   =
TỔNG                                                                    2.3   117→120    120→120    111→118    (trên 120 item mỗi bên; trùng = TB)

=== CIR CATALOG (cir_v1_07) ===
Truy vấn                               đích (loại|giới|màu)           trùng  loại v1→v2 giới v1→v2  màu v1→v2   giây v1→v2
57325 + chuyển sang màu trắng          Bra | Women | White                8      10→10      10→10      10→10    0.21→0.38   =
43776 + chuyển sang màu bạc            Earrings | Women | Silver          0      10→10      10→10      10→10    0.41→0.19   =
11442 + đổi sang màu xám               Tops | Women | Grey                3      10→10      10→10      10→10    0.31→0.13   =
31107 + mẫu dành cho nam               Tshirts | Men | Green              1      10→10      10→10      10→10    0.33→0.25   =
11714 + mẫu dành cho nam               Shirts | Men | Blue                0      10→10      10→10      10→10    0.22→0.41   =
14134 + đổi sang cho nam               Track Pants | Men | Grey           8      10→10      10→10      10→10    0.26→0.13   =
TỔNG                                                                    3.3    60→60      60→60      60→60     (trên 60 item mỗi bên; trùng = TB)

=== ẢNH → ẢNH (model_only, bỏ chính ảnh truy vấn) ===
Truy vấn                               đích (loại|giới|màu)           trùng  loại v1→v2 giới v1→v2  màu v1→v2   giây v1→v2
46884                                  Casual Shoes | Boys | Black        0       8→9        3→1        6→3     0.55→0.55   ▼
5419                                   Tshirts | Boys | Black             0       9→9        1→5        9→9     0.41→0.30   ▲
32318                                  Watches | Men | White              0       9→9        9→9        3→7     0.31→0.31   ▲
32012                                  Socks | Men | Black                3       9→9        9→9        8→8     0.34→0.34   =
38166                                  Sunglasses | Women | White         1       9→9        9→9        0→0     0.23→0.36   =
TỔNG                                                                    0.8    44→45      31→33      26→27     (trên 45 item mỗi bên; trùng = TB)

▲ vit-2 tốt hơn (tổng số item đúng loại+giới+màu nhiều hơn), ▼ kém hơn, = bằng nhau. 'giây' là thời gian app hiển thị (một lần đo, gồm cả vẽ giao diện).
```
