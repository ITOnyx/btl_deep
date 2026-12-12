# So sánh vit-1 và vit-2 trên cùng truy vấn (test_gallery, N = 1.290, top_k = 10)

- vit-1: bản sao tạm của `config.yaml.bak_vit1` + `index/_backup_vit1/test_gallery` (hash `e2f82fee26c7…`, Hash Guard khớp).
- vit-2: `config.yaml` + `index/test_gallery` hiện tại (hash `5ceac0189763…`, Hash Guard khớp).
- Hai config chỉ khác `checkpoint_dir`, `checkpoint_file`, `read_only`, `checkpoint_hash`; `id_map.json` của hai index giống hệt nhau. Không sửa checkpoint/index/config; bản sao tạm đã xóa sau khi chạy.
- Script: `compare_vit1_vit2.py`, `summarize_compare.py` (bản sao trong thư mục này). Dữ liệu: `per_query.csv` (từng truy vấn, Top-10 của cả hai), `raw.json`.
- **Đúng loại / giới / màu** = số item trong Top-10 khớp thuộc tính đích (giới `Unisex` được tính là khớp; thuộc tính không nêu thì tính khớp hết). Thuộc tính đích của câu Text→Ảnh do người viết gán tay (xem `per_query.csv`); CIR lấy `target_attrs` trong `eval/cir_eval_test.json`; Ảnh→Ảnh lấy thuộc tính của ảnh truy vấn.
- Số truy vấn nhỏ (12 / 6 / 5) nên đây là so sánh định tính. CI 95% là bootstrap theo truy vấn (2.000 lần) của chênh lệch vit-2 − vit-1; **CI chứa 0 nghĩa là nằm trong sai số**.
- Lỗi: không có truy vấn nào lỗi ở cả hai checkpoint.
- Bước 5 (chụp màn hình Streamlit) **không làm**: cần đổi config qua lại, và phần so sánh bằng script đã đủ.

## 1. Tổng hợp theo cấu hình

| Luồng / cấu hình | n | overlap@10 TB | Δ đúng loại [CI 95%] | Δ đúng giới [CI 95%] | Δ đúng màu [CI 95%] | cos top-1 TB (v1 → v2) | ms trung vị (v1 → v2) |
|---|---:|---:|---|---|---|---|---|
| Text→Ảnh `cfg_v5_09` | 12 | 4,4 / 10 | +0,50 [-0,67; +2,17] (trong sai số) | -0,25 [-0,75; +0,00] (trong sai số) | +0,50 [-0,33; +1,33] (trong sai số) | 0,587 → 0,619 | 24,4 → 27,4 |
| Text→Ảnh `cfg_v5_11` | 12 | 6,9 / 10 | +0,08 [+0,00; +0,25] (trong sai số) | +0,00 [+0,00; +0,00] (trong sai số) | -0,25 [-0,75; +0,00] (trong sai số) | 0,637 → 0,670 | 29,2 → 30,1 |
| CIR Catalog `cir_v1_05` | 6 | 0,5 / 10 | +2,33 [+0,67; +4,00] | +0,50 [+0,00; +1,17] (trong sai số) | +4,00 [+1,83; +6,50] | 0,095 → 0,121 | 25,8 → 27,4 |
| CIR Catalog `cir_v1_07` | 6 | 7,0 / 10 | +0,00 [+0,00; +0,00] (trong sai số) | +0,00 [+0,00; +0,00] (trong sai số) | +0,00 [+0,00; +0,00] (trong sai số) | 0,723 → 0,784 | 27,7 → 32,1 |
| Ảnh→Ảnh `model_only` | 5 | 5,0 / 10 | +0,00 [+0,00; +0,00] (trong sai số) | -0,80 [-1,40; -0,20] | +0,80 [-0,20; +2,20] (trong sai số) | 0,906 → 0,958 | 75,1 → 77,7 |

Ghi chú: cosine top-1 của hai checkpoint nằm trên hai không gian vector khác nhau nên chỉ so được xu hướng, không so tuyệt đối. Độ trễ đo một lần mỗi truy vấn (truy vấn đầu tiên của mỗi luồng có thể chậm do khởi động, ví dụ CIR #57325 vit-1 164,5 ms, Ảnh→Ảnh #46884 vit-1 307,3 ms), nên chỉ dùng trung vị.

## 2. Từng truy vấn

| Cấu hình | Truy vấn | Dạng | overlap@10 | Loại v1/v2 | Giới v1/v2 | Màu v1/v2 | cos top-1 v1/v2 | ms v1/v2 |
|---|---|---|---:|---|---|---|---|---|
| `cfg_v5_09` | áo sơ mi nam màu xanh dương | có dấu | 6 | 10/10 | 10/10 | 10/10 | 0,754/0,809 | 27,3/26,6 |
| `cfg_v5_09` | ao so mi nam mau xanh | không dấu | 2 | 0/0 | 10/10 | 10/8 | 0,584/0,497 | 23,8/28,3 |
| `cfg_v5_09` | giày thể thao chạy bộ nam màu đen | có dấu | 8 | 6/6 | 10/10 | 10/10 | 0,822/0,829 | 24,4/40,1 |
| `cfg_v5_09` | dam da hoi nu mau do sang trong | không dấu | 1 | 0/0 | 10/10 | 4/5 | 0,448/0,384 | 23,8/24,9 |
| `cfg_v5_09` | túi đeo chéo nam đựng ipad | có dấu, ngoài lexicon | 5 | 1/1 | 10/10 | 10/10 | 0,435/0,385 | 22,8/25,0 |
| `cfg_v5_09` | quan tay nu mau den | không dấu | 1 | 0/1 | 10/10 | 10/9 | 0,445/0,446 | 25,4/25,6 |
| `cfg_v5_09` | đồng hồ nam dây da | có dấu | 5 | 10/10 | 10/10 | 10/10 | 0,705/0,654 | 34,3/32,2 |
| `cfg_v5_09` | dep quai hau nam | không dấu, ngoài lexicon | 5 | 10/10 | 10/10 | 10/10 | 0,507/0,545 | 29,8/26,1 |
| `cfg_v5_09` | áo thun nữ màu trắng | có dấu | 6 | 10/8 | 9/9 | 6/9 | 0,700/0,803 | 24,8/38,9 |
| `cfg_v5_09` | quan jean nam xanh | không dấu | 0 | 0/9 | 10/10 | 10/10 | 0,426/0,498 | 24,5/60,0 |
| `cfg_v5_09` | balo du lịch màu đen | có dấu, ngoài lexicon | 7 | 10/8 | 10/10 | 6/8 | 0,696/0,720 | 23,7/28,1 |
| `cfg_v5_09` | ví da nữ màu nâu | có dấu | 7 | 9/9 | 10/7 | 4/7 | 0,519/0,859 | 24,3/24,4 |
| `cfg_v5_11` | áo sơ mi nam màu xanh dương | có dấu | 6 | 10/10 | 10/10 | 10/10 | 0,754/0,809 | 54,5/34,1 |
| `cfg_v5_11` | ao so mi nam mau xanh | không dấu | 2 | 10/10 | 10/10 | 6/3 | 0,694/0,742 | 36,7/31,1 |
| `cfg_v5_11` | giày thể thao chạy bộ nam màu đen | có dấu | 8 | 10/10 | 10/10 | 6/6 | 0,725/0,759 | 35,1/29,6 |
| `cfg_v5_11` | dam da hoi nu mau do sang trong | không dấu | 8 | 10/10 | 10/10 | 0/0 | 0,665/0,448 | 28,2/27,0 |
| `cfg_v5_11` | túi đeo chéo nam đựng ipad | có dấu, ngoài lexicon | 5 | 4/4 | 10/10 | 10/10 | 0,526/0,384 | 27,1/27,0 |
| `cfg_v5_11` | quan tay nu mau den | không dấu | 10 | 3/3 | 10/10 | 7/7 | 0,732/0,648 | 28,4/34,6 |
| `cfg_v5_11` | đồng hồ nam dây da | có dấu | 5 | 10/10 | 10/10 | 10/10 | 0,705/0,654 | 25,7/34,8 |
| `cfg_v5_11` | dep quai hau nam | không dấu, ngoài lexicon | 8 | 10/10 | 10/10 | 10/10 | 0,644/0,546 | 26,2/24,7 |
| `cfg_v5_11` | áo thun nữ màu trắng | có dấu | 6 | 10/10 | 10/10 | 6/6 | 0,700/0,803 | 31,5/32,3 |
| `cfg_v5_11` | quan jean nam xanh | không dấu | 9 | 10/10 | 10/10 | 9/9 | 0,279/0,652 | 30,0/30,6 |
| `cfg_v5_11` | balo du lịch màu đen | có dấu, ngoài lexicon | 7 | 5/6 | 10/10 | 10/10 | 0,696/0,735 | 32,3/25,7 |
| `cfg_v5_11` | ví da nữ màu nâu | có dấu | 9 | 10/10 | 10/10 | 3/3 | 0,519/0,859 | 23,0/28,8 |
| `cir_v1_05` | #57325 (Bra/Women/Grey) + "chuyển sang màu trắng" | đổi màu | 1 | 2/2 | 4/6 | 10/10 | 0,098/0,106 | 164,5/28,7 |
| `cir_v1_05` | #43776 (Earrings/Women/White) + "chuyển sang màu bạc" | đổi màu | 0 | 0/6 | 9/10 | 4/7 | 0,085/0,133 | 28,3/25,7 |
| `cir_v1_05` | #11442 (Tops/Women/Purple) + "đổi sang màu xám" | đổi màu | 0 | 1/3 | 4/4 | 8/10 | 0,106/0,123 | 24,5/27,3 |
| `cir_v1_05` | #31107 (Tshirts/Boys/Green) + "mẫu dành cho nam" | đổi giới tính | 0 | 6/8 | 10/10 | 0/9 | 0,089/0,095 | 26,2/27,2 |
| `cir_v1_05` | #11714 (Shirts/Women/Blue) + "mẫu dành cho nam" | đổi giới tính | 2 | 10/10 | 10/10 | 2/6 | 0,107/0,152 | 25,3/28,3 |
| `cir_v1_05` | #14134 (Track Pants/Women/Grey) + "đổi sang cho nam" | đổi giới tính | 0 | 0/4 | 10/10 | 0/6 | 0,082/0,117 | 25,3/27,5 |
| `cir_v1_07` | #57325 (Bra/Women/Grey) + "chuyển sang màu trắng" | đổi màu | 9 | 10/10 | 10/10 | 4/4 | 0,732/0,742 | 27,1/27,8 |
| `cir_v1_07` | #43776 (Earrings/Women/White) + "chuyển sang màu bạc" | đổi màu | 9 | 10/10 | 10/10 | 3/3 | 0,837/0,921 | 25,7/28,0 |
| `cir_v1_07` | #11442 (Tops/Women/Purple) + "đổi sang màu xám" | đổi màu | 4 | 10/10 | 10/10 | 4/4 | 0,924/0,650 | 27,7/35,6 |
| `cir_v1_07` | #31107 (Tshirts/Boys/Green) + "mẫu dành cho nam" | đổi giới tính | 9 | 10/10 | 10/10 | 10/10 | 0,868/0,926 | 27,7/33,9 |
| `cir_v1_07` | #11714 (Shirts/Women/Blue) + "mẫu dành cho nam" | đổi giới tính | 6 | 10/10 | 10/10 | 10/10 | 0,635/0,693 | 37,6/41,1 |
| `cir_v1_07` | #14134 (Track Pants/Women/Grey) + "đổi sang cho nam" | đổi giới tính | 5 | 5/5 | 10/10 | 7/7 | 0,339/0,769 | 32,9/30,4 |
| `model_only` | #46884 (Casual Shoes/Boys/Black) | ảnh test_gallery | 3 | 9/9 | 4/3 | 5/5 | 0,933/0,899 | 307,3/61,1 |
| `model_only` | #5419 (Tshirts/Boys/Black) | ảnh test_gallery | 6 | 10/10 | 3/2 | 9/10 | 0,800/0,966 | 102,6/101,0 |
| `model_only` | #32318 (Watches/Men/White) | ảnh test_gallery | 5 | 10/10 | 10/10 | 3/6 | 0,953/0,969 | 73,7/81,6 |
| `model_only` | #32012 (Socks/Men/Black) | ảnh test_gallery | 5 | 10/10 | 9/9 | 3/4 | 0,860/0,974 | 75,1/77,7 |
| `model_only` | #38166 (Sunglasses/Women/White) | ảnh test_gallery | 6 | 10/10 | 10/8 | 1/0 | 0,985/0,983 | 58,0/63,8 |

## 3. Truy vấn khác biệt nhiều (overlap@10 ≤ 5)

| Cấu hình | Truy vấn | overlap | Thay đổi chính |
|---|---|---:|---|
| `cfg_v5_09` | ao so mi nam mau xanh | 2 | đúng màu 10→8 |
| `cfg_v5_09` | dam da hoi nu mau do sang trong | 1 | đúng màu 4→5 |
| `cfg_v5_09` | túi đeo chéo nam đựng ipad | 5 | Thứ hạng thay đổi nhưng số item đúng loại/giới/màu không đổi |
| `cfg_v5_09` | quan tay nu mau den | 1 | đúng loại 0→1, đúng màu 10→9 |
| `cfg_v5_09` | đồng hồ nam dây da | 5 | Thứ hạng thay đổi nhưng số item đúng loại/giới/màu không đổi |
| `cfg_v5_09` | dep quai hau nam | 5 | Thứ hạng thay đổi nhưng số item đúng loại/giới/màu không đổi |
| `cfg_v5_09` | quan jean nam xanh | 0 | đúng loại 0→9 |
| `cfg_v5_11` | ao so mi nam mau xanh | 2 | đúng màu 6→3 |
| `cfg_v5_11` | túi đeo chéo nam đựng ipad | 5 | Thứ hạng thay đổi nhưng số item đúng loại/giới/màu không đổi |
| `cfg_v5_11` | đồng hồ nam dây da | 5 | Thứ hạng thay đổi nhưng số item đúng loại/giới/màu không đổi |
| `cir_v1_05` | #57325 (Bra/Women/Grey) + "chuyển sang màu trắng" | 1 | đúng giới 4→6 |
| `cir_v1_05` | #43776 (Earrings/Women/White) + "chuyển sang màu bạc" | 0 | đúng loại 0→6, đúng giới 9→10, đúng màu 4→7 |
| `cir_v1_05` | #11442 (Tops/Women/Purple) + "đổi sang màu xám" | 0 | đúng loại 1→3, đúng màu 8→10 |
| `cir_v1_05` | #31107 (Tshirts/Boys/Green) + "mẫu dành cho nam" | 0 | đúng loại 6→8, đúng màu 0→9 |
| `cir_v1_05` | #11714 (Shirts/Women/Blue) + "mẫu dành cho nam" | 2 | đúng màu 2→6 |
| `cir_v1_05` | #14134 (Track Pants/Women/Grey) + "đổi sang cho nam" | 0 | đúng loại 0→4, đúng màu 0→6 |
| `cir_v1_07` | #11442 (Tops/Women/Purple) + "đổi sang màu xám" | 4 | Thứ hạng thay đổi nhưng số item đúng loại/giới/màu không đổi |
| `cir_v1_07` | #14134 (Track Pants/Women/Grey) + "đổi sang cho nam" | 5 | Thứ hạng thay đổi nhưng số item đúng loại/giới/màu không đổi |
| `model_only` | #46884 (Casual Shoes/Boys/Black) | 3 | đúng giới 4→3 |
| `model_only` | #32318 (Watches/Men/White) | 5 | đúng màu 3→6 |
| `model_only` | #32012 (Socks/Men/Black) | 5 | đúng màu 3→4 |
