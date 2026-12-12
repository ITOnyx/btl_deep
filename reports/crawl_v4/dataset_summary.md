# crawl_v4 — biến thể màu bổ sung kho demo

- Thời điểm: `2026-11-26T17:20:01+00:00`. Mỗi ảnh là MỘT màu của một sản phẩm (ảnh gắn với biến thể màu trên trang).
- Loại mọi sản phẩm đã có trong crawl_v2 / external_test / crawl_v3 (theo URL gốc) và khử trùng chéo (SHA-1, pHash ≤ 4) với crawl_v2, crawl_v3 và ảnh huấn luyện có trên máy. KHÔNG dùng cho số liệu đánh giá.
- Ảnh pass sau crawl: 2,166 → sạch: **1,956** (nhãn ok: **1,800**).
- Loại bỏ: `{'missing_file': 129, 'dup_sha1': 22, 'dup_phash_cung_mau': 1, 'overlap_crawl_v2_v3': 51, 'overlap_catalog': 7}`.
- Độ phủ tổ hợp (loại, giới, màu) thông dụng trong kho gộp: trống 51 → **44**, dưới 10 sản phẩm 208/481 → **186/481**.

## Theo thương hiệu (nhãn ok)

| Thương hiệu | Ảnh |
|---|---:|
| Cardina | 607 |
| Pantio | 571 |
| YaMe | 350 |
| Coolmate | 197 |
| Old Sailor | 72 |
| Dottie | 3 |

## Theo loại × màu (nhãn ok, 25 tổ hợp nhiều nhất)

| Loại | Màu | Ảnh |
|---|---|---:|
| Tshirts | Black | 78 |
| Tshirts | White | 53 |
| Jackets | Blue | 47 |
| Dresses | Black | 40 |
| Tshirts | Grey | 37 |
| Jackets | Brown | 37 |
| Shirts | White | 36 |
| Shirts | Black | 32 |
| Dresses | Blue | 30 |
| Jackets | Black | 28 |
| Skirts | Black | 27 |
| Tshirts | Blue | 27 |
| Jackets | Pink | 26 |
| Dresses | Brown | 25 |
| Trousers | Brown | 25 |
| Trousers | Black | 24 |
| Shorts | Black | 22 |
| Tshirts | Brown | 22 |
| Shirts | Blue | 22 |
| Dresses | White | 22 |
| Tops | Black | 21 |
| Sweaters | Blue | 21 |
| Socks | Black | 21 |
| Dresses | Pink | 20 |
| Sweaters | Black | 20 |
