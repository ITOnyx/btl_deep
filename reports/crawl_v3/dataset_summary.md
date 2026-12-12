# crawl_v3 — tập test ngoài miền mới

- Thời điểm: `2026-11-26T05:51:30+00:00`. Chỉ gồm sản phẩm chưa có trong crawl_v2 / external_test (theo URL), đã khử trùng nội bộ (SHA-1, pHash ≤ 1) và chéo với crawl_v2 + ảnh huấn luyện có trên máy (SHA-1, pHash ≤ 4).
- Ảnh pass sau crawl: 4,374 → sạch: **3,890** (nhãn ok: **3,587**, needs_review: 303).
- Loại bỏ: `{'dup_sha1': 211, 'dup_phash': 49, 'overlap_crawl_v2': 179, 'overlap_catalog': 45}`.
- Giới hạn: ảnh Tiki dùng khi huấn luyện checkpoint không có trên máy nên không đối chiếu trùng được.

## Theo thương hiệu (nhãn ok)

| Thương hiệu | Ảnh |
|---|---:|
| Pantio | 601 |
| IVY moda | 476 |
| Cardina | 476 |
| Old Sailor | 410 |
| Coolmate | 366 |
| WatchStore | 298 |
| YaMe | 261 |
| Aristino | 202 |
| Teelab | 151 |
| Biti's | 147 |
| Rabity | 72 |
| Dottie | 67 |
| Chautfifth | 53 |
| Mắt Kính Shady | 7 |

## Theo loại (nhãn ok) và so với crawl_v2

| articleType | crawl_v3 | crawl_v2 |
|---|---:|---:|
| Tshirts | 754 | 1218 |
| Shirts | 456 | 1028 |
| Shorts | 304 | 249 |
| Watches | 298 | 976 |
| Dresses | 272 | 889 |
| Trousers | 222 | 474 |
| Jackets | 184 | 446 |
| Tops | 150 | 34 |
| Jeans | 146 | 54 |
| Skirts | 144 | 439 |
| Sweaters | 106 | 70 |
| Sweatshirts | 76 | 15 |
| Socks | 76 | 85 |
| Handbags | 68 | 262 |
| Sandals | 37 | 498 |
| Sports Shoes | 36 | 492 |
| Blazers | 30 | 25 |
| Clothing Set | 26 | 101 |
| Flip Flops | 25 | 273 |
| Belts | 24 | 91 |
| Trunk | 22 | 3 |
| Track Pants | 15 | 2 |
| Briefs | 15 | 40 |
| Backpacks | 13 | 180 |
| Caps | 13 | 23 |
| Casual Shoes | 9 | 47 |
| Hat | 8 | 2 |
| Sunglasses | 7 | 1306 |
| Swimwear | 6 | 12 |
| Bra | 6 | 2 |
| Messenger Bag | 6 | 41 |
| Boxers | 5 | 43 |
| Night suits | 5 | 0 |
| Flats | 4 | 109 |
| Waistcoat | 4 | 7 |
| Heels | 3 | 104 |
| Clutches | 3 | 27 |
| Leggings | 3 | 0 |
| Formal Shoes | 2 | 52 |
| Wallets | 2 | 85 |
| Waist Pouch | 1 | 1 |
| Duffel Bag | 1 | 39 |

- Loại MỚI so với crawl_v2: ['Leggings', 'Night suits']
- Có màu: 2638/3587 (73.5%)
