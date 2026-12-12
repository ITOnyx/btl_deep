# Chia crawl_v2 thành dev / test (theo mẫu sản phẩm)

- Nguồn: `index/crawl_v2_gallery` (10,057 ảnh). Phân tầng theo (thương hiệu, loại); seed 42.
- Nhóm mẫu sản phẩm: 7,585 nhóm (biến thể màu của cùng một mẫu luôn cùng phía).
- **Dev:** 3,131 ảnh (31.1%) — `index/crawl_v2_dev_gallery`, `eval/crawl_v2_dev_split.json`
- **Test (tham khảo):** 6,926 ảnh (68.9%) — `index/crawl_v2_test_gallery`, `eval/crawl_v2_test_split.json`
- Lưu ý: crawl_v2 đã được xem kết quả khi sửa code, nên phần test 70% vẫn có thể lạc quan. Test chính thức ngoài miền là crawl_v3.

## Sửa nhãn bằng TaxonomyMapperV3

- Số ảnh có ít nhất một nhãn được sửa: **379** (articleType 37, gender 87, baseColour 255).
- Ảnh chuyển sang `needs_review` (không dùng làm truy vấn): 43.

| Sửa | Số ảnh |
|---|---:|
| baseColour Bronze->(trống) | 255 |
| gender Boys->needs_review | 40 |
| articleType Dresses->Trousers | 24 |
| gender Boys->Unisex | 21 |
| gender Boys->Women | 11 |
| gender Boys->Men | 9 |
| articleType Dresses->Skirts | 8 |
| gender Girls->needs_review | 3 |
| gender Boys->Girls | 2 |
| articleType Sports Shoes->Shorts | 1 |
| gender Men->Girls | 1 |
| articleType Shirts->Skirts | 1 |
| articleType Flip Flops->Messenger Bag | 1 |
| articleType Clothing Set->Casual Shoes | 1 |
| articleType Dresses->Tshirts | 1 |

## Phân bố

| Thương hiệu | Dev | Test |
|---|---:|---:|
| Aristino | 465 | 1036 |
| Biti's | 413 | 924 |
| Coolmate | 16 | 21 |
| IVY moda | 756 | 1717 |
| Juno | 211 | 448 |
| Leonardo | 32 | 55 |
| MIA.vn | 67 | 153 |
| Mắt Kính Shady | 387 | 900 |
| Rabity | 270 | 547 |
| WatchStore | 293 | 683 |
| YaMe | 221 | 442 |
