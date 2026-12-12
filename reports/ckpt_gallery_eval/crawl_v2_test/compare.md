# Chấm checkpoint trên crawl_v2_test_gallery (ngoài dataset, model_only, tìm kiếm vét cạn)

6,926 ảnh, 250 truy vấn Text→Ảnh đã đóng băng; K = 10.

| Checkpoint | R@1 | R@5 | R@10 | mAP@10 | Đúng loại @10 | Đúng giới tính @10 | Đúng màu @10 | Sai lĩnh vực @10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| siglip2 | 61.2% | 84.4% | 88.8% | 44.2% | 70.1% | 86.3% | 50.3% | 5.0% |
| vit2 | 24.0% | 43.6% | 55.6% | 17.3% | 41.0% | 75.6% | 36.6% | 19.5% |

Theo kiểu truy vấn (R@10 / mAP@10):

| Checkpoint | template | title | unaccented |
|---|---:|---:|---:|
| siglip2 | 84.0% / 35.0% (n=150) | 96.0% / 58.1% (n=100) | 79.2% / 29.3% (n=48) |
| vit2 | 54.7% / 16.2% (n=150) | 57.0% / 18.9% (n=100) | 22.9% / 5.4% (n=48) |
