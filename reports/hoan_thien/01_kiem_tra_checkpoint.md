# 01 — Kiểm tra checkpoint: đã fine-tune chưa, fine-tune phần nào

Pha 1 · tạo 03/12/2026 · commit `98639e5` (cây làm việc có thay đổi chưa commit) · seed 42 · chỉ đọc checkpoint (Luật 1).

## 1. Cách đo

- Script: `scripts/check_finetune.py` (tự viết: tệp `check_finetune.py` gửi kèm không có trong máy). Hình: `scripts/plot_checkpoint_check.py`.
- Base model lấy qua `checkpoint_settings(<config>)` (`config.yaml` cho SigLIP2, `config.yaml.bak_vit2` / `config.yaml.bak_vit1` cho bản cũ), trọng số gốc đọc từ cache HuggingFace (`local_files_only`, không cần mạng).
- Mỗi tensor của checkpoint (bỏ tiền tố `siglip.`) được so với tensor cùng tên của base: % phần tử khác (so khớp tuyệt đối, cả hai float32) và thay đổi tương đối ‖W_ft − W₀‖ / ‖W₀‖. Tensor "đã đổi" khi thay đổi tương đối > 1e-6.
- SHA-256 của cả ba checkpoint được kiểm trước khi đọc (Hash Guard) — đều khớp.

Lệnh (chạy tại gốc repo, `HF_HUB_OFFLINE=1`, `PYTHONIOENCODING=utf-8`):

```
.venv_siglip2/Scripts/python scripts/check_finetune.py --tag siglip2 --config config.yaml \
    --checkpoint data/checkpoints_siglip2/best_model.pt --expected-hash 2a67b15f… \
    --out reports/hoan_thien/data/checkpoint_check_siglip2.json
python scripts/check_finetune.py --tag vit2 --config config.yaml.bak_vit2 \
    --checkpoint data/checkpoints_siglip-vit-2/best_model.pt --expected-hash 5ceac018… \
    --out reports/hoan_thien/data/checkpoint_check_vit2.json
python scripts/check_finetune.py --tag vit1 --config config.yaml.bak_vit1 \
    --checkpoint "D:/$RECYCLE.BIN/…/$RAY75L7/best_model.pt" --expected-hash e2f82fee… \
    --out reports/hoan_thien/data/checkpoint_check_vit1.json
python scripts/plot_checkpoint_check.py
```

Ghi chú vit-1: thư mục `data/checkpoints_siglip-vit/` không còn; tệp duy nhất có SHA-256 `e2f82fee…` nằm trong Thùng rác ổ D. Đã đọc tại chỗ, **không khôi phục, không sao chép**. Người dùng quyết định có giữ lại hay không.

| Checkpoint | Base (theo config) | Python | Tiền tố khóa | SHA-256 |
|---|---|---|---|---|
| SigLIP2 (đang dùng) | `google/siglip2-so400m-patch16-256` | `.venv_siglip2` (transformers 5.25) | `siglip.` | `2a67b15f…` ✔ |
| SigLIP (vit-2) | `google/siglip-so400m-patch14-224` | hệ thống (transformers 4.46) | `siglip.` | `5ceac018…` ✔ |
| vit-1 (tham khảo) | `google/siglip-so400m-patch14-224` | hệ thống | `siglip.` | `e2f82fee…` ✔ |

## 2. Kết quả tổng

Bảng 1.1 — Tỷ lệ tham số thay đổi so với base (nguồn: `reports/hoan_thien/data/checkpoint_check_*.json`)

| | SigLIP2 | SigLIP (vit-2) | vit-1 |
|---|---:|---:|---:|
| Tham số SigLIP so được với base | 1.135.670.962 | 877.360.306 | 877.360.306 |
| Tham số nằm trong tensor đã đổi | 243.832.064 | 243.850.496 | 243.850.498 |
| **% tham số SigLIP đã đổi** | **21,47 %** | **27,79 %** | **27,79 %** |
| Tensor chỉ có trong checkpoint (thừa) | 20 tensor, 9.844.097 tham số (`cir_combiner`) | 21 tensor, 9.973.121 (`cir_combiner` + 112 hàng position mở rộng) | như vit-2 |
| Tensor base mà checkpoint thiếu | 0 | 0 | 0 |
| % tham số toàn mô hình (gồm `cir_combiner`) khác base hoặc mới | 22,15 % (253.676.161 / 1.145.515.059) | 28,61 % (253.823.617 / 887.333.427) | 28,61 % |

Bảng 1.2 — Theo nhóm tham số (✔ = đổi, — = giữ nguyên bit-by-bit so với base)

| Nhóm | SigLIP2 | vit-2 | vit-1 |
|---|---|---|---|
| Vision embeddings (patch + position) | — | — | — |
| Vision khối 0–18 | — | — | — |
| **Vision khối 19–26 (8 khối cuối)** | ✔ 100 % phần tử, Δ 1,2–2,7 % | ✔ Δ 1,2–3,2 % | ✔ Δ 1,2–3,2 % |
| Vision head (attention pooling) + post_layernorm | — | — | — |
| Text token embedding | — (256.000 × 1152, Gemma) | — (32.000 × 1152) | — |
| Text position embedding | — (64 vị trí gốc, không kéo dài) | ✔ 16 hàng gốc đổi (Δ 0,60 %) + 112 hàng thêm khi kéo dài 16 → 128, đã được học (không còn là bản sao hàng 15) | ✔ như vit-2 |
| Text khối 0–18 | — | — | — |
| **Text khối 19–26 (8 khối cuối)** | ✔ Δ 4,0–5,7 % | ✔ Δ 3,5–5,6 % | ✔ Δ 3,2–5,2 % |
| Text head (linear) + final_layer_norm | — | — | — |
| `logit_scale` / `logit_bias` | — (4,6994 / −15,9324) | — (4,7143 / −16,5451) | ✔ (4,7095 / −12,8853; base −16,5451) |
| `cir_combiner` (không có trong base) | có, 9.844.097 tham số — không có bản gốc để so | có | có |

Theo nhánh: SigLIP2 đổi 28,49 % tham số nhánh ảnh (121,9 M / 427,9 M) và 17,23 % nhánh văn bản (121,9 M / 707,8 M — nhánh văn bản lớn do bảng token Gemma 256k bị đóng băng). vit-2: 28,51 % nhánh ảnh, 27,12 % nhánh văn bản.

Hình 1.1 — Mức thay đổi tương đối trọng số theo khối encoder của ba checkpoint. Tệp: `reports/hoan_thien/figures/checkpoint_check_blocks.png`, sinh bởi `scripts/plot_checkpoint_check.py`.

![](figures/checkpoint_check_blocks.png)

## 3. Kết luận

| Checkpoint | Đã fine-tune? | Fine-tune phần nào |
|---|---|---|
| SigLIP2 | **ĐÃ** | **8 khối Transformer cuối (19–26/27) của cả hai nhánh** + `cir_combiner`. Không phải toàn bộ mô hình; cũng **không** phải "chỉ lớp chiếu": các lớp đầu ra (vision attention-pooling head, text head/projection, các layernorm cuối) và `logit_scale/bias` giữ nguyên giá trị gốc. |
| SigLIP (vit-2) | **ĐÃ** | 8 khối cuối hai nhánh + text position embedding (kéo dài 16 → 128 và được học) + `cir_combiner`. Lớp đầu ra, `logit_scale/bias` giữ nguyên. |
| vit-1 | **ĐÃ** | Như vit-2, thêm `logit_scale` và `logit_bias` có đổi (bias −16,55 → −12,89). |

Đối chiếu đề cương (`docs/context.md`, Bước 2): đề cương ghi "fine-tune lớp chiếu/lớp cuối". Thực tế cả ba checkpoint fine-tune **một phần backbone (8 khối cuối mỗi nhánh, ≈ 21–28 % tham số)**, còn chính lớp chiếu/lớp đầu ra lại **được đóng băng**. Nếu báo cáo diễn đạt là "fine-tune các khối cuối", cần nói rõ là 8 khối encoder cuối, không phải projection head.

Ghi chú về `logit_scale/bias`: hàm loss lúc train dùng nhiệt độ/bias riêng của loss (không nằm trong `best_model.pt`), nên giá trị gốc trong SigLIP2 và vit-2 không bị đụng tới. Lúc suy luận hệ thống chỉ dùng cosine giữa vector đã L2-normalize nên hai tham số này không ảnh hưởng xếp hạng.

## 4. Đối chiếu nhật ký huấn luyện

Nguồn có trong repo: `data/checkpoints_siglip2/train_history.json` (43 dòng) và `data/checkpoints_siglip2/test_metrics.json`. vit-2 và vit-1 **không có** train_history/test_metrics trong repo → cấu hình thực tế lúc train của hai bản này **không xác minh được** (notebook `notebooks/siglip_vietnamese_ecommerce_colab_ver4_vit2.ipynb` ghi `MAX_EPOCHS = 100`, `BATCH_SIZE = 512`, `WARMUP_STEPS = 800`, `unfreeze_last_blocks=8`; đó là cấu hình trong notebook, không phải nhật ký chạy). Kết quả đo trọng số ở trên khớp `unfreeze_last_blocks=8` của notebook.

Bảng 1.3 — Đề cương so với thực tế (SigLIP2)

| Mục | Đề cương (`docs/context.md`) | Thực tế SigLIP2 | Bằng chứng |
|---|---|---|---|
| Phần được fine-tune | lớp chiếu/lớp cuối | 8 khối encoder cuối mỗi nhánh + `cir_combiner`; lớp chiếu đóng băng | đo trọng số (mục 2) |
| Backbone | SigLIP ViT-SO400M | SigLIP2 so400m-patch16-256 | `config.yaml`, khóa base khớp 888/888 tensor |
| Loss | NT-Xent hoặc sigmoid contrastive | sigmoid + triplet (`EnhancedECommerceLoss`, nhiệt độ/bias riêng) | `D:\Download\Hoc_sau_ver4\train.py.bak_truoc_hardneg` (ngoài repo, xem lưu ý) |
| Batch size | 256 | 256 | `config.yaml`; train.py mặc định `--batch 256`; ≈ 430 bước/epoch (suy ra dưới) |
| Optimizer | AdamW | AdamW, weight decay 1e-2 | train.py |
| Learning rate | 1e-4 | đỉnh 1e-4 cho nhóm `cir_combiner` + loss (giá trị được ghi trong `lr`); backbone 1e-5 (×0,1) theo train.py | `train_history.json` (`lr` đạt 1,0e-4 ở epoch 2) |
| Warmup | linear 1.000 bước | 800 bước, sau đó cosine | lr cuối epoch 1 = 5,375e-5 = 0,5375 × đỉnh → ≈ 430 bước/epoch; khớp warmup 800 |
| Số epoch | 10 | **lịch 70 epoch, chạy 43, giữ epoch 33** | lr theo epoch khớp cosine 70 epoch: tiến độ (43·430 − 800)/(70·430 − 800) = 0,604 ⇒ lr/đỉnh = 0,340 (log: 0,3399); best = val_loss nhỏ nhất 14,327 ở epoch 33; dừng ở 43 = 33 + patience 10 (`--patience 10`) |
| Chọn best | — | theo val loss | `test_metrics.json` `best_val_loss` = 14,327 khớp epoch 33 |

Nhật ký SigLIP2 (tập val nội bộ lúc train — cùng nguồn với train, chỉ tham khảo, không phải số báo cáo): val R@10 41,38 % (epoch 1) → 55,11 % (epoch 33), đỉnh 55,58 % ở epoch 29; val mAP 0,1804 → 0,2676; train loss 32,33 → 1,244 (epoch 33). `test_metrics.json`: test_all (n = 13.914) R@10 57,49 %, mAP 0,2796; test_legacy (n = 2.971) R@10 89,09 %, mAP 0,5549.

Lưu ý về nguồn train.py: gói Colab `D:\Download\Hoc_sau_ver4\` có hai bản. Bản hiện tại (`train.py`, sửa 02/12 07:31) mặc định **mở cả lớp đầu ra** (`--freeze-out-heads` tắt) và LR backbone ×0,2; bản `train.py.bak_truoc_hardneg` (07:26) chỉ mở 8 khối cuối, LR backbone ×0,1. Trọng số đo được (lớp đầu ra không đổi) **khớp bản `.bak_truoc_hardneg`** (hoặc bản hiện tại chạy với `--freeze-out-heads`). Không có log Colab để xác định chính xác tệp nào đã chạy → ghi "khớp với", không ghi "đã xác minh".

Những điều **không xác minh được**: số mẫu train thực tế mỗi epoch (chỉ suy ra ≈ 430 × 256 ≈ 110 nghìn từ lịch lr), có dùng `--precision bf16` hay fp16, `cir_combiner` có thật sự nhận gradient lúc train không (không có trọng số khởi tạo để so).

## 5. Tệp sinh ra

- `scripts/check_finetune.py`, `scripts/plot_checkpoint_check.py` (mới)
- `reports/hoan_thien/data/checkpoint_check_siglip2.json`, `…_vit2.json`, `…_vit1.json` (có từng tensor)
- `reports/hoan_thien/figures/checkpoint_check_blocks.png`
