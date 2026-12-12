# crawl_v3: InternVL2-2B thuần (Config A) và kết hợp bổ trợ Vintern-1B (Config B)

- Ngày chạy: 2026-11-26. Git HEAD `0d7982a`. Seed 42. Cả hai model chạy 8-bit (bitsandbytes) trên RTX 2050 4 GB.
- Mẫu: 300 ảnh crawl_v3 đã duyệt tay (`reports/crawl_v3/label_audit/sample_300_filled.csv`, 14 thương hiệu, 6 tờ × 50 ảnh).
- Model: `OpenGVLab/InternVL2-2B@e4f6747b`, `5CD-AI/Vintern-1B-v3_5@b98f263e`. Prompt `v1.0` (`src/caption/prompts.py`), `max_new_tokens=48`, greedy. Hợp nhất bằng `merge_v1` (`src/caption/merger.py`), đúng pipeline Pha 2. Số trong báo cáo này dùng bản **`merge_v1.1`**, tức `merge_v1` sau khi sửa lỗi cắt caption (xem §6). Logic ghép không đổi, chỉ thay bước cắt.
- Script: `scripts/caption_crawl_v3_sample.py` (sinh caption), `scripts/eval_crawl_v3_caption_ab.py` (chấm điểm). Số liệu thô: `summary.json`, `per_item.csv`.

| Cấu hình | Thành phần | Vai trò |
|---|---|---|
| **A** | Chỉ InternVL2-2B | Baseline theo đề cương (Luật 5/7) |
| **B** | InternVL2-2B + Vintern-1B + metadata crawl + `merge_v1` | Cấu hình đang dùng |
| C | Chỉ Vintern-1B | Tham chiếu |
| B_vis | `merge_v1` với metadata để trống (chỉ ghép A + C) | Tham chiếu: B khi bỏ phần nhãn crawl |

## 1. Chất lượng văn bản

| | A | B | C | B_vis |
|---|---:|---:|---:|---:|
| Lặp lại đề bài | **96,3%** | 0% | 0% | 0% |
| Caption trùng nhau | **93,7%** | 0% | 0% | 0% |
| Số từ vựng khác nhau (cả 300 caption) | 191 | 601 | 715 | 624 |
| Token SigLIP, trung vị / max | 68 / 72 | 125 / 128 | 166 / 217 | 125 / 128 |
| Vượt 128 token | 0% | 0% | **97,7%** | 0% |
| Lẫn tiếng Anh | 2,7% | 2,0% | 3,7% | 2,0% |
| Chữ Hán | 0% | 0% | 0% | 0% |
| Kết thúc bằng ký tự hỏng `�` | 2,7% | 0% (merge_v1 cũ: **29,3%**) | 0% | 0% (cũ: 24,0%) |

- **A hỏng gần như hoàn toàn.** 278/300 caption là đúng một chuỗi `"Mô tả ngắn gọn, súc tích sản phẩm thời trang trong hình bằng"`, cả bộ chỉ có 19 caption khác nhau. InternVL2-2B chép lại prompt cho đến khi hết 48 token. Lỗi này đã thấy ở pilot val/test (`docs/BAO_CAO_PIPELINE.md` §5) và xuất hiện lại y hệt trên dữ liệu ngoài miền.
- Đã thử thêm hai prompt cho InternVL2-2B (10 ảnh mỗi prompt, chỉ để tham chiếu, không phải Config A):
  - Prompt tiếng Việt rút gọn: vẫn lặp đề bài 10/10 ảnh.
  - Chỉ dẫn tiếng Anh, yêu cầu trả lời tiếng Việt: hết lặp, nhưng trả lời bằng tiếng Anh (`"Product type: Blouse, Gender: Female…"`) hoặc ra tiếng Việt vô nghĩa (`"Gender: Học, Main colour: Đữa đậu"`).
  - Kết luận: lỗi nằm ở khả năng sinh tiếng Việt của InternVL2-2B (ở 8-bit, greedy), không phải ở cách viết prompt. Không chạy biến thể này cho đủ 300 ảnh.
- **Lỗi cắt của `merge_v1` (đã sửa, §6):** 255/300 caption B chạm trần 128 token và bị cắt. Bản cũ decode lại token SigLIP, nên 88/300 caption kết thúc giữa một ký tự UTF-8, câu còn mất cả dấu câu và chữ hoa.

## 2. Đúng thuộc tính so với nhãn duyệt tay

Cách chấm: dùng `parser_v3` của app trích loại / giới tính / màu từ caption rồi so với nhãn đã sửa tay. "Đúng loại" là loại được nhắc **sớm nhất** trong câu. Loại được chấm trên 282 ảnh: 18 ảnh có nhãn mà parser không biểu diễn được ("Áo" chung chung, "Bộ quần áo", "Đồ bơi") nên bị loại. Màu được chấm trên 245 ảnh (bỏ ảnh không có màu hoặc nhiều màu).

| | A | B | C | B_vis | B − A [CI 95%] |
|---|---:|---:|---:|---:|---|
| Đúng loại (nhắc sớm nhất) | 1,8% | **96,1%** | 48,9% | 48,2% | +94,3 điểm [+91,5; +96,8] |
| Đúng nhóm loại (tier 2) | 2,8% | 98,2% | 64,5% | 63,8% | +95,4 [+92,6; +97,9] |
| Caption nhắc thêm loại thuộc nhóm khác | 0% | **23,8%** | 30,9% | 25,2% | |
| Không nhắc loại | 97,2% | 0% | 12,1% | 14,5% | |
| Đúng giới tính | 8,7%¹ | 96,3% | 57,3% | 56,3% | +87,7 [+83,7; +91,7] |
| Sai giới tính | 0% | 3,7% | 11,7% | 11,3% | |
| Có nhắc đúng màu | 2,4% | 87,8% | 70,6% | 67,8% | +85,3 [+80,8; +89,8] |
| Màu nhắc sớm nhất đúng | 2,4% | 67,4% | 66,9% | 66,9% | |
| Đúng cả 3 (231 ảnh) | 0% | **61,5%** | 22,5% | 21,6% | +61,5 [+55,4; +68,0] |

¹ Chỉ là các ảnh unisex: caption không nhắc giới tính nên được tính đúng.

**Phần thắng của B gần như hoàn toàn đến từ nhãn crawl, không đến từ hai model:**
- Nhãn crawl đúng loại 96,3%, đúng giới tính 96,7%. Tiền tố `[loại] [giới] màu [màu]` mà `merge_v1` lấy từ metadata cho ra gần đúng các con số này. Đo như vậy có tính vòng tròn, vì tiền tố của B chính là nhãn crawl.
- Bỏ metadata đi (B_vis) thì kết quả ngang C: B_vis − C, đúng loại −0,7 điểm [−1,8; 0]; đúng cả 3 −0,9 [−2,2; 0]. **Phần InternVL2-2B đóng góp vào B gần bằng 0**, vì caption A là chuỗi lặp đề bài. `merge_v1` bỏ những caption bắt đầu bằng "mô tả", nên trên thực tế chỉ có Vintern đóng vai trò mô tả hình ảnh.
- **B kế thừa lỗi nhãn crawl.** Khi nhãn crawl sai, caption B tự đúng được: loại 3/11, giới tính **0/10**, màu 39/64. Vintern một mình (C) đúng được loại 5/11, giới tính 7/10, màu 44/64. Giới tính kém nhất vì `merge_v1` chủ động thay "nữ"↔"nam" trong câu của Vintern cho khớp nhãn crawl (7,7% caption có xung đột bị sửa kiểu này).
- **Caption B tự mâu thuẫn ở 23,8% ảnh.** Tiền tố đúng nhưng phần thân từ Vintern tả sai vật. Ví dụ `cr3_003272` (mặt dây lưng): *"Thắt lưng nam. Ảnh hiển thị một chiếc áo khoác nam màu đen…"*; `cr3_002772`: *"Áo blazer nam màu be. áo khoác ngoài màu trắng tinh khiết. Đây là một chiếc áo khoác ngoài nam…"* (chữ "nữ" gốc của Vintern đã bị đổi thành "nam").

## 3. Truy xuất caption → ảnh (checkpoint vit-2, gallery crawl_v3 3.587 ảnh)

Mỗi caption được dùng làm truy vấn để tìm lại đúng ảnh của nó (cosine SigLIP thuần, không dùng parser hay bonus thuộc tính).

| | A | B | C | B_vis | B − A [CI 95%] |
|---|---:|---:|---:|---:|---|
| R@1 | 0% | 4,3% | 0% | 0% | +4,3 [+2,3; +6,7] |
| R@5 | 0,3% | 10,7% | 1,0% | 1,7% | |
| R@10 | 0,7% | **16,3%** | 3,0% | 3,3% | +15,7 [+11,3; +19,7] |
| MRR | 0,003 | 0,090 | 0,014 | 0,015 | +0,087 [+0,065; +0,111] |
| Hạng trung vị | 1.436 | 83,5 | 418 | 405 | |

- B hơn A rất rõ, và CI không chứa 0. Nhưng B_vis − C ≈ 0 (R@10 +0,3 điểm [−1,3; +2,0]), nên phần hơn này cũng đến từ tiền tố metadata.
- Số tuyệt đối thấp ở mọi cấu hình. Theo Luật D.5, checkpoint vit-2 chưa từng được huấn luyện với caption InternVL2, nên các số này **không so trực tiếp** với số liệu lúc huấn luyện. Chúng cũng không so được với crawl_v2 T2I (truy vấn ngắn, có parser và bonus).

## 4. Chi phí (đo trên 300 ảnh)

| | InternVL2-2B | Vintern-1B | B (cả hai + merge) |
|---|---:|---:|---:|
| Thời gian / ảnh | 6,15 s | 8,65 s | ≈ 14,8 s |
| Peak VRAM | 3,44 GB | 1,51 GB | 3,44 GB (chạy tuần tự) |

## 5. Đánh giá

1. **InternVL2-2B thuần (Config A) không dùng được làm caption tiếng Việt** trong cấu hình hiện tại: 96% lặp đề bài, 94% caption trùng nhau, đúng cả 3 thuộc tính 0%, R@10 0,7%. Đổi prompt không sửa được.
2. **Config B tốt hơn A rất rõ trên mọi chỉ số**, và mọi CI 95% đều không chứa 0. Tuy vậy, ablation B_vis cho thấy phần hơn này gần như hoàn toàn là nhờ **nhãn crawl** (tiền tố metadata) cộng với **Vintern**. InternVL2-2B đóng góp gần như không đáng kể. Trong báo cáo nên ghi rõ: "B tốt hơn A" ≠ "Vintern bổ trợ làm InternVL2 tốt hơn".
3. Các rủi ro của B nên ghi vào phần hạn chế:
   - Kế thừa và **che lỗi nhãn crawl**: giới tính sai thì không bao giờ được sửa, vì `merge_v1` ép caption theo nhãn.
   - 24% caption tự mâu thuẫn.
4. Đề xuất (chưa làm):
   - Khi caption Vintern trái với nhãn crawl, gắn cờ để duyệt thay vì tự đổi giới tính.
   - Nếu vẫn phải giữ InternVL2-2B theo đề cương: thử chạy fp16 / không lượng tử hóa (cần GPU > 4 GB), hoặc dùng prompt tiếng Anh cho InternVL2 rồi dịch, để kiểm tra lỗi có phải do 8-bit không.

## 6. Sửa lỗi cắt caption: `merge_v1` → `merge_v1.1`

- **Lỗi:** khi caption vượt 128 token, `merge_v1` cắt mảng token SigLIP rồi `decode` lại thành chữ. Tokenizer SigLIP chuẩn hóa văn bản nên khi decode câu mất dấu câu và chữ hoa. Điểm cắt lại rơi giữa các byte của một ký tự tiếng Việt, để lại `�`.
- **Sửa** (`truncate_to_token_budget` trong `src/caption/merger.py`): chỉ cắt trên chuỗi gốc, theo ranh giới từ.
  - Tìm nhị phân số từ lớn nhất còn vừa 128 token.
  - Nếu có dấu kết câu nằm sau 85% đoạn giữ lại thì cắt tại đó. Nếu không, bỏ dấu phẩy/gạch thừa ở cuối và thêm dấu chấm.
  - Phiên bản ghi trong kết quả đổi thành `merge_v1.1`. `batch_runner.py` và `caption_val_gallery.py` ghi `combination_method` theo phiên bản trả về.
  - Shard caption val/test và index đã dựng trước đó **không sinh lại**, vẫn ghi `merge_v1`.
- **Tác động trên 300 caption B (cùng caption A và C, chỉ khác bước cắt):**

| | merge_v1 | merge_v1.1 |
|---|---:|---:|
| Kết thúc bằng `�` | 88/300 | **0/300** |
| Kết thúc bằng dấu câu | 0% | 99,7% |
| Token trung vị | 128 | 125 |
| Đúng loại / giới tính / màu / cả 3 | 96,1 / 96,3 / 87,8 / 61,5% | không đổi |
| R@1 | 2,3% | 4,3% |
| R@10 | 17,0% | 16,3% (hiệu −0,7 điểm, CI [−2,3; +1,0]) |
| MRR | 0,074 | 0,090 (CI của hiệu [+0,004; +0,030]) |

- Test: thêm 2 test vào `tests/test_phase2_caption.py`: không vỡ ký tự, giữ chữ hoa / dấu câu / tiền tố, mọi từ là từ nguyên vẹn của chuỗi gốc, ≤ 128 token. Toàn bộ suite: 251 passed, 2 skipped.
