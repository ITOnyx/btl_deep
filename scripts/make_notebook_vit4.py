"""
Tạo notebooks/siglip_vietnamese_ecommerce_colab_ver4_vit4.ipynb từ bản vit3 (giữ mọi sửa lỗi của vit3), tối ưu tốc độ:
  - BATCH_SIZE 512 -> 256; RUN_NAME mới "merged_v3_b256" (không chạy tiếp nhầm trạng thái của batch 512).
  - Tiền xử lý ảnh + token hóa chuyển vào DataLoader workers (song song nhiều CPU). Bản cũ gọi processor(images=...)
    trên tiến trình chính ở mỗi bước nên GPU phải chờ CPU.
  - Giải mã JPEG ở độ phân giải giảm (Image.draft): ảnh gốc ~1080x1440 chỉ cần 224x224.
  - Tăng cường dữ liệu: RandomResizedCrop + lật ngang + chỉnh sáng/tương phản nhẹ. Bỏ hue/saturation (làm sai màu
    sản phẩm, mà màu là thuộc tính tìm kiếm) và bỏ xoay/phối cảnh (chậm, ảnh catalog nền trắng không cần).
    Tăng cường chữ (đồng nghĩa, chọn ngẫu nhiên nhiều dạng câu) giữ nguyên. Dropout 0,1 trên vector (từ vit3).
  - Định dạng số: BF16 autocast + TF32 trên A100/L4 (Ampere trở lên); FP16 + GradScaler trên T4/V100.
  - Attention SDPA (FlashAttention/mem-efficient) cho SigLIP; tắt gradient checkpointing khi GPU >= 39 GB
    (nhanh hơn khoảng 25-30%, đổi lấy VRAM).
  - Mỗi worker có seed riêng cho phần chọn câu ngẫu nhiên; eval batch 256 trên GPU lớn.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "siglip_vietnamese_ecommerce_colab_ver4_vit3.ipynb"
DST = ROOT / "notebooks" / "siglip_vietnamese_ecommerce_colab_ver4_vit4.ipynb"

OLD_PROC_BLOCK = (
    '            inputs = processor(\n'
    '                images=batch["images"],\n'
    '                text=batch["texts"],\n'
    '                padding="max_length",\n'
    '                truncation=True,\n'
    '                max_length=self.model.max_text_len,\n'
    '                return_tensors="pt"\n'
    '            )\n'
    '            pixel_values = inputs["pixel_values"].to(self.device, non_blocking=True)\n'
    '            input_ids = inputs["input_ids"].to(self.device, non_blocking=True)\n'
    '            attention_mask = inputs.get("attention_mask").to(self.device, non_blocking=True) if "attention_mask" in inputs else None\n'
)
NEW_PROC_BLOCK = (
    '            # vit4: ảnh và chữ đã được workers chuẩn hóa/token hóa sẵn, chỉ việc chép lên GPU\n'
    '            pixel_values = batch["pixel_values"].to(self.device, non_blocking=True)\n'
    '            input_ids = batch["input_ids"].to(self.device, non_blocking=True)\n'
    '            attention_mask = batch["attention_mask"].to(self.device, non_blocking=True) if batch.get("attention_mask") is not None else None\n'
)

# (đoạn cũ, đoạn mới, số lần xuất hiện mong đợi)
PATCHES = [
    # ---------------- cấu hình (ô 18)
    ('RUN_NAME = globals().get("RUN_NAME", "merged_v2")',
     'RUN_NAME = globals().get("RUN_NAME", "merged_v3_b256")', 1),
    ("BATCH_SIZE = 512  # Đã tăng lên 512 theo yêu cầu",
     "BATCH_SIZE = 256  # vit4", 1),
    ("EVAL_BATCH_SIZE = 128 if GPU_VRAM_GB >= 35.0 else 64",
     "EVAL_BATCH_SIZE = 256 if GPU_VRAM_GB >= 35.0 else 64  # đánh giá không cần gradient nên chạy batch lớn được\n"
     "USE_GRAD_CHECKPOINT = GPU_VRAM_GB < 39.0  # vit4: GPU 40/80 GB không cần checkpointing -> nhanh hơn ~25-30%\n"
     "MAX_TEXT_LEN = 128", 1),
    ("NUM_WORKERS = min(8, os.cpu_count() or 4) if IS_COLAB else 2",
     "NUM_WORKERS = (os.cpu_count() or 4) if IS_COLAB else 2  # vit4: tiền xử lý ảnh chạy trong workers nên dùng hết CPU\n"
     'os.environ["TOKENIZERS_PARALLELISM"] = "false"  # tránh tokenizer tự đa luồng trong từng worker', 1),
    ('print(f"   • Batch Size      : {BATCH_SIZE} (Eval: {EVAL_BATCH_SIZE}) | Workers: {NUM_WORKERS}")',
     'print(f"   • Batch Size      : {BATCH_SIZE} (Eval: {EVAL_BATCH_SIZE}) | Workers: {NUM_WORKERS} | Grad checkpointing: {USE_GRAD_CHECKPOINT}")', 1),
    # ---------------- tăng cường dữ liệu + chuẩn hóa giống processor của SigLIP
    ("train_image_transform = transforms.Compose([\n"
     "    transforms.RandomResizedCrop(IMG_RES, scale=(0.82, 1.0), ratio=(0.88, 1.12), interpolation=transforms.InterpolationMode.BILINEAR),\n"
     "    transforms.RandomHorizontalFlip(p=0.5),\n"
     "    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),\n"
     "    transforms.RandomRotation(degrees=8, fill=255),\n"
     "    transforms.RandomPerspective(distortion_scale=0.08, p=0.25, fill=255)\n"
     "])\n"
     "\n"
     "eval_image_transform = transforms.Compose([\n"
     "    transforms.Resize((IMG_RES, IMG_RES), interpolation=transforms.InterpolationMode.BILINEAR)\n"
     "])\n",
     "# vit4: chuẩn hóa lấy đúng từ processor của SigLIP để ảnh huấn luyện khớp với lúc suy luận\n"
     "from transformers import AutoProcessor\n"
     "PROCESSOR = AutoProcessor.from_pretrained(MODEL_NAME)\n"
     "TOKENIZER = PROCESSOR.tokenizer\n"
     "_ip = PROCESSOR.image_processor\n"
     "_EVAL_INTERP = transforms.InterpolationMode.BICUBIC if int(getattr(_ip, 'resample', 3)) == 3 else transforms.InterpolationMode.BILINEAR\n"
     "_to_model = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=_ip.image_mean, std=_ip.image_std)])\n"
     "\n"
     "# Tăng cường ảnh: cắt-co giãn ngẫu nhiên, lật ngang, sáng/tương phản nhẹ.\n"
     "# Không đổi hue/saturation (màu là thuộc tính tìm kiếm), không xoay/phối cảnh (chậm, ảnh catalog nền trắng).\n"
     "train_image_transform = transforms.Compose([\n"
     "    transforms.RandomResizedCrop(IMG_RES, scale=(0.80, 1.0), ratio=(0.85, 1.15), interpolation=transforms.InterpolationMode.BILINEAR),\n"
     "    transforms.RandomHorizontalFlip(p=0.5),\n"
     "    transforms.ColorJitter(brightness=0.12, contrast=0.12),\n"
     "    _to_model,\n"
     "])\n"
     "\n"
     "eval_image_transform = transforms.Compose([\n"
     "    transforms.Resize((IMG_RES, IMG_RES), interpolation=_EVAL_INTERP),\n"
     "    _to_model,\n"
     "])\n", 1),
    ("            with Image.open(full_path) as img:\n"
     "                img_rgb = img.convert(\"RGB\")\n"
     "                return train_image_transform(img_rgb) if self.is_train else eval_image_transform(img_rgb)\n"
     "        except Exception:\n"
     "            return Image.new(\"RGB\", (IMG_RES, IMG_RES), color=(240, 240, 240))\n",
     "            with Image.open(full_path) as img:\n"
     "                img.draft(\"RGB\", (IMG_RES * 2, IMG_RES * 2))  # vit4: giải mã JPEG ở độ phân giải giảm -> nhanh hơn nhiều\n"
     "                img_rgb = img.convert(\"RGB\")\n"
     "                return train_image_transform(img_rgb) if self.is_train else eval_image_transform(img_rgb)\n"
     "        except Exception:\n"
     "            return eval_image_transform(Image.new(\"RGB\", (IMG_RES, IMG_RES), color=(240, 240, 240)))\n", 1),
    ("def ecom_collate_fn(batch):\n"
     "    return {\n"
     "        \"images\": [b[\"image\"] for b in batch],\n",
     "def ecom_collate_fn(batch):\n"
     "    # vit4: ghép tensor ảnh và token hóa ngay trong worker\n"
     "    texts = [b[\"texts\"] if \"texts\" in b else b[\"text\"] for b in batch]\n"
     "    tok = TOKENIZER(texts, padding=\"max_length\", truncation=True, max_length=MAX_TEXT_LEN, return_tensors=\"pt\")\n"
     "    return {\n"
     "        \"pixel_values\": torch.stack([b[\"image\"] for b in batch]),\n"
     "        \"input_ids\": tok[\"input_ids\"],\n"
     "        \"attention_mask\": tok.get(\"attention_mask\"),\n", 1),
    # ---------------- mô hình (ô 19)
    ("        self.siglip = AutoModel.from_pretrained(model_name)\n",
     "        try:\n"
     "            self.siglip = AutoModel.from_pretrained(model_name, attn_implementation=\"sdpa\")  # vit4: attention nhanh\n"
     "        except Exception as e:\n"
     "            print(f\"ℹ️ Không bật được SDPA ({e}); dùng attention mặc định.\")\n"
     "            self.siglip = AutoModel.from_pretrained(model_name)\n", 1),
    ("        if hasattr(self.siglip, \"gradient_checkpointing_enable\"):\n"
     "            self.siglip.gradient_checkpointing_enable()\n",
     "        if globals().get(\"USE_GRAD_CHECKPOINT\", True) and hasattr(self.siglip, \"gradient_checkpointing_enable\"):\n"
     "            self.siglip.gradient_checkpointing_enable()\n", 1),
    (OLD_PROC_BLOCK, NEW_PROC_BLOCK, 2),
    ('    "collate_fn": ecom_collate_fn,\n',
     '    "collate_fn": ecom_collate_fn,\n'
     '    "worker_init_fn": _seed_worker,\n', 1),
    ("loader_kwargs = {\n",
     "def _seed_worker(worker_id):\n"
     "    # vit4: mỗi worker một seed riêng để chọn câu/đồng nghĩa ngẫu nhiên không bị lặp giữa các worker\n"
     "    info = torch.utils.data.get_worker_info()\n"
     "    if info is not None and hasattr(info.dataset, \"rng\"):\n"
     "        info.dataset.rng = random.Random(torch.initial_seed() % (2 ** 32))\n"
     "\n"
     "loader_kwargs = {\n", 1),
    # ---------------- ô dựng FAISS (ô 30)
    ('        inputs = processor(images=batch["images"], return_tensors="pt")\n'
     '        pixel_values = inputs["pixel_values"].to(DEVICE)\n',
     '        pixel_values = batch["pixel_values"].to(DEVICE)  # vit4: đã chuẩn hóa sẵn trong DataLoader\n', 1),
]


def main() -> None:
    nb = json.load(open(SRC, encoding="utf-8"))
    srcs = ["".join(c["source"]) for c in nb["cells"]]
    for old, new, want in PATCHES:
        total = sum(s.count(old) for s in srcs)
        if total != want:
            raise SystemExit(f"Đoạn cần sửa xuất hiện {total} lần (cần {want}): {old[:90]!r}")
        srcs = [s.replace(old, new) for s in srcs]
    left = [i for i, s in enumerate(srcs) if 'batch["images"]' in s]
    if left:
        raise SystemExit(f"Vẫn còn ô dùng batch['images']: {left}")
    for c, s in zip(nb["cells"], srcs):
        if "".join(c["source"]) != s:
            c["source"] = s.splitlines(keepends=True)
            if c["cell_type"] == "code":
                c["outputs"], c["execution_count"] = [], None
    if DST.exists():
        raise SystemExit(f"{DST} đã tồn tại — xóa thủ công nếu muốn tạo lại.")
    json.dump(nb, open(DST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Đã áp {len(PATCHES)} chỗ sửa -> {DST}")


if __name__ == "__main__":
    main()
