"""
Tạo notebooks/siglip_vietnamese_ecommerce_colab_ver4_vit3.ipynb từ bản vit2 (không sửa bản vit2), với các sửa:
  1. Chạy tiếp sau khi Colab ngắt: lưu/nạp ĐỦ trạng thái (model, optimizer, scheduler, scaler, nhiệt độ/độ lệch
     của loss, early stopping, lịch sử) trong last_state.pt. Bản cũ chỉ nạp trọng số -> loss nhảy 3,13 -> 6,01 ở epoch 16.
  2. MAX_EPOCHS 100 -> 30 để lịch cosine thực sự hạ LR; RUN_NAME mới "merged_v2" để không nạp nhầm checkpoint cũ.
  3. Dùng train_clean_v2.jsonl (thêm tên sản phẩm gốc cho Myntra) và đưa captions["name"] vào câu huấn luyện.
  4. Sampler: xáo trộn đều thay vì hoán vị theo trọng số + dồn ảnh của cụm lớn vào các batch cuối.
  5. Che âm tính giả theo độ tương đồng văn bản: ngưỡng 0,95 -> 0,99 (vẫn che cặp cùng nhóm, cùng câu).
  6. Đánh giá: gọi loss_fn.eval() để val loss không chạy dropout; dropout trên vector 0,3 -> 0,1.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "siglip_vietnamese_ecommerce_colab_ver4_vit2.ipynb"
DST = ROOT / "notebooks" / "siglip_vietnamese_ecommerce_colab_ver4_vit3.ipynb"

PATCHES = [
    # ---- 2, 3, 6: cấu hình
    ('RUN_NAME = globals().get("RUN_NAME", "merged_v1")',
     'RUN_NAME = globals().get("RUN_NAME", "merged_v2")  # vit3: thư mục checkpoint mới, không nạp nhầm lần chạy cũ'),
    ("MAX_EPOCHS = 100  # Nâng lên 100 epochs theo yêu cầu",
     "MAX_EPOCHS = 30  # vit3: 30 epoch để lịch cosine hạ LR thật sự (100 epoch thì tới epoch 57 LR vẫn còn cao)"),
    ("DROPOUT_RATE = 0.3  # Thêm cơ chế Dropout mạnh mẽ hơn chống overfitting",
     "DROPOUT_RATE = 0.1  # vit3: dropout áp lên vector đầu ra trước loss; 0,3 làm nhiễu tín hiệu học"),
    ('train_file_to_use = os.path.join(ANNOT_DIR, "train_clean.jsonl")',
     'train_file_to_use = os.path.join(ANNOT_DIR, "train_clean_v2.jsonl")  # vit3: có captions["name"] cho Myntra\n'
     'if not os.path.exists(train_file_to_use):\n'
     '    print("⚠️ Không thấy train_clean_v2.jsonl — tải file này lên thư mục annotations. Tạm dùng train_clean.jsonl.")\n'
     '    train_file_to_use = os.path.join(ANNOT_DIR, "train_clean.jsonl")'),
    ('            for key in ("query", "detail", "attrs", "distinguishing"):',
     '            for key in ("query", "detail", "attrs", "distinguishing", "name"):'),
    # ---- 4: sampler
    ("            weights = self.index_to_weight[active_indices]\n"
     "            weights = weights / weights.sum()\n"
     "            ordered = rng.choice(active_indices, size=len(active_indices), replace=False, p=weights).tolist()\n",
     "            # vit3: xáo trộn đều. Bản cũ hoán vị theo trọng số (không đổi tần suất, chỉ đẩy ảnh trọng số cao lên đầu)\n"
     "            # nên ảnh của các cụm lớn bị dồn vào các batch cuối.\n"
     "            ordered = rng.permutation(active_indices).tolist()\n"),
    ("            for idx in deferred:\n"
     "                current_batch.append(idx)\n",
     "            rng.shuffle(deferred)  # vit3: trộn phần bị hoãn để không thành batch toàn một cụm\n"
     "            for idx in deferred:\n"
     "                current_batch.append(idx)\n"),
    # ---- 5: ngưỡng che âm tính giả (lần khởi tạo chính + lần khởi tạo dự phòng ở ô vòng lặp)
    ("    dropout_rate=DROPOUT_RATE,\n    semantic_mask_thresh=0.95\n",
     "    dropout_rate=DROPOUT_RATE,\n    semantic_mask_thresh=0.99  # vit3: 0,95 che quá nhiều cặp âm khi câu mô tả na ná nhau\n"),
    ("            dropout_rate=0.3,\n            semantic_mask_thresh=0.95\n",
     "            dropout_rate=DROPOUT_RATE,\n            semantic_mask_thresh=0.99\n"),
    ("if 'MAX_EPOCHS' not in globals():\n    MAX_EPOCHS = 100",
     "if 'MAX_EPOCHS' not in globals():\n    MAX_EPOCHS = 30"),
    # ---- 6: loss_fn.eval() khi đánh giá, train() khi huấn luyện
    ("    def train_epoch(self, epoch: int) -> float:\n        self.model.train()\n",
     "    def train_epoch(self, epoch: int) -> float:\n        self.model.train()\n"
     "        if isinstance(self.loss_fn, nn.Module):\n            self.loss_fn.train()\n"),
    ('    def evaluate(self, dataloader, desc="Evaluation") -> dict:\n        self.model.eval()\n',
     '    def evaluate(self, dataloader, desc="Evaluation") -> dict:\n        self.model.eval()\n'
     "        if isinstance(self.loss_fn, nn.Module):\n            self.loss_fn.eval()  # vit3: tắt dropout của loss khi tính val loss\n"),
    # ---- 1: nạp đủ trạng thái khi chạy tiếp
    ("# Tự động nạp lại checkpoint nếu bị ngắt kết nối đột ngột trên Colab\n"
     "has_checkpoint = load_model_checkpoint(model, CHECKPOINT_DIR, DRIVE_CHECKPOINT_DIR, device=DEVICE)\n"
     "start_epoch = 1\n"
     "\n"
     "if has_checkpoint:\n",
     "# vit3: nạp ĐỦ trạng thái huấn luyện (model, optimizer, scheduler, scaler, loss, early stopping) nếu Colab bị ngắt\n"
     "start_epoch = 1\n"
     "has_checkpoint = False\n"
     "STATE_CANDIDATES = [os.path.join(DRIVE_CHECKPOINT_DIR, 'last_state.pt'), os.path.join(CHECKPOINT_DIR, 'last_state.pt')]\n"
     "state_path = next((p for p in STATE_CANDIDATES if os.path.exists(p)), None)\n"
     "if state_path:\n"
     "    st = torch.load(state_path, map_location=DEVICE, weights_only=False)\n"
     "    model.load_state_dict(st['model'])\n"
     "    trainer.loss_fn.load_state_dict(st['loss_fn'])\n"
     "    trainer.optimizer.load_state_dict(st['optimizer'])\n"
     "    trainer.scheduler.load_state_dict(st['scheduler'])\n"
     "    trainer.scaler.load_state_dict(st['scaler'])\n"
     "    es = trainer.early_stopping\n"
     "    es.best_loss, es.counter, es.best_epoch = st['best_loss'], st['es_counter'], st['best_epoch']\n"
     "    trainer.train_history = st['history']\n"
     "    start_epoch = st['epoch'] + 1\n"
     "    print(f\"✅ Đã nạp đủ trạng thái từ {state_path}: chạy tiếp từ epoch {start_epoch}, best val loss {es.best_loss:.4f} (epoch {es.best_epoch}).\")\n"
     "elif load_model_checkpoint(model, CHECKPOINT_DIR, DRIVE_CHECKPOINT_DIR, device=DEVICE):\n"
     "    has_checkpoint = True\n"
     "    print('⚠️ Chỉ có trọng số kiểu cũ: optimizer, lịch học, nhiệt độ loss sẽ bắt đầu lại — loss sẽ nhảy ở epoch đầu.')\n"
     "\n"
     "if has_checkpoint:\n"),
    # ---- 1: lưu đủ trạng thái sau mỗi epoch (sau bước early stopping để lưu đúng best_loss/counter)
    ("    # 5. Lưu checkpoint của Epoch cuối cùng (Last Checkpoint)\n"
     "    torch.save(model.state_dict(), trainer.last_checkpoint_path)\n"
     "    if trainer.drive_backup_dir and os.path.exists(trainer.drive_backup_dir):\n"
     "        shutil.copy2(trainer.last_checkpoint_path, os.path.join(trainer.drive_backup_dir, \"last_model.pt\"))\n",
     "    # 5. vit3: trạng thái đầy đủ được lưu ở bước 6b (sau early stopping); không lưu last_model.pt riêng nữa\n"),
    ("    if trainer.early_stopping.early_stop:\n         break\n",
     "    # 6b. vit3: lưu ĐỦ trạng thái để chạy tiếp đúng nếu Colab ngắt\n"
     "    state = {\n"
     "        'epoch': epoch, 'model': model.state_dict(), 'loss_fn': trainer.loss_fn.state_dict(),\n"
     "        'optimizer': trainer.optimizer.state_dict(), 'scheduler': trainer.scheduler.state_dict(),\n"
     "        'scaler': trainer.scaler.state_dict(), 'best_loss': trainer.early_stopping.best_loss,\n"
     "        'es_counter': trainer.early_stopping.counter, 'best_epoch': trainer.early_stopping.best_epoch,\n"
     "        'history': trainer.train_history,\n"
     "    }\n"
     "    local_state = os.path.join(trainer.checkpoint_dir, 'last_state.pt')\n"
     "    torch.save(state, local_state + '.tmp')\n"
     "    os.replace(local_state + '.tmp', local_state)\n"
     "    if trainer.drive_backup_dir and os.path.exists(trainer.drive_backup_dir):\n"
     "        shutil.copy2(local_state, os.path.join(trainer.drive_backup_dir, 'last_state.pt.tmp'))\n"
     "        os.replace(os.path.join(trainer.drive_backup_dir, 'last_state.pt.tmp'), os.path.join(trainer.drive_backup_dir, 'last_state.pt'))\n"
     "    print(f'   💾 Đã lưu trạng thái đầy đủ (epoch {epoch}) để chạy tiếp nếu bị ngắt.')\n"
     "\n"
     "    if trainer.early_stopping.early_stop:\n         break\n"),
]


def main() -> None:
    nb = json.load(open(SRC, encoding="utf-8"))
    srcs = ["".join(c["source"]) for c in nb["cells"]]
    for old, new in PATCHES:
        hits = [i for i, s in enumerate(srcs) if old in s]
        total = sum(s.count(old) for s in srcs)
        if total != 1:
            raise SystemExit(f"Đoạn cần sửa xuất hiện {total} lần (cần đúng 1): {old[:80]!r}")
        i = hits[0]
        srcs[i] = srcs[i].replace(old, new)
    for c, s in zip(nb["cells"], srcs):
        lines = s.splitlines(keepends=True)
        if c["source"] != lines and "".join(c["source"]) != s:
            c["source"] = lines
            if c["cell_type"] == "code":
                c["outputs"] = []
                c["execution_count"] = None
    if DST.exists():
        raise SystemExit(f"{DST} đã tồn tại — xóa thủ công nếu muốn tạo lại.")
    json.dump(nb, open(DST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Đã áp {len(PATCHES)} chỗ sửa -> {DST}")


if __name__ == "__main__":
    main()
