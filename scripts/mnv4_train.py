"""Train MobileNetV4 phụ trợ (ngoại lệ Luật 1, người dùng duyệt 11/12/2026). Đầu ra: data/catalog/mnv4/best.pt

Đọc data/catalog/mnv4/manifest.csv (từ mnv4_prepare_data.py). Chọn epoch tốt nhất theo split "val"
(Myntra 5% + COCO 10%): trung bình acc loại, giới, màu và acc cổng thời trang.
Chạy: .venv_siglip2/Scripts/python scripts/mnv4_train.py [--epochs 12] [--bs 48]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model.mnv4_classifier import IMG_SIZE, MNV4MultiHead, preprocess_image  # noqa: E402

OUT = ROOT / "data" / "catalog" / "mnv4"
MIN_COUNT = 30
HEADS = ("type", "gender", "colour")
COL = {"type": "article", "gender": "gender", "colour": "colour"}


def load_manifest():
    with open(OUT / "manifest.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_vocab(train_rows):
    labels = {}
    for h in HEADS:
        cnt = Counter(r[COL[h]] for r in train_rows if r[COL[h]])
        labels[h] = sorted(k for k, v in cnt.items() if v >= MIN_COUNT)
    return labels


class DS(Dataset):
    def __init__(self, rows, labels, train: bool):
        self.rows, self.train = rows, train
        self.idx = {h: {k: i for i, k in enumerate(labels[h])} for h in HEADS}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(OUT / "cache" / f"{r['key']}.jpg").convert("RGB")
        if self.train:  # cắt ngẫu nhiên mạnh hơn, xoay nhẹ, sáng/tương phản; không đổi sắc độ để giữ nhãn màu
            s = random.uniform(0.45, 1.0)
            ar = random.uniform(0.8, 1.25)
            w, h = min(256, int(256 * s * ar ** 0.5)), min(256, int(256 * s / ar ** 0.5))
            x0, y0 = random.randint(0, 256 - w), random.randint(0, 256 - h)
            img = img.crop((x0, y0, x0 + w, y0 + h))
            if random.random() < 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() < 0.3:
                img = img.rotate(random.uniform(-10, 10), resample=Image.BILINEAR, fillcolor=(255, 255, 255))
            from PIL import ImageEnhance
            img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.2))
            img = ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.2))
        x = preprocess_image(img)
        y = [float(r["is_fashion"])] + [self.idx[h].get(r[COL[h]], -1) for h in HEADS]
        return x, torch.tensor(y[0]), torch.tensor(y[1:], dtype=torch.long)


def run_epoch(model, loader, opt=None, scaler=None, sched=None, dev="cuda"):
    train = opt is not None
    model.train(train)
    tot, n = 0.0, 0
    correct = {h: [0, 0] for h in ("fashion",) + HEADS}
    for x, yf, yc in loader:
        x, yf, yc = x.to(dev, non_blocking=True), yf.to(dev), yc.to(dev)
        with torch.autocast("cuda", dtype=torch.float16), torch.set_grad_enabled(train):
            out = model(x)
            loss = F.binary_cross_entropy_with_logits(out["fashion"].float(), yf)
            for j, h in enumerate(HEADS):
                if (yc[:, j] >= 0).any():
                    loss = loss + F.cross_entropy(out[h].float(), yc[:, j], ignore_index=-1, label_smoothing=0.1)
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        tot += float(loss) * len(x)
        n += len(x)
        with torch.no_grad():
            pf = (out["fashion"] > 0).float()
            correct["fashion"][0] += int((pf == yf).sum())
            correct["fashion"][1] += len(x)
            for j, h in enumerate(HEADS):
                m = yc[:, j] >= 0
                correct[h][0] += int((out[h].argmax(-1)[m] == yc[m, j]).sum())
                correct[h][1] += int(m.sum())
    acc = {h: c / max(t, 1) for h, (c, t) in correct.items()}
    return tot / n, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    random.seed(42), np.random.seed(42), torch.manual_seed(42)

    rows = load_manifest()
    train = [r for r in rows if r["split"] == "train"]
    # chọn epoch theo ảnh crawl (crawl_v2_dev + COCO dev), không theo Myntra val; crawl_v2_test giữ sạch
    val = [r for r in rows if r["split"] == "dev"]
    labels = build_vocab(train)
    print({h: len(v) for h, v in labels.items()}, f"train={len(train)} val={len(val)}", flush=True)

    # Lấy mẫu mỗi epoch: ảnh âm ≈ 15%, Myntra ≈ 35%, ảnh kiểu crawl (Shopping100k + crawl_v4) ≈ 50%
    share = {"coco": 0.15, "myntra": 0.35, "shopping100k": 0.40, "crawl_v4": 0.10}
    cnt = Counter(r["source"] for r in train)
    w = np.array([share[r["source"]] / cnt[r["source"]] for r in train])
    sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w), num_samples=min(len(train), 60000), replacement=True)
    tl = DataLoader(DS(train, labels, True), batch_size=a.bs, sampler=sampler, num_workers=a.workers,
                    pin_memory=True, drop_last=True)
    vl = DataLoader(DS(val, labels, False), batch_size=a.bs * 2, num_workers=a.workers)

    model = MNV4MultiHead(len(labels["type"]), len(labels["gender"]), len(labels["colour"]), pretrained=True).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(tl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best, log = -1.0, []
    for ep in range(a.epochs):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, tl, opt, scaler, sched)
        va_loss, va_acc = run_epoch(model, vl)
        score = float(np.mean(list(va_acc.values())))
        log.append(dict(epoch=ep, train_loss=tr_loss, val_loss=va_loss, val_acc=va_acc, score=score,
                        sec=time.time() - t0))
        print(json.dumps(log[-1]), flush=True)
        if score > best:
            best = score
            torch.save({"state_dict": model.state_dict(), "labels": labels, "epoch": ep, "val_acc": va_acc,
                        "img_size": IMG_SIZE}, OUT / "best.pt")
    json.dump(log, open(OUT / "train_log.json", "w"), indent=1)
    print("best score", best)


if __name__ == "__main__":
    main()
