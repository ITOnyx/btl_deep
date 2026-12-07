"""
Chấm một (hoặc nhiều) checkpoint trên gallery NGOÀI dataset huấn luyện, chạy trên máy cá nhân.

Gallery mặc định: crawl_v2_test (6.926 ảnh crawl từ 11 shop thời trang VN, đã lọc trùng với Shopping100k / Kaggle
fashion-dataset, không nằm trong data/merged_dataset). Ảnh được MÃ HÓA LẠI bằng chính checkpoint đang chấm, nên chấm
được cả checkpoint SigLIP2 mới train trên Colab mà app chưa nạp được.

  Truy vấn : eval/<gallery>_t2i_queries.json (đã đóng băng, kiểm SHA-256 trước khi chạy)
  Ảnh/nhãn : index/<gallery>_gallery/id_map.json (đường dẫn ảnh + articleType / gender / baseColour)
  Chấm     : giống cấu hình model_only của scripts/run_crawl_v2_eval.py — R@1/5/10, mAP@10 (AP chia min(số liên quan, 10)),
             độ chính xác @10 theo loại / giới tính / màu, tỉ lệ sai lĩnh vực; ground truth is_item_relevant, giới tính hybrid.
             Tìm kiếm vét cạn (cosine chính xác), không qua HNSW và không qua các bước rerank của app.

crawl_v3 (test chính thức, chỉ chạy một lần) KHÔNG có trong danh sách gallery của script này.

Ví dụ:
  python scripts/eval_checkpoint_gallery.py --ckpt data/checkpoints_siglip-vit-2/best_model.pt --tag vit2
  python scripts/eval_checkpoint_gallery.py --ckpt D:/Download/siglip2_b256_hardneg/best_model.pt --tag siglip2_hardneg
  (nhiều checkpoint một lần: lặp --ckpt và --tag theo cùng thứ tự)

SigLIP2 cần transformers >= 4.49 (máy đang có bản cũ hơn thì script báo và dừng).
Kết quả: reports/ckpt_gallery_eval/<gallery>/{<tag>/summary.json, <tag>/per_query.csv, compare.md}
Vector ảnh được lưu đệm theo SHA-256 checkpoint ở reports/ckpt_gallery_eval/cache/ (chạy lại không phải mã hóa lại).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import compute_average_precision, is_item_relevant, load_gender_gt_policy  # noqa: E402
from src.serve.taxonomy import get_taxonomy  # noqa: E402

GALLERIES = ("crawl_v2_test", "crawl_v2_dev")
K = 10
OUT_ROOT = ROOT / "reports" / "ckpt_gallery_eval"
MODEL_BY_PATCH = {14: "google/siglip-so400m-patch14-224", 16: "google/siglip2-so400m-patch16-256"}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", required=True, help="đường dẫn best_model.pt (lặp lại để chấm nhiều checkpoint)")
    ap.add_argument("--tag", action="append", help="tên ngắn cho từng --ckpt (mặc định: tên thư mục chứa checkpoint)")
    ap.add_argument("--gallery", choices=GALLERIES, default="crawl_v2_test")
    ap.add_argument("--model", default="", help="tên backbone HF; để trống = tự nhận theo kích thước patch trong checkpoint")
    ap.add_argument("--batch", type=int, default=32, help="batch mã hóa ảnh (RTX 2050 4 GB: 32 là an toàn)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-cache", action="store_true", help="luôn mã hóa lại ảnh gallery")
    return ap.parse_args()


# ------------------------------------------------------------------------------ dữ liệu
def sha256_file(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def load_eval_set(name: str):
    for line in (ROOT / "eval" / f"{name}_eval_set.sha256").read_text(encoding="utf-8").splitlines():
        digest, fname = line.split()
        if sha256_file(ROOT / "eval" / fname) != digest:
            raise SystemExit(f"eval/{fname} đã bị sửa sau khi đóng băng (SHA-256 lệch) — dừng.")
    q = json.load(open(ROOT / "eval" / f"{name}_t2i_queries.json", encoding="utf-8"))
    id_map_path = ROOT / "index" / f"{name}_gallery" / "id_map.json"
    if sha256_file(id_map_path) != q["gallery_id_map_sha256"]:
        raise SystemExit(f"{id_map_path} không khớp gallery_id_map_sha256 của bộ truy vấn — dừng.")
    id_map = json.load(open(id_map_path, encoding="utf-8"))
    missing = [m["path"] for m in id_map if not (ROOT / m["path"]).exists()]
    if missing:
        raise SystemExit(f"Thiếu {len(missing)} ảnh gallery, vd {missing[:3]}")
    return q["queries"], id_map


class GalleryImages(Dataset):
    def __init__(self, paths, image_processor):
        self.paths, self.ip = paths, image_processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            rgb = img.convert("RGB")
        return self.ip(images=rgb, return_tensors="pt")["pixel_values"][0]


# ------------------------------------------------------------------------------ mô hình
class Encoder:
    """Chỉ phần SigLIP của best_model.pt (bỏ cir_combiner) — cùng cách mã hóa với train.py / app."""

    def __init__(self, ckpt: Path, model_name: str, device: str):
        import transformers
        from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

        sd = torch.load(ckpt, map_location="cpu", weights_only=True)
        if not model_name:
            patch = int(sd["siglip.vision_model.embeddings.patch_embedding.weight"].shape[-1])
            model_name = MODEL_BY_PATCH.get(patch) or sys.exit(f"Không nhận ra backbone (patch {patch}); truyền --model.")
        self.is_siglip2 = "siglip2" in model_name.lower()
        if self.is_siglip2 and not hasattr(transformers, "Siglip2Model"):
            sys.exit(f"Checkpoint SigLIP2 cần transformers >= 4.49 (máy đang có {transformers.__version__}). "
                     "Nâng cấp trong môi trường riêng, vd: python -m venv .venv_siglip2 && "
                     ".venv_siglip2\\Scripts\\pip install torch --index-url https://download.pytorch.org/whl/cu124 "
                     "\"transformers>=4.50\" pillow numpy sentencepiece protobuf")
        self.model_name = model_name
        self.siglip = AutoModel.from_pretrained(model_name)
        # Độ dài câu khi train: SigLIP2 giữ 64 vị trí gốc; SigLIP cũ kéo dài 16 -> 128 (như train.py / app)
        n_pos = int(sd["siglip.text_model.embeddings.position_embedding.weight"].shape[0])
        pe = self.siglip.text_model.embeddings
        if pe.position_embedding.weight.shape[0] != n_pos:
            pe.position_embedding = torch.nn.Embedding(n_pos, pe.position_embedding.weight.shape[1])
            pe.position_ids = torch.arange(n_pos).expand((1, -1))
            self.siglip.config.text_config.max_position_embeddings = n_pos
        self.max_len = n_pos
        sub = {k[len("siglip."):]: v for k, v in sd.items() if k.startswith("siglip.")}
        missing, unexpected = self.siglip.load_state_dict(sub, strict=False)
        missing = [k for k in missing if "position_ids" not in k]
        if missing or unexpected:
            sys.exit(f"Nạp trọng số lỗi: missing={missing[:5]} unexpected={unexpected[:5]}")
        del sd, sub
        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.siglip = self.siglip.to(device, self.dtype).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.image_processor = AutoImageProcessor.from_pretrained(model_name)

    @staticmethod
    def _pooled(out):
        return out[1] if isinstance(out, tuple) else out.pooler_output

    @torch.no_grad()
    def images(self, paths, batch: int, workers: int) -> np.ndarray:
        dl = DataLoader(GalleryImages(paths, self.image_processor), batch_size=batch, num_workers=workers)
        out, t0 = [], time.time()
        for i, pv in enumerate(dl):
            e = self._pooled(self.siglip.vision_model(pixel_values=pv.to(self.device, self.dtype)))
            out.append(F.normalize(e.float(), dim=-1).cpu())
            if i % 20 == 0:
                print(f"  mã hóa ảnh {min((i + 1) * batch, len(paths)):,}/{len(paths):,} ({time.time() - t0:.0f}s)", flush=True)
        return torch.cat(out).numpy()

    @torch.no_grad()
    def texts(self, texts) -> np.ndarray:
        texts = [t.strip().lower() if self.is_siglip2 else t.strip() for t in texts]  # SigLIP2 train bằng chữ thường
        out = []
        for s in range(0, len(texts), 64):
            ids = self.tokenizer(texts[s:s + 64], padding="max_length", truncation=True, max_length=self.max_len,
                                 return_tensors="pt")["input_ids"].to(self.device)
            out.append(F.normalize(self._pooled(self.siglip.text_model(input_ids=ids)).float(), dim=-1).cpu())
        return torch.cat(out).numpy()


# ------------------------------------------------------------------------------ chấm điểm (giống run_crawl_v2_eval.score)
def score(ranked, spec, id_map, strict):
    top = [id_map[i] for i in ranked[:K]]
    rel = [int(is_item_relevant(spec, m, "hybrid", strict)) for m in top]
    tot = sum(is_item_relevant(spec, m, "hybrid", strict) for m in id_map)
    t_dom = get_taxonomy({"articleType": spec["articleType"][0]})[0]
    out = {"r1": float(any(rel[:1])), "r5": float(any(rel[:5])), "r10": float(any(rel[:10])),
           "ap10": compute_average_precision(rel, total_relevant=min(tot, K)) if tot else 0.0,
           "type_p10": float(np.mean([m.get("articleType") in spec["articleType"] for m in top])),
           "dom_err10": float(np.mean([get_taxonomy({"articleType": m.get("articleType")})[0] != t_dom for m in top])),
           "n_rel": tot}
    if spec.get("gender"):
        out["gender_p10"] = float(np.mean([m.get("gender") in (spec["gender"], "Unisex") for m in top]))
    if spec.get("baseColour"):
        out["colour_p10"] = float(np.mean([m.get("baseColour") in spec["baseColour"] for m in top]))
    return out


def agg(rows):
    keys = ["r1", "r5", "r10", "ap10", "type_p10", "gender_p10", "colour_p10", "dom_err10"]
    return {k: round(float(np.mean([r[k] for r in rows if k in r])), 4) for k in keys if any(k in r for r in rows)} | {
        "n": len(rows)}


def evaluate(ckpt: Path, tag: str, args, queries, id_map, strict, device) -> dict:
    print(f"\n=== {tag}: {ckpt}", flush=True)
    t0 = time.time()
    ck_sha = sha256_file(ckpt)
    enc = Encoder(ckpt, args.model, device)
    print(f"  backbone {enc.model_name} | câu {enc.max_len} token{' (chữ thường)' if enc.is_siglip2 else ''} | {device}",
          flush=True)
    cache = OUT_ROOT / "cache" / f"{args.gallery}_{ck_sha[:16]}.npy"
    if cache.exists() and not args.no_cache:
        G = np.load(cache)
        print(f"  dùng vector ảnh đã lưu: {cache.name}", flush=True)
    else:
        G = enc.images([str(ROOT / m["path"]) for m in id_map], args.batch, args.workers)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, G)
    # Kiểm tra khớp với index của app khi chấm đúng checkpoint đã dùng để dựng index (bắt lỗi tiền xử lý / nạp trọng số)
    parity = None
    man = json.load(open(ROOT / "index" / f"{args.gallery}_gallery" / "manifest.json", encoding="utf-8"))
    if man.get("checkpoint_hash") == ck_sha:
        ref = np.load(ROOT / "index" / f"{args.gallery}_gallery" / "image_embeddings.npy").astype(np.float32)
        cos = (G * (ref / np.linalg.norm(ref, axis=1, keepdims=True))).sum(1)
        parity = {"min": round(float(cos.min()), 5), "mean": round(float(cos.mean()), 5)}
        print(f"  so với vector ảnh của app (cùng checkpoint): cosine min {parity['min']}, trung bình {parity['mean']}",
              flush=True)
    Q = enc.texts([q["query"] for q in queries])
    del enc
    if device == "cuda":
        torch.cuda.empty_cache()
    ranked = np.argsort(-(Q @ G.T), axis=1)[:, :K]
    per = []
    for q, r in zip(queries, ranked):
        per.append(score(r, q["spec"], id_map, strict) | {"id": q["id"], "kind": q["kind"], "query": q["query"],
                                                          "unacc": not q["has_diacritics"],
                                                          "top3": ";".join(f"{id_map[i]['articleType']}/{id_map[i]['gender']}/"
                                                                           f"{id_map[i]['baseColour']}" for i in r[:3])})
    slices = {"all": agg(per)}
    for kind in sorted({r["kind"] for r in per}):
        slices[kind] = agg([r for r in per if r["kind"] == kind])
    slices["unaccented"] = agg([r for r in per if r["unacc"]])
    summary = {"tag": tag, "checkpoint": str(ckpt), "checkpoint_sha256": ck_sha, "gallery": f"{args.gallery}_gallery",
               "n_gallery": len(id_map), "n_queries": len(queries), "k": K, "search": "exact cosine (model_only, no rerank)",
               "app_index_parity": parity, "slices": slices, "minutes": round((time.time() - t0) / 60, 1)}
    out = OUT_ROOT / args.gallery / tag
    out.mkdir(parents=True, exist_ok=True)
    json.dump(summary, open(out / "summary.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    cols = ["id", "kind", "query", "r1", "r5", "r10", "ap10", "type_p10", "gender_p10", "colour_p10", "dom_err10", "n_rel", "top3"]
    with open(out / "per_query.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(per)
    print(f"  {tag}: {slices['all']}  -> {out}", flush=True)
    return summary


def write_compare(gallery: str) -> None:
    rows = [json.load(open(p, encoding="utf-8")) for p in sorted((OUT_ROOT / gallery).glob("*/summary.json"))]
    if not rows:
        return
    lines = [f"# Chấm checkpoint trên {gallery}_gallery (ngoài dataset, model_only, tìm kiếm vét cạn)", "",
             f"{rows[0]['n_gallery']:,} ảnh, {rows[0]['n_queries']} truy vấn Text→Ảnh đã đóng băng; K = {K}.", "",
             "| Checkpoint | R@1 | R@5 | R@10 | mAP@10 | Đúng loại @10 | Đúng giới tính @10 | Đúng màu @10 | Sai lĩnh vực @10 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    pct = lambda v: f"{v * 100:.1f}%" if v is not None else "—"  # noqa: E731
    for s in rows:
        a = s["slices"]["all"]
        lines.append(f"| {s['tag']} | {pct(a['r1'])} | {pct(a['r5'])} | {pct(a['r10'])} | {pct(a['ap10'])} | "
                     f"{pct(a.get('type_p10'))} | {pct(a.get('gender_p10'))} | {pct(a.get('colour_p10'))} | "
                     f"{pct(a.get('dom_err10'))} |")
    lines += ["", "Theo kiểu truy vấn (R@10 / mAP@10):", "",
              "| Checkpoint | " + " | ".join(k for k in rows[0]["slices"] if k != "all") + " |",
              "|---|" + "---:|" * (len(rows[0]["slices"]) - 1)]
    for s in rows:
        lines.append(f"| {s['tag']} | " + " | ".join(f"{pct(v['r10'])} / {pct(v['ap10'])} (n={v['n']})"
                                                    for k, v in s["slices"].items() if k != "all") + " |")
    (OUT_ROOT / gallery / "compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)


def main() -> None:
    args = parse_args()
    tags = args.tag or []
    if tags and len(tags) != len(args.ckpt):
        sys.exit("Số --tag phải bằng số --ckpt.")
    ckpts = [Path(c) for c in args.ckpt]
    for c in ckpts:
        if not c.exists():
            sys.exit(f"Không thấy checkpoint {c}")
    tags = tags or [c.parent.name for c in ckpts]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    queries, id_map = load_eval_set(args.gallery)
    policy = load_gender_gt_policy(ROOT / "eval" / "gender_gt_policy.json")
    strict = set(policy["policies"]["hybrid"].get("strict_categories", []))
    print(f"Gallery {args.gallery}: {len(id_map):,} ảnh, {len(queries)} truy vấn | thiết bị {device}", flush=True)
    for c, t in zip(ckpts, tags):
        evaluate(c, t, args, queries, id_map, strict, device)
    write_compare(args.gallery)


if __name__ == "__main__":
    main()
