"""
Pha 4.C — 10 ví dụ tốt và 10 ví dụ lỗi (B1, Model thuần) cho mỗi bộ, chọn ngẫu nhiên seed 42:
  tốt = đúng ở hạng 1; lỗi = không có ảnh đúng trong top-10. Mỗi hàng: truy vấn + top-5 (viền xanh = đúng).

Đầu ra:
  - reports/hoan_thien/figures/bench_fashion200k_t2i_examples_{good,bad}.png
  - reports/hoan_thien/figures/bench_fashion200k_i2i_examples_{good,bad}.png
  - reports/hoan_thien/figures/bench_fashioniq_cir_examples_{good,bad}.png
"""
from __future__ import annotations

import json
import pathlib
import random
import sys
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval.benchmarks import protocols as P  # noqa: E402

DATA = ROOT / "reports" / "hoan_thien" / "data"
FIG = ROOT / "reports" / "hoan_thien" / "figures"
T = 150


def font(sz=13):
    for f in ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"):
        if pathlib.Path(f).exists():
            return ImageFont.truetype(f, sz)
    return ImageFont.load_default()


def thumb(path, ok=None):
    im = Image.open(ROOT / path).convert("RGB")
    im.thumbnail((T, T))
    c = Image.new("RGB", (T + 8, T + 8), "white")
    c.paste(im, (4 + (T - im.width) // 2, 4 + (T - im.height) // 2))
    if ok is not None:
        ImageDraw.Draw(c).rectangle([0, 0, T + 7, T + 7], outline=(0, 150, 60) if ok else (200, 200, 200), width=4)
    return c


def sheet(rows, title, out):
    W, H = 260 + 6 * (T + 12), 34 + len(rows) * (T + 40)
    S = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(S)
    d.text((8, 8), title, fill="black", font=font(16))
    y = 34
    for r in rows:
        d.multiline_text((8, y + 4), "\n".join(textwrap.wrap(r["text"], 34)[:7]), fill="black", font=font(12))
        x = 260
        if r.get("qimg"):
            S.paste(thumb(r["qimg"]), (x, y))
        x += T + 12
        for p, ok in r["res"][:5]:
            S.paste(thumb(p, ok), (x, y))
            x += T + 12
        y += T + 40
    FIG.mkdir(parents=True, exist_ok=True)
    S.save(out)
    print(out)


def load_npz_dict(path: pathlib.Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def pick(z: dict[str, np.ndarray], metric_r1: str, metric_r10: str):
    r1 = z[metric_r1]
    r10 = z[metric_r10]
    good = [j for j in range(len(z["qids"])) if r1[j] == 1]
    bad = [j for j in range(len(z["qids"])) if r10[j] == 0]
    rng = random.Random(42)
    return rng.sample(good, min(10, len(good))), rng.sample(bad, min(10, len(bad)))


def main() -> None:
    tr = json.load(open(DATA / "bench_translations_fashion200k.json", encoding="utf-8"))["translations"]
    idmap = json.load(open(ROOT / "index/bench_fashion200k_B1/id_map.json", encoding="utf-8"))
    qs = {q["qid"]: q for q in P.fashion200k_t2i(idmap)}
    z = load_npz_dict(DATA / "bench_perquery/fashion200k__t2i__B1__vi__full.npz")
    for name, sel in zip(("good", "bad"), pick(z, "r_at_1", "r_at_10")):
        rows = []
        for j in sel:
            q = qs[str(z["qids"][j])]
            rel = set(q["relevant"])
            rows.append({
                "text": f"VI: {tr[q['text_en']]}\nEN: {q['text_en']}\n(số ảnh đúng: {len(rel)})",
                "res": [(idmap[i]["path"], i in rel) for i in z["top10"][j] if i >= 0],
            })
        sheet(
            rows,
            f"Fashion200K Text→Ảnh, B1 (SigLIP2 fine-tune), truy vấn dịch VI — 10 ví dụ {'tốt (R@1)' if name == 'good' else 'lỗi (ngoài top-10)'}",
            FIG / f"bench_fashion200k_t2i_examples_{name}.png",
        )

    qi = {q["qid"]: q for q in P.fashion200k_i2i(idmap)}
    z = load_npz_dict(DATA / "bench_perquery/fashion200k__i2i__B1__img__full.npz")
    for name, sel in zip(("good", "bad"), pick(z, "r_at_1", "r_at_10")):
        rows = []
        for j in sel:
            q = qi[str(z["qids"][j])]
            rel = set(q["relevant"])
            rows.append({
                "text": f"{idmap[q['query_idx']]['description']}\n(ảnh cùng sản phẩm: {len(rel)})",
                "qimg": idmap[q["query_idx"]]["path"],
                "res": [(idmap[i]["path"], i in rel) for i in z["top10"][j] if i >= 0],
            })
        sheet(
            rows,
            f"Fashion200K Ảnh→Ảnh (giao thức dự án), B1 — 10 ví dụ {'tốt (R@1)' if name == 'good' else 'lỗi (ngoài top-10)'}",
            FIG / f"bench_fashion200k_i2i_examples_{name}.png",
        )

    trq = json.load(open(DATA / "bench_translations_fashioniq.json", encoding="utf-8"))["translations"]
    rows_by = {"good": [], "bad": []}
    for c in P.FIQ_CATS:
        im = json.load(open(ROOT / f"index/bench_fashioniq_B1/{c}/id_map.json", encoding="utf-8"))
        gal = {cc: (im if cc == c else []) for cc in P.FIQ_CATS}
        cq = {q["qid"]: q for q in P.fashioniq_cir(gal)[c]["queries"]}
        z = load_npz_dict(DATA / f"bench_perquery/fashioniq__{c}__B1__vi__sum__bo_tham_chieu__full.npz")
        g, b = pick(z, "r_at_1", "r_at_10")
        for name, sel in (("good", g[:4 if c != "toptee" else 2]), ("bad", b[:4 if c != "toptee" else 2])):
            for j in sel:
                q = cq[str(z["qids"][j])]
                rows_by[name].append({
                    "text": f"[{c}] VI: {trq.get(q['text_en'], '')}\nEN: {q['text_en']}",
                    "qimg": im[q["ref_idx"]]["path"],
                    "res": [(im[i]["path"], i == q["target_idx"]) for i in z["top10"][j] if i >= 0],
                })
    for name, rows in rows_by.items():
        sheet(
            rows,
            f"FashionIQ CIR (ảnh + câu sửa, tổng vector), B1, VI — 10 ví dụ {'tốt (R@1)' if name == 'good' else 'lỗi (ngoài top-10)'}",
            FIG / f"bench_fashioniq_cir_examples_{name}.png",
        )


if __name__ == "__main__":
    main()
