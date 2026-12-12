import json, sys
from pathlib import Path
import numpy as np

OUT = Path(sys.argv[1]) / "reports" / "compare_vit1_vit2"
raw = json.load(open(OUT / "raw.json", encoding="utf-8"))
d = json.load(open(OUT / "rows.json", encoding="utf-8"))
rows = d["rows"]
rng = np.random.default_rng(42)


def ci(diff):
    a = np.asarray(diff, float)
    b = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(2000)]
    return a.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def f(x):
    return f"{x:+.2f}".replace(".", ",")


def g(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


cfgs = ["cfg_v5_09", "cfg_v5_11", "cir_v1_05", "cir_v1_07", "model_only"]
L = []
w = L.append
w("# So sánh vit-1 và vit-2 trên cùng truy vấn (test_gallery, N = 1.290, top_k = 10)\n")
w("- vit-1: bản sao tạm của `config.yaml.bak_vit1` + `index/_backup_vit1/test_gallery` (hash `"
  f"{d['hash_guard']['vit-1']['manifest']}…`, Hash Guard {'khớp' if d['hash_guard']['vit-1']['ok'] else 'LỆCH'}).")
w("- vit-2: `config.yaml` + `index/test_gallery` hiện tại (hash `"
  f"{d['hash_guard']['vit-2']['manifest']}…`, Hash Guard {'khớp' if d['hash_guard']['vit-2']['ok'] else 'LỆCH'}).")
w("- Hai config chỉ khác `checkpoint_dir`, `checkpoint_file`, `read_only`, `checkpoint_hash`; `id_map.json` của hai index giống hệt nhau. Không sửa checkpoint/index/config; bản sao tạm đã xóa sau khi chạy.")
w("- Script: `compare_vit1_vit2.py` (scratchpad). Dữ liệu: `per_query.csv` (từng truy vấn, Top-10 của cả hai), `raw.json`.")
w("- **Đúng loại / giới / màu** = số item trong Top-10 khớp thuộc tính đích (giới `Unisex` được tính là khớp; thuộc tính không nêu thì tính khớp hết). "
  "Thuộc tính đích của câu Text→Ảnh do người viết gán tay (xem `per_query.csv`); CIR lấy `target_attrs` trong `eval/cir_eval_test.json`; Ảnh→Ảnh lấy thuộc tính của ảnh truy vấn.")
w("- Số truy vấn nhỏ (12 / 6 / 5) nên đây là so sánh định tính. CI 95% là bootstrap theo truy vấn (2.000 lần) của chênh lệch vit-2 − vit-1; **CI chứa 0 nghĩa là nằm trong sai số**.")
w("- Lỗi: không có truy vấn nào lỗi ở cả hai checkpoint.")
w("- Bước 5 (chụp màn hình Streamlit) **không làm**: cần đổi config qua lại, và phần so sánh bằng script đã đủ.\n")

w("## 1. Tổng hợp theo cấu hình\n")
w("| Luồng / cấu hình | n | overlap@10 TB | Δ đúng loại [CI 95%] | Δ đúng giới [CI 95%] | Δ đúng màu [CI 95%] | cos top-1 TB (v1 → v2) | ms trung vị (v1 → v2) |")
w("|---|---:|---:|---|---|---|---|---|")
for c in cfgs:
    rs = [r for r in rows if r["cau_hinh"] == c]
    cells = []
    for k in ("loai", "gioi", "mau"):
        m, lo, hi = ci([r[f"dung_{k}_v2"] - r[f"dung_{k}_v1"] for r in rs])
        tag = " (trong sai số)" if lo <= 0 <= hi else ""
        cells.append(f"{f(m)} [{f(lo)}; {f(hi)}]{tag}")
    ov = np.mean([r["overlap10"] for r in rs])
    c1 = np.mean([r["cos_top1_v1"] for r in rs]); c2 = np.mean([r["cos_top1_v2"] for r in rs])
    m1 = np.median([r["ms_v1"] for r in rs]); m2 = np.median([r["ms_v2"] for r in rs])
    w(f"| {rs[0]['luong']} `{c}` | {len(rs)} | {g(ov, 1)} / 10 | " + " | ".join(cells) + f" | {g(c1, 3)} → {g(c2, 3)} | {g(m1, 1)} → {g(m2, 1)} |")
w("\nGhi chú: cosine top-1 của hai checkpoint nằm trên hai không gian vector khác nhau nên chỉ so được xu hướng, không so tuyệt đối. "
  "Độ trễ đo một lần mỗi truy vấn (truy vấn đầu tiên của mỗi luồng có thể chậm do khởi động, ví dụ CIR #57325 vit-1 164,5 ms, Ảnh→Ảnh #46884 vit-1 307,3 ms), nên chỉ dùng trung vị.\n")

w("## 2. Từng truy vấn\n")
w("| Cấu hình | Truy vấn | Dạng | overlap@10 | Loại v1/v2 | Giới v1/v2 | Màu v1/v2 | cos top-1 v1/v2 | ms v1/v2 |")
w("|---|---|---|---:|---|---|---|---|---|")
for r in rows:
    w(f"| `{r['cau_hinh']}` | {r['truy_van']} | {r['dang']} | {r['overlap10']} | {r['dung_loai_v1']}/{r['dung_loai_v2']} | {r['dung_gioi_v1']}/{r['dung_gioi_v2']} | "
      f"{r['dung_mau_v1']}/{r['dung_mau_v2']} | {g(r['cos_top1_v1'], 3)}/{g(r['cos_top1_v2'], 3)} | {g(r['ms_v1'], 1)}/{g(r['ms_v2'], 1)} |")

w("\n## 3. Truy vấn khác biệt nhiều (overlap@10 ≤ 5)\n")
w("| Cấu hình | Truy vấn | overlap | Thay đổi chính |")
w("|---|---|---:|---|")
for r in rows:
    if r["overlap10"] <= 5:
        ch = []
        for k, nm in (("loai", "loại"), ("gioi", "giới"), ("mau", "màu")):
            dv = r[f"dung_{k}_v2"] - r[f"dung_{k}_v1"]
            if dv:
                ch.append(f"đúng {nm} {r[f'dung_{k}_v1']}→{r[f'dung_{k}_v2']}")
        w(f"| `{r['cau_hinh']}` | {r['truy_van']} | {r['overlap10']} | {', '.join(ch) or 'Thứ hạng thay đổi nhưng số item đúng loại/giới/màu không đổi'} |")
(OUT / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
