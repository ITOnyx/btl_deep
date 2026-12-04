"""Pha 4.2 — Ghi data/public_benchmarks/<bộ>/README.md từ download_summary.json và leakage_summary.json."""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
B = ROOT / "data" / "public_benchmarks"

INFO = {
    "fashion200k": {
        "title": "Fashion200K — phần test (Text→Ảnh, Ảnh→Ảnh dự phòng)",
        "source": "github.com/xthan/fashion-200k (Han và cộng sự, ICCV 2017); nhãn từ thư mục Google Drive của tác giả "
                  "(labels/*_test_detect_all.txt), ảnh tải theo image_urls.txt (CDN lyst.com).",
        "license": "Apache-2.0 (tệp LICENSE của repo, © 2017 Xintong Han). Dữ liệu chỉ dùng cho đánh giá nghiên cứu.",
        "version": "Drive của tác giả ngày sửa 26/08/2017; không còn tệp women.tar.gz nên không có tệp nén để băm.",
        "not_downloaded": "ảnh train, thư mục detection/",
    },
    "fashioniq": {
        "title": "FashionIQ — split val (CIR)",
        "source": "github.com/XiaoxiaoGuo/fashion-iq (Wu và cộng sự, CVPR 2021): captions/cap.*.val.json, "
                  "image_splits/split.*.val.json; ảnh tải theo image_url/asin2url.*.txt của "
                  "github.com/hongwang600/fashion-iq-metadata (README chính thức trỏ tới), CDN images-amazon.com.",
        "license": "Community Data License Agreement (CDLA, README không ghi phiên bản).",
        "version": "nhánh master của hai repo tại ngày tải; split test không dùng (không có trường target).",
        "not_downloaded": "train, test, đặc trưng thuộc tính",
    },
}


def main() -> None:
    for ds, inf in INFO.items():
        d = B / ds
        s = json.load(open(d / "download_summary.json", encoding="utf-8"))
        lk = json.load(open(d / "leakage_summary.json", encoding="utf-8")) if (d / "leakage_summary.json").exists() else None
        sm = s["summary"]
        sc = sm["status_counts"]
        lines = [f"# {inf['title']}", "",
                 f"- Nguồn: {inf['source']}", f"- Giấy phép: {inf['license']}", f"- Phiên bản: {inf['version']}",
                 f"- Ngày tải: {s['downloaded_at']}", f"- Không tải: {inf['not_downloaded']}",
                 "- Script: `src/eval/benchmarks/download.py` (trạng thái từng ảnh: `download_status.csv`)", "",
                 "## Số ảnh", "", "| Trạng thái | Số ảnh |", "|---|---:|",
                 f"| Yêu cầu | {sm['n_requested']} |", f"| Tải được, giải mã được (ok) | {sc.get('ok', 0)} |",
                 f"| Lỗi HTTP (link chết) | {sc.get('http_error', 0)} |",
                 f"| Lỗi giải mã (lưu ở `_rejected/decode_error/`) | {sc.get('decode_error', 0)} |",
                 f"| Ảnh giữ chỗ \"không có ảnh\" (lưu ở `_rejected/placeholder/`) | {sc.get('placeholder', 0)} |",
                 f"| Không có URL | {sm.get('no_url', 0)} |", "",
                 f"Nhóm ảnh giống hệt từng byte xuất hiện ≥ 5 lần: {sm['identical_bytes_ge5']['n_hashes']} nhóm, "
                 f"{sm['identical_bytes_ge5']['n_images']} ảnh (giữ nguyên, là nội dung gốc của bộ dữ liệu).", "",
                 "Chỉ đánh giá trên ảnh `ok`.", "", "## Tệp siêu dữ liệu (SHA-256)", "", "| Tệp | Byte | SHA-256 |", "|---|---:|---|"]
        lines += [f"| `{m['file']}` | {m['bytes']} | `{m['sha256']}` |" for m in s["meta_files"]]
        if lk:
            lines += ["", "## Kiểm rò rỉ với dữ liệu huấn luyện", "",
                      f"So {lk['n_checked']} ảnh ok với {lk['n_train_images']} ảnh merged_dataset (Shopping100k + Kaggle/Myntra): "
                      f"SHA-1 trùng {lk['n_sha1_match']}, pHash Hamming ≤ {lk['phash_hamming_threshold']} trùng {lk['n_phash_match']}, "
                      f"tổng {lk['n_leak']} ảnh ({lk['leak_rate']:.4%}). Chi tiết: `leakage.csv`.",
                      f"Nguồn train bị trùng: {lk['matched_train_sources']}."]
        (d / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(d / "README.md")


if __name__ == "__main__":
    sys.exit(main())
