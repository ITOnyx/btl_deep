"""Tỷ lệ tương phản WCAG 2.x của các cặp màu chữ/nền trên trang người dùng (Pha 3b, V13).

Màu đọc trực tiếp từ app/ui_style.py và .streamlit/config.toml (không chép tay), công thức độ chói tương đối
của WCAG 2.1. Ngưỡng AA: 4,5:1 cho chữ thường, 3:1 cho chữ lớn (>= 24 px, hoặc >= 18,66 px đậm) và thành phần
giao diện (viền ô nhập). Chỉ là kiểm màu: không thay cho thử với người dùng thật.
Đầu ra: reports/hoan_thien/data/contrast.json; mã thoát 1 nếu có cặp chữ hoặc thành phần giao diện chưa đạt.
"""
from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def luminance(hex_colour: str) -> float:
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)


def contrast(fg: str, bg: str) -> float:
    a, b = sorted((luminance(fg), luminance(bg)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def main() -> int:
    from app import ui_style as u

    theme = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]
    assert theme["primaryColor"].upper() == u.ACCENT.upper() and theme["textColor"].upper() == u.TEXT.upper()
    # (mô tả, chữ, nền, loại: text | large | ui | decor)
    pairs = [
        ("Chữ thân trên nền trắng", u.TEXT, u.BG, "text"),
        ("Chữ thân trong ô nhập (nền xám nhạt)", u.TEXT, u.BG_SOFT, "text"),
        ("Chữ phụ (thương hiệu, ghi chú, chân trang) trên nền trắng", u.TEXT_MUTED, u.BG, "text"),
        ("Chữ gợi ý (placeholder) trong ô nhập, đặt bằng CSS = chữ phụ", u.TEXT_MUTED, u.BG_SOFT, "text"),
        ("Chữ trắng trên nút chính (Tìm)", "#FFFFFF", u.ACCENT, "text"),
        ("Liên kết / chip đang chọn (màu nhấn trên nền trắng)", u.ACCENT, u.BG, "text"),
        ("Viền ô nhập trên nền trắng (thành phần giao diện)", u.HOVER_BORDER, u.BG, "ui"),
        ("Viền khi rê chuột trên nền trắng (thành phần giao diện)", u.HOVER_BORDER, u.BG, "ui"),
        # viền thẻ/nút: chỉ trang trí, nút đã có nhãn chữ nên WCAG 1.4.11 không đòi 3:1 -> ghi để minh bạch
        ("Viền thẻ/nút (trang trí; nút có nhãn chữ)", u.BORDER, u.BG, "decor"),
    ]
    need = {"text": 4.5, "large": 3.0, "ui": 3.0, "decor": None}
    rows = []
    for name, fg, bg, kind in pairs:
        r = round(contrast(fg, bg), 2)
        ok = None if need[kind] is None else r >= need[kind]
        rows.append({"pair": name, "fg": fg, "bg": bg, "kind": kind, "ratio": r, "required": need[kind], "pass_AA": ok})
        tag = "K.ÁP" if ok is None else ("ĐẠT " if ok else "CHƯA")
        req = "không áp dụng" if ok is None else f"cần {need[kind]}"
        print(f"{tag} {r:5.2f}:1 ({req}) {name}  {fg} / {bg}")
    out = ROOT / "reports" / "hoan_thien" / "data" / "contrast.json"
    out.write_text(json.dumps({"script": "scripts/check_contrast.py", "standard": "WCAG 2.1 AA", "pairs": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", out)
    return 0 if all(x["pass_AA"] for x in rows if x["kind"] in ("text", "ui")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
