"""Unit test cho giao diện kiểu sàn thương mại (lưới top 10, cột lọc, sắp xếp), tab đăng ký và script tạo cửa hàng mẫu.
Không nạp mô hình: dùng dữ liệu giả."""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from app.components.result_grid import SORTS, TOP_N_SHOWN, sort_items  # noqa: E402
from seed_sellers import clean_title, pick  # noqa: E402


def _items(n=30):
    types = ["Handbags", "Backpacks", "Wallets"]
    cols = ["Black", "Red", "Blue"]
    return [{"item_id": str(i), "rank": i + 1, "articleType": types[i % 3], "baseColour": cols[(i // 3) % 3],
             "gender": "Women" if i % 2 else "Men", "brand": "Shopping100k", "display_name_vi": f"Sản phẩm {chr(65 + i % 26)}{i}",
             "image_path": ""} for i in range(n)]


# ------------------------------------------------------------------ hàm thuần
def test_top_n_la_10():
    assert TOP_N_SHOWN == 10


def test_sort_giu_thu_tu_phu_hop():
    items = _items(5)
    assert [x["item_id"] for x in sort_items(items, SORTS[0])] == ["0", "1", "2", "3", "4"]


def test_sort_ten_a_z_va_z_a():
    items = [{"display_name_vi": n} for n in ["Chân váy", "Áo khoác", "Balo"]]
    az = [x["display_name_vi"] for x in sort_items(items, SORTS[1])]
    za = [x["display_name_vi"] for x in sort_items(items, SORTS[2])]
    assert az == sorted(az, key=str.lower) and za == az[::-1]


def test_sort_khong_doi_danh_sach_goc():
    items = _items(4)
    before = [x["item_id"] for x in items]
    sort_items(items, SORTS[2])
    assert [x["item_id"] for x in items] == before


@pytest.mark.parametrize("title,brand,want", [
    ("Áo Blazer Nam Aristino Business ABZ123", "Aristino", "Áo Blazer Nam Business"),
    ("BAV93857 - Áo vest công sở vải thô đũi", "IVY moda", "Áo vest công sở vải thô đũi"),
    ("Giày Cao Gót Biti's Nữ Màu Trắng BFW001", "Biti's", "Giày Cao Gót Nữ Màu Trắng"),
    ("Ví Cầm Tay Canvas #Y2010 096 Màu Đen", "x", "Ví Cầm Tay Canvas Màu Đen"),
    ("Thắt lưng da (S)", "", "Thắt lưng da"),
])
def test_clean_title_bo_thuong_hieu_va_ma_hang(title, brand, want):
    assert clean_title(title, brand) == want


def test_pick_trai_deu_theo_loai_va_khong_lap():
    rows = [{"crawl_id": f"c{i}", "articleType": t} for i, t in enumerate(["A"] * 10 + ["B"] * 2 + ["C"] * 2)]
    used = {"c0"}
    out = pick(rows, lambda r: True, 6, used, random.Random(0))
    assert len(out) == 6 and "c0" not in {r["crawl_id"] for r in out}
    assert {r["articleType"] for r in out} == {"A", "B", "C"}
    assert len({r["crawl_id"] for r in out}) == 6


# ------------------------------------------------------------------ giao diện (AppTest, không mô hình)
def _grid_app():
    import streamlit as st
    from app.components.result_grid import render_results_area
    items = [{"item_id": str(i), "rank": i + 1, "articleType": ["Handbags", "Backpacks", "Wallets"][i % 3],
              "baseColour": ["Black", "Red", "Blue"][(i // 3) % 3], "gender": "Women" if i % 2 else "Men",
              "brand": "Shopping100k", "display_name_vi": f"Sản phẩm {i}", "image_path": ""} for i in range(30)]
    render_results_area(items, 1, top_extra=lambda: st.markdown("EXTRA"))


def _cards(at):
    return [b for b in at.button if b.key and b.key.startswith("uopen_")]


def test_luoi_chi_hien_10_va_khong_co_xem_them():
    at = AppTest.from_function(_grid_app).run()
    assert not at.exception
    assert len(_cards(at)) == 10
    assert not [b for b in at.button if "Xem thêm" in (b.label or "")]
    assert any("10 sản phẩm phù hợp nhất" in m.value for m in at.markdown)
    assert any(m.value == "EXTRA" for m in at.markdown)  # hàng sản phẩm cửa hàng nằm trên lưới


def test_cot_loc_co_o_tich_va_loc_dung():
    at = AppTest.from_function(_grid_app).run()
    labels = [c.label for c in at.checkbox]
    assert any(lb.startswith("Ví cầm tay") or "(10)" in lb for lb in labels)
    # tích một loại -> vẫn 10 thẻ (30 ứng viên, mỗi loại 10), có chữ "(đã lọc)"
    at.checkbox[[i for i, c in enumerate(at.checkbox) if "(10)" in c.label][0]].check().run()
    assert not at.exception and len(_cards(at)) == 10
    assert any("(đã lọc)" in m.value for m in at.markdown)
    # nút bỏ lọc đưa về trạng thái ban đầu
    [b for b in at.button if b.label == "Bỏ tất cả bộ lọc"][0].click().run()
    assert not any(c.value for c in at.checkbox)


def test_tich_nhieu_o_loc_cung_luc_khong_loi():
    at = AppTest.from_function(_grid_app).run()
    # tích hai ô ở hai nhóm khác nhau cùng lúc
    for c in at.checkbox[:2]:
        c.check()
    at.run()
    assert not at.exception


def test_sap_xep_khong_loi():
    at = AppTest.from_function(_grid_app).run()
    key = [s.key for s in at.selectbox if s.key and s.key.startswith("u_sort_")][0]
    at.selectbox(key=key).select(SORTS[2]).run()
    assert not at.exception and len(_cards(at)) == 10


def test_trang_dang_nhap_mo_san_tab_dang_ky(tmp_path, monkeypatch):
    monkeypatch.setenv("FASHIONSEARCH_USERS", str(tmp_path / "u.json"))
    at = AppTest.from_file(str(ROOT / "app/pages/dang_nhap.py"))
    at.query_params["tab"] = "dang-ky"
    at.run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Đăng nhập", "Đăng ký bán hàng"]
