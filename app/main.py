"""
Điểm vào của ứng dụng Streamlit tra cứu sản phẩm thời trang.

Hai trang (st.navigation, thanh điều hướng ẩn):
- "/"          : trang người dùng (app/user_app.py) — một thanh tìm kiếm, không có chữ kỹ thuật.
- "/ky-thuat"  : chế độ kỹ thuật (app/pages/1_Che_do_ky_thuat.py) — giao diện 4 tab của Pha 3, chọn gallery,
                 config_id, điểm thô, Hash Guard, bảng độ trễ. Chỉ tài khoản quản trị mở được (app/auth.py).
- "/dang-nhap", "/nguoi-ban" (người bán, quản trị), "/quan-tri" (quản trị).
"""
from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path so that `app` and `src` packages can be resolved
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

DEFAULT_GALLERY = "reference_plus_crawl_v4_s100k_gallery"  # kho lớn ~110.700 sản phẩm (mọi nguồn trừ crawl_v3), chỉ để demo
TECH_PAGE = "pages/1_Che_do_ky_thuat.py"


def main() -> None:
    st.set_page_config(page_title="Tìm đồ thời trang", layout="wide", initial_sidebar_state="auto")
    st.session_state.setdefault("default_gallery", DEFAULT_GALLERY)

    from app.user_app import render_user_page

    from app import shell

    home = st.Page(render_user_page, title="Tìm đồ thời trang", url_path="tim-kiem", default=True)
    shell.HOME_PAGE = home
    pages = [
        home,
        st.Page(TECH_PAGE, title="Chế độ kỹ thuật", url_path="ky-thuat"),
        st.Page("pages/dang_nhap.py", title="Đăng nhập", url_path="dang-nhap"),
        st.Page("pages/nguoi_ban.py", title="Người bán", url_path="nguoi-ban"),
        st.Page("pages/quan_tri.py", title="Quản trị", url_path="quan-tri"),
    ]
    nav = st.navigation(pages, position="hidden")
    shell.navbar(on_search_page=(nav is home or nav.url_path == home.url_path))
    nav.run()


if __name__ == "__main__":
    main()
