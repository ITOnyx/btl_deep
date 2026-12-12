"""Đăng nhập / đăng ký bán hàng (/dang-nhap). Người mua không cần tài khoản.
Đăng ký bán hàng tạo tài khoản người bán ở trạng thái chờ duyệt; quản trị duyệt ở trang Quản trị."""
from __future__ import annotations

import streamlit as st

from app.auth import ROLE_VI, AuthError, current_user, login_form, register_seller
from app.shell import page_header
from app.ui_style import inject_base_css


def _register() -> None:
    with st.form("signup", clear_on_submit=False):
        shop = st.text_input("Tên cửa hàng", max_chars=60)
        un = st.text_input("Tên đăng nhập (chữ thường không dấu, số, _)", max_chars=32)
        pw = st.text_input("Mật khẩu (≥ 8 ký tự)", type="password")
        pw2 = st.text_input("Nhập lại mật khẩu", type="password")
        agree = st.checkbox("Tôi cam kết chỉ đăng sản phẩm mình có quyền bán, ảnh và mô tả đúng sự thật.")
        ok = st.form_submit_button("Gửi đăng ký", type="primary", use_container_width=True)
    if not ok:
        return
    try:
        if pw != pw2:
            raise AuthError("Hai lần nhập mật khẩu không khớp.")
        if not agree:
            raise AuthError("Hãy đánh dấu ô cam kết trước khi gửi.")
        u = register_seller(un, pw, shop)
    except AuthError as e:
        st.error(str(e))
        return
    st.success(f"Đã gửi đăng ký cho “{u['display_name']}”. Quản trị viên sẽ duyệt, sau đó bạn đăng nhập bằng "
               f"tên “{u['username']}”.")


def render_login_page() -> None:
    inject_base_css()
    user = current_user()
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        if user is not None:
            page_header("Tài khoản", "")
            st.success(f"Xin chào {user['display_name']} — {ROLE_VI.get(user['role'], user['role'])}.")
            st.page_link("pages/nguoi_ban.py", label="Mở kênh người bán →")
            if user["role"] == "admin":
                st.page_link("pages/quan_tri.py", label="Mở trang quản trị →")
            return
        page_header("Dành cho người bán", "Người mua tìm kiếm không cần tài khoản.")
        want_signup = st.query_params.get("tab") == "dang-ky"
        t1, t2 = st.tabs(["Đăng nhập", "Đăng ký bán hàng"], default="Đăng ký bán hàng" if want_signup else None)
        with t1:
            if login_form("login_page"):
                st.rerun()
        with t2:
            _register()


render_login_page()
