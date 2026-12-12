"""Khung giao diện chung cho mọi trang: thanh đầu trang (tên hệ thống, điều hướng theo vai trò, tài khoản),
tiêu đề trang và hàng thẻ số liệu. Màu lấy từ app/ui_style.py để khớp chủ đề sáng hiện có."""
from __future__ import annotations

import html
from typing import Iterable, Optional, Tuple

import streamlit as st

from app.auth import ROLE_VI, current_user, logout
from app.ui_style import ACCENT, BG_SOFT, BORDER, TEXT, TEXT_MUTED

BRAND = "Tìm đồ thời trang"
BRAND_SUB = "Tra cứu sản phẩm bằng chữ và ảnh"

_SHELL_CSS = f"""
<style>
[data-testid="stMainBlockContainer"] {{ padding-top: 0.6rem; }}
.st-key-app_navbar {{
    border-bottom: 1px solid {BORDER}; padding: 6px 0 10px 0; margin-bottom: 14px;
}}
.app-brand {{ display: flex; align-items: center; gap: 10px; }}
.app-logo {{
    width: 34px; height: 34px; border-radius: 9px; background: {ACCENT}; color: #fff; font-weight: 700;
    display: flex; align-items: center; justify-content: center; font-size: 17px;
}}
.app-brand-name {{ font-weight: 700; font-size: 17px; color: {TEXT}; line-height: 1.1; }}
.app-brand-sub {{ font-size: 12px; color: {TEXT_MUTED}; }}
.st-key-app_navbar [data-testid="stPageLink"] a {{
    border-radius: 8px; padding: 4px 10px; justify-content: center;
}}
.st-key-app_navbar [data-testid="stPageLink"] a:hover {{ background: {BG_SOFT}; }}
.app-user {{ text-align: right; font-size: 13px; color: {TEXT_MUTED}; line-height: 1.2; }}
.app-user b {{ color: {TEXT}; font-size: 14px; }}
.app-role {{
    display: inline-block; margin-top: 2px; padding: 0 8px; border-radius: 10px; font-size: 12px;
    background: #E7F0FD; color: {ACCENT}; font-weight: 600;
}}
.app-page-title {{ font-size: 26px; font-weight: 700; color: {TEXT}; margin: 2px 0 0 0; }}
.app-page-sub {{ font-size: 14px; color: {TEXT_MUTED}; margin-bottom: 14px; }}
.app-stat {{
    border: 1px solid {BORDER}; border-radius: 10px; padding: 12px 14px; background: #fff; height: 100%;
}}
.app-stat-label {{ font-size: 13px; color: {TEXT_MUTED}; }}
.app-stat-value {{ font-size: 24px; font-weight: 700; color: {TEXT}; margin-top: 2px; }}
.st-key-app_topbar {{
    background: {BG_SOFT}; border-bottom: 1px solid {BORDER}; margin: 0 0 10px 0; border-radius: 0 0 8px 8px;
    padding: 2px 10px; min-height: 34px;
}}
.st-key-app_topbar [data-testid="stPageLink"] a {{ padding: 2px 8px; min-height: 0; }}
.st-key-app_topbar [data-testid="stPageLink"] p {{ font-size: 13px; color: {TEXT_MUTED}; text-transform: uppercase;
    letter-spacing: .02em; }}
.st-key-app_topbar [data-testid="stPageLink"] a:hover p {{ color: {ACCENT}; }}
.st-key-app_topbar button {{ min-height: 0; padding: 2px 8px; }}
.st-key-app_topbar button p {{ font-size: 13px; text-transform: uppercase; }}
.app-hello {{ font-size: 13px; color: {TEXT}; padding: 0 6px; white-space: nowrap; }}
.app-brand-lg .app-logo {{ width: 46px; height: 46px; font-size: 24px; border-radius: 12px; }}
.app-brand-lg .app-brand-name {{ font-size: 21px; }}
.app-badge-new {{
    display: inline-block; padding: 0 8px; border-radius: 10px; font-size: 12px; font-weight: 600;
    background: #FFF1D6; color: #8A5300;
}}
</style>
"""

HOME_PAGE: Optional[object] = None  # st.Page của trang tìm kiếm, main.py gán mỗi lần chạy

NAV = (  # (trang, nhãn, vai trò được thấy; None = mọi người)
    ("main_user", "Tìm kiếm", None),
    ("pages/nguoi_ban.py", "Người bán", ("seller", "admin")),
    ("pages/quan_tri.py", "Quản trị", ("admin",)),
    ("pages/1_Che_do_ky_thuat.py", "Kỹ thuật", ("admin",)),
)


def brand_html(large: bool = False) -> str:
    return (f'<div class="app-brand{" app-brand-lg" if large else ""}"><div class="app-logo">T</div><div>'
            f'<div class="app-brand-name">{BRAND}</div><div class="app-brand-sub">{BRAND_SUB}</div></div></div>')


def topbar() -> None:
    """Dải tiện ích mảnh trên cùng (kiểu sàn thương mại): lối vào cho người bán / quản trị và tài khoản."""
    user = current_user()
    role = user.get("role") if user else None
    with st.container(key="app_topbar", horizontal=True, horizontal_alignment="right",
                      vertical_alignment="center", gap="small"):
        if user:
            for p, label, roles in NAV[1:]:
                if role in roles:
                    st.page_link(p, label="Kênh người bán" if p == "pages/nguoi_ban.py" else label)
            st.markdown(f'<span class="app-hello">Xin chào, <b>{html.escape(user["display_name"])}</b> · '
                        f'{ROLE_VI.get(role, role)}</span>', unsafe_allow_html=True)
            st.button("Đăng xuất", on_click=logout, key="shell_logout", type="tertiary")
        else:
            st.page_link("pages/dang_nhap.py", label="Kênh người bán")
            st.page_link("pages/dang_nhap.py", label="Đăng nhập")
            st.page_link("pages/dang_nhap.py", label="Đăng ký bán hàng", query_params={"tab": "dang-ky"})


def navbar(on_search_page: bool = False) -> None:
    """Đầu trang, vẽ một lần ở main.py: dải tiện ích + (trừ trang tìm kiếm) hàng tên hệ thống và điều hướng.
    Trang tìm kiếm tự vẽ hàng logo + ô tìm kiếm lớn (app/user_app.py)."""
    st.markdown(_SHELL_CSS, unsafe_allow_html=True)
    topbar()
    if on_search_page:
        return
    user = current_user()
    role = user.get("role") if user else None
    links = [(p, label) for p, label, roles in NAV if roles is None or role in roles]
    with st.container(key="app_navbar"):
        cols = st.columns([3.2] + [1] * len(links) + [1.4], vertical_alignment="center")
        cols[0].markdown(brand_html(), unsafe_allow_html=True)
        for c, (p, label) in zip(cols[1:-1], links):
            target = HOME_PAGE if p == "main_user" else p
            if target is not None:
                c.page_link(target, label=label)


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="app-page-title">{html.escape(title)}</div>'
                + (f'<div class="app-page-sub">{html.escape(subtitle)}</div>' if subtitle else ""),
                unsafe_allow_html=True)


def stat_row(stats: Iterable[Tuple[str, str]]) -> None:
    stats = list(stats)
    for c, (label, value) in zip(st.columns(len(stats)), stats):
        c.markdown(f'<div class="app-stat"><div class="app-stat-label">{html.escape(label)}</div>'
                   f'<div class="app-stat-value">{html.escape(value)}</div></div>', unsafe_allow_html=True)
