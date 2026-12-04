"""Hộp thoại chi tiết sản phẩm của trang người dùng: ảnh lớn, tên, thương hiệu, loại/màu/giới tính
(chỉ trường có giá trị — không có "Không xác định", không mã nội bộ) và 10 sản phẩm tương tự.

"Sản phẩm tương tự" dùng search_similar_by_item (model_only, như Pha 3), bỏ chính nó.
Bấm một sản phẩm tương tự -> chuyển hộp thoại sang sản phẩm đó (chỉ chạy lại hộp thoại, không chạy lại trang).
"""
from __future__ import annotations

import html
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

from app.components.errors import show_search_error
from app.components.result_grid import display_name, real_brand, render_grid
from app.display_names import enrich
from app.i18n_vi import translate_article_type, translate_color, translate_gender
from app.query_log import log_query
from app.search_router import SIMILAR

N_SIMILAR = 10
_MISSING = ("", "N/A", "None", "nan")


def detail_rows(meta: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Các dòng thông tin hiển thị; trường thiếu thì bỏ hẳn dòng (hàm thuần, có test)."""
    rows: List[Tuple[str, str]] = []
    for field, label, fmt in (("articleType", "Loại", translate_article_type),
                              ("baseColour", "Màu", lambda v: translate_color(v).capitalize()),
                              ("gender", "Giới tính", lambda v: translate_gender(v).capitalize())):
        v = str(meta.get(field) or "").strip()
        if v and v not in _MISSING:
            rows.append((label, fmt(v)))
    return rows


def _switch_to(item_id: str) -> None:
    st.session_state["u_detail_cur"] = str(item_id)


def _go_similar(item_id: str) -> None:
    st.session_state["u_request"] = {"action": "similar", "item_id": str(item_id)}
    st.session_state["u_detail_open"] = False


def _similar(service: Any, item_id: str, gallery: Optional[str]) -> Tuple[List[Dict[str, Any]], float]:
    cache = st.session_state.setdefault("u_detail_sims", {})
    if item_id not in cache:
        try:
            sims, ms = service.search_similar_by_item(item_id, top_k=N_SIMILAR)
        except Exception as e:
            log_query(SIMILAR, None, config_id="model_only", gallery=gallery, top_k=N_SIMILAR, ok=False,
                      error=type(e).__name__, entry="router", log_text=False)
            raise
        log_query(SIMILAR, ms, config_id="model_only", gallery=gallery, top_k=N_SIMILAR, n_results=len(sims),
                  entry="router", log_text=False)
        cache[item_id] = (sims, ms)
    return cache[item_id]


@st.dialog("Chi tiết sản phẩm", width="large")
def detail_dialog(service: Any, gallery: Optional[str] = None) -> None:
    item_id = st.session_state.get("u_detail_cur")
    meta = service.item_details(item_id) if item_id else None
    if meta is None:
        st.warning("Không tìm thấy sản phẩm này trong kho.")
        return
    from app.service_loader import get_display_meta  # tránh import vòng
    dmeta = get_display_meta(gallery) if gallery else {}
    enrich([meta], dmeta)
    name = display_name(meta)
    c_img, c_info = st.columns([2, 3])
    with c_img:
        try:
            st.image(meta.get("image_path"), use_container_width=True)
        except Exception:  # noqa: BLE001
            st.caption("Không có ảnh")
    with c_info:
        st.markdown(f"### {html.escape(name)}")
        brand = real_brand(meta)
        if brand:
            st.markdown(f'<div class="u-brand" style="font-size:16px">{html.escape(brand)}</div>', unsafe_allow_html=True)
        if meta.get("full_name_vi"):
            st.markdown(f'<div class="u-note">Tên trên cửa hàng: {html.escape(meta["full_name_vi"])}</div>',
                        unsafe_allow_html=True)
        rows = "".join(f'<div>{html.escape(label)}: <b>{html.escape(value)}</b></div>' for label, value in detail_rows(meta))
        if rows:
            st.markdown(f'<div class="u-detail-rows">{rows}</div>', unsafe_allow_html=True)
        if meta.get("desc_vi"):
            st.markdown(f"Mô tả: {html.escape(meta['desc_vi'])}")
        if meta.get("shop_url"):
            st.link_button("Xem trên cửa hàng ↗", meta["shop_url"])
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Tìm mẫu tương tự", key=f"ud_sim_{item_id}", type="primary", use_container_width=True):
                _go_similar(item_id)
                st.rerun()  # chạy lại cả trang (không chỉ hộp thoại) để trang chính chạy tìm kiếm và đóng hộp thoại
        with c2:
            if st.button("Mẫu này nhưng…", key=f"ud_mod_{item_id}", use_container_width=True):
                st.session_state["u_modify_item"] = str(item_id)
                st.session_state["u_modify_open"] = True
                st.rerun()  # Streamlit chỉ mở được một hộp thoại: đóng chi tiết, mở hộp đổi thuộc tính
    st.markdown("#### Sản phẩm tương tự")
    try:
        sims, _ = _similar(service, item_id, gallery)
    except Exception as e:  # noqa: BLE001
        show_search_error(e, technical=False)
        return
    if not sims:
        st.caption("Chưa có sản phẩm tương tự.")
        return
    enrich(sims, dmeta)
    render_grid(sims, key=f"ud_{item_id}", num_cols=5, on_open=_switch_to)
