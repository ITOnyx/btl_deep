"""Trang người dùng: một thanh tìm kiếm, kết quả dạng lưới, chi tiết sản phẩm. Không có thanh bên, không có chữ kỹ thuật.

Mọi lần tìm đi qua app/search_router.py (đúng config_id mặc định của engine). Log độ trễ: KHÔNG lưu câu tìm,
không lưu ảnh (chỉ luồng, ms, số kết quả, ok/lỗi).
"""
from __future__ import annotations

import html
import itertools
import logging
from typing import Any, Dict, Optional

import streamlit as st

from app.components.errors import show_search_error
from app.components.home import remember, render_home
from app.components.modify_dialog import modify_dialog
from app.components.product_detail import detail_dialog
from app.components.result_grid import display_name, image_html, open_detail, real_brand, render_results_area
from app.components.search_bar import clear_image, current_image, render_search_bar
from app.components.supply_notice import supply_message
from app.search_router import (CIR_CATALOG, CIR_UPLOAD, I2I, MODIFY_STREAMS, SIMILAR, T2I, TYPE_TIP, route,
                                run_search)
from app.display_names import enrich
from app.service_loader import default_gallery, get_display_meta, get_gallery_brands, load_service_or_stop
from app.ui_style import inject_base_css, inject_user_css

logger = logging.getLogger(__name__)
_NONCE = itertools.count(1)

FOOTER_PRIVACY = ("Ứng dụng chỉ lưu thời gian xử lý của mỗi lần tìm để theo dõi tốc độ; "
                  "không lưu câu tìm, không lưu ảnh.")
MODIFY_NOTE = "Kết quả đổi thuộc tính có thể chưa chính xác."
NOT_FASHION_MSG = ("Ảnh này có vẻ không phải sản phẩm thời trang, nên kết quả có thể không liên quan. "
                   "Hãy thử ảnh chụp rõ món đồ (áo, quần, váy, giày, túi, đồng hồ…) hoặc gõ tên món đồ.")


def head_for_text(text: str, understood: Optional[str]) -> str:
    """C7: câu đã hiểu (câu engine đã encode) đứng trước, câu gõ trong ngoặc; chỉ khi hai câu khác nhau."""
    if understood:
        return f"Kết quả cho “{understood}” (bạn gõ: {text})"
    return f"Kết quả cho “{text}”"


def _head_text(plan, request: Dict[str, Any], service: Any, understood: Optional[str] = None) -> str:
    """Dòng tiêu đề kết quả bằng lời của người dùng (không có mã sản phẩm)."""
    if plan.stream == T2I:
        return head_for_text(plan.text, understood)
    if plan.stream == I2I:
        return "Sản phẩm giống ảnh của bạn"
    if plan.stream == CIR_UPLOAD:
        return f"Giống ảnh của bạn, “{plan.text}”"
    meta = service.item_details(plan.item_id) or {}
    enrich([meta], get_display_meta(default_gallery()))
    name = display_name(meta) if meta else "sản phẩm đã chọn"
    if plan.stream == SIMILAR:
        return f"Mẫu tương tự “{name}”"
    return f"“{name}”, {plan.text}"  # CIR_CATALOG


def _do_search(service: Any, request: Dict[str, Any]) -> None:
    gallery = default_gallery()
    image, fid = None, None
    if request.get("use_image"):
        img = current_image()
        image, fid = (img["image"], img.get("fid")) if img else (None, None)
        st.session_state["u_query_image"] = img["bytes"] if img else None
    else:
        st.session_state["u_query_image"] = None
    try:
        plan = route(text=request.get("text"), has_image=image is not None, action=request.get("action"),
                     item_id=request.get("item_id"))
    except Exception as e:  # noqa: BLE001
        show_search_error(e, technical=False)
        return
    if plan is None:
        st.warning("Hãy gõ món đồ bạn muốn tìm, hoặc bấm “📷 Tìm bằng ảnh” để tải ảnh lên.")
        return
    with st.spinner("Đang tìm…"):
        try:
            out = run_search(service, plan, image, gallery=gallery, log_text=False,
                             gallery_brands=get_gallery_brands(gallery))
        except Exception as e:  # noqa: BLE001
            show_search_error(e, technical=False)
            st.session_state["u_outcome"] = None  # không để kết quả của lần tìm trước nằm dưới thông báo lỗi
            return
    dmeta = get_display_meta(gallery)
    enrich(out.results, dmeta)
    # V7: sản phẩm trong kho trùng ảnh tải lên. Ảnh→Ảnh tìm ra nó; CIR Upload (engine đã tự bỏ ảnh gần trùng)
    # dùng lại kết quả của lần tìm Ảnh→Ảnh trước với CÙNG ảnh đó.
    if plan.stream == I2I:
        st.session_state["u_img_match"] = (fid, out.query_match)
    elif plan.stream == CIR_UPLOAD:
        prev = st.session_state.get("u_img_match")
        if prev and fid and prev[0] == fid:
            out.query_match = prev[1]
    if out.query_match:
        enrich([out.query_match], dmeta)
    st.session_state["u_outcome"] = out
    st.session_state["u_head"] = _head_text(plan, request, service, out.understood_text)
    remember(request, st.session_state["u_head"], used_image=plan.needs_image)
    if not plan.needs_image:
        clear_image()  # B1: lần tìm không dùng ảnh (chip, ô danh mục, lịch sử, sản phẩm) thì bỏ ảnh còn gắn
    st.session_state["u_active_text"] = plan.text if plan.stream == T2I else None
    st.session_state["u_nonce"] = next(_NONCE)
    ref = None
    if plan.stream in (SIMILAR, CIR_CATALOG):
        ref = service.item_details(plan.item_id)
        if ref:
            enrich([ref], dmeta)
    st.session_state["u_ref_item"] = ref


def _item_block(item: Dict[str, Any], title: str, note: str, key: str) -> None:
    """Khối một sản phẩm phía trên lưới: ảnh nhỏ, tên, thương hiệu, Xem chi tiết, Xem trên cửa hàng (nếu có URL)."""
    st.markdown(f'<div class="u-result-head">{html.escape(title)}</div>', unsafe_allow_html=True)
    c_img, c_txt = st.container(key=f"u_item_block_{key}").columns([1, 6], vertical_alignment="center")
    name = display_name(item)
    with c_img:
        st.markdown(image_html(item.get("image_path", ""), name), unsafe_allow_html=True)
    with c_txt:
        brand = real_brand(item)
        st.markdown(f"**{html.escape(name)}**" + (f" — {html.escape(brand)}" if brand else ""))
        if note:
            st.markdown(f'<div class="u-note">{html.escape(note)}</div>', unsafe_allow_html=True)
        b1, b2, _ = st.columns([1, 1, 2])
        with b1:
            st.button("Xem chi tiết", key=f"ublk_{key}", on_click=open_detail, args=(str(item.get("item_id")),),
                      use_container_width=True)
        if item.get("shop_url"):
            with b2:
                st.link_button("Xem trên cửa hàng ↗", item["shop_url"], use_container_width=True)


def _render_outcome(service: Any) -> None:
    """C1: [← Trang đầu] -> khối một sản phẩm (nếu có) -> tiêu đề "… · N" -> gợi ý -> bộ lọc -> lưới."""
    out = st.session_state.get("u_outcome")
    if out is None:
        return
    nonce = st.session_state.get("u_nonce", 0)
    st.button("← Trang đầu", key="u_home_btn", type="tertiary", on_click=_go_home)
    if out.query_match:
        _item_block(out.query_match, "Sản phẩm này có trong kho",
                    "Ảnh bạn tải lên trùng với sản phẩm này; danh sách bên dưới là các mẫu khác giống nó.",
                    f"m{nonce}")
    ref = st.session_state.get("u_ref_item")
    if ref and out.plan.stream in (SIMILAR, CIR_CATALOG):
        _item_block(ref, "Sản phẩm bạn chọn", "", f"r{nonce}")
    st.markdown(f'<div class="u-result-head u-main-head">{html.escape(st.session_state.get("u_head", ""))}'
                f' <span class="u-note">· {len(out.results)}</span></div>', unsafe_allow_html=True)
    if out.show_type_tip:
        # B2: chỉ là mẹo, KHÔNG ẩn lưới; không hiện khi câu nêu thương hiệu (search_router.show_type_tip)
        st.markdown(f'<div class="u-tip">{html.escape(TYPE_TIP)}</div>', unsafe_allow_html=True)
    if out.image_not_fashion and not st.session_state.get(f"u_anyway_{nonce}"):
        # ảnh: báo nhầm 0,14% trên ảnh dev (<= 2%) -> ẩn lưới, cho nút "Vẫn xem kết quả"
        st.warning(NOT_FASHION_MSG)
        if st.button("Vẫn xem kết quả", key=f"u_anyway_btn_{nonce}"):
            st.session_state[f"u_anyway_{nonce}"] = True
            st.rerun()
        return
    if out.plan.stream in MODIFY_STREAMS:
        msg = supply_message((out.parsed or {}).get("colour_supply"), out.plan.display_k, out.plan.config_id)
        if msg:
            st.info(msg)
    render_results_area(out.results, nonce)
    if out.plan.stream in MODIFY_STREAMS:
        st.markdown(f'<div class="u-note">{MODIFY_NOTE}</div>', unsafe_allow_html=True)


def _go_home() -> None:
    for k in ("u_outcome", "u_active_text", "u_ref_item", "u_query_image", "u_q"):
        st.session_state.pop(k, None)
    clear_image()  # B1: về trang đầu thì bỏ ảnh còn gắn


def _footer() -> None:
    st.markdown(f'<div class="u-footer">{FOOTER_PRIVACY}</div>', unsafe_allow_html=True)
    if str(st.query_params.get("dev", "")) == "1":
        st.page_link("pages/1_Che_do_ky_thuat.py", label="Chế độ kỹ thuật")


def render_user_page() -> None:
    inject_base_css()
    inject_user_css()
    service = load_service_or_stop(default_gallery(), technical=False)

    on_home = st.session_state.get("u_outcome") is None
    st.markdown('<div class="u-title">Tìm đồ thời trang</div>'
                + ('<div class="u-sub">Gõ món đồ bạn muốn tìm, có dấu hay không dấu đều được, hoặc tải ảnh lên.</div>'
                   if on_home else ""), unsafe_allow_html=True)
    shown_active = st.session_state.get("u_active_text")
    nonce_before = st.session_state.get("u_nonce")
    submitted = render_search_bar(shown_active, on_home=on_home)
    request: Optional[Dict[str, Any]] = st.session_state.pop("u_request", None) or submitted
    if request:
        _do_search(service, request)
        if st.session_state.get("u_nonce") != nonce_before:
            # vẽ lại thanh tìm kiếm theo trạng thái mới (chip "Thử:" ẩn khi có kết quả, nhãn ảnh, chip tô đúng câu);
            # không tìm lại vì u_request đã lấy ra
            st.rerun()
    if st.session_state.get("u_outcome") is None:
        render_home(service, default_gallery())
    else:
        _render_outcome(service)
    if st.session_state.pop("u_detail_open", False):
        detail_dialog(service, default_gallery())
    elif st.session_state.pop("u_modify_open", False):
        modify_dialog(service, default_gallery(), get_display_meta(default_gallery()))
    _footer()
