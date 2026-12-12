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
from app.search_router import (CIR_CATALOG, CIR_UPLOAD, I2I, MODIFY_STREAMS, SIMILAR, T2I, TEXT_NOT_FOUND_MSG, route,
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
    st.session_state["u_seller_hits"] = _seller_hits(service, plan, out, image)


def _seller_hits(service: Any, plan, out, image) -> list:
    """Sản phẩm mới của người bán (kho phủ, app/seller_store.py) đủ gần truy vấn, cho cả năm luồng.
    Không thay đổi danh sách kết quả của kho chính; lỗi ở đây không được làm hỏng trang.
    - Văn bản→Ảnh: đúng loại / màu / giới tính câu nêu (hoặc đủ gần nếu câu không nêu loại).
    - Ảnh→Ảnh, Tìm mẫu tương tự: đủ gần ảnh để vào danh sách ứng viên của kho chính.
    - Hai luồng đổi thuộc tính: giữ loại + giới tính của sản phẩm gốc, đổi sang màu câu yêu cầu; nếu câu không
      đổi màu/loại thì thêm điều kiện đủ gần ảnh gốc."""
    try:
        from app.seller_store import SellerStore, encode_image, encode_text, overlay_matches
        store = SellerStore()
        if store.is_empty():
            return []
        kw: Dict[str, Any] = {}
        if plan.stream == T2I:
            from src.serve.taxonomy import match_query_taxonomy
            parsed = out.parsed or {}
            vec = encode_text(service, plan.text or "", plan.config_id)
            colours = parsed.get("baseColour") or [None]
            kw = dict(target_type=match_query_taxonomy(plan.text or "", parsed).get("articleType"),
                      target_colour=colours[0], target_gender=parsed.get("gender"))
        elif plan.stream == I2I:
            vec = encode_image(service, image)
        else:
            if plan.stream == CIR_UPLOAD:
                vec = encode_image(service, image)
                inf = (out.parsed or {}).get("upload_inference") or {}
                ref = {"articleType": inf.get("type"), "gender": inf.get("gender")}
            else:  # SIMILAR, CIR_CATALOG: vector ảnh đã lưu của sản phẩm gốc
                idx = service.item_id_to_idx.get(str(plan.item_id))
                if idx is None:
                    return []
                vec = service.embeddings[idx]
                ref = service.id_map[idx]
            if plan.stream == SIMILAR:
                kw = dict(target_type=ref.get("articleType"), use_bar=True)
            else:
                parsed = out.parsed or {}
                new_type = (parsed.get("articleType") or [None])[0]
                new_col = (parsed.get("baseColour") or [None])[0]
                kw = dict(target_type=new_type or ref.get("articleType"), target_colour=new_col,
                          target_gender=ref.get("gender") if ref.get("gender") not in (None, "Unisex") else None,
                          use_bar=not (new_type or new_col))
        return overlay_matches(store, vec, out.results, **kw)
    except Exception:  # noqa: BLE001
        logger.exception("Không tìm được trong kho người bán")
        return []


def _open_seller_detail(item_id: str) -> None:
    st.session_state["u_seller_cur"] = item_id
    st.session_state["u_seller_detail_open"] = True


def _render_seller_row(hits: list, nonce: int) -> None:
    if not hits:
        return
    from app.seller_store import format_price
    st.markdown('<div class="u-result-head">Sản phẩm mới từ cửa hàng <span class="app-badge-new">Mới</span></div>',
                unsafe_allow_html=True)
    cols = st.columns(5)
    for c, h in zip(cols, hits[:5]):
        with c:
            st.markdown(image_html(h.get("image_path", ""), h.get("title", "")), unsafe_allow_html=True)
            stock = int(h.get("stock", 0) or 0)
            st.markdown(f'<div class="u-card-name">{html.escape(h.get("title", ""))}</div>'
                        f'<div class="u-price">{format_price(h.get("price"))}</div>'
                        f'<div class="u-brand">{html.escape(h.get("shop_name") or "")}'
                        f'{" · Hết hàng" if stock == 0 else ""}</div>', unsafe_allow_html=True)
            st.button("Xem chi tiết", key=f"u_sd_{nonce}_{h['item_id']}", on_click=_open_seller_detail,
                      args=(h["item_id"],), use_container_width=True)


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
    st.markdown(f'<div class="u-page-title">{html.escape(st.session_state.get("u_head", ""))}</div>',
                unsafe_allow_html=True)
    if out.show_type_tip and not st.session_state.get(f"u_anyway_{nonce}"):
        # câu không nêu loại thời trang và không nêu thương hiệu (vd "tai nghe laptop") -> ẩn lưới, báo không tìm thấy
        st.warning(TEXT_NOT_FOUND_MSG)
        if st.button("Vẫn xem kết quả", key=f"u_anyway_txt_btn_{nonce}"):
            st.session_state[f"u_anyway_{nonce}"] = True
            st.rerun()
        return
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
    render_results_area(out.results, nonce, query_label=st.session_state.get("u_active_text") or "",
                        top_extra=lambda: _render_seller_row(st.session_state.get("u_seller_hits") or [], nonce))
    if out.plan.stream in MODIFY_STREAMS:
        st.markdown(f'<div class="u-note">{MODIFY_NOTE}</div>', unsafe_allow_html=True)


def _go_home() -> None:
    for k in ("u_outcome", "u_active_text", "u_ref_item", "u_query_image", "u_q", "u_seller_hits"):
        st.session_state.pop(k, None)
    clear_image()  # B1: về trang đầu thì bỏ ảnh còn gắn


def _footer() -> None:
    st.markdown(f'<div class="u-footer">{FOOTER_PRIVACY}</div>', unsafe_allow_html=True)
    # đăng nhập / điều hướng theo vai trò nằm ở thanh đầu trang (app/shell.py)


def render_user_page() -> None:
    inject_base_css()
    inject_user_css()
    service = load_service_or_stop(default_gallery(), technical=False)

    on_home = st.session_state.get("u_outcome") is None
    from app.shell import brand_html
    shown_active = st.session_state.get("u_active_text")
    nonce_before = st.session_state.get("u_nonce")
    # hàng đầu kiểu sàn thương mại: logo bên trái, ô tìm kiếm lớn bên phải
    c_logo, c_search = st.columns([1.7, 6], gap="medium", vertical_alignment="top")
    with c_logo:
        st.markdown(f'<div style="padding-top:2px">{brand_html(large=True)}</div>', unsafe_allow_html=True)
    with c_search:
        submitted = render_search_bar(shown_active, on_home=on_home)
        if on_home:
            st.markdown('<div class="u-sub">Gõ món đồ bạn muốn tìm, có dấu hay không dấu đều được, '
                        'hoặc tải ảnh lên.</div>', unsafe_allow_html=True)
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
    if st.session_state.pop("u_seller_detail_open", False):
        from app.components.seller_detail import seller_detail_dialog
        seller_detail_dialog(service)
    elif st.session_state.pop("u_detail_open", False):
        detail_dialog(service, default_gallery())
    elif st.session_state.pop("u_modify_open", False):
        modify_dialog(service, default_gallery(), get_display_meta(default_gallery()))
    _footer()
