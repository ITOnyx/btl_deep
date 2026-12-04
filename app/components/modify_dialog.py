"""Hộp thoại "Mẫu này nhưng…" (V3): đổi màu / giới tính của một sản phẩm đang xem, mã lấy tự động từ thẻ.

Gọi search_cir_catalog với DEFAULT_CIR_CONFIG (cir_v1_08). Với họ cấu hình này câu chỉnh sửa CHỈ đi qua parser v3
(không qua text encoder), nên chỉ màu, giới tính, loại sản phẩm, phủ định có tác dụng; không có nút "tay ngắn/dài".
Nút nhanh chỉ gồm:
- màu mà parser hiểu đúng khi viết "nhưng màu <tên tiếng Việt>" (kiểm khứ hồi khi chạy) VÀ kho có hàng cho đúng
  loại + giới của sản phẩm (đếm từ id_map như _colour_supply của engine);
- giới tính khác giới gốc mà kho có hàng cùng loại.

Hành vi (C4, đợt 03c; ghi ở 03b_thiet_ke_giao_dien.md mục 3.6): bấm nút màu / giới tính = CHỌN (nút được tô, bấm lại
để bỏ; mỗi nhóm chọn tối đa một), có thể gõ thêm, rồi bấm Tìm. Hủy đóng hộp, không tìm.
Câu gửi engine = các phần đã chọn nối bằng ", " (vd. "nhưng màu đen, nhưng cho nữ"; parser v3 hiểu cả hai).
"""
from __future__ import annotations

import html
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

from app.components.result_grid import display_name, image_html, open_modify  # noqa: F401
from app.display_names import enrich
from app.i18n_vi import translate_color, translate_gender
from src.serve.taxonomy import get_taxonomy

MAX_COLOUR_BUTTONS = 8
GENDER_SWAP = {"Men": ["Women"], "Women": ["Men"], "Boys": ["Girls"], "Girls": ["Boys"], "Unisex": ["Men", "Women"]}
HINT = "Hiện hệ thống hiểu: màu, giới tính, loại sản phẩm."
EMPTY_WARNING = "Hãy chọn một màu / giới tính ở trên hoặc gõ điều bạn muốn đổi, ví dụ: nhưng màu đỏ."


def compose_modify_text(*parts: Optional[str]) -> str:
    """Nối các phần đã chọn/gõ thành câu chỉnh sửa; bỏ phần rỗng. Hàm thuần, có test."""
    return ", ".join(" ".join(str(p).split()) for p in parts if p and str(p).strip())


def colour_phrase_vi(colour: str) -> str:
    vi = translate_color(colour).lower()
    return vi[4:] if vi.startswith("màu ") else vi


@st.cache_resource(show_spinner=False)
def parser_safe_colours() -> frozenset:
    """Màu (nhãn tiếng Anh của kho) mà parser v3 hiểu lại đúng từ câu "nhưng màu <tiếng Việt>"."""
    from app.i18n_vi import COLOR_VI
    from src.serve.parser_v3 import VietnameseQueryParserV3

    p = VietnameseQueryParserV3()
    ok = set()
    for c in COLOR_VI:
        got = (p.parse(f"nhưng màu {colour_phrase_vi(c)}").get("baseColour") or [None])[0]
        if got == c:
            ok.add(c)
    return frozenset(ok)


@st.cache_resource(show_spinner=False)
def supply_counter(gallery: str, _id_map: Any) -> Counter:
    """(loại theo taxonomy, giới, màu) -> số sản phẩm trong kho. _id_map không băm (đối số bắt đầu bằng _)."""
    return Counter((get_taxonomy(m)[2], m.get("gender"), m.get("baseColour")) for m in _id_map)


def quick_options(meta: Dict[str, Any], counts: Counter, safe: frozenset) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """(nút màu, nút giới tính) dạng (nhãn, câu chỉnh sửa). Hàm thuần, có test."""
    t = get_taxonomy(meta)[2]
    g = meta.get("gender")
    own = meta.get("baseColour")
    genders_ok = {g, "Unisex"} if g and g != "Unisex" else None
    per_colour: Counter = Counter()
    for (tt, gg, cc), n in counts.items():
        if tt == t and cc and cc != own and cc in safe and (genders_ok is None or gg in genders_ok):
            per_colour[cc] += n
    colours = [(colour_phrase_vi(c).capitalize(), f"nhưng màu {colour_phrase_vi(c)}")
               for c, _ in sorted(per_colour.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_COLOUR_BUTTONS]]
    genders = []
    for ng in GENDER_SWAP.get(g or "", []):
        if sum(n for (tt, gg, _), n in counts.items() if tt == t and gg == ng):
            vi = translate_gender(ng).lower()
            genders.append((f"Cho {vi}", f"nhưng cho {vi}"))
    return colours, genders


def _forget_choices(item_id: str) -> None:
    """Mở lại hộp cho cùng sản phẩm thì bắt đầu từ trạng thái chưa chọn."""
    for k in [k for k in st.session_state if str(k).startswith(("umq_c_", "umq_g_", "umq_free_")) and str(k).endswith(f"_{item_id}")]:
        del st.session_state[k]


def _submit(item_id: str, text: str) -> None:
    _forget_choices(item_id)
    st.session_state["u_request"] = {"action": "modify", "item_id": str(item_id), "text": text}
    st.session_state["u_modify_open"] = False
    st.rerun()  # chạy lại cả trang: trang chính chạy tìm kiếm, hộp thoại đóng


def _cancel(item_id: str) -> None:
    _forget_choices(item_id)
    st.session_state["u_modify_open"] = False
    st.rerun()  # hộp thoại chỉ mở lại khi u_modify_open được đặt


@st.dialog("Mẫu này nhưng…")
def modify_dialog(service: Any, gallery: Optional[str], dmeta: Dict[str, Any]) -> None:
    item_id = st.session_state.get("u_modify_item")
    meta = service.item_details(item_id) if item_id else None
    if meta is None:
        st.warning("Không tìm thấy sản phẩm này trong kho.")
        return
    enrich([meta], dmeta)
    name = display_name(meta)
    c_img, c_txt = st.columns([1, 3], vertical_alignment="center")
    with c_img, st.container(key="umq_head"):  # khóa umq_: CSS điện thoại giữ hàng này 2 cột (ảnh nhỏ bên trái)
        st.markdown(image_html(meta.get("image_path", ""), name), unsafe_allow_html=True)
    with c_txt:
        st.markdown(f"**{html.escape(name)}**")
        st.markdown("Bạn muốn đổi gì?")
    colours, genders = quick_options(meta, supply_counter(gallery or "", service.id_map), parser_safe_colours())
    picked_colour = picked_gender = None
    if colours:
        col_map = dict(colours)
        c = st.pills("Màu khác", options=list(col_map), selection_mode="single", key=f"umq_c_{item_id}")
        picked_colour = col_map.get(c) if c else None
    if genders:
        gen_map = dict(genders)
        g = st.pills("Giới tính", options=list(gen_map), selection_mode="single", key=f"umq_g_{item_id}")
        picked_gender = gen_map.get(g) if g else None
    free = st.text_input("Hoặc gõ thêm điều muốn đổi", placeholder="ví dụ: nhưng màu be, không phải màu đen",
                         max_chars=200, key=f"umq_free_{item_id}")
    st.markdown(f'<div class="u-note">Bấm để chọn (bấm lại để bỏ), rồi bấm Tìm. {HINT}</div>', unsafe_allow_html=True)
    with st.container(key="umq_actions", horizontal=True, horizontal_alignment="right", gap="small"):
        if st.button("Hủy", key=f"umq_cancel_{item_id}", width=110):
            _cancel(item_id)
        if st.button("Tìm", key=f"umq_go_{item_id}", type="primary", width=110):
            text = compose_modify_text(picked_colour, picked_gender, free)
            if text:
                _submit(item_id, text)
            else:
                st.warning(EMPTY_WARNING)
