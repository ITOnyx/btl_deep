"""Hộp chi tiết cho sản phẩm của người bán (kho phủ): ảnh, giá, tồn kho, mô tả, thuộc tính, cửa hàng,
sản phẩm tương tự trong hệ thống và sản phẩm khác của cùng cửa hàng."""
from __future__ import annotations

import html
from typing import Any

import streamlit as st

from app.components.result_grid import image_html, open_detail
from app.i18n_vi import translate_article_type, translate_color, translate_gender
from app.seller_store import SellerStore, format_price


def _pick_seller(item_id: str) -> None:
    st.session_state["u_seller_cur"] = item_id
    st.session_state["u_seller_detail_open"] = True


@st.dialog("Chi tiết sản phẩm", width="large")
def seller_detail_dialog(service: Any) -> None:
    store = SellerStore()
    it = store.get(st.session_state.get("u_seller_cur") or "")
    if it is None or it.get("status") != "active":
        st.warning("Sản phẩm này không còn được bán.")
        return
    c_img, c_info = st.columns([2, 3], gap="large")
    with c_img:
        st.image(str(store.image_path(it)), use_container_width=True)
    with c_info:
        stock = int(it.get("stock", 0) or 0)
        st.markdown(f"### {html.escape(it['title'])}")
        st.markdown(f"<div style='font-size:22px;font-weight:700'>{format_price(it.get('price'))}</div>",
                    unsafe_allow_html=True)
        st.markdown(("**Hết hàng**" if stock == 0 else f"Còn **{stock}** sản phẩm")
                    + f" · Cửa hàng **{html.escape(it.get('shop_name') or it['owner'])}**")
        rows = [("Loại", translate_article_type(it.get("articleType"))), ("Dành cho", translate_gender(it.get("gender"))),
                ("Màu", translate_color(it.get("baseColour")))]
        st.markdown("<br>".join(f"{k}: {html.escape(v)}" for k, v in rows if v), unsafe_allow_html=True)
        if it.get("description"):
            st.markdown("**Mô tả**")
            st.write(it["description"])
    vec = store.embedding_of(it["item_id"])
    if vec is not None:
        st.markdown("**Sản phẩm tương tự**")
        _, idx = service.hnsw.search(vec[None, :].astype("float32"), top_k=6)
        for c, i in zip(st.columns(6), idx[0]):
            if i < 0:
                continue
            iid = str(service.id_map[int(i)]["item_id"])
            meta = service.item_details(iid) or {}
            with c:
                st.markdown(image_html(meta.get("image_path", ""), iid), unsafe_allow_html=True)
                if st.button("Xem", key=f"sd_sim_{iid}", use_container_width=True):
                    open_detail(iid)
                    st.rerun()  # chạy lại cả trang để đóng hộp này và mở hộp chi tiết của kho chính
    others = [o for o in store.items(owner=it["owner"]) if o["item_id"] != it["item_id"]][:6]
    if others:
        st.markdown(f"**Sản phẩm khác của {html.escape(it.get('shop_name') or it['owner'])}**")
        for c, o in zip(st.columns(6), others):
            with c:
                st.markdown(image_html(str(store.image_path(o)), o["title"]), unsafe_allow_html=True)
                st.caption(format_price(o.get("price")))
                if st.button("Xem", key=f"sd_shop_{o['item_id']}", use_container_width=True):
                    _pick_seller(o["item_id"])
                    st.rerun()
