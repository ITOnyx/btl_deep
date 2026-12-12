"""Kênh người bán (/nguoi-ban): đăng sản phẩm mới (kiểm tra trùng, gắn thuộc tính tự động từ ảnh và từ mô tả),
quản lý sản phẩm (giá, tồn kho, sửa, gỡ), xem sản phẩm tương tự, đổi mật khẩu.
Sản phẩm lưu vào kho phủ app/seller_store.py, không ghi vào chỉ mục dùng để đánh giá."""
from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from app.auth import account_tab, require_role
from app.components.result_grid import image_html
from app.i18n_vi import ARTICLE_VI, COLOR_VI, GENDER_VI, translate_article_type, translate_color, translate_gender
from app.seller_store import (SellerStore, attributes_from_text, encode_image, find_duplicates, format_price,
                              image_bytes_to_pil, suggest_attributes)
from app.service_loader import default_gallery, load_service_or_stop
from app.shell import page_header, stat_row
from app.ui_style import inject_base_css

TYPES = sorted(ARTICLE_VI, key=lambda k: ARTICLE_VI[k])
GENDERS = list(GENDER_VI)
COLOURS = sorted(COLOR_VI, key=lambda k: COLOR_VI[k])
SRC_VI = {"text": "từ mô tả", "image": "từ ảnh"}


def _select(label: str, options, fmt, value, key: str):
    idx = options.index(value) if value in options else 0
    return st.selectbox(label, options, index=idx, format_func=fmt, key=key)


def _merged_attrs(img_sugg: dict, txt_sugg: dict) -> dict:
    """Mô tả người bán viết thắng gợi ý từ ảnh ở trường nào mô tả có nêu."""
    out = {}
    for k in ("type", "gender", "colour"):
        if txt_sugg.get(k):
            out[k], out[k + "_src"] = txt_sugg[k], "text"
        elif img_sugg.get(k):
            out[k], out[k + "_src"] = img_sugg[k], "image"
        else:
            out[k], out[k + "_src"] = None, None
    return out


def _add_tab(service, store: SellerStore, user) -> None:
    up = st.file_uploader("1. Ảnh sản phẩm (JPG/PNG)", type=["jpg", "jpeg", "png", "webp"], key="sb_upload")
    if up is None:
        st.caption("Tải ảnh lên: hệ thống kiểm tra trùng với sản phẩm đã có và gợi ý loại, giới tính, màu.")
        return
    data = up.getvalue()
    fid = f"{up.name}:{len(data)}"
    if st.session_state.get("sb_fid") != fid:
        try:
            img = image_bytes_to_pil(data)
        except Exception as e:  # noqa: BLE001
            st.error(f"Ảnh không hợp lệ: {e}")
            return
        with st.spinner("Đang phân tích ảnh…"):
            vec = encode_image(service, img)
            st.session_state.update(sb_fid=fid, sb_vec=vec, sb_sugg=suggest_attributes(service, vec),
                                    sb_dups=find_duplicates(service, store, vec), sb_confirm=False,
                                    sb_txt={}, sb_ver=st.session_state.get("sb_ver", 0) + 1)
    vec, sugg, dups = st.session_state["sb_vec"], st.session_state["sb_sugg"], st.session_state["sb_dups"]
    ver = st.session_state["sb_ver"]
    c_img, c_form = st.columns([1, 2], gap="large")
    with c_img:
        st.image(data, use_container_width=True)
        if sugg.get("domain") is None:
            st.info("Ảnh không giống sản phẩm thời trang nào trong kho; hãy tự chọn thuộc tính.")
    with c_form:
        if dups:
            st.warning(f"Có {len(dups)} sản phẩm rất giống ảnh này đã có trong hệ thống:")
            for c, d in zip(st.columns(len(dups)), dups):
                with c:
                    st.markdown(image_html(d.get("image_path", ""), str(d.get("item_id"))), unsafe_allow_html=True)
                    st.caption(f"{d['where']} · giống {d['cosine_score']:.0%}")
            st.checkbox("Tôi xác nhận đây là sản phẩm khác, vẫn đăng", key="sb_confirm")
        title = st.text_input("2. Tên sản phẩm", max_chars=120, key=f"sb_title_{ver}",
                              placeholder="VD: Áo thun cotton nam cổ tròn màu trắng")
        desc = st.text_area("Mô tả", max_chars=1000, key=f"sb_desc_{ver}", height=90,
                            placeholder="Chất liệu, kiểu dáng, màu sắc, đối tượng…")
        if st.button("Gắn thuộc tính từ tên và mô tả", key=f"sb_parse_{ver}"):
            st.session_state["sb_txt"] = attributes_from_text(service.parser_v3, f"{title}. {desc}")
            st.session_state["sb_ver"] = ver + 1
            st.session_state[f"sb_title_{ver + 1}"], st.session_state[f"sb_desc_{ver + 1}"] = title, desc
            st.rerun()
        attrs = _merged_attrs(sugg, st.session_state.get("sb_txt") or {})
        srcs = ", ".join(f"{lbl} {SRC_VI[attrs[k + '_src']]}" for k, lbl in
                         (("type", "loại"), ("gender", "giới tính"), ("colour", "màu")) if attrs[k + "_src"])
        if srcs:
            st.caption(f"Đã điền sẵn: {srcs}. Sửa lại nếu chưa đúng.")
        with st.form(f"sb_add_form_{ver}"):
            st.markdown("**3. Thuộc tính, giá và tồn kho**")
            c1, c2, c3 = st.columns(3)
            with c1:
                a_type = _select("Loại sản phẩm", TYPES, translate_article_type, attrs["type"], f"sb_type_{ver}")
            with c2:
                gender = _select("Giới tính", GENDERS, translate_gender, attrs["gender"], f"sb_gender_{ver}")
            with c3:
                colour = _select("Màu", COLOURS, translate_color, attrs["colour"], f"sb_colour_{ver}")
            p1, p2 = st.columns(2)
            price = p1.number_input("Giá bán (đồng)", min_value=0, max_value=1_000_000_000, step=1000, value=0)
            stock = p2.number_input("Tồn kho", min_value=0, max_value=1_000_000, step=1, value=1)
            ok = st.form_submit_button("Đăng sản phẩm", type="primary", use_container_width=True)
        if ok:
            if dups and not st.session_state.get("sb_confirm"):
                st.error("Ảnh trùng với sản phẩm đã có: hãy xác nhận ở ô phía trên trước khi đăng.")
                return
            try:
                item = store.add_item(user["username"], data, title, a_type, gender, colour, vec,
                                      ext=Path(up.name).suffix, price=price, stock=stock, description=desc,
                                      shop_name=user["display_name"])
            except ValueError as e:
                st.error(str(e))
                return
            st.session_state.pop("sb_fid", None)
            st.success(f"Đã đăng “{item['title']}” (mã {item['item_id']}). Người mua sẽ thấy sản phẩm khi tìm.")


def _similar(service, store: SellerStore, item_id: str) -> None:
    vec = store.embedding_of(item_id)
    if vec is None:
        return
    res, idx = service.hnsw.search(vec[None, :].astype("float32"), top_k=10)
    cols = st.columns(5)
    for n, (i, s) in enumerate(zip(idx[0], res[0])):
        if i < 0:
            continue
        meta = service.item_details(str(service.id_map[int(i)]["item_id"])) or {}
        with cols[n % 5]:
            st.markdown(image_html(meta.get("image_path", ""), str(meta.get("item_id"))), unsafe_allow_html=True)
            st.caption(f"{translate_article_type(meta.get('articleType'))} · giống {float(s):.0%}")


def _edit_form(store: SellerStore, it: dict) -> None:
    iid = it["item_id"]
    with st.form(f"sb_ef_{iid}"):
        t = st.text_input("Tên", value=it["title"], max_chars=120)
        d = st.text_area("Mô tả", value=it.get("description", ""), max_chars=1000, height=80)
        c1, c2, c3 = st.columns(3)
        with c1:
            a = _select("Loại", TYPES, translate_article_type, it["articleType"], f"sb_et_{iid}")
        with c2:
            g = _select("Giới tính", GENDERS, translate_gender, it["gender"], f"sb_eg_{iid}")
        with c3:
            c = _select("Màu", COLOURS, translate_color, it["baseColour"], f"sb_ec_{iid}")
        p1, p2 = st.columns(2)
        pr = p1.number_input("Giá bán (đồng)", min_value=0, max_value=1_000_000_000, step=1000,
                             value=int(it.get("price", 0)))
        sk = p2.number_input("Tồn kho", min_value=0, max_value=1_000_000, step=1, value=int(it.get("stock", 0)))
        if st.form_submit_button("Lưu thay đổi", type="primary"):
            try:
                store.update_item(iid, title=t, description=d, articleType=a, gender=g, baseColour=c,
                                  price=pr, stock=sk)
                st.rerun()
            except ValueError as e:
                st.error(str(e))


def _list_tab(service, store: SellerStore, user) -> None:
    owner = None if user["role"] == "admin" else user["username"]
    items = store.items(owner=owner)
    if not items:
        st.info("Chưa có sản phẩm nào. Đăng sản phẩm đầu tiên ở tab “Đăng sản phẩm mới”.")
        return
    q = st.text_input("Tìm trong sản phẩm của tôi", placeholder="Tên hoặc mã sản phẩm", key="sb_list_q")
    if q:
        items = [it for it in items if q.lower() in it["title"].lower() or q.lower() in it["item_id"].lower()]
    for it in sorted(items, key=lambda r: r["created_at"], reverse=True):
        iid = it["item_id"]
        with st.container(border=True):
            c1, c2 = st.columns([1, 5])
            with c1:
                st.markdown(image_html(str(store.image_path(it)), it["title"]), unsafe_allow_html=True)
            with c2:
                stock = int(it.get("stock", 0))
                badge = "Hết hàng" if stock == 0 else f"Còn {stock}"
                st.markdown(f"**{html.escape(it['title'])}** · `{iid}`"
                            + (f" · {html.escape(it.get('shop_name') or it['owner'])}" if owner is None else ""))
                st.caption(f"{format_price(it.get('price'))} · {badge} · {translate_article_type(it['articleType'])}"
                           f" · {translate_gender(it['gender'])} · {translate_color(it['baseColour'])}"
                           f" · đăng {it['created_at'].replace('T', ' ')}")
                b1, b2, b3, _ = st.columns([1, 1.4, 1, 2])
                b1.toggle("Sửa", key=f"sb_edit_{iid}")
                if b2.button("Sản phẩm tương tự", key=f"sb_sim_{iid}"):
                    st.session_state["sb_sim"] = None if st.session_state.get("sb_sim") == iid else iid
                if b3.button("Gỡ", key=f"sb_rm_{iid}"):
                    store.remove_item(iid)
                    st.rerun()
            if st.session_state.get(f"sb_edit_{iid}"):
                _edit_form(store, it)
            if st.session_state.get("sb_sim") == iid:
                st.markdown("Sản phẩm giống nhất trong hệ thống (gợi ý cho trang sản phẩm):")
                _similar(service, store, iid)


def render_seller_page() -> None:
    inject_base_css()
    user = require_role("seller", "admin")
    page_header("Kênh người bán", "Đăng sản phẩm mới, quản lý gian hàng và xem sản phẩm tương tự trong hệ thống.")
    service = load_service_or_stop(default_gallery(), technical=False)
    store = SellerStore()
    owner = None if user["role"] == "admin" else user["username"]
    mine = store.items(owner=owner)
    removed = [it for it in store.items(owner=owner, include_removed=True) if it["status"] == "removed"]
    stat_row([("Sản phẩm đang bán", str(len(mine))),
              ("Hết hàng", str(sum(1 for it in mine if int(it.get("stock", 0)) == 0))),
              ("Đã gỡ", str(len(removed))),
              ("Sản phẩm trong hệ thống", f"{len(service.id_map) + len(store.items()):,}".replace(",", "."))])
    st.write("")
    t1, t2, t3 = st.tabs(["Đăng sản phẩm mới", "Sản phẩm của tôi" if owner else "Tất cả sản phẩm", "Tài khoản"])
    with t1:
        _add_tab(service, store, user)
    with t2:
        _list_tab(service, store, user)
    with t3:
        account_tab(user)


render_seller_page()
