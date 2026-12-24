"""Trang quản trị (/quan-tri): tổng quan, log truy vấn, tài khoản, kho sản phẩm người bán.
Chế độ kỹ thuật (4 luồng, Hash Guard, cấu hình) ở /ky-thuat, cũng chỉ dành cho quản trị."""
from __future__ import annotations

import collections
import datetime as dt

import streamlit as st

from app.auth import (ROLE_VI, AuthError, account_tab, approve_user, create_user, delete_user, list_users,
                      require_role, set_password)
from app.query_log import default_log_path, read_log, summarize
from app.seller_store import SellerStore
from app.shell import page_header, stat_row
from app.ui_style import inject_base_css

STREAM_VI = {"text_to_image": "Văn bản → Ảnh", "image_to_image": "Ảnh → Ảnh",
             "image_to_image_mnv4": "Ảnh → Ảnh (MobileNetV4)", "cir_catalog": "Kết hợp (Catalog)",
             "cir_upload": "Kết hợp (Tải lên)", "similar": "Tìm tương tự"}
fmt = lambda v: "–" if v is None else f"{v:.0f}"  # noqa: E731


def _overview(rows, store: SellerStore) -> None:
    today = dt.date.today().isoformat()
    n_today = sum(1 for r in rows if str(r.get("ts", "")).startswith(today))
    summ = summarize(rows)
    p95 = max((d["p95_ms"] for d in summ.values() if d["p95_ms"] is not None), default=None)
    users = list_users()
    stat_row([("Truy vấn hôm nay", f"{n_today:,}"), ("Tổng truy vấn", f"{len(rows):,}"),
              ("p95 chậm nhất (ms)", fmt(p95)),
              ("Người bán", str(sum(1 for u in users if u["role"] == "seller"))),
              ("Sản phẩm người bán", str(len(store.items())))])
    by_day = collections.Counter(str(r.get("ts", ""))[:10] for r in rows if r.get("ts"))
    if by_day:
        st.markdown("##### Số truy vấn theo ngày (14 ngày gần nhất)")
        days = sorted(by_day)[-14:]
        st.bar_chart({"Ngày": days, "Số truy vấn": [by_day[d] for d in days]}, x="Ngày", y="Số truy vấn",
                     height=220)


def _logs(rows) -> None:
    st.caption(f"Tệp log: `{default_log_path()}`. Log chỉ có thời gian xử lý, luồng, số kết quả; "
               "không có ảnh người dùng.")
    summ = summarize(rows)
    if not summ:
        st.info("Chưa có truy vấn nào.")
        return
    st.markdown("##### Độ trễ theo luồng")
    st.dataframe([{"Luồng": STREAM_VI.get(s, s), "Số truy vấn": d["n"], "Lỗi": d["n_error"],
                   "p50 (ms)": fmt(d["p50_ms"]), "p95 (ms)": fmt(d["p95_ms"]), "max (ms)": fmt(d["max_ms"])}
                  for s, d in summ.items()], hide_index=True, use_container_width=True)
    st.markdown("##### 200 truy vấn gần nhất")
    st.dataframe([{"Thời gian": str(r.get("ts", "")).replace("T", " ")[:19],
                   "Luồng": STREAM_VI.get(r.get("stream"), r.get("stream")),
                   "Độ trễ (ms)": fmt(r.get("elapsed_ms")), "Số kết quả": r.get("n_results"),
                   "Trạng thái": "OK" if r.get("ok", True) else f"Lỗi: {r.get('error', '')}"}
                  for r in reversed(rows[-200:])], hide_index=True, use_container_width=True)


def _accounts(me) -> None:
    users = list_users()
    pending = [u for u in users if u["status"] == "pending"]
    if pending:
        st.markdown(f"##### Đăng ký bán hàng chờ duyệt ({len(pending)})")
        for u in pending:
            c1, c2, c3 = st.columns([4, 1, 1], vertical_alignment="center")
            c1.markdown(f"**{u['display_name']}** · `{u['username']}` · gửi {(u['created_at'] or '').replace('T', ' ')}")
            if c2.button("Duyệt", key=f"adm_ok_{u['username']}", type="primary", use_container_width=True):
                approve_user(u["username"])
                st.rerun()
            if c3.button("Từ chối", key=f"adm_no_{u['username']}", use_container_width=True):
                delete_user(u["username"])
                st.rerun()
        st.divider()
    st.markdown("##### Tất cả tài khoản")
    st.dataframe([{"Tên đăng nhập": u["username"], "Tên hiển thị": u["display_name"],
                   "Vai trò": ROLE_VI.get(u["role"], u["role"]),
                   "Trạng thái": "Chờ duyệt" if u["status"] == "pending" else "Hoạt động",
                   "Ngày tạo": (u["created_at"] or "").replace("T", " ")}
                  for u in users], hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1, st.form("adm_new_user", clear_on_submit=True):
        st.markdown("**Tạo tài khoản**")
        un = st.text_input("Tên đăng nhập")
        dn = st.text_input("Tên hiển thị (tên cửa hàng)")
        role = st.selectbox("Vai trò", ["seller", "admin"], format_func=ROLE_VI.get)
        pw = st.text_input("Mật khẩu (≥ 8 ký tự)", type="password")
        if st.form_submit_button("Tạo", type="primary"):
            try:
                create_user(un, pw, role, dn)
                st.success(f"Đã tạo tài khoản “{un.strip().lower()}”.")
            except AuthError as e:
                st.error(str(e))
    with c2, st.form("adm_edit_user", clear_on_submit=True):
        st.markdown("**Đặt lại mật khẩu / xóa tài khoản**")
        target = st.selectbox("Tài khoản", [u["username"] for u in users])
        pw = st.text_input("Mật khẩu mới", type="password")
        b1, b2 = st.columns(2)
        do_set = b1.form_submit_button("Đặt mật khẩu")
        do_del = b2.form_submit_button("Xóa tài khoản")
        try:
            if do_set:
                set_password(target, pw)
                st.success("Đã đổi mật khẩu.")
            if do_del:
                if target == me["username"]:
                    raise AuthError("Không thể tự xóa tài khoản đang đăng nhập.")
                delete_user(target)
                st.success(f"Đã xóa “{target}”.")
                st.rerun()
        except AuthError as e:
            st.error(str(e))


def _store(store: SellerStore) -> None:
    items = store.items()
    by_owner = collections.Counter(it["owner"] for it in items)
    if not items:
        st.info("Chưa có sản phẩm nào từ người bán.")
        return
    st.dataframe([{"Cửa hàng": o, "Số sản phẩm đang bán": n} for o, n in by_owner.most_common()],
                 hide_index=True, use_container_width=True)
    pick = st.selectbox("Gỡ sản phẩm", [it["item_id"] for it in items],
                        format_func=lambda i: next(f"{i} — {it['title']}" for it in items if it["item_id"] == i))
    if st.button("Gỡ khỏi trang người mua"):
        store.remove_item(pick)
        st.rerun()


def render_admin_page() -> None:
    inject_base_css()
    me = require_role("admin")
    page_header("Quản trị hệ thống", "Theo dõi sử dụng, quản lý tài khoản và sản phẩm của người bán.")
    rows = read_log()
    store = SellerStore()
    n_pending = sum(1 for u in list_users() if u["status"] == "pending")
    t0, t1, t2, t3, t4 = st.tabs(["Tổng quan", "Log truy vấn",
                                  "Tài khoản" + (f" ({n_pending} chờ duyệt)" if n_pending else ""),
                                  "Sản phẩm người bán", "Mật khẩu của tôi"])
    with t0:
        _overview(rows, store)
        st.page_link("pages/1_Che_do_ky_thuat.py", label="Mở chế độ kỹ thuật (4 luồng, cấu hình, Hash Guard) →")
    with t1:
        _logs(rows)
    with t2:
        _accounts(me)
    with t3:
        _store(store)
    with t4:
        account_tab(me)


render_admin_page()
