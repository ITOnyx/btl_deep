"""Chế độ kỹ thuật (/ky-thuat): giữ nguyên giao diện 4 luồng của Pha 3 cho người chấm/đánh giá.

Có: chọn gallery, cấu hình Tốt nhất/baseline (config_id), số lượng kết quả, điểm thô, mã sản phẩm, nguồn,
thông tin hệ thống/Hash Guard, công tắc lưu câu vào log, bảng p50/p95/p99 từ log độ trễ.
"""
from __future__ import annotations

import streamlit as st

from app.auth import require_role

from app.components.sidebar import render_sidebar
from app.engine_service import DEFAULT_CIR_CONFIG, DEFAULT_T2I_CONFIG
from app.query_log import default_log_path, read_log, summarize
from app.search_router import K_UI
from app.service_loader import default_gallery, load_service_or_stop
from app.tabs.cir_catalog import render_tab_cir_catalog
from app.tabs.cir_upload import render_tab_cir_upload
from app.tabs.image_to_image import render_tab_image_to_image
from app.tabs.text_to_image import render_tab_text_to_image
from app.ui_style import inject_base_css

STREAM_VI = {"text_to_image": "Văn bản → Ảnh", "image_to_image": "Ảnh → Ảnh",
             "image_to_image_mnv4": "Ảnh → Ảnh (MobileNetV4)", "cir_catalog": "Kết hợp (Catalog)",
             "cir_upload": "Kết hợp (Tải lên)", "similar": "Tìm tương tự"}


def _latency_tab() -> None:
    path = default_log_path()
    rows = read_log(path)
    st.caption(f"Tệp log: `{path}` · {len(rows)} dòng. Đây là log sử dụng thực tế (gồm cả truy vấn đầu tiên lúc mô hình "
               "vừa nạp, không warmup), không phải phép đo chuẩn AGENTS C.8 — số liệu báo cáo lấy từ script đo riêng.")
    src = st.radio("Nguồn truy vấn", ["Tất cả", "Trang người dùng", "Trang kỹ thuật"], horizontal=True, key="tech_lat_src")
    if src == "Trang người dùng":
        rows = [r for r in rows if r.get("entry") == "router"]
    elif src == "Trang kỹ thuật":
        rows = [r for r in rows if r.get("entry") != "router"]
    summ = summarize(rows)
    if not summ:
        st.info("Chưa có truy vấn nào trong log.")
        return
    fmt = lambda v: "" if v is None else f"{v:.1f}"  # noqa: E731
    table = [{"Luồng": STREAM_VI.get(s, s), "Số truy vấn": d["n"], "Lỗi": d["n_error"], "p50 (ms)": fmt(d["p50_ms"]),
              "p95 (ms)": fmt(d["p95_ms"]), "p99 (ms)": fmt(d["p99_ms"]), "max (ms)": fmt(d["max_ms"])}
             for s, d in summ.items()]
    st.dataframe(table, hide_index=True, use_container_width=True)


def _system_tab(meta: dict, gallery: str) -> None:
    ckpt = meta.get("checkpoint_hash") or ""
    guard = meta.get("hash_guard_ok")
    rows = [
        ("Gallery đang nạp", gallery),
        ("Gallery của trang người dùng (DEFAULT_GALLERY)", default_gallery()),
        ("Số vector", f"{meta.get('total_items'):,}" if isinstance(meta.get("total_items"), int) else "N/A"),
        ("Checkpoint SHA-256", ckpt or "N/A"),
        ("Hash Guard", "Hợp lệ" if guard is True else ("Không hợp lệ" if guard is False else "N/A")),
        ("Thiết bị", f"{meta.get('device', 'cpu')} {meta.get('device_name', '')}".strip()),
        ("Seed", str(meta.get("seed", "N/A"))),
        ("Trang người dùng: config_id Văn bản → Ảnh", DEFAULT_T2I_CONFIG),
        ("Trang người dùng: config_id Kết hợp", DEFAULT_CIR_CONFIG),
        ("Trang người dùng: số ứng viên mỗi lần tìm (K_UI)", str(K_UI)),
    ]
    st.dataframe([{"Mục": k, "Giá trị": v} for k, v in rows], hide_index=True, use_container_width=True)


def render_tech_page() -> None:
    inject_base_css()
    require_role("admin")
    st.title("Chế độ kỹ thuật")
    st.caption("Giao diện cho người chấm/đánh giá: 4 luồng riêng, điểm thô, mã sản phẩm, cấu hình. "
               "Trang người dùng ở địa chỉ gốc của ứng dụng.")
    st.markdown('<a href="./" target="_self">← Về trang tìm kiếm</a>', unsafe_allow_html=True)

    active_gallery = st.session_state.get("active_gallery", default_gallery())
    service = load_service_or_stop(active_gallery, technical=True)
    config = render_sidebar(service.get_system_metadata())

    if config.get("log_query_text"):
        st.warning("Đang BẬT lưu nội dung câu truy vấn vào log độ trễ (công tắc ở thanh bên). "
                   "Ảnh tải lên không bao giờ được lưu.")

    settings_sig = (config["gallery_name"], config["t2i_config_id"], config["cir_config_id"], config["top_k"])
    if st.session_state.get("results_settings_sig") != settings_sig:
        for key in ("t2i_results", "i2i_results", "cir_cat_results", "cir_upl_results"):
            st.session_state[key] = None
        st.session_state["results_settings_sig"] = settings_sig

    if config["gallery_name"] != active_gallery:
        st.session_state["active_gallery"] = config["gallery_name"]
        st.rerun()

    tabs = st.tabs(["Văn bản", "Hình ảnh", "Kết hợp (Catalog)", "Kết hợp (Tải lên)", "Độ trễ", "Hệ thống"])
    with tabs[0]:
        render_tab_text_to_image(service, config)
    with tabs[1]:
        render_tab_image_to_image(service, config)
    with tabs[2]:
        render_tab_cir_catalog(service, config)
    with tabs[3]:
        render_tab_cir_upload(service, config)
    with tabs[4]:
        _latency_tab()
    with tabs[5]:
        _system_tab(service.get_system_metadata(), active_gallery)


render_tech_page()
