"""CSS dùng chung cho trang người dùng và trang kỹ thuật (chủ đề sáng, khớp .streamlit/config.toml).

Màu: chữ chính #1F2328, chữ phụ #57606A, nền #FFFFFF / #F5F6F8, viền #D0D7DE, nhấn #0B5FD8.
Tương phản (WCAG) kiểm bằng scripts/check_contrast.py.
Bộ chọn dựa trên data-testid / st-key-<key> của Streamlit 1.65 (đã cố định phiên bản trong requirements_siglip2.txt).
"""
from __future__ import annotations

import streamlit as st

TEXT = "#1F2328"
TEXT_MUTED = "#57606A"
BG = "#FFFFFF"
BG_SOFT = "#F5F6F8"
BORDER = "#D0D7DE"
ACCENT = "#0B5FD8"
HOVER_BORDER = "#8C959F"  # viền khi rê chuột: khác hẳn màu "đang chọn" (ACCENT) để không bị nhầm là đang chọn

_BASE_CSS = f"""
<style>
#MainMenu {{visibility: hidden;}}
footer {{visibility: hidden;}}
header [data-testid="stToolbar"] {{visibility: hidden;}}
html, body, [data-testid="stAppViewContainer"] {{ font-size: 16px; color: {TEXT}; }}
.main .block-container, [data-testid="stMainBlockContainer"] {{
    max-width: 1200px; padding-top: 1.2rem; padding-bottom: 2rem;
}}
/* "Press Enter to submit form" / "Press Enter to apply": thay bằng hướng dẫn tiếng Việt của trang */
[data-testid="InputInstructions"] {{ display: none !important; }}

/* ---------- thẻ sản phẩm (dùng chung) ---------- */
.product-img-container {{
    width: 100%; aspect-ratio: 1 / 1; background-color: #FFFFFF; border-radius: 8px;
    border: 1px solid {BORDER}; display: flex; align-items: center; justify-content: center;
    overflow: hidden; margin-bottom: 4px;
}}
.product-img {{ width: 100%; height: 100%; object-fit: contain; display: block; }}
.product-img-placeholder {{ color: {TEXT_MUTED}; font-size: 14px; background-color: {BG_SOFT}; }}
.product-info-container {{ padding: 2px 0 4px 0; }}
.product-meta-row {{ display: flex; justify-content: space-between; font-size: 13px; font-weight: 500; }}
.product-rank {{ color: {ACCENT}; font-weight: 600; }}
.product-score {{ color: {TEXT_MUTED}; }}
.product-title {{
    font-size: 15px; font-weight: 500; line-height: 1.3; max-height: 40px; overflow: hidden;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; color: {TEXT};
}}
.product-id {{ font-size: 13px; color: {TEXT_MUTED}; }}
.detail-content {{ font-size: 14px; color: {TEXT}; line-height: 1.6; }}
.detail-content code {{ color: {ACCENT}; font-size: 13px; }}
.system-info-box {{ font-size: 13px; color: {TEXT_MUTED}; line-height: 1.6; }}
.sidebar-title {{ font-size: 17px; font-weight: 600; color: {TEXT}; margin-bottom: 1rem; }}
</style>
"""

_USER_CSS = f"""
<style>
/* ---------- thanh tìm kiếm ---------- */
.st-key-u_search_form input {{ height: 48px; font-size: 17px; }}
/* ô nhập: viền đủ tương phản (>= 3:1, WCAG 1.4.11) vì nền xám nhạt gần như không phân biệt với nền trắng */
[data-testid="stTextInput"] [data-baseweb="input"] {{ border: 1px solid {HOVER_BORDER}; }}
[data-testid="stTextInput"] input::placeholder {{ color: {TEXT_MUTED}; opacity: 1; }}
.st-key-u_search_form button, .st-key-u_img_pop button {{ min-height: 48px; font-size: 16px; }}
.u-hint {{ font-size: 15px; color: {TEXT_MUTED}; margin: -4px 0 6px 0; }}
.u-title {{ font-size: 28px; font-weight: 700; color: {TEXT}; margin: 0 0 2px 0; }}
.u-sub {{ font-size: 16px; color: {TEXT_MUTED}; margin-bottom: 10px; }}
.u-result-head {{ font-size: 18px; font-weight: 600; color: {TEXT}; margin: 10px 0 4px 0; }}
.u-footer {{ font-size: 14px; color: {TEXT_MUTED}; border-top: 1px solid {BORDER}; padding-top: 8px; margin-top: 24px; }}
.u-note {{ font-size: 14px; color: {TEXT_MUTED}; }}

/* chip: viền hover xám, chip "đang chọn" là nút primary (nền ACCENT) */
[class*="st-key-u_chip_"] button {{ border-radius: 18px; min-height: 40px; font-size: 15px; }}
[class*="st-key-u_chip_"] button[kind="secondary"]:hover,
[class*="st-key-u_chip_"] [data-testid="stBaseButton-secondary"]:hover {{ border-color: {HOVER_BORDER}; color: {TEXT}; }}

/* ---------- thẻ kết quả gọn (C3): ảnh + tên + thương hiệu; cả thẻ là một vùng bấm ---------- */
[class*="st-key-ucard_"] {{ position: relative; gap: 0; }}
[class*="st-key-ucard_"] .product-img-container {{ margin-bottom: 6px; }}
/* Streamlit đặt margin-bottom -1rem cho khối markdown: trong thẻ, dòng thương hiệu bị tràn ra dưới hàng kế tiếp */
[class*="st-key-ucard_"] [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
[class*="st-key-u_item_block_"] [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
.u-card-name {{
    font-size: 15px; font-weight: 500; line-height: 1.3; color: {TEXT}; height: 2.6em; overflow: hidden;
    display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
}}
[class*="st-key-ucard_"]:hover .u-card-name {{ color: {ACCENT}; text-decoration: underline; }}
[class*="st-key-ucard_"]:hover .product-img-container {{ border-color: {HOVER_BORDER}; }}
.u-brand {{ font-size: 14px; line-height: 1.4; color: {TEXT_MUTED}; margin: 0; white-space: nowrap;
    overflow: hidden; text-overflow: ellipsis; }}
/* nút trong suốt phủ cả thẻ (và cả ô danh mục, C5): bấm đâu cũng mở */
[class*="st-key-uopen_"], [class*="st-key-utile_btn_"] {{
    position: absolute !important; inset: 0; z-index: 2; width: 100% !important; height: 100%;
}}
[class*="st-key-uopen_"] button, [class*="st-key-utile_btn_"] button {{
    width: 100%; height: 100%; opacity: 0; cursor: pointer; border: none; padding: 0;
}}
[class*="st-key-uopen_"] button:focus-visible, [class*="st-key-utile_btn_"] button:focus-visible {{
    opacity: 0.25; outline: 3px solid {ACCENT};
}}
.u-detail-rows {{ font-size: 16px; line-height: 1.9; margin: 0.4rem 0 0.8rem 0; }}
.u-rank {{ font-size: 13px; color: {TEXT_MUTED}; }}
/* ---------- trang kết quả kiểu sàn thương mại ---------- */
.u-page-title {{ font-size: 26px; font-weight: 700; color: {TEXT}; margin: 14px 0 6px 0;
    padding-bottom: 10px; border-bottom: 1px solid {BORDER}; }}
.u-count {{ font-size: 16px; color: {TEXT_MUTED}; }}
.u-side-head {{ font-size: 16px; font-weight: 600; color: {TEXT}; margin: 14px 0 4px 0;
    padding-top: 10px; border-top: 1px solid {BORDER}; }}
[class*="st-key-u_side_"] [data-testid="stCheckbox"] label p {{ font-size: 15px; color: {TEXT_MUTED}; }}
[class*="st-key-u_side_"] [data-testid="stVerticalBlock"] {{ gap: 0.15rem; }}
[class*="st-key-ucard_"] {{ background: #fff; border: 1px solid transparent; border-radius: 10px; padding: 6px;
    transition: box-shadow .15s ease; }}
[class*="st-key-ucard_"]:hover {{ box-shadow: 0 4px 14px rgba(31,35,40,.12); border-color: {BORDER}; }}
.u-price {{ font-size: 18px; font-weight: 700; color: #C2410C; margin: 2px 0; }}
.st-key-u_search_form [data-testid="stFormSubmitButton"] button {{ min-height: 48px; font-weight: 600; }}

.u-tip {{ font-size: 15px; color: {TEXT_MUTED}; background: {BG_SOFT}; border-radius: 6px; padding: 6px 10px; margin: 2px 0 6px 0; }}
.u-main-head {{ margin-top: 2px; }}

/* thanh tìm: nhãn "Đang tìm kèm ảnh" + nút ✕ (B1); ảnh nhỏ + hướng dẫn chung một khối */
.st-key-u_img_pop {{ flex-wrap: nowrap; }}
.st-key-u_img_pop [data-testid="stPopover"] {{ flex: 1 1 auto; min-width: 0; }}
.st-key-u_img_pop [data-testid="stPopover"] button {{ width: 100%; }}
.st-key-u_img_pop [data-testid="stPopover"] button span[data-testid="stIconMaterial"] {{ font-size: 22px; }}
.st-key-u_img_clear button {{ min-height: 48px; min-width: 48px; font-size: 18px; }}
.u-img-row {{ display: flex; align-items: center; gap: 10px; margin: 2px 0 4px 0; }}
.u-img-row img {{ width: 56px; height: 56px; object-fit: cover; border-radius: 6px; border: 1px solid {BORDER}; flex: 0 0 auto; }}
.u-img-row .u-hint {{ margin: 0; }}

/* bộ lọc gọn: một hàng nút, mỗi nút mở danh sách chip */
[class*="st-key-u_filters_"] {{ margin: 2px 0 6px 0; }}
[class*="st-key-u_filters_"] [data-testid="stPopover"] button {{ min-height: 38px; font-size: 15px; }}
[data-testid="stPopoverBody"] [data-testid="stPills"] label {{ display: none; }}

/* chip lọc (st.pills) */
[data-testid="stPills"] button, [data-testid="stButtonGroup"] button {{ font-size: 14px; }}

/* màn hình đầu: ô danh mục, lịch sử */
.u-section {{ font-size: 17px; font-weight: 600; color: {TEXT}; margin: 18px 0 6px 0; }}
[class*="st-key-utile_"] {{ position: relative; gap: 0; }}
[class*="st-key-utile_"] .product-img-container {{ margin-bottom: 4px; }}
.u-tile-label {{ font-size: 15px; font-weight: 500; text-align: center; color: {TEXT}; }}
[class*="st-key-utile_"]:hover .u-tile-label {{ color: {ACCENT}; text-decoration: underline; }}
[class*="st-key-utile_"]:hover .product-img-container {{ border-color: {HOVER_BORDER}; }}
[class*="st-key-uhist_"]:not([class*="st-key-uhist_go_"]):not([class*="st-key-uhist_x_"]) {{
    flex-direction: row; flex-wrap: nowrap; align-items: center; gap: 2px;
}}
[class*="st-key-uhist_go_"] {{ flex: 1 1 auto; min-width: 0; }}
[class*="st-key-uhist_go_"] button p {{ white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
[class*="st-key-uhist_x_"] {{ flex: 0 0 auto; width: auto; }}
[class*="st-key-uhist_x_"] button {{ padding: 0 10px; }}

/* điện thoại: lưới 2 cột, vùng bấm >= 44 px (WCAG 2.5.5), chữ thân giữ 16 px */
@media (max-width: 480px) {{
  .block-container, [data-testid="stMainBlockContainer"] {{ padding-left: 0.8rem; padding-right: 0.8rem; padding-top: 0.4rem; }}
  .u-title {{ font-size: 22px; }}
  /* C3 (đợt 03c): bớt khoảng trên lưới để màn 390x844 thấy trọn 2 hàng thẻ */
  .u-result-head {{ font-size: 16px; margin: 4px 0 2px 0; }}
  [data-testid="stHeader"] {{ height: 0; min-height: 0; }}
  [data-testid="stVerticalBlock"]:not([class*="st-key-ucard_"]) {{ gap: 0.5rem; }}
  /* khối một sản phẩm (Ảnh→Ảnh, Tìm tương tự): ảnh 1/3 bên trái, chữ và nút bên phải, nút xếp dọc đủ rộng */
  [class*="st-key-u_item_block_"] > [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap; }}
  [class*="st-key-u_item_block_"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {{
      flex: 0 0 32% !important; min-width: 32% !important;
  }}
  [class*="st-key-u_item_block_"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {{
      flex: 1 1 auto !important; min-width: 0 !important;
  }}
  [class*="st-key-u_item_block_"] [data-testid="stColumn"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
      flex-basis: 100% !important; min-width: 100% !important;
  }}
  [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; gap: 0.6rem; }}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
      flex: 1 1 calc(50% - 0.6rem) !important; min-width: calc(50% - 0.6rem) !important; width: calc(50% - 0.6rem);
  }}
  /* thanh tìm kiếm và khối một sản phẩm: mỗi phần một dòng */
  [data-testid="stHorizontalBlock"]:has(.st-key-u_search_form) > [data-testid="stColumn"] {{
      flex-basis: 100% !important; min-width: 100% !important;
  }}
  .st-key-u_search_form [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap; }}
  .st-key-u_search_form [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:first-child {{
      flex: 1 1 auto !important; min-width: 0 !important;
  }}
  .st-key-u_search_form [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:last-child {{
      flex: 0 0 auto !important; min-width: 76px !important; width: auto;
  }}
  .stButton button, [data-testid="stFormSubmitButton"] button, [data-testid="stPopover"] button,
  [data-testid="stLinkButton"] a {{ min-height: 44px; }}
  /* nút phủ thẻ / ô danh mục có kích thước theo thẻ, không áp min-height */
  [class*="st-key-uopen_"] button, [class*="st-key-utile_btn_"] button {{ min-height: 0; }}
  [class*="st-key-u_filters_"] {{ flex-wrap: nowrap !important; overflow-x: auto; padding-bottom: 2px; }}
  [class*="st-key-u_filters_"] > div {{ flex: 0 0 auto; }}
  .u-card-name {{ font-size: 15px; }}
  [data-testid="stPills"] button, [data-testid="stButtonGroup"] button {{ min-height: 44px; }}
  /* tiêu đề kết quả một dòng; chip lọc một hàng cuộn ngang để lưới không bị đẩy xuống */
  [data-testid="stHorizontalBlock"]:has(.u-result-head) > [data-testid="stColumn"]:first-child {{
      flex-basis: 75% !important; min-width: 75% !important;
  }}
  [data-testid="stHorizontalBlock"]:has(.u-result-head) > [data-testid="stColumn"]:last-child {{
      flex-basis: 20% !important; min-width: 20% !important;
  }}
  [data-testid="stPills"] [data-testid="stButtonGroup"], [data-testid="stButtonGroup"] > div {{
      flex-wrap: nowrap !important; overflow-x: auto; scrollbar-width: thin; padding-bottom: 4px;
  }}
  [data-testid="stButtonGroup"] button {{ flex: 0 0 auto; white-space: nowrap; }}
  [data-testid="stDialog"] [role="dialog"] {{ width: 100% !important; max-width: 100% !important; padding: 1rem; }}
  /* trong hộp thoại: ảnh / thông tin / nút xếp dọc; lưới "Sản phẩm tương tự" vẫn 2 cột */
  [data-testid="stDialog"] [data-testid="stHorizontalBlock"]:not(:has([class*="st-key-ucard_"])):not(:has([class*="st-key-umq_"])) > [data-testid="stColumn"] {{
      flex-basis: 100% !important; min-width: 100% !important;
  }}
}}
</style>
"""


def inject_base_css() -> None:
    st.markdown(_BASE_CSS, unsafe_allow_html=True)


def inject_user_css() -> None:
    st.markdown(_USER_CSS, unsafe_allow_html=True)
