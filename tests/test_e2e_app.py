"""Kiểm thử toàn diện (đầu-cuối) trang web với mô hình thật và kho mặc định ~110k sản phẩm.

Chạy chậm (vài phút) nên mặc định bỏ qua. Bật:
    set FASHIONSEARCH_E2E=1   (PowerShell: $env:FASHIONSEARCH_E2E=1)
    .venv_siglip2\\Scripts\\python.exe -m pytest -q tests/test_e2e_app.py

Chạy trên BẢN SAO tài khoản và kho người bán (thư mục tạm), không ghi vào data/ thật.
Tài khoản quản trị và mật khẩu người bán dùng trong test sinh ngẫu nhiên trên bản sao, không lưu trong mã.
"""
from __future__ import annotations

import os
import secrets
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MAIN = str(ROOT / "app/main.py")
GALLERY = "reference_plus_crawl_v4_s100k_gallery"
TIMEOUT = 600

pytestmark = pytest.mark.skipif(os.environ.get("FASHIONSEARCH_E2E") != "1",
                                reason="kiểm thử đầu-cuối: đặt FASHIONSEARCH_E2E=1 để chạy")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """Bản sao dữ liệu + tài khoản test. Trả về {admin_pw, seller, seller_pw}."""
    d = tmp_path_factory.mktemp("e2e")
    shutil.copy(ROOT / "data/app_users.json", d / "users.json")
    shutil.copytree(ROOT / "data/seller_store", d / "store")
    old = {k: os.environ.get(k) for k in ("FASHIONSEARCH_USERS", "FASHIONSEARCH_SELLER_STORE")}
    os.environ["FASHIONSEARCH_USERS"] = str(d / "users.json")
    os.environ["FASHIONSEARCH_SELLER_STORE"] = str(d / "store")
    from app.auth import create_user, set_password
    from app.seller_store import SellerStore
    admin_pw, seller_pw = secrets.token_urlsafe(10), secrets.token_urlsafe(10)
    create_user("qa_admin", admin_pw, "admin", "QA Admin")
    owners = {it["owner"] for it in SellerStore().items()}
    seller = "phogiay" if "phogiay" in owners else sorted(owners)[0]
    set_password(seller, seller_pw)
    yield {"admin_pw": admin_pw, "seller": seller, "seller_pw": seller_pw}
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _exc(at):
    return [str(e.value)[:200] for e in at.exception]


def _cards(at):
    return [b for b in at.button if b.key and b.key.startswith("uopen_")]


def _search(at, q):
    at.text_input(key="u_q").input(q)
    [b for b in at.button if b.label == "Tìm"][0].click()
    at.run()
    return at


def _login(at, user, pw, rerun=True):
    at.text_input[0].input(user)
    at.text_input[1].input(pw)
    [b for b in at.button if b.label == "Đăng nhập"][0].click()
    at.run()
    if rerun:  # trang gọi st.rerun() sau khi đăng nhập đúng
        at.run()
    return at


@pytest.fixture(scope="module")
def buyer(env):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(MAIN, default_timeout=TIMEOUT).run()
    assert not _exc(at), _exc(at)
    return at


# ------------------------------------------------------------------ người mua
def test_trang_chu_co_o_tim_va_logo(buyer):
    assert any(t.key == "u_q" for t in buyer.text_input)
    assert any("app-brand-lg" in m.value and "app-logo" in m.value for m in buyer.markdown)


@pytest.mark.parametrize("q,need_seller", [
    ("túi xách nữ", True), ("giày cao gót", True), ("chân váy nâu", True),
    ("ao thun nam", False), ("áo khoác nam đen", False),
])
def test_tim_bang_chu_ra_10_the(buyer, q, need_seller):
    at = _search(buyer, q)
    assert not _exc(at), _exc(at)
    assert len(_cards(at)) == 10
    if need_seller:
        assert at.session_state["u_seller_hits"], f"không có sản phẩm cửa hàng cho '{q}'"


def test_loc_sap_xep_bo_loc(buyer):
    at = _search(buyer, "túi xách nữ")
    at.checkbox[0].check().run()
    assert not _exc(at) and _cards(at)
    key = [s.key for s in at.selectbox if s.key and s.key.startswith("u_sort_")][0]
    at.selectbox(key=key).select("Tên A → Z").run()
    assert not _exc(at)
    [b for b in at.button if b.label == "Bỏ tất cả bộ lọc"][0].click().run()
    assert not _exc(at) and not any(c.value for c in at.checkbox)


def test_chi_tiet_va_mau_tuong_tu(buyer):
    at = _search(buyer, "túi xách nữ")
    _cards(at)[0].click().run()
    assert not _exc(at), _exc(at)
    sim = [b for b in at.button if "tương tự" in (b.label or "")]
    assert sim, "không có nút Tìm mẫu tương tự"
    sim[0].click().run()
    assert not _exc(at) and len(_cards(at)) == 10


def test_chi_tiet_san_pham_cua_hang(buyer):
    at = _search(buyer, "giày cao gót")
    sd = [b for b in at.button if b.key and b.key.startswith("u_sd_")]
    assert sd, "không có nút Xem chi tiết sản phẩm cửa hàng"
    sd[0].click().run()
    assert not _exc(at), _exc(at)


def test_ve_trang_dau(buyer):
    at = _search(buyer, "giày cao gót")
    [b for b in at.button if b.key == "u_home_btn"][0].click().run()
    assert not _exc(at) and "u_outcome" not in at.session_state


@pytest.mark.parametrize("q", ["   ", "xyzqwe 12345 !!!"])
def test_cau_rong_va_vo_nghia_khong_loi(buyer, q):
    assert not _exc(_search(buyer, q))


# ------------------------------------------------------------------ luồng ảnh (cùng hàm router trang dùng)
@pytest.fixture(scope="module")
def svc(env):
    from app.service_loader import load_gallery_service
    return load_gallery_service(GALLERY)


@pytest.fixture(scope="module")
def heels_img(env):
    from PIL import Image
    from app.seller_store import SellerStore
    st_ = SellerStore()
    it = next((x for x in st_.items() if x["articleType"] == "Heels"), None)
    if it is None:
        pytest.skip("kho người bán không có giày cao gót")
    return it, Image.open(st_.image_path(it)).convert("RGB")


def test_anh_sang_anh_va_tim_ra_san_pham_cua_hang(svc, heels_img):
    from app import user_app
    from app.search_router import route, run_search
    it, img = heels_img
    plan = route(None, True)
    out = run_search(svc, plan, image=img)
    assert len(out.results) > 0
    assert it["item_id"] in {h["item_id"] for h in user_app._seller_hits(svc, plan, out, img)}


def test_anh_cong_chu_va_luong_tu_kho(svc, heels_img):
    from app.search_router import route, run_search
    _, img = heels_img
    out = run_search(svc, route("màu đen", True), image=img)
    assert len(out.results) > 0
    ref = out.results[0]["item_id"]
    assert run_search(svc, route(None, False, action="similar", item_id=ref)).results
    assert run_search(svc, route("màu đỏ", False, action="modify", item_id=ref)).results


# ------------------------------------------------------------------ người bán / quản trị / phân quyền
def _app(page):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(MAIN, default_timeout=TIMEOUT).run()
    return at.switch_page(page).run()


def test_nguoi_ban_sai_mat_khau_bi_tu_choi(env):
    at = _login(_app("pages/nguoi_ban.py"), env["seller"], "sai-mat-khau-123", rerun=False)
    assert any("không đúng" in e.value for e in at.error)
    assert not any("Kênh người bán" in m.value for m in at.markdown)


def test_nguoi_ban_dang_nhap_va_so_lieu(env):
    at = _login(_app("pages/nguoi_ban.py"), env["seller"], env["seller_pw"])
    assert not _exc(at), _exc(at)
    assert any("Kênh người bán" in m.value for m in at.markdown)
    assert len([m for m in at.markdown if m.value.startswith('<div class="app-stat">')]) >= 3


def test_nguoi_ban_khong_vao_duoc_quan_tri(env):
    at = _login(_app("pages/quan_tri.py"), env["seller"], env["seller_pw"])
    assert not any(t.label == "Log truy vấn" for t in at.tabs)


def test_khach_bi_chan_o_quan_tri_va_ky_thuat(env):
    for page in ("pages/quan_tri.py", "pages/1_Che_do_ky_thuat.py"):
        at = _app(page)
        assert not _exc(at) and len(at.text_input) >= 2  # chỉ có form đăng nhập
        assert not any(t.label == "Tổng quan" for t in at.tabs)


def test_quan_tri_cac_tab_khong_loi(env):
    at = _login(_app("pages/quan_tri.py"), "qa_admin", env["admin_pw"])
    assert not _exc(at), _exc(at)
    labels = [t.label for t in at.tabs]
    assert labels[0] == "Tổng quan" and "Sản phẩm người bán" in labels


def test_trang_dang_nhap_dang_ky(env):
    at = _app("pages/dang_nhap.py")
    assert not _exc(at) and [t.label for t in at.tabs][:2] == ["Đăng nhập", "Đăng ký bán hàng"]


def test_ky_thuat_tim_bang_anh_hai_mo_hinh(env, tmp_path, monkeypatch):
    """Trang kỹ thuật, kho mặc định: tìm bằng cùng ảnh mẫu với SigLIP2 rồi MobileNetV4."""
    from app.query_log import read_log
    log = tmp_path / "q.jsonl"
    monkeypatch.setenv("FASHIONSEARCH_QUERY_LOG", str(log))
    at = _login(_app("pages/1_Che_do_ky_thuat.py"), "qa_admin", env["admin_pw"])
    assert not _exc(at), _exc(at)
    at.checkbox(key="i2i_use_sample").check().run()
    for enc in ("siglip2", "mnv4"):
        at.radio(key="i2i_encoder").set_value(enc).run()
        at.button(key="btn_i2i_submit").click().run()
        assert not _exc(at) and not at.error, (_exc(at), [e.value for e in at.error])
        res = at.session_state["i2i_results"]
        assert len(res) == 10 and res[0]["cosine_score"] > 0.99, enc  # ảnh mẫu có sẵn trong kho: hạng 1 là chính nó
        print(enc, at.session_state["i2i_elapsed_s"], [r["item_id"] for r in res])
    assert [r["stream"] for r in read_log(log)] == ["image_to_image", "image_to_image_mnv4"]
