"""Đăng nhập, phân quyền và kho sản phẩm người bán (kho phủ) — không cần GPU."""
import json

import numpy as np
import pytest

from app import auth
from app.seller_store import SellerStore, overlay_matches


@pytest.fixture
def users(tmp_path, monkeypatch):
    p = tmp_path / "users.json"
    monkeypatch.setenv("FASHIONSEARCH_USERS", str(p))
    return p


def test_password_hashed_not_stored_raw(users):
    auth.create_user("shop_a", "matkhau123", "seller", "Shop A")
    raw = users.read_text(encoding="utf-8")
    assert "matkhau123" not in raw
    rec = json.loads(raw)["shop_a"]
    assert set(rec) >= {"salt", "hash", "role"}
    assert auth.authenticate("shop_a", "matkhau123")["role"] == "seller"
    assert auth.authenticate("SHOP_A", "matkhau123") is not None
    assert auth.authenticate("shop_a", "sai_mat_khau") is None
    assert auth.authenticate("khong_co", "matkhau123") is None


def test_salt_differs_per_user(users):
    auth.create_user("aaa", "matkhau123", "seller")
    auth.create_user("bbb", "matkhau123", "seller")
    d = json.loads(users.read_text(encoding="utf-8"))
    assert d["aaa"]["hash"] != d["bbb"]["hash"]


@pytest.mark.parametrize("name,pw", [("ab", "matkhau123"), ("Có dấu", "matkhau123"), ("hop_le", "ngan")])
def test_validation(users, name, pw):
    with pytest.raises(auth.AuthError):
        auth.create_user(name, pw, "seller")


def test_duplicate_and_role(users):
    auth.create_user("abc", "matkhau123", "seller")
    with pytest.raises(auth.AuthError):
        auth.create_user("abc", "matkhau123", "seller")
    with pytest.raises(auth.AuthError):
        auth.create_user("xyz", "matkhau123", "buyer")


def test_last_admin_cannot_be_deleted(users):
    auth.create_user("admin", "matkhau123", "admin")
    assert auth.has_admin()
    with pytest.raises(auth.AuthError):
        auth.delete_user("admin")
    auth.create_user("admin2", "matkhau123", "admin")
    auth.delete_user("admin")
    assert [u["username"] for u in auth.list_users()] == ["admin2"]


def test_set_password(users):
    auth.create_user("abc", "matkhau123", "seller")
    auth.set_password("abc", "matkhaumoi1")
    assert auth.authenticate("abc", "matkhau123") is None
    assert auth.authenticate("abc", "matkhaumoi1") is not None


def _vec(i, d=8):
    v = np.zeros(d, dtype=np.float32)
    v[i] = 1.0
    return v


def test_store_add_update_remove(tmp_path):
    s = SellerStore(tmp_path / "store")
    assert s.is_empty()
    a = s.add_item("shop_a", b"img", "Áo thun trắng", "Tshirts", "Men", "White", _vec(0))
    b = s.add_item("shop_b", b"img", "Váy đỏ", "Dresses", "Women", "Red", _vec(1) * 3)
    assert a["item_id"] == "S-shop_a-0001" and (tmp_path / "store" / "images" / a["image_file"]).is_file()
    assert np.isclose(np.linalg.norm(s.embedding_of(b["item_id"])), 1.0)
    assert [it["item_id"] for it in s.items(owner="shop_a")] == [a["item_id"]]
    s.update_item(a["item_id"], title="Áo thun trắng basic", baseColour="Black")
    assert s.get(a["item_id"])["baseColour"] == "Black"
    with pytest.raises(ValueError):
        s.update_item(a["item_id"], title="  ")
    with pytest.raises(ValueError):
        s.add_item("shop_a", b"img", "", "Tshirts", "Men", "White", _vec(2))
    s.remove_item(a["item_id"])
    assert [it["item_id"] for it in s.items()] == [b["item_id"]]
    assert all(h["item_id"] != a["item_id"] for h in s.search(_vec(0), top_k=10))
    assert (tmp_path / "store" / "images" / a["image_file"]).is_file()  # gỡ không xóa tệp


def test_overlay_threshold_and_type(tmp_path):
    s = SellerStore(tmp_path / "store")
    engine = [{"item_id": str(i), "cosine_score": c} for i, c in enumerate([0.9, 0.8, 0.7])]
    assert overlay_matches(s, _vec(0), engine) == []  # kho rỗng -> không có gì
    s.add_item("shop", b"i", "Áo gần", "Tshirts", "Men", "White", _vec(0) + 0.1 * _vec(1))  # cos ~0.995
    s.add_item("shop", b"i", "Váy xa", "Dresses", "Women", "Red", _vec(0) + 2 * _vec(2))    # cos ~0.447
    hits = overlay_matches(s, _vec(0), engine, k_ref=3)
    assert [h["title"] for h in hits] == ["Áo gần"]
    # câu nêu loại: thuộc tính khai báo là điều kiện, kể cả khi cosine thấp
    assert [h["title"] for h in overlay_matches(s, _vec(0), engine, target_type="Dresses", k_ref=3)] == ["Váy xa"]
    assert overlay_matches(s, _vec(0), engine, target_type="Dresses", target_colour="Blue") == []
    assert overlay_matches(s, _vec(0), engine, target_type="Tshirts", target_gender="Women") == []
    assert overlay_matches(s, _vec(0), engine)[0]["seller_item"] is True


def test_engine_results_untouched(tmp_path):
    s = SellerStore(tmp_path / "store")
    s.add_item("shop", b"i", "Áo", "Tshirts", "Men", "White", _vec(0))
    engine = [{"item_id": "1", "cosine_score": 0.5}]
    before = [dict(r) for r in engine]
    overlay_matches(s, _vec(0), engine)
    assert engine == before


def test_store_never_inside_index_dir():
    from app.seller_store import store_root
    assert "index" not in store_root().parts


def test_pending_seller_cannot_login_until_approved(users):
    auth.create_user("admin", "matkhau123", "admin")
    u = auth.register_seller("shop_moi", "matkhau123", "Shop Mới")
    assert u["status"] == "pending"
    assert auth.authenticate("shop_moi", "matkhau123") is None
    assert auth.is_pending("shop_moi", "matkhau123") and not auth.is_pending("shop_moi", "sai_mat_khau")
    auth.approve_user("shop_moi")
    assert auth.authenticate("shop_moi", "matkhau123")["role"] == "seller"
    with pytest.raises(auth.AuthError):
        auth.register_seller("shop_x", "matkhau123", "  ")


def test_change_password_needs_old(users):
    auth.create_user("abc", "matkhau123", "seller")
    with pytest.raises(auth.AuthError):
        auth.change_password("abc", "sai_mat_khau", "matkhaumoi1")
    with pytest.raises(auth.AuthError):
        auth.change_password("abc", "matkhau123", "matkhau123")
    auth.change_password("abc", "matkhau123", "matkhaumoi1")
    assert auth.authenticate("abc", "matkhaumoi1") is not None


def test_price_stock_description(tmp_path):
    from app.seller_store import format_price
    s = SellerStore(tmp_path / "store")
    it = s.add_item("shop", b"i", "Áo", "Tshirts", "Men", "White", _vec(0), price=199000, stock=3,
                    description="Cotton 100%", shop_name="Shop A")
    assert (it["price"], it["stock"], it["shop_name"]) == (199000, 3, "Shop A")
    assert format_price(199000) == "199.000 đ" and format_price(0) == "Liên hệ"
    s.update_item(it["item_id"], price=150000, stock=0)
    assert s.get(it["item_id"])["stock"] == 0
    for bad in ({"price": -1}, {"stock": "nhiều"}):
        with pytest.raises(ValueError):
            s.update_item(it["item_id"], **bad)


def test_attributes_from_text():
    from src.serve.parser_v3 import VietnameseQueryParserV3
    from app.seller_store import attributes_from_text
    p = VietnameseQueryParserV3()
    assert attributes_from_text(p, "Đầm dự tiệc nữ màu đỏ") == {"type": "Dresses", "gender": "Women", "colour": "Red"}
    assert attributes_from_text(p, "Túi xách da")["colour"] is None
    assert attributes_from_text(p, "") == {"type": None, "gender": None, "colour": None}


def test_overlay_use_bar_with_type(tmp_path):
    s = SellerStore(tmp_path / "store")
    s.add_item("shop", b"i", "Váy xa", "Dresses", "Women", "Red", _vec(0) + 2 * _vec(2))  # cos ~0.447
    engine = [{"cosine_score": c} for c in (0.9, 0.8)]
    assert overlay_matches(s, _vec(0), engine, target_type="Dresses")  # chỉ xét thuộc tính
    assert overlay_matches(s, _vec(0), engine, target_type="Dresses", use_bar=True) == []
