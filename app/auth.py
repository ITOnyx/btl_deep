"""Tài khoản và phân quyền cho người bán / quản trị.

- Người mua không cần đăng nhập.
- Tài khoản lưu ở data/app_users.json (đổi bằng biến môi trường FASHIONSEARCH_USERS): chỉ lưu salt + băm
  PBKDF2-SHA256 (200.000 vòng), không bao giờ lưu mật khẩu thô.
- Tạo tài khoản quản trị đầu tiên: python scripts/create_user.py --username admin --role admin
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROLES = ("seller", "admin")
ROLE_VI = {"seller": "Người bán", "admin": "Quản trị"}
PBKDF2_ROUNDS = 200_000
USERNAME_RE = re.compile(r"^[a-z0-9_]{3,32}$")
MIN_PASSWORD = 8
MAX_FAILS = 5
LOCK_SECONDS = 60
_LOCK = threading.Lock()


class AuthError(ValueError):
    """Lỗi nghiệp vụ tài khoản (thông báo tiếng Việt hiển thị được cho người dùng)."""


def users_path() -> Path:
    env = os.environ.get("FASHIONSEARCH_USERS")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "data" / "app_users.json"


def hash_password(password: str, salt: Optional[bytes] = None) -> Dict[str, str]:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ROUNDS)
    return {"salt": salt.hex(), "hash": digest.hex()}


def verify_password(password: str, record: Dict[str, Any]) -> bool:
    try:
        salt = bytes.fromhex(record["salt"])
        expected = bytes.fromhex(record["hash"])
    except (KeyError, ValueError, TypeError):
        return False
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ROUNDS)
    return hmac.compare_digest(digest, expected)


def _load(path: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    p = path or users_path()
    if not p.is_file():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def _save(users: Dict[str, Dict[str, Any]], path: Optional[Path] = None) -> None:
    p = path or users_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".users_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(users, f, ensure_ascii=False, indent=2)
        os.replace(tmp, p)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _check_username(username: str) -> str:
    u = (username or "").strip().lower()
    if not USERNAME_RE.match(u):
        raise AuthError("Tên đăng nhập phải dài 3–32 ký tự, chỉ gồm chữ thường không dấu, số và dấu gạch dưới.")
    return u


def _check_password(password: str) -> None:
    if not password or len(password) < MIN_PASSWORD:
        raise AuthError(f"Mật khẩu phải có ít nhất {MIN_PASSWORD} ký tự.")


def create_user(username: str, password: str, role: str, display_name: str = "",
                path: Optional[Path] = None, status: str = "active") -> Dict[str, Any]:
    """status: "active" hoặc "pending" (người bán tự đăng ký, chờ quản trị duyệt)."""
    u = _check_username(username)
    _check_password(password)
    if role not in ROLES:
        raise AuthError("Vai trò không hợp lệ.")
    with _LOCK:
        users = _load(path)
        if u in users:
            raise AuthError(f"Tên đăng nhập “{u}” đã tồn tại.")
        users[u] = {"role": role, "status": "pending" if status == "pending" else "active",
                    "display_name": (display_name or u).strip()[:60],
                    "created_at": dt.datetime.now().isoformat(timespec="seconds"), **hash_password(password)}
        _save(users, path)
    return public_user(u, users[u])


def public_user(username: str, rec: Dict[str, Any]) -> Dict[str, Any]:
    return {"username": username, "role": rec.get("role"), "display_name": rec.get("display_name") or username,
            "created_at": rec.get("created_at"), "status": rec.get("status", "active")}


def authenticate(username: str, password: str, path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    u = (username or "").strip().lower()
    rec = _load(path).get(u)
    if rec is None:
        hash_password(password or "")  # cùng thời gian xử lý khi tên không tồn tại
        return None
    if not verify_password(password or "", rec) or rec.get("status", "active") != "active":
        return None
    return public_user(u, rec)


def is_pending(username: str, password: str, path: Optional[Path] = None) -> bool:
    """Đúng mật khẩu nhưng tài khoản chưa được duyệt (chỉ báo "chờ duyệt" khi đã đúng mật khẩu)."""
    rec = _load(path).get((username or "").strip().lower())
    return rec is not None and rec.get("status") == "pending" and verify_password(password or "", rec)


def register_seller(username: str, password: str, display_name: str, path: Optional[Path] = None) -> Dict[str, Any]:
    """Người bán tự đăng ký: tài khoản ở trạng thái chờ duyệt, chưa đăng nhập được."""
    if not (display_name or "").strip():
        raise AuthError("Hãy nhập tên cửa hàng.")
    return create_user(username, password, "seller", display_name, path=path, status="pending")


def approve_user(username: str, path: Optional[Path] = None) -> None:
    with _LOCK:
        users = _load(path)
        if username not in users:
            raise AuthError("Không có tài khoản này.")
        users[username]["status"] = "active"
        _save(users, path)


def change_password(username: str, old: str, new: str, path: Optional[Path] = None) -> None:
    """Người dùng tự đổi mật khẩu: phải nhập đúng mật khẩu cũ."""
    rec = _load(path).get(username)
    if rec is None or not verify_password(old or "", rec):
        raise AuthError("Mật khẩu hiện tại không đúng.")
    if old == new:
        raise AuthError("Mật khẩu mới phải khác mật khẩu hiện tại.")
    set_password(username, new, path)


def list_users(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    return [public_user(u, r) for u, r in sorted(_load(path).items())]


def has_admin(path: Optional[Path] = None) -> bool:
    return any(r.get("role") == "admin" and r.get("status", "active") == "active" for r in _load(path).values())


def set_password(username: str, password: str, path: Optional[Path] = None) -> None:
    _check_password(password)
    with _LOCK:
        users = _load(path)
        if username not in users:
            raise AuthError("Không có tài khoản này.")
        users[username].update(hash_password(password))
        _save(users, path)


def delete_user(username: str, path: Optional[Path] = None) -> None:
    with _LOCK:
        users = _load(path)
        rec = users.get(username)
        if rec is None:
            raise AuthError("Không có tài khoản này.")
        if rec.get("role") == "admin" and sum(1 for r in users.values() if r.get("role") == "admin") <= 1:
            raise AuthError("Không thể xóa tài khoản quản trị cuối cùng.")
        del users[username]
        _save(users, path)


# ---------------------------------------------------------------- phiên Streamlit
SESSION_KEY = "auth_user"


def current_user() -> Optional[Dict[str, Any]]:
    import streamlit as st
    return st.session_state.get(SESSION_KEY)


def logout() -> None:
    import streamlit as st
    st.session_state.pop(SESSION_KEY, None)


def login_form(key: str = "login") -> Optional[Dict[str, Any]]:
    """Form đăng nhập; khóa 60 giây sau 5 lần sai liên tiếp trong phiên. Trả về user khi đăng nhập thành công."""
    import streamlit as st
    if not has_admin():
        st.info("Chưa có tài khoản quản trị. Mở cửa sổ lệnh tại thư mục dự án và chạy:\n\n"
                "`.venv_siglip2\\Scripts\\python.exe scripts\\create_user.py --username admin --role admin`")
    locked_until = st.session_state.get("auth_locked_until", 0.0)
    if time.time() < locked_until:
        st.error(f"Sai mật khẩu quá {MAX_FAILS} lần. Thử lại sau {int(locked_until - time.time()) + 1} giây.")
        return None
    with st.form(key):
        username = st.text_input("Tên đăng nhập")
        password = st.text_input("Mật khẩu", type="password")
        ok = st.form_submit_button("Đăng nhập", type="primary")
    if not ok:
        return None
    user = authenticate(username, password)
    if user is None and is_pending(username, password):
        st.warning("Tài khoản đang chờ quản trị duyệt. Bạn sẽ đăng nhập được sau khi được duyệt.")
        return None
    if user is None:
        fails = st.session_state.get("auth_fails", 0) + 1
        st.session_state["auth_fails"] = fails
        if fails >= MAX_FAILS:
            st.session_state["auth_locked_until"] = time.time() + LOCK_SECONDS
            st.session_state["auth_fails"] = 0
        st.error("Tên đăng nhập hoặc mật khẩu không đúng.")
        return None
    st.session_state["auth_fails"] = 0
    st.session_state[SESSION_KEY] = user
    return user


def require_role(*roles: str) -> Dict[str, Any]:
    """Dừng trang (st.stop) nếu chưa đăng nhập hoặc sai vai trò; hiện form đăng nhập ngay tại chỗ."""
    import streamlit as st
    user = current_user()
    if user and user.get("role") in roles:
        return user
    if user:
        st.error(f"Tài khoản “{user['username']}” ({ROLE_VI.get(user['role'], user['role'])}) "
                 "không có quyền mở trang này.")
        st.button("Đăng xuất", on_click=logout, key="auth_logout_denied")
        st.stop()
    st.markdown("### Đăng nhập")
    st.caption("Trang này dành cho " + " / ".join(ROLE_VI[r].lower() for r in roles) + ".")
    if login_form(key=f"login_{'_'.join(roles)}"):
        st.rerun()
    st.stop()
    raise RuntimeError("unreachable")


def account_bar() -> None:
    """Dòng nhỏ: tên + vai trò + Đăng xuất (khi đã đăng nhập)."""
    import streamlit as st
    user = current_user()
    if not user:
        return
    c1, c2 = st.columns([5, 1], vertical_alignment="center")
    c1.caption(f"Đang đăng nhập: **{user['display_name']}** ({ROLE_VI.get(user['role'], user['role'])})")
    c2.button("Đăng xuất", on_click=logout, key="auth_logout_bar", use_container_width=True)


def account_tab(user: Dict[str, Any]) -> None:
    """Tab tài khoản: thông tin + tự đổi mật khẩu."""
    import html

    import streamlit as st
    st.markdown(f"Tên đăng nhập: `{user['username']}` · Tên hiển thị: **{html.escape(user['display_name'])}**")
    with st.form("acc_pw", clear_on_submit=True):
        st.markdown("**Đổi mật khẩu**")
        old = st.text_input("Mật khẩu hiện tại", type="password")
        new = st.text_input("Mật khẩu mới (≥ 8 ký tự)", type="password")
        new2 = st.text_input("Nhập lại mật khẩu mới", type="password")
        if st.form_submit_button("Đổi mật khẩu", type="primary"):
            try:
                if new != new2:
                    raise AuthError("Hai lần nhập mật khẩu mới không khớp.")
                change_password(user["username"], old, new)
                st.success("Đã đổi mật khẩu.")
            except AuthError as e:
                st.error(str(e))
