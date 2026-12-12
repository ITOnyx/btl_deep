"""Tạo tài khoản cho app (người bán / quản trị). Mật khẩu nhập ẩn, chỉ lưu bản băm.

    .venv_siglip2\\Scripts\\python.exe scripts\\create_user.py --username admin --role admin
"""
from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.auth import AuthError, create_user, users_path  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--username", required=True)
    ap.add_argument("--role", choices=["seller", "admin"], required=True)
    ap.add_argument("--display-name", default="")
    a = ap.parse_args()
    pw = getpass.getpass("Mật khẩu: ")
    if pw != getpass.getpass("Nhập lại mật khẩu: "):
        print("Hai lần nhập không khớp.")
        return 1
    try:
        u = create_user(a.username, pw, a.role, a.display_name)
    except AuthError as e:
        print(e)
        return 1
    print(f"Đã tạo {u['username']} ({u['role']}) trong {users_path()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
