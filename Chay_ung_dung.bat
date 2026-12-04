@echo off
rem Chạy app Windows (cửa sổ riêng). Dùng khi không có shortcut hoặc cần xem lỗi trong console.
chcp 65001 >nul
cd /d "%~dp0"
rem Mô hình SigLIP2 cần transformers >= 4.49 -> dùng môi trường .venv_siglip2 nếu có (xem checkpoint.python_env trong config.yaml)
if exist ".venv_siglip2\Scripts\python.exe" (
    ".venv_siglip2\Scripts\python.exe" app\desktop.py
) else (
    python app\desktop.py
)
if errorlevel 1 pause
