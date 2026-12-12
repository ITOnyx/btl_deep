@echo off
cd /d "%~dp0..\.."
chcp 65001 >nul
where py >nul 2>nul && (py -3.12 src\eval\dev_v6\build_cache.py || python src\eval\dev_v6\build_cache.py) || python src\eval\dev_v6\build_cache.py
echo.
echo Xong. Co the dong cua so nay.
pause
