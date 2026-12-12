@echo off
cd /d "%~dp0..\..\.."
chcp 65001 >nul
echo Hay TAT app Streamlit truoc khi chay (tranh tranh chap GPU).
where py >nul 2>nul && (py -3.12 reports\dev_v6\run3_all_queries\run_all.py || python reports\dev_v6\run3_all_queries\run_all.py) || python reports\dev_v6\run3_all_queries\run_all.py
echo.
echo Xong. Co the dong cua so nay.
pause
