@echo off
cd /d "%~dp0..\..\.."
chcp 65001 >nul
where py >nul 2>nul && (py -3.12 reports\dev_v6\run2_final\run_final.py || python reports\dev_v6\run2_final\run_final.py) || python reports\dev_v6\run2_final\run_final.py
echo.
echo Xong. Co the dong cua so nay.
pause
