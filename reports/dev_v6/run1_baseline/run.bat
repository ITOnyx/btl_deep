@echo off
cd /d "%~dp0..\..\.."
chcp 65001 >nul
where py >nul 2>nul && (py -3.12 reports\dev_v6\run1_baseline\run_t2i_test.py || python reports\dev_v6\run1_baseline\run_t2i_test.py) || python reports\dev_v6\run1_baseline\run_t2i_test.py
echo.
echo Xong. Co the dong cua so nay.
pause
