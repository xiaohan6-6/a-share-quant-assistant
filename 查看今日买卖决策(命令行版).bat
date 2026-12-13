@echo off
chcp 65001 >nul
title A股每日买卖决策简报
cd /d "%~dp0"
python cli.py decide --pool watchlist --style balanced --max-holdings 3 --source auto
echo.
pause
