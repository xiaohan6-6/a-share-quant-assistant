@echo off
chcp 65001 >nul
title A股量化交易助手 - 本地控制台
cd /d "%~dp0"

echo ========================================================
echo   A股量化交易助手正在启动...
echo   启动后将自动打开浏览器: http://127.0.0.1:8050
echo   （使用期间请不要关闭此黑色窗口，关闭即停止服务）
echo ========================================================
echo.

start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:8050"
python cli.py serve

echo.
echo 服务已停止。如果上面有报错，请截图或复制信息发给我排查。
pause
