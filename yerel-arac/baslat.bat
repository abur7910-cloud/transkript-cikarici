@echo off
rem baslat.bat - Araci baslatir; tarayicida otomatik acilir. Kapatmak icin bu pencereyi kapatin.
chcp 65001 >nul
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto calistir
echo.
echo Önce kur.bat'ı çalıştırın ^(sadece bir kez gerekir^).
echo.
pause
exit /b 1

:calistir
echo Araç açılıyor, tarayıcınızda bir sayfa açılacak...
".venv\Scripts\python.exe" app.py
if errorlevel 1 pause
