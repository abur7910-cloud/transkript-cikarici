@echo off
rem Siteyi bu bilgisayarda denemek icin kucuk bir sunucu acar (internete acmaz).
rem Neden gerekli? index.html'e cift tiklayinca tarayici model dosyalarini engeller.
cd /d "%~dp0"
where py >nul 2>nul && (set "PYTHON=py") || (set "PYTHON=python")
echo.
echo   Site aciliyor: http://localhost:8123
echo   Isin bitince bu pencereyi kapat.
echo.
start "" http://localhost:8123
%PYTHON% -c "import http.server as h; H=h.SimpleHTTPRequestHandler; H.extensions_map.update({'.js':'text/javascript','.css':'text/css'}); h.test(H, h.ThreadingHTTPServer, port=8123, bind='127.0.0.1')"
echo.
echo   Sunucu acilamadi. Python kurulu mu, bu pencere iki kez mi acildi?
pause
