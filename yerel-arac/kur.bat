@echo off
rem ============================================================================
rem  kur.bat - Yerel transkript aracini TEK SEFER kurar.
rem  Ne yapar: Python sanal ortami (.venv) acar, ekran karti destekli PyTorch'u
rem  ve diger paketleri kurar, .env dosyasini hazirlar.
rem  Not: Bu dosya bilerek sade tutuldu (parantezli bloklar yok); cmd Turkce
rem  karakterlerde ve parantezlerde kolay sasirdigi icin.
rem ============================================================================
chcp 65001 >nul
rem Bu dosyanin bulundugu klasore gec (cift tiklayinca baska klasorde acilabilir).
cd /d "%~dp0"
echo.
echo === Konuşmacı Transkript - Kurulum ===
echo.

rem --- 1) Python'u bul: once py ile 3.12, olmazsa 3.11 -------------------------
rem PYKOMUT: Python'u calistiran komut, ornegin "py -3.12" ya da "python".
set "PYKOMUT="
py -3.12 --version >nul 2>&1
if not errorlevel 1 set "PYKOMUT=py -3.12"
if defined PYKOMUT goto python_tamam
py -3.11 --version >nul 2>&1
if not errorlevel 1 set "PYKOMUT=py -3.11"
if defined PYKOMUT goto python_tamam

rem --- py baslaticisi yoksa: PATH'teki "python" komutunu dene ------------------
rem "python --version" ornegin "Python 3.12.4" yazar. Ikinci kelimeyi (3.12.4)
rem PYTAM'a, ilk iki parcasini (3.12) PYANA'ya aliriz; sadece 3.11 ve 3.12 kabul.
set "PYTAM="
set "PYANA="
for /f "tokens=2" %%v in ('python --version 2^>nul') do set "PYTAM=%%v"
if defined PYTAM for /f "tokens=1,2 delims=." %%a in ("%PYTAM%") do set "PYANA=%%a.%%b"
if "%PYANA%"=="3.12" set "PYKOMUT=python"
if "%PYANA%"=="3.11" set "PYKOMUT=python"
if defined PYKOMUT goto python_tamam

echo [HATA] Python 3.12 ^(ya da 3.11^) bulunamadı.
echo Lütfen https://www.python.org/downloads/ adresinden Python 3.12 indirip kurun.
echo ÖNEMLİ: Kurulumun ilk ekranında "Add python.exe to PATH" kutusunu işaretleyin.
echo Kurulumdan sonra bu dosyayı yeniden çalıştırın.
echo.
pause
exit /b 1

:python_tamam
echo Python bulundu: %PYKOMUT%

rem --- 2) Sanal ortam (.venv): paketler sadece bu klasore kurulur ---------------
if exist ".venv\Scripts\python.exe" goto venv_var
echo Sanal ortam oluşturuluyor...
%PYKOMUT% -m venv .venv
if errorlevel 1 goto hata
:venv_var

echo pip güncelleniyor...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto hata

rem --- 3) PyTorch: ONCE, ekran karti ^(CUDA 12.8^) surumu ---------------------------
rem RTX 5070 (sm_120) en az CUDA 12.8 ister; PyPI'daki varsayilan Windows torch'u
rem sadece islemci surumudur. Bu yuzden torch + torchaudio, cu128 adresinden ve
rem BIRLIKTE kurulur (pyannote.audio 4.x ikisinin de 2.8 veya uzeri olmasini ister).
rem Sonraki "pip install -r requirements.txt" adiminda torch/torchaudio zaten
rem kurulu ve "2.8 veya uzeri" kosulunu sagliyor (surum "2.x.y+cu128"), bu yuzden pip onlari
rem DEGISTIRMEZ ve islemci surumu gelmez. requirements.txt'de torch bilerek yok,
rem av sabitlemesi de orada kalir.
echo PyTorch ^(ekran kartı destekli^) kuruluyor, bu birkaç GB indirir...
".venv\Scripts\python.exe" -m pip install "torch>=2.8" "torchaudio>=2.8" --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto hata
rem Daha once baska bir yolla (or. duz "pip install torch") ISLEMCI surumu kurulduysa
rem pip onu "zaten var" sayip degistirmez. Surum adinda "+cu" yoksa zorla degistiriyoruz.
".venv\Scripts\python.exe" -c "import sys, torch; sys.exit(0 if '+cu' in torch.__version__ else 1)"
if not errorlevel 1 goto torch_tamam
echo Islemci surumu PyTorch bulundu, ekran karti surumuyle degistiriliyor...
".venv\Scripts\python.exe" -m pip install --force-reinstall --no-deps torch torchaudio --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto hata
:torch_tamam

rem --- 4) Diger paketler (faster-whisper, pyannote.audio, gradio ...) ---------
echo Diğer paketler kuruluyor...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto hata

rem --- 5) Ekran karti gorunuyor mu? -------------------------------------------
echo.
echo Ekran kartı kontrolü:
".venv\Scripts\python.exe" -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'EKRAN KARTI BULUNAMADI - araç işlemciyle çalışır ama çok yavaş olur')"

rem --- 6) .env dosyasi: yoksa ornekten kopyala ve Not Defteri'nde ac ------------
if exist ".env" goto env_var
copy ".env.ornek" ".env" >nul
echo.
echo .env dosyası oluşturuldu. Not Defteri açılıyor: HF_TOKEN= yazısının sonuna
echo Hugging Face token'ınızı yapıştırıp kaydedin ^(rehber: README.md^).
start "" notepad ".env"
:env_var

echo.
echo Kurulum tamamlandı. Aracı başlatmak için baslat.bat dosyasını çalıştırın.
echo.
pause
exit /b 0

:hata
echo.
echo [HATA] Kurulum tamamlanamadı. Yukarıdaki hata mesajını okuyun.
echo İnternet bağlantınızı kontrol edip kur.bat'ı yeniden çalıştırabilirsiniz.
echo.
pause
exit /b 1
