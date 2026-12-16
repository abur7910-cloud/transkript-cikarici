# app.py testleri: gerçek model ve tarayıcı YOK. pipeline.run sahte bir fonksiyonla
# değiştirilir; Blocks kurulur ama launch edilmez.
# Çalıştırmak için: cd yerel-arac && python -m pytest -q
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402
import pipeline  # noqa: E402

ORNEK = [
    {"speaker": 0, "start": 0.0, "end": 4.0, "text": "Merhaba, toplantıyı başlatalım."},
    {"speaker": 1, "start": 4.5, "end": 9.0, "text": "Günaydın, gündem nedir?"},
]
TURKCE_AD = "10. Hafta-…Toplantı Kaydı.mp4"


def _sahte_run(sonuc=None, hata=None, cagrilar=None):
    def run(path, language="tr", num_speakers=None, model="large-v3", progress=None):
        if cagrilar is not None:
            cagrilar.append(dict(path=path, language=language, num_speakers=num_speakers,
                                 model=model))
        if progress:
            progress(0.5, "Konuşma metne dökülüyor…")
        if hata:
            raise hata
        return sonuc
    return run


def test_build_app_kurulur():
    assert app.build_app() is not None


def test_basarili_calisma_txt_srt_ve_metin(monkeypatch):
    cagrilar, ilerleme = [], []
    monkeypatch.setattr(pipeline, "run", _sahte_run(
        {"segments": ORNEK, "device": "cuda", "duration": 9.0}, cagrilar=cagrilar))
    durum, metin, txt, srt = app.isle(
        f"/x/{TURKCE_AD}", "Almanca", "Hızlı (large-v3-turbo)", "3",
        progress=lambda oran, desc=None: ilerleme.append((oran, desc)))

    assert cagrilar == [dict(path=f"/x/{TURKCE_AD}", language="de", num_speakers=3,
                             model="large-v3-turbo")]
    assert ilerleme == [(0.5, "Konuşma metne dökülüyor…")]
    assert metin == ("[00:00] Kişi 1: Merhaba, toplantıyı başlatalım.\n"
                     "[00:04] Kişi 2: Günaydın, gündem nedir?")
    assert Path(txt).read_text(encoding="utf-8") == metin
    assert Path(txt).name == "10. Hafta-…Toplantı Kaydı.txt"
    srt_icerik = Path(srt).read_text(encoding="utf-8")
    assert "1\n00:00:00,000 --> 00:00:04,000\nKişi 1: Merhaba" in srt_icerik
    assert Path(srt).suffix == ".srt"
    assert "Tamamlandı" in durum and "ekran kartıyla" in durum


def test_varsayilanlar_turkce_otomatik(monkeypatch):
    cagrilar = []
    monkeypatch.setattr(pipeline, "run", _sahte_run(
        {"segments": ORNEK, "device": "cpu", "duration": 9.0}, cagrilar=cagrilar))
    durum, *_ = app.isle("a.mp3", "Türkçe", "Doğru (large-v3)", "Otomatik", progress=lambda *a, **k: None)
    assert cagrilar[0]["language"] == "tr" and cagrilar[0]["num_speakers"] is None
    assert cagrilar[0]["model"] == "large-v3"
    assert "işlemciyle" in durum


def test_kullanici_hatasi_mesaji_gosterilir(monkeypatch):
    monkeypatch.setattr(pipeline, "run", _sahte_run(hata=pipeline.KullaniciHatasi("Token yok.")))
    durum, metin, txt, srt = app.isle("a.mp3", "Türkçe", "Doğru (large-v3)", "Otomatik",
                                      progress=lambda *a, **k: None)
    assert durum == "Token yok." and metin == "" and txt is None and srt is None


def test_beklenmeyen_hata_cokmez_ekranda_sadece_turkce(monkeypatch, capsys):
    monkeypatch.setattr(pipeline, "run", _sahte_run(hata=ValueError("bozuk")))
    durum, _, txt, _ = app.isle("a.mp3", "Türkçe", "Doğru (large-v3)", "Otomatik",
                                progress=lambda *a, **k: None)
    # Ekranda sadece Türkçe mesaj; İngilizce hata türü/metni ekrana girmez.
    assert durum == ("Beklenmeyen bir hata oluştu. Ayrıntı siyah pencerede yazıyor; "
                     "ekran görüntüsünü gönder.")
    assert "ValueError" not in durum and "bozuk" not in durum and txt is None
    # Ayrıntı (İngilizce tür ve mesaj) sadece konsola, stderr'e yazılır.
    cikti = capsys.readouterr()
    assert "ValueError: bozuk" in cikti.err and "ValueError" not in cikti.out


def test_sessiz_kayit(monkeypatch):
    monkeypatch.setattr(pipeline, "run", _sahte_run({"segments": [], "device": "cpu", "duration": 5.0}))
    durum, metin, txt, srt = app.isle("a.mp3", "Türkçe", "Doğru (large-v3)", "Otomatik",
                                      progress=lambda *a, **k: None)
    assert durum == "Konuşma bulunamadı." and txt is None and srt is None


def test_dosya_secilmediyse_uyarir():
    durum, _, txt, _ = app.isle(None, "Türkçe", "Doğru (large-v3)", "Otomatik")
    assert "dosyası seçin" in durum and txt is None


def test_gradio_istatistigi_import_oncesi_kapatilir():
    """app.py içe aktarılınca GRADIO_ANALYTICS_ENABLED=False olmalı (gradio'dan önce).
    Ayrı bir Python süreci kullanırız; bu süreçte conftest.py'nin ayarı yoktur."""
    import os
    import subprocess

    ortam = {k: v for k, v in os.environ.items() if k != "GRADIO_ANALYTICS_ENABLED"}
    ortam["HF_HUB_OFFLINE"] = "1"
    kod = ("import os, app, gradio.analytics as a; "
           "print(os.environ['GRADIO_ANALYTICS_ENABLED'], a.analytics_enabled())")
    cikti = subprocess.run([sys.executable, "-c", kod], cwd=Path(app.__file__).parent,
                           env=ortam, capture_output=True, text=True, timeout=300)
    assert cikti.returncode == 0, cikti.stderr
    assert cikti.stdout.split()[-2:] == ["False", "False"]


# ---------------------------------------------------------------------------
# Sabit çıktı klasörü (yerel-arac/ciktilar/) ve yazma hataları
# (conftest.py testlerde core.CIKTI_KLASORU'nu geçici bir klasöre çevirir.)
# ---------------------------------------------------------------------------

def _basarili(monkeypatch):
    monkeypatch.setattr(pipeline, "run", _sahte_run(
        {"segments": ORNEK, "device": "cuda", "duration": 9.0}))
    return app.isle(f"/x/{TURKCE_AD}", "Türkçe", "Doğru (large-v3)", "Otomatik",
                    progress=lambda *a, **k: None)


def test_ciktilar_klasorune_de_yazilir_ve_yol_gosterilir(monkeypatch, gecici_cikti_klasoru):
    durum, metin, _, _ = _basarili(monkeypatch)
    txt = gecici_cikti_klasoru / "10. Hafta-…Toplantı Kaydı-transkript.txt"
    srt = gecici_cikti_klasoru / "10. Hafta-…Toplantı Kaydı-transkript.srt"
    assert txt.read_bytes().decode("utf-8") == metin
    assert srt.read_text(encoding="utf-8").startswith("1\n00:00:00,000 --> ")
    assert str(txt) in durum and str(srt) in durum


def test_ciktilar_ustune_yazmaz_benzersiz_ad(monkeypatch, gecici_cikti_klasoru):
    _basarili(monkeypatch)
    durum, *_ = _basarili(monkeypatch)
    ikinci = gecici_cikti_klasoru / "10. Hafta-…Toplantı Kaydı-transkript (2).txt"
    assert ikinci.exists() and str(ikinci) in durum


def test_ciktilar_yazilamazsa_indirme_yine_calisir(monkeypatch, tmp_path):
    engel = tmp_path / "dosya"
    engel.write_text("x")
    monkeypatch.setattr(app.core, "CIKTI_KLASORU", engel / "ciktilar")  # klasör açılamaz
    durum, metin, txt, srt = _basarili(monkeypatch)
    assert Path(txt).read_text(encoding="utf-8") == metin and Path(srt).exists()
    assert "Tamamlandı" in durum and "kaydedilemedi" in durum


def test_hicbir_dosya_yazilamazsa_metin_yine_gosterilir(monkeypatch, tmp_path):
    engel = tmp_path / "dosya"
    engel.write_text("x")
    monkeypatch.setattr(app.core, "CIKTI_KLASORU", engel / "ciktilar")

    def yazamaz(*a, **k):
        raise PermissionError("izin yok")
    monkeypatch.setattr(app.tempfile, "mkdtemp", yazamaz)
    durum, metin, txt, srt = _basarili(monkeypatch)
    assert metin.startswith("[00:00] Kişi 1:") and txt is None and srt is None
    assert "kaydedilemedi" in durum and "kopyala" in durum


def test_bellek_hatasi_turkce(monkeypatch):
    monkeypatch.setattr(pipeline, "run", _sahte_run(hata=MemoryError()))
    durum, _, txt, _ = app.isle("a.mp3", "Türkçe", "Doğru (large-v3)", "Otomatik",
                                progress=lambda *a, **k: None)
    assert durum == pipeline.MESAJ_BELLEK and txt is None


def test_sadece_gecici_dosya_yazilamazsa_kalici_yol_gosterilir(monkeypatch, gecici_cikti_klasoru):
    def yazamaz(*a, **k):
        raise PermissionError("izin yok")
    monkeypatch.setattr(app.tempfile, "mkdtemp", yazamaz)
    durum, _, txt, _ = _basarili(monkeypatch)
    assert txt is None and "yukarıdaki yoldan" in durum
    assert str(gecici_cikti_klasoru / "10. Hafta-…Toplantı Kaydı-transkript.txt") in durum


# ---------------------------------------------------------------------------
# Video oynatıcı, tıklanabilir transkript ve isim değiştirme
# ---------------------------------------------------------------------------

def test_medya_guncelle_video_ve_ses():
    v, s = app.medya_guncelle("C:/x/Toplantı Kaydı.MP4")
    assert v["visible"] is True and v["value"].endswith(".MP4") and s["visible"] is False
    v, s = app.medya_guncelle("kayit.m4a")
    assert v["visible"] is False and s["visible"] is True and s["value"] == "kayit.m4a"
    v, s = app.medya_guncelle(None)
    assert v["visible"] is False and s["visible"] is False


def test_transkript_html_tiklanabilir_ve_kacislanmis():
    segs = [{"speaker": 0, "start": 75.4, "end": 80, "text": "a < b & c"}]
    h = app.transkript_html(segs, {0: "<Hoca>"})
    assert 'data-start="75.40"' in h and "[01:15]" in h
    assert "a &lt; b &amp; c" in h and "&lt;Hoca&gt;:" in h and "<Hoca>" not in h
    assert app.transkript_html([]) == ""


def test_isle_arayuz_secenek_ve_durum(monkeypatch, gecici_cikti_klasoru):
    monkeypatch.setattr(pipeline, "run", _sahte_run(
        {"segments": ORNEK, "device": "cuda", "duration": 9.0}))
    durum, metin, txt, srt, html_, kisi_sec, bilgi = app.isle_arayuz(
        f"/x/{TURKCE_AD}", "Türkçe", "Doğru (large-v3)", "Otomatik",
        progress=lambda *a, **k: None)
    assert kisi_sec["choices"] == ["Kişi 1", "Kişi 2"] and kisi_sec["value"] == "Kişi 1"
    assert bilgi["segments"] == ORNEK and bilgi["names"] == {} and bilgi["kalici"]
    assert 'data-start="4.50"' in html_


def test_ad_degistir_metni_ve_dosyalari_gunceller(monkeypatch, gecici_cikti_klasoru):
    monkeypatch.setattr(pipeline, "run", _sahte_run(
        {"segments": ORNEK, "device": "cuda", "duration": 9.0}))
    *_, bilgi = app.isle_arayuz(f"/x/{TURKCE_AD}", "Türkçe", "Doğru (large-v3)",
                                "Otomatik", progress=lambda *a, **k: None)
    mesaj, metin, txt, srt, html_, kisi_sec, bilgi2 = app.ad_degistir(bilgi, "Kişi 2", " Hoca ")
    assert "[00:04] Hoca: Günaydın" in metin and "Kişi 1: Merhaba" in metin
    assert Path(txt).read_text(encoding="utf-8") == metin
    assert "Hoca: Günaydın" in Path(srt).read_text(encoding="utf-8")
    assert Path(bilgi["kalici"][0]).read_text(encoding="utf-8") == metin  # ciktilar/ güncel
    assert kisi_sec["choices"] == ["Kişi 1", "Hoca"] and kisi_sec["value"] == "Hoca"
    assert bilgi2["names"] == {1: "Hoca"} and bilgi["names"] == {}  # eski durum değişmez
    # Değiştirilmiş adı tekrar seçip boş ad verince "Kişi 2"ye döner.
    _, metin3, *_, bilgi3 = app.ad_degistir(bilgi2, "Hoca", "")
    assert "Kişi 2: Günaydın" in metin3 and bilgi3["names"] == {}


def test_ad_degistir_sonuc_yokken_uyarir():
    mesaj, *_, bilgi = app.ad_degistir(None, "Kişi 1", "Ali")
    assert mesaj == "Önce bir kayıt işleyin." and bilgi is None
