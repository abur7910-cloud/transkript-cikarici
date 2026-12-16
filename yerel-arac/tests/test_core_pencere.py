# core.py: uzun kaydı parçalara (pencerelere) bölme ve çıktı dosyası yazma testleri.
# Çalıştırmak için: cd yerel-arac && python -m pytest -q
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core  # noqa: E402
from core import (  # noqa: E402
    drop_boundary_duplicates,
    plan_windows,
    speech_gaps,
    write_outputs,
)

DK = 60  # bir dakika (saniye)


# ---------- plan_windows ----------
def test_kisa_kayit_tek_pencere():
    assert plan_windows(10 * DK, []) == [(0, 10 * DK)]
    # sınır: hedef + esneklik (25 + 5 = 30 dk) kadar olan kayıt bölünmez
    assert plan_windows(30 * DK, []) == [(0, 30 * DK)]


def test_bos_kayit_pencere_yok():
    assert plan_windows(0, []) == []


def test_sessizlik_yoksa_hedefte_zorla_kesilir():
    assert plan_windows(60 * DK, []) == [(0, 25 * DK), (25 * DK, 50 * DK), (50 * DK, 60 * DK)]


def test_hedefe_en_yakin_sessizligin_ortasindan_kesilir():
    sessizlikler = [(20 * DK, 20 * DK + 2), (24 * DK, 24 * DK + 4), (40 * DK, 40 * DK + 2)]
    pencereler = plan_windows(50 * DK, sessizlikler)
    # 25. dakikaya en yakın sessizlik 24:00–24:04, ortası 24:02.
    assert pencereler[0] == (0, 24 * DK + 2)
    # Sonraki hedef 24:02 + 25 dk = 49:02; 44:02–54:02 aralığında sessizlik yok.
    # Kalan 25:58 dk, 30 dk'dan kısa olduğu için tek pencere kalır.
    assert pencereler[1:] == [(24 * DK + 2, 50 * DK)]


def test_aralik_disindaki_sessizlik_kullanilmaz():
    # 19:00 sessizliği hedefin (25:00) 5 dk'dan uzağında: zorla kesilir.
    assert plan_windows(40 * DK, [(19 * DK, 19 * DK + 2)])[0] == (0, 25 * DK)


def test_hedeften_sonraki_sessizlik_de_kullanilir():
    assert plan_windows(40 * DK, [(27 * DK, 27 * DK + 2)])[0] == (0, 27 * DK + 1)


def test_pencereler_bitisik_ve_tum_kaydi_kaplar():
    sure = 3 * 3600 + 17
    sessizlikler = [(t, t + 3) for t in range(100, sure, 731)]
    pencereler = plan_windows(sure, sessizlikler)
    assert pencereler[0][0] == 0 and pencereler[-1][1] == sure
    for (_, son), (bas, _) in zip(pencereler, pencereler[1:]):
        assert son == bas
    for bas, son in pencereler:
        assert 0 < son - bas <= 30 * DK


def test_ayarlanabilir_hedef_ve_esneklik():
    assert plan_windows(100, [], window_sec=40, slack_sec=10) == [(0, 40), (40, 80), (80, 100)]


def test_zorla_kesimde_verilen_fonksiyon_kesim_noktasini_secer():
    # Sessizlik yoksa kesim noktasını forced_cut(hedef) belirler (ör. en sessiz an).
    hedefler = []

    def en_sessiz(hedef):
        hedefler.append(hedef)
        return hedef - 7
    assert plan_windows(60 * DK, [], forced_cut=en_sessiz) == [
        (0, 25 * DK - 7), (25 * DK - 7, 50 * DK - 14), (50 * DK - 14, 60 * DK)]
    assert hedefler == [25 * DK, 50 * DK - 7]


def test_zorla_kesim_fonksiyonu_sessizlik_varsa_cagrilmaz():
    def cagrilmamali(hedef):
        raise AssertionError("sessizlik varken çağrıldı")
    assert plan_windows(40 * DK, [(27 * DK, 27 * DK + 2)],
                        forced_cut=cagrilmamali)[0] == (0, 27 * DK + 1)


def test_zorla_kesim_pencere_disina_cikarsa_hedef_kullanilir():
    # Kesim pencere başından önceye ya da kaydın sonuna taşamaz.
    assert plan_windows(100, [], window_sec=40, slack_sec=10,
                        forced_cut=lambda hedef: -5) == [(0, 40), (40, 80), (80, 100)]
    assert plan_windows(100, [], window_sec=40, slack_sec=10,
                        forced_cut=lambda hedef: 100)[0] == (0, 40)


# ---------- speech_gaps ----------
def test_konusma_araliklarindan_sessizlikler():
    # VAD örnek (sample) numarası verir; 16 kHz'de 16000 örnek = 1 sn.
    konusma = [{"start": 16000, "end": 32000}, {"start": 64000, "end": 80000}]
    assert speech_gaps(konusma, 16000, 10.0) == [(0.0, 1.0), (2.0, 4.0), (5.0, 10.0)]


def test_konusma_yoksa_tum_kayit_sessiz():
    assert speech_gaps([], 16000, 7.5) == [(0.0, 7.5)]


def test_bitisik_konusmalar_arasinda_bos_sessizlik_yok():
    konusma = [{"start": 0, "end": 16000}, {"start": 16000, "end": 160000}]
    assert speech_gaps(konusma, 16000, 10.0) == []


def test_dilimlerden_gelen_ortusen_konusmalar_birlesir():
    # VAD dilimleri üst üste biner: aynı konuşma iki dilimden de gelir ve sıra
    # bozulabilir. Sessizlik, konuşmaların BİRLEŞİMİNİN dışında kalan yerlerdir.
    sr = 16000
    birinci_dilim = [{"start": 0, "end": 1 * sr}, {"start": 3 * sr, "end": 5 * sr}]
    ikinci_dilim = [{"start": int(2.5 * sr), "end": 4 * sr}, {"start": 7 * sr, "end": 8 * sr}]
    assert speech_gaps(birinci_dilim + ikinci_dilim, sr, 10.0) == [
        (1.0, 2.5), (5.0, 7.0), (8.0, 10.0)]


# ---------- drop_boundary_duplicates ----------
def k(text, start, end):
    return {"text": text, "start": start, "end": end}


def test_pencere_sinirinda_tekrar_eden_kelime_atilir():
    onceki = [k("bugün", 9.0, 9.6), k("hava", 9.7, 10.2)]
    yeni = [k("Hava,", 10.0, 10.3), k("çok", 10.4, 10.6), k("güzel", 10.7, 11.0)]
    # "Hava," büyük harf/noktalama farkıyla aynı kelime ve 10,2 - 0,05'ten önce başlıyor.
    assert drop_boundary_duplicates(onceki, yeni) == yeni[1:]


def test_ayni_metin_ama_gec_baslarsa_atilmaz():
    onceki = [k("hava", 9.7, 10.2)]
    yeni = [k("hava", 10.15, 10.5)]  # 10,15 >= 10,2 - 0,05: gerçek tekrar sayılır
    assert drop_boundary_duplicates(onceki, yeni) == yeni


def test_farkli_kelime_ortusse_de_atilmaz():
    onceki = [k("hava", 9.7, 10.2)]
    yeni = [k("güzel", 10.0, 10.4)]
    assert drop_boundary_duplicates(onceki, yeni) == yeni


def test_sadece_sinirdaki_kelimelere_bakilir():
    # İlk tutulan kelimeden sonra kontrol biter; pencerenin içi olduğu gibi kalır.
    onceki = [k("evet", 9.0, 10.0)]
    yeni = [k("evet", 9.5, 10.1), k("tamam", 10.2, 10.5), k("evet", 9.6, 10.6)]
    assert drop_boundary_duplicates(onceki, yeni) == yeni[1:]


def test_onceki_bossa_hepsi_kalir():
    yeni = [k("merhaba", 0.0, 0.5)]
    assert drop_boundary_duplicates([], yeni) == yeni
    assert drop_boundary_duplicates([k("a", 0, 1)], []) == []


# ---------- write_outputs ----------
def test_cikti_dosyalari_yazilir_utf8_ve_lf(tmp_path):
    klasor = tmp_path / "yeni klasör"
    txt, srt = write_outputs(klasor, "10. Hafta Toplantı", "satır1\nsatır2", "1\nŞ\n")
    assert txt == klasor / "10. Hafta Toplantı-transkript.txt"
    assert srt == klasor / "10. Hafta Toplantı-transkript.srt"
    assert txt.read_bytes() == "satır1\nsatır2".encode("utf-8")
    assert srt.read_bytes() == "1\nŞ\n".encode("utf-8")


def test_cikti_ustune_yazar_benzersiz_degilse(tmp_path):
    write_outputs(tmp_path, "a", "eski", "eski")
    txt, _ = write_outputs(tmp_path, "a", "yeni", "yeni")
    assert txt.name == "a-transkript.txt" and txt.read_text(encoding="utf-8") == "yeni"


def test_cikti_benzersiz_ad_alir(tmp_path):
    write_outputs(tmp_path, "a", "1", "1", unique=True)
    (tmp_path / "a-transkript (2).srt").write_text("x", encoding="utf-8")  # sadece srt var
    txt, srt = write_outputs(tmp_path, "a", "3", "3", unique=True)
    # (2)'nin srt'si dolu olduğu için txt/srt çifti (3) olur, eşleşen adlarla.
    assert (txt.name, srt.name) == ("a-transkript (3).txt", "a-transkript (3).srt")
    assert (tmp_path / "a-transkript.txt").read_text(encoding="utf-8") == "1"


def test_cikti_yazilamazsa_oserror(tmp_path):
    engel = tmp_path / "dosya"
    engel.write_text("x")
    with pytest.raises(OSError):
        write_outputs(engel / "alt", "a", "t", "s")


def test_cikti_klasoru_yerel_arac_altinda(monkeypatch):
    # conftest testlerde bunu geçici klasöre çevirir; undo() asıl değeri geri getirir.
    monkeypatch.undo()
    assert core.CIKTI_KLASORU == Path(core.__file__).resolve().parent / "ciktilar"
