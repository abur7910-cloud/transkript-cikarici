# core.py için testler. Çalıştırmak için: cd yerel-arac && python -m pytest -q
# Web sitesindeki test/format.test.js ve test/align.test.js ile aynı vakaları içerir,
# ek olarak paragraf bölme (split_paragraphs) testleri vardır.
import math
import sys
from pathlib import Path

# core.py bir üst klasörde; testin onu bulabilmesi için yolu ekliyoruz.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import (  # noqa: E402
    assign_speakers,
    format_clock,
    format_srt_time,
    renumber_speakers,
    split_paragraphs,
    to_srt,
    to_txt,
)


def plain(segments):
    """Karşılaştırmayı kolaylaştırmak için segmentlerden iç `words` listesini çıkarır."""
    return [{k: v for k, v in s.items() if k != "words"} for s in segments]


# ---------- format ----------
def test_format_clock_dakika_saniye():
    assert format_clock(62) == "01:02"
    assert format_clock(0) == "00:00"
    assert format_clock(62.9) == "01:02"  # kesirli kısım atılır


def test_format_clock_saat_varsa():
    assert format_clock(3723) == "1:02:03"


def test_format_srt_time():
    assert format_srt_time(62.5) == "00:01:02,500"
    assert format_srt_time(0) == "00:00:00,000"
    assert format_srt_time(3723.007) == "01:02:03,007"


def test_to_txt_varsayilan_ve_verilen_ad():
    segs = [{"speaker": 0, "start": 3, "end": 5, "text": "Merhaba"}]
    assert to_txt(segs, {}) == "[00:03] Kişi 1: Merhaba"
    assert to_txt(segs) == "[00:03] Kişi 1: Merhaba"
    assert to_txt(segs, {0: "Ahmet"}) == "[00:03] Ahmet: Merhaba"


def test_to_txt_satirlar_birlesir():
    segs = [
        {"speaker": 0, "start": 3, "end": 5, "text": "Merhaba"},
        {"speaker": 1, "start": 6, "end": 8, "text": "Selam"},
    ]
    assert to_txt(segs, {}) == "[00:03] Kişi 1: Merhaba\n[00:06] Kişi 2: Selam"


def test_to_srt_numarali_bloklar():
    segs = [
        {"speaker": 0, "start": 3, "end": 5, "text": "Merhaba"},
        {"speaker": 1, "start": 6, "end": 8.5, "text": "Selam"},
    ]
    assert to_srt(segs, {}) == (
        "1\n00:00:03,000 --> 00:00:05,000\nKişi 1: Merhaba\n\n"
        "2\n00:00:06,000 --> 00:00:08,500\nKişi 2: Selam\n"
    )
    assert "Ahmet: Merhaba" in to_srt(segs[:1], {0: "Ahmet"})


def test_bos_liste_bos_cikti():
    assert to_txt([], {}) == ""
    assert to_srt([], {}) == ""


# ---------- assign_speakers ----------
def test_iki_konusmaci_basit_ayrim():
    words = [
        {"text": " Merhaba", "start": 0, "end": 0.5},
        {"text": " nasılsın", "start": 0.5, "end": 1},
        {"text": " İyiyim", "start": 1.2, "end": 1.8},
    ]
    turns = [
        {"speaker": 0, "start": 0, "end": 1.1},
        {"speaker": 1, "start": 1.1, "end": 2},
    ]
    assert plain(assign_speakers(words, turns)) == [
        {"speaker": 0, "start": 0, "end": 1, "text": "Merhaba nasılsın"},
        {"speaker": 1, "start": 1.2, "end": 1.8, "text": "İyiyim"},
    ]


def test_bosluktaki_kelime_en_yakin_turne_gider():
    words = [{"text": "selam", "start": 5, "end": 5.4}]
    turns = [
        {"speaker": 0, "start": 0, "end": 1},
        {"speaker": 1, "start": 4, "end": 4.5},
    ]
    assert assign_speakers(words, turns)[0]["speaker"] == 1


def test_coklu_turnde_en_cok_ortusen_kazanir():
    # Kelime iki turn'ün de içinde; ikinci turn ile daha çok örtüşüyor.
    words = [{"text": "x", "start": 1.0, "end": 2.0}]
    turns = [
        {"speaker": 0, "start": 0, "end": 1.55},
        {"speaker": 1, "start": 1.4, "end": 3},
    ]
    assert assign_speakers(words, turns)[0]["speaker"] == 1


def test_turn_listesi_bossa_herkes_0():
    words = [
        {"text": "a", "start": 0, "end": 1},
        {"text": "b", "start": 1, "end": 2},
    ]
    assert plain(assign_speakers(words, [])) == [
        {"speaker": 0, "start": 0, "end": 2, "text": "a b"}
    ]


def test_3_sn_sessizlik_segmenti_boler():
    words = [
        {"text": "bir", "start": 0, "end": 1},
        {"text": "iki", "start": 4, "end": 5},
    ]
    segs = assign_speakers(words, [{"speaker": 0, "start": 0, "end": 5}])
    assert len(segs) == 2
    assert segs[0]["text"] == "bir"
    assert segs[1]["text"] == "iki"


def test_bos_giris_bos_liste():
    assert assign_speakers([], [{"speaker": 0, "start": 0, "end": 1}]) == []
    assert assign_speakers([], []) == []


def test_gecersiz_zaman_damgasi_cokmez():
    words = [
        {"text": "bir", "start": 0, "end": 1},
        {"text": "iki", "start": 1, "end": None},
        {"text": "üç", "start": math.nan, "end": math.nan},
    ]
    segs = assign_speakers(words, [{"speaker": 0, "start": 0, "end": 3}])
    assert len(segs) == 1
    assert segs[0]["text"] == "bir iki üç"
    assert math.isfinite(segs[0]["start"]) and math.isfinite(segs[0]["end"])


def test_gecersiz_baslangic_onceki_bitisi_kullanir():
    # Web sitesindeki align.js ile aynı kural: başlangıç geçersizse önceki
    # kelimenin bitişi (yoksa 0); bitiş ondan önceyse başlangıca çekilir.
    words = [
        {"text": "bir", "start": 0, "end": 2},
        {"text": "iki", "start": None, "end": 2.5},
        {"text": "üç", "start": math.nan, "end": 1.0},
    ]
    segs = assign_speakers(words, [{"speaker": 0, "start": 0, "end": 3}])
    assert segs[0]["words"][1] == {"text": "iki", "start": 2, "end": 2.5}
    assert segs[0]["words"][2] == {"text": "üç", "start": 2.5, "end": 2.5}


def test_ilk_kelimenin_baslangici_gecersizse_sifir():
    segs = assign_speakers([{"text": "a", "start": None, "end": 0.5}], [])
    assert segs[0]["words"][0] == {"text": "a", "start": 0, "end": 0.5}


def test_segmentler_kelime_listesi_tasir():
    words = [{"text": " a", "start": 0, "end": 1}, {"text": " b", "start": 1, "end": 2}]
    segs = assign_speakers(words, [])
    assert [w["text"] for w in segs[0]["words"]] == [" a", " b"]


# ---------- renumber_speakers ----------
def test_renumber_ilk_konusan_0():
    segs = [
        {"speaker": 2, "start": 0, "end": 1, "text": "a"},
        {"speaker": 0, "start": 1, "end": 2, "text": "b"},
        {"speaker": 2, "start": 2, "end": 3, "text": "c"},
        {"speaker": 5, "start": 3, "end": 4, "text": "d"},
    ]
    assert [s["speaker"] for s in renumber_speakers(segs)] == [0, 1, 0, 2]


def test_renumber_girdiyi_degistirmez():
    segs = [{"speaker": 1, "start": 0, "end": 1, "text": "a"}]
    out = renumber_speakers(segs)
    assert out == [{"speaker": 0, "start": 0, "end": 1, "text": "a"}]
    assert segs[0]["speaker"] == 1
    assert out[0] is not segs[0]


def test_renumber_bos_liste():
    assert renumber_speakers([]) == []


def test_renumber_pyannote_etiketleri():
    segs = [
        {"speaker": "SPEAKER_03", "start": 0, "end": 1, "text": "a"},
        {"speaker": "SPEAKER_00", "start": 1, "end": 2, "text": "b"},
        {"speaker": "SPEAKER_03", "start": 2, "end": 3, "text": "c"},
    ]
    assert [s["speaker"] for s in renumber_speakers(segs)] == [0, 1, 0]


def test_assign_speakers_pyannote_etiketi_kabul_eder():
    words = [{"text": "a", "start": 0, "end": 1}]
    turns = [{"speaker": "SPEAKER_01", "start": 0, "end": 1}]
    segs = renumber_speakers(assign_speakers(words, turns))
    assert segs[0]["speaker"] == 0


# ---------- split_paragraphs ----------
def make_words(total, sentence_end_times=(), step=1.0):
    """0'dan `total` saniyeye kadar 1 sn'lik kelimeler üretir.
    Bitişi `sentence_end_times` içinde olan kelime nokta ile biter."""
    words = []
    t = 0.0
    while t < total:
        end = t + step
        text = f"k{int(t)}" + ("." if end in sentence_end_times else "")
        words.append({"text": text, "start": t, "end": end})
        t = end
    return words


def one_segment(words):
    return assign_speakers(words, [{"speaker": 0, "start": 0, "end": 1000}])


def test_paragraf_cumle_sonunda_boler():
    # Cümle sonları 20/35/50/66. sn: 20'de paragraf 20 sn (<=30) -> bölünmez;
    # 35'te 35 sn (>30) -> bölünür. İkinci paragraf 35'te başlar;
    # 50'de 15 sn -> bölünmez; 66'da 31 sn (>30) -> bölünür.
    segs = one_segment(make_words(70, {20.0, 35.0, 50.0, 66.0}))
    assert len(segs) == 1
    paras = split_paragraphs(segs)
    assert [(p["start"], p["end"]) for p in paras] == [(0.0, 35.0), (35.0, 66.0), (66.0, 70.0)]
    assert all(p["speaker"] == 0 for p in paras)
    assert paras[0]["text"].startswith("k0 k1 ") and paras[0]["text"].endswith("k34.")


def test_paragraf_tam_30_sn_bolmez():
    # Süre tam 30 sn ise "30'u geçince" koşulu sağlanmaz.
    paras = split_paragraphs(one_segment(make_words(40, {30.0})))
    assert len(paras) == 1


def test_paragraf_cumle_sonu_yoksa_45te_zorla_boler():
    paras = split_paragraphs(one_segment(make_words(70)))
    assert [(p["start"], p["end"]) for p in paras] == [(0.0, 45.0), (45.0, 70.0)]


def test_paragraf_bos_girdi():
    assert split_paragraphs([]) == []


def test_paragraf_kisa_segment_aynen_kalir():
    segs = one_segment(make_words(10, {10.0}))
    paras = split_paragraphs(segs)
    assert plain(paras) == plain(segs)


def test_paragraf_kelime_zamanlarini_korur_ve_girdiyi_degistirmez():
    segs = one_segment(make_words(70, {35.0}))
    before = [dict(s) for s in segs]
    paras = split_paragraphs(segs)
    assert segs == before
    assert paras[0]["words"][-1]["end"] == 35.0
    assert paras[1]["words"][0]["start"] == 35.0
    assert sum(len(p["words"]) for p in paras) == 70


def test_paragraf_konusmaci_degisimi_korunur():
    words = make_words(40)
    turns = [{"speaker": 0, "start": 0, "end": 20}, {"speaker": 1, "start": 20, "end": 40}]
    paras = split_paragraphs(assign_speakers(words, turns))
    assert [p["speaker"] for p in paras] == [0, 1]


def test_paragraf_ozel_esikler():
    paras = split_paragraphs(one_segment(make_words(30)), soft_sec=5, hard_sec=10)
    assert [(p["start"], p["end"]) for p in paras] == [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)]


def test_paragraf_uc_nokta_karakteri_cumle_sonu():
    words = make_words(40)
    words[34]["text"] = "bitti…"
    paras = split_paragraphs(one_segment(words))
    assert paras[0]["end"] == 35.0


def test_paragraf_kapanis_tirnak_ve_parantez_cumle_sonu():
    # `."`, `.)`, `!»`, `?”` gibi kapanışlı cümle sonları da paragraf böler.
    for ending in ('bitti."', "bitti.)", "bitti!»", "bitti?”"):
        words = make_words(40)
        words[34]["text"] = ending
        paras = split_paragraphs(one_segment(words))
        assert paras[0]["end"] == 35.0, ending


def test_paragraf_kapanis_tek_basina_cumle_sonu_degil():
    # Önünde cümle sonu işareti olmayan kapanış (örn. `söz")`) bölmez.
    words = make_words(40)
    words[34]["text"] = 'bitti")'
    assert len(split_paragraphs(one_segment(words))) == 1


# ---------- v2.1: sağlamlık ----------
def test_format_clock_gecersiz_degerler_sifir():
    # NaN / None / negatif / sonsuz değer çökertmez, "00:00" olur.
    for deger in (math.nan, None, -1, -0.5, math.inf):
        assert format_clock(deger) == "00:00", deger


def test_format_srt_time_gecersiz_degerler_sifir():
    for deger in (math.nan, None, -1, -0.0004, math.inf):
        assert format_srt_time(deger) == "00:00:00,000", deger


def test_format_srt_time_yuvarlama_dakikaya_tasar():
    # 59,9996 sn milisaniyeye yuvarlanınca 60,000 sn olur: "00:00:59,1000" değil.
    assert format_srt_time(59.9996) == "00:01:00,000"


def test_ad_sozlugu_sayi_ya_da_metin_anahtar_kabul_eder():
    segs = [{"speaker": 0, "start": 3, "end": 5, "text": "Merhaba"},
            {"speaker": 1, "start": 6, "end": 8, "text": "Selam"}]
    assert to_txt(segs, {"0": "Ahmet", 1: "Ayşe"}) == (
        "[00:03] Ahmet: Merhaba\n[00:06] Ayşe: Selam")
    assert "Ahmet: Merhaba" in to_srt(segs, {"0": "Ahmet"})


def test_paragraf_kaynak_segmentin_ek_alanlarini_korur():
    segs = one_segment(make_words(70, {35.0}))
    segs[0]["kaynak"] = "pencere-1"  # core'un bilmediği ek bir alan
    paras = split_paragraphs(segs)
    assert len(paras) == 2
    assert all(p["kaynak"] == "pencere-1" for p in paras)
    # start/end/text/words yine paragrafın kendi kelimelerinden gelir.
    assert (paras[1]["start"], paras[1]["end"]) == (35.0, 70.0)
