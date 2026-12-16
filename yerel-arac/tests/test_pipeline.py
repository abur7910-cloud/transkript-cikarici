# pipeline.py ve transkript.py için testler. Gerçek model YOK: Whisper ve pyannote
# sahte (mock) sınıflarla değiştirilir, böylece testler ekran kartı ve internet
# olmadan saniyeler içinde çalışır.
# Çalıştırmak için: cd yerel-arac && python -m pytest -q
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
from pyannote.audio.pipelines.speaker_diarization import DiarizeOutput
from pyannote.core import Annotation, Segment

# pipeline.py ve transkript.py bir üst klasörde.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pipeline  # noqa: E402
import transkript  # noqa: E402

SR = 16000
TURKCE_AD = "10. Hafta-…Toplantı Kaydı.mp4"


# ---------------------------------------------------------------------------
# Sahte (mock) nesneler
# ---------------------------------------------------------------------------

def kelime(text, start, end):
    """faster-whisper'ın Word nesnesine benzer (alan adları kaynakla aynı: word/start/end)."""
    return SimpleNamespace(word=text, start=start, end=end, probability=0.9)


def whisper_segmenti(start, end, words):
    return SimpleNamespace(start=start, end=end, text=" ".join(w.word for w in words),
                           words=words)


ORNEK_SEGMENTLER = [
    whisper_segmenti(0.0, 2.0, [kelime(" Merhaba", 0.0, 0.8), kelime(" arkadaşlar.", 0.9, 2.0)]),
    whisper_segmenti(3.0, 5.0, [kelime(" Selam", 3.0, 3.6), kelime(" hocam.", 3.7, 5.0)]),
]


class SahteWhisper:
    """WhisperModel yerine geçer; çağrıları `kayit` listesine yazar."""

    kayit: list = []
    segmentler: list = ORNEK_SEGMENTLER
    # Doluysa her transcribe çağrısı (her pencere) sıradaki listeyi döndürür.
    pencere_segmentleri: list | None = None
    hata_cihazi: str | None = None  # bu cihazda model açılırken RuntimeError fırlatır
    # (cihaz, hata, kaç_segment_sonra): o cihazda, o kadar segment ürettikten
    # sonra hata fırlatır (0 = hiç segment üretmeden).
    transcribe_hatasi: tuple | None = None

    def __init__(self, model, device="auto", compute_type="default", **kw):
        if device == SahteWhisper.hata_cihazi:
            raise RuntimeError("Library cublas64_12.dll is not found")
        self.device = device
        SahteWhisper.kayit.append(("init", model, device, compute_type))

    def transcribe(self, audio, **kw):
        SahteWhisper.kayit.append(("transcribe", audio, kw))
        if SahteWhisper.pencere_segmentleri is not None:
            segmentler = SahteWhisper.pencere_segmentleri.pop(0)
        else:
            segmentler = SahteWhisper.segmentler
        hata = SahteWhisper.transcribe_hatasi
        if hata and hata[0] == self.device:
            def jenerator():  # gerçek transcribe gibi: hata döngü sırasında çıkar
                yield from segmentler[:hata[2]]
                raise hata[1]
            return jenerator(), SimpleNamespace(duration=len(audio) / SR)
        return iter(segmentler), SimpleNamespace(duration=len(audio) / SR)


def annotation(turns):
    ann = Annotation(uri="waveform")
    for i, (start, end, label) in enumerate(turns):
        ann[Segment(start, end), i] = label
    return ann


class SahtePyannote:
    """pyannote Pipeline yerine geçer. Çıktı gerçek pyannote DiarizeOutput/Annotation
    nesneleridir; böylece kodumuzun gerçek 4.x çıktısını doğru okuduğu test edilir."""

    kayit: list = []
    hata: Exception | None = None
    cagri_hatasi: Exception | None = None  # diarization sırasında fırlatılır
    # True ise gömme döngüsü "0 parçadan 0'ı bitti" (total=0) bilgisiyle de çağrılır
    # (speaker_diarization.py'deki ilerleme hook'u; toplam 0 olabilir).
    sifir_toplamli_gomme: bool = False

    @classmethod
    def from_pretrained(cls, checkpoint, token=None, **kw):
        SahtePyannote.kayit.append(("from_pretrained", checkpoint, token))
        if SahtePyannote.hata is not None:
            raise SahtePyannote.hata
        return cls()

    def to(self, device):
        SahtePyannote.kayit.append(("to", device))
        return self

    def __call__(self, file, hook=None, **kw):
        SahtePyannote.kayit.append(("call", file, kw))
        if SahtePyannote.cagri_hatasi is not None:
            raise SahtePyannote.cagri_hatasi
        # Gerçek pipeline'ın çağırdığı adımlar (speaker_diarization.py'deki hook çağrıları)
        if hook:
            hook("segmentation", None, file=file, completed=0, total=2)
            hook("segmentation", None, file=file, completed=2, total=2)
            hook("speaker_counting", object(), file=file)
            if SahtePyannote.sifir_toplamli_gomme:
                hook("embeddings", None, file=file, completed=0, total=0)
            hook("embeddings", None, file=file, completed=1, total=4)
            hook("embeddings", None, file=file, completed=8, total=4)  # total'ı aşabilir
            # Gömmeler bitti (speaker_diarization.py: hook("embeddings", embeddings)),
            # hemen ardından kümeleme (clustering) başlar; onun kendi hook'u yoktur.
            hook("embeddings", object(), file=file)
            hook("discrete_diarization", object(), file=file)
        # exclusive: üst üste konuşma içermeyen, metne dökme için hazırlanmış sürüm
        return DiarizeOutput(
            speaker_diarization=annotation([(0.0, 5.0, "SPEAKER_09")]),
            exclusive_speaker_diarization=annotation(
                [(0.0, 2.5, "SPEAKER_01"), (2.5, 5.0, "SPEAKER_00")]
            ),
        )


@pytest.fixture
def ortam(monkeypatch, tmp_path):
    """Her test için temiz sahte ortam: 6 sn'lik ses, geçerli token, CUDA yok."""
    SahteWhisper.kayit = []
    SahteWhisper.segmentler = ORNEK_SEGMENTLER
    SahteWhisper.hata_cihazi = None
    SahteWhisper.pencere_segmentleri = None
    SahteWhisper.transcribe_hatasi = None
    SahtePyannote.kayit = []
    SahtePyannote.hata = None
    SahtePyannote.cagri_hatasi = None
    SahtePyannote.sifir_toplamli_gomme = False

    ses = tmp_path / TURKCE_AD
    ses.write_bytes(b"sahte")

    cagrilar = SimpleNamespace(decode=[], hub=[], empty_cache=0, sira=[], vad=[])

    def sahte_decode(f, sampling_rate=16000):
        cagrilar.decode.append((f.name, sampling_rate))
        return np.zeros(6 * SR, dtype=np.float32)

    def sahte_hub(repo_id, filename, token=None, **kw):
        cagrilar.hub.append((repo_id, filename, token))
        return str(tmp_path / "config.yaml")

    def sahte_empty_cache():
        cagrilar.empty_cache += 1
        cagrilar.sira.append("empty_cache")

    orijinal_from_pretrained = SahtePyannote.from_pretrained.__func__

    def from_pretrained_sirali(cls, *a, **kw):
        cagrilar.sira.append("from_pretrained")
        return orijinal_from_pretrained(cls, *a, **kw)

    monkeypatch.setattr(SahtePyannote, "from_pretrained", classmethod(from_pretrained_sirali))
    monkeypatch.setattr(pipeline, "decode_audio", sahte_decode)
    monkeypatch.setattr(pipeline, "WhisperModel", SahteWhisper)
    monkeypatch.setattr(pipeline, "hf_hub_download", sahte_hub)
    monkeypatch.setattr(pipeline, "_pyannote_pipeline_sinifi", lambda: SahtePyannote)

    def sahte_vad(audio, vad_options=None, **kw):  # kısa kayıtta hiç çağrılmamalı
        cagrilar.vad.append(len(audio))
        return []

    monkeypatch.setattr(pipeline, "get_speech_timestamps", sahte_vad)
    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(pipeline.torch.cuda, "empty_cache", sahte_empty_cache)
    monkeypatch.setattr(pipeline, "ENV_DOSYASI", tmp_path / ".env")  # yok
    monkeypatch.setenv("HF_TOKEN", "hf_testtoken")
    return SimpleNamespace(ses=ses, tmp=tmp_path, cagrilar=cagrilar)


def mesajlar_topla():
    olaylar = []
    return olaylar, lambda oran, mesaj: olaylar.append((oran, mesaj))


# ---------------------------------------------------------------------------
# Token ve model şartları
# ---------------------------------------------------------------------------

def test_token_yoksa_turkce_adimli_hata_ve_whisper_calismaz(ortam, monkeypatch):
    monkeypatch.delenv("HF_TOKEN")
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.ses))
    mesaj = str(e.value)
    assert "token" in mesaj.lower()
    assert "https://huggingface.co/settings/tokens" in mesaj
    assert "HF_TOKEN=" in mesaj and ".env" in mesaj
    assert "https://huggingface.co/pyannote/speaker-diarization-community-1" in mesaj
    assert "Agree" in mesaj
    # Saatlerce metne döküp sonra hata vermemek için en başta kontrol edilir.
    assert SahteWhisper.kayit == []


def test_token_env_dosyasindan_okunur(ortam, monkeypatch):
    monkeypatch.delenv("HF_TOKEN")
    (ortam.tmp / ".env").write_text("HF_TOKEN=hf_dosyadan\n", encoding="utf-8")
    pipeline.run(str(ortam.ses))
    assert ortam.cagrilar.hub[0][2] == "hf_dosyadan"
    assert ("from_pretrained", pipeline.PYANNOTE_MODELI, "hf_dosyadan") in SahtePyannote.kayit


def test_token_hf_ile_baslamiyorsa_hata(ortam, monkeypatch):
    # pyannote "hf_" ile başlamayan token'ı sessizce atar (utils/hf_hub.py), o yüzden biz söyleriz.
    monkeypatch.setenv("HF_TOKEN", "benim-tokenim")
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.ses))
    assert "hf_" in str(e.value)


def http_hatasi(sinif, kod):
    return sinif(f"{kod} hata", response=mock.Mock(headers={}, status_code=kod))


@pytest.mark.parametrize("hata", [
    http_hatasi(GatedRepoError, 403),
    http_hatasi(HfHubHTTPError, 401),
    http_hatasi(HfHubHTTPError, 403),
    http_hatasi(RepositoryNotFoundError, 404),
])
def test_sartlar_kabul_edilmemis_veya_token_gecersiz_turkce_hata(ortam, monkeypatch, hata):
    def reddeden_hub(*a, **kw):
        raise hata
    monkeypatch.setattr(pipeline, "hf_hub_download", reddeden_hub)
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.ses))
    mesaj = str(e.value)
    assert "Agree" in mesaj and "settings/tokens" in mesaj
    assert SahteWhisper.kayit == []


@pytest.mark.parametrize("kod", [500, 502, 503, 429, 404])
def test_hugging_face_ulasilamiyorsa_token_mesaji_verilmez(ortam, monkeypatch, kod):
    def hatali_hub(*a, **kw):
        raise http_hatasi(HfHubHTTPError, kod)
    monkeypatch.setattr(pipeline, "hf_hub_download", hatali_hub)
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.ses))
    assert str(e.value) == "Hugging Face'e şu an ulaşılamıyor, biraz sonra tekrar dene."


def test_pyannote_yuklenirken_sunucu_hatasi_ulasilamiyor(ortam):
    SahtePyannote.hata = http_hatasi(HfHubHTTPError, 503)
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.ses))
    assert "ulaşılamıyor" in str(e.value)


def test_pyannote_yuklenirken_yetki_hatasi_da_turkce(ortam):
    SahtePyannote.hata = GatedRepoError("403", response=mock.Mock(headers={}, status_code=403))
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.ses))
    assert "Agree" in str(e.value)


def test_kullanici_hatasi_mesaj_adimlari():
    mesaj = pipeline.token_hata_mesaji()
    for parca in ["1.", "2.", "3.", "Read", "HF_TOKEN=hf_", "yerel-arac"]:
        assert parca in mesaj


# ---------------------------------------------------------------------------
# Cihaz seçimi
# ---------------------------------------------------------------------------

def test_cuda_yoksa_cpu_int8_ve_turkce_mesaj(ortam):
    olaylar, progress = mesajlar_topla()
    sonuc = pipeline.run(str(ortam.ses), progress=progress)
    assert sonuc["device"] == "cpu"
    assert ("init", "large-v3", "cpu", "int8") in SahteWhisper.kayit
    assert any(m == "Ekran kartı bulunamadı, işlemciyle devam ediliyor…" for _, m in olaylar)
    # pyannote ekran kartına taşınmaz
    assert not any(k[0] == "to" for k in SahtePyannote.kayit)


def test_cuda_varsa_float16_ve_bellek_bosaltilir(ortam, monkeypatch):
    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: True)
    sonuc = pipeline.run(str(ortam.ses), model="large-v3-turbo")
    assert sonuc["device"] == "cuda"
    assert ("init", "large-v3-turbo", "cuda", "float16") in SahteWhisper.kayit
    assert not any(k[0] == "init" and k[3] == "int8_float16" for k in SahteWhisper.kayit)
    assert ("to", torch.device("cuda")) in SahtePyannote.kayit
    # Whisper bırakılıp önbellek boşaltıldıktan SONRA pyannote yüklenir.
    sira = ortam.cagrilar.sira
    assert "empty_cache" in sira and sira.index("empty_cache") < sira.index("from_pretrained")


def test_cuda_calismiyorsa_isleminciye_duser(ortam, monkeypatch):
    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: True)
    SahteWhisper.hata_cihazi = "cuda"
    olaylar, progress = mesajlar_topla()
    sonuc = pipeline.run(str(ortam.ses), progress=progress)
    assert sonuc["device"] == "cpu"
    assert ("init", "large-v3", "cpu", "int8") in SahteWhisper.kayit
    # Mesaj sadece Türkçe: İngilizce hata metni (cublas…dll) cümlenin içine girmez.
    assert any(m == pipeline.MESAJ_GPU_YEDEK for _, m in olaylar)
    assert not any("cublas" in m for _, m in olaylar)
    assert sonuc["segments"]  # yine de sonuç üretilir


def test_ilk_segmentten_once_cuda_kutuphane_hatasi_islemciye_duser(ortam, monkeypatch):
    # Model açıldı ama ilk hesaplamada cuBLAS bulunamadı (Windows'ta tipik).
    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: True)
    SahteWhisper.transcribe_hatasi = ("cuda", RuntimeError("Library cublas64_12.dll is not found"), 0)
    sonuc = pipeline.run(str(ortam.ses))
    assert sonuc["device"] == "cpu" and sonuc["segments"]


def test_ilk_segmentten_sonra_hata_islemciye_dusmez_turkce_hata(ortam, monkeypatch):
    # Saatlerce çalıştıktan sonra çıkan hatada sessizce baştan (işlemciyle,
    # çok daha yavaş) başlamak yerine durup kullanıcıya söyleriz.
    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: True)
    SahteWhisper.transcribe_hatasi = ("cuda", RuntimeError("CUDA failed with error unknown"), 1)
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.ses))
    assert str(e.value) == pipeline.MESAJ_METIN_HATASI
    assert not any(k[0] == "init" and k[2] == "cpu" for k in SahteWhisper.kayit)


def test_cuda_disi_hata_islemciye_dusmez(ortam, monkeypatch):
    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: True)
    SahteWhisper.transcribe_hatasi = ("cuda", ValueError("bozuk bir şey"), 0)
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.ses))
    assert str(e.value) == pipeline.MESAJ_METIN_HATASI
    assert not any(k[0] == "init" and k[2] == "cpu" for k in SahteWhisper.kayit)


def test_islemcide_hata_turkce(ortam):
    SahteWhisper.transcribe_hatasi = ("cpu", RuntimeError("bilinmeyen"), 0)
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.ses))
    assert str(e.value) == pipeline.MESAJ_METIN_HATASI


def test_islemciye_dusunce_ilerleme_geri_gitmez(ortam, monkeypatch):
    # İlk pencere sessiz (segment yok) ama ilerleme ilerledi; ikinci pencerede
    # ekran kartı hatası: işlemciye düşülür, ilerleme yine de geri gitmez.
    monkeypatch.setattr(pipeline, "PENCERE_SN", 3)
    monkeypatch.setattr(pipeline, "PENCERE_ESNEKLIK_SN", 0)
    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: True)

    class IkinciPencerede(SahteWhisper):
        def transcribe(self, audio, **kw):
            if self.device == "cuda" and any(k[0] == "transcribe" for k in SahteWhisper.kayit):
                raise RuntimeError("cuDNN failed with status CUDNN_STATUS_NOT_INITIALIZED")
            return super().transcribe(audio, **kw)

    monkeypatch.setattr(pipeline, "WhisperModel", IkinciPencerede)
    SahteWhisper.segmentler = []
    olaylar, progress = mesajlar_topla()
    sonuc = pipeline.run(str(ortam.ses), progress=progress)
    assert sonuc["device"] == "cpu"
    oranlar = [o for o, _ in olaylar]
    assert oranlar == sorted(oranlar)
    assert any(m == pipeline.MESAJ_GPU_YEDEK for _, m in olaylar)


# ---------------------------------------------------------------------------
# Bellek yetmezse
# ---------------------------------------------------------------------------

def bellek_mesaji_mi(mesaj):
    return mesaj == pipeline.MESAJ_BELLEK and "Hızlı" in mesaj and "kapat" in mesaj and "böl" in mesaj


@pytest.mark.parametrize("hata", [
    MemoryError(),
    RuntimeError("CUDA failed with error out of memory"),
])
def test_metne_dokerken_bellek_yetmezse_turkce_hata(ortam, monkeypatch, hata):
    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: True)
    SahteWhisper.transcribe_hatasi = ("cuda", hata, 0)
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.ses))
    assert bellek_mesaji_mi(str(e.value))
    # Bellek hatası "ekran kartı çalışmıyor" sayılmaz: işlemciyle baştan başlanmaz.
    assert not any(k[0] == "init" and k[2] == "cpu" for k in SahteWhisper.kayit)


def test_konusmaci_ayirirken_cuda_bellegi_yetmezse_turkce_hata(ortam):
    SahtePyannote.cagri_hatasi = torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate")
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.ses))
    assert bellek_mesaji_mi(str(e.value))


def test_ses_okunurken_bellek_yetmezse_turkce_hata(ortam, monkeypatch):
    def dolu(f, sampling_rate=16000):
        raise MemoryError()
    monkeypatch.setattr(pipeline, "decode_audio", dolu)
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.ses))
    assert bellek_mesaji_mi(str(e.value))


@pytest.mark.parametrize("hata,beklenen", [
    (MemoryError(), True),
    (torch.cuda.OutOfMemoryError("x"), True),
    (RuntimeError("CUDA failed with error out of memory"), True),
    (RuntimeError("cublas64_12.dll is not found"), False),
    (ValueError("out of memory"), False),
])
def test_bellek_hatasi_mi(hata, beklenen):
    assert pipeline.bellek_hatasi_mi(hata) is beklenen


# ---------------------------------------------------------------------------
# Uzun kayıt: pencerelere bölerek metne dökme
# ---------------------------------------------------------------------------

def test_kisa_kayitta_tek_pencere_ve_vad_calismaz(ortam):
    pipeline.run(str(ortam.ses))
    transcribe = [k for k in SahteWhisper.kayit if k[0] == "transcribe"]
    assert len(transcribe) == 1 and len(transcribe[0][1]) == 6 * SR
    assert ortam.cagrilar.vad == []


def test_uzun_kayit_sessizliklerden_pencerelere_bolunur(ortam, monkeypatch):
    # 6 sn'lik sahte kayıt; pencere 2 sn, esneklik 0,5 sn diye küçültülür.
    monkeypatch.setattr(pipeline, "PENCERE_SN", 2)
    monkeypatch.setattr(pipeline, "PENCERE_ESNEKLIK_SN", 0.5)

    def sahte_vad(audio, vad_options=None, **kw):
        ortam.cagrilar.vad.append(len(audio))
        # 1,9–2,1 sn arası sessiz: ilk kesim ortasından (2,0 sn); sonra sessizlik yok.
        return [{"start": 0, "end": int(1.9 * SR)}, {"start": int(2.1 * SR), "end": 6 * SR}]

    monkeypatch.setattr(pipeline, "get_speech_timestamps", sahte_vad)
    SahteWhisper.pencere_segmentleri = [
        [whisper_segmenti(0.0, 1.5, [kelime(" Merhaba", 0.0, 0.5), kelime(" arkadaşlar.", 0.6, 1.5)])],
        [],  # ikinci pencere sessiz
        [whisper_segmenti(0.5, 1.5, [kelime(" Selam", 0.5, 0.9), kelime(" hocam.", 1.0, 1.5)])],
    ]
    olaylar, progress = mesajlar_topla()
    sonuc = pipeline.run(str(ortam.ses), progress=progress)

    assert ortam.cagrilar.vad == [6 * SR]  # VAD bütün kayıtta bir kez
    transcribe = [k for k in SahteWhisper.kayit if k[0] == "transcribe"]
    assert [len(k[1]) for k in transcribe] == [2 * SR, 2 * SR, 2 * SR]
    # Model bir kez açılır, her pencere aynı modelle işlenir.
    assert len([k for k in SahteWhisper.kayit if k[0] == "init"]) == 1
    # Kelime zamanlarına pencerenin başlangıcı eklenir (üçüncü pencere 4. sn'de başlar).
    from core import to_txt
    assert to_txt(sonuc["segments"]) == (
        "[00:00] Kişi 1: Merhaba arkadaşlar.\n[00:04] Kişi 2: Selam hocam."
    )
    assert sonuc["segments"][1]["start"] == pytest.approx(4.5)
    assert sonuc["segments"][1]["end"] == pytest.approx(5.5)
    # İlerleme pencereler boyunca hiç geri gitmez ve %70'te biter.
    whisper = [o for o, m in olaylar if m == pipeline.MESAJ_METIN]
    assert whisper == sorted(whisper) and whisper[-1] == pytest.approx(0.70)
    assert pytest.approx(1.5 / 6 * 0.70) in whisper and pytest.approx(5.5 / 6 * 0.70) in whisper


def test_vad_dilim_dilim_calisir_ve_zamanlar_kaydirilir(ortam, monkeypatch):
    # VAD de bütün kaydın kopyalarını çıkarır; RAM için onu da dilimlere bölüyoruz.
    # Dilimler VAD_ORTUSME_SN kadar üst üste biner.
    monkeypatch.setattr(pipeline, "PENCERE_SN", 2)
    monkeypatch.setattr(pipeline, "PENCERE_ESNEKLIK_SN", 0.5)
    monkeypatch.setattr(pipeline, "VAD_DILIM_SN", 4)
    monkeypatch.setattr(pipeline, "VAD_ORTUSME_SN", 0.5)

    def sahte_vad(audio, vad_options=None, **kw):
        ortam.cagrilar.vad.append(len(audio))
        if len(audio) == int(4.5 * SR):  # ilk dilim (0–4,5 sn): 0–3,6 sn konuşma
            return [{"start": 0, "end": int(3.6 * SR)}]
        return [{"start": int(0.2 * SR), "end": 2 * SR}]  # ikinci dilim (4. sn'den)

    monkeypatch.setattr(pipeline, "get_speech_timestamps", sahte_vad)
    SahteWhisper.segmentler = []
    pipeline.run(str(ortam.ses))
    assert ortam.cagrilar.vad == [int(4.5 * SR), 2 * SR]
    # İkinci dilimin zamanları 4 sn kaydırılınca sessizlik 3,6–4,2 sn olur (ortası 3,9).
    # İlk kesim: 2 sn hedefinin ±0,5 sn'sinde sessizlik yok -> zorla, en sessiz 0,25 sn'lik
    #   karede; ses tamamen sessiz (sıfır) olduğu için eşitlikte hedefin kendisi: 2 sn.
    # İkinci kesim: hedef 4 sn, sessizliğin ortası 3,9 sn -> 3,9 sn'de.
    transcribe = [k for k in SahteWhisper.kayit if k[0] == "transcribe"]
    assert [len(k[1]) for k in transcribe] == [
        2 * SR, int(3.9 * SR) - 2 * SR, 6 * SR - int(3.9 * SR)]


def test_dilim_sinirini_asan_konusmada_sahte_sessizlik_olusmaz(ortam, monkeypatch):
    # Konuşma 3. sn'deki dilim sınırının üzerinden kesintisiz sürüyor. Silero yeni
    # dilimin en başındaki konuşmayı biraz geç (0,05 sn sonra) başlatır; dilimler üst
    # üste binmeseydi 3,00–3,05 sn arası "sessizlik" sanılır ve oradan kesilirdi.
    monkeypatch.setattr(pipeline, "PENCERE_SN", 3)
    monkeypatch.setattr(pipeline, "PENCERE_ESNEKLIK_SN", 1.5)
    monkeypatch.setattr(pipeline, "VAD_DILIM_SN", 3)
    monkeypatch.setattr(pipeline, "VAD_ORTUSME_SN", 0.5)

    def sahte_vad(audio, vad_options=None, **kw):
        ortam.cagrilar.vad.append(len(audio))
        if len(audio) == int(3.5 * SR):  # ilk dilim 0–3,5 sn: baştan sona konuşma
            return [{"start": 0, "end": len(audio)}]
        # ikinci dilim 3–6 sn: konuşma 0,05 sn'de başlar; gerçek sessizlik 4,4–4,6 sn
        return [{"start": int(0.05 * SR), "end": int(1.4 * SR)},
                {"start": int(1.6 * SR), "end": 3 * SR}]

    monkeypatch.setattr(pipeline, "get_speech_timestamps", sahte_vad)
    SahteWhisper.segmentler = []
    pipeline.run(str(ortam.ses))
    assert ortam.cagrilar.vad == [int(3.5 * SR), 3 * SR]
    transcribe = [k for k in SahteWhisper.kayit if k[0] == "transcribe"]
    # Kesim 3,025 sn'deki sahte boşluktan değil, gerçek sessizliğin ortasından (4,5 sn).
    assert [len(k[1]) for k in transcribe] == [int(4.5 * SR), 6 * SR - int(4.5 * SR)]


def test_kisa_son_dilim_icin_vad_bosuna_calismaz(ortam, monkeypatch):
    # Üst üste binme payıyla ilk dilim kaydın sonuna ulaşıyorsa ikinci dilim açılmaz.
    monkeypatch.setattr(pipeline, "PENCERE_SN", 2)
    monkeypatch.setattr(pipeline, "PENCERE_ESNEKLIK_SN", 0.5)
    monkeypatch.setattr(pipeline, "VAD_DILIM_SN", 5)
    monkeypatch.setattr(pipeline, "VAD_ORTUSME_SN", 1)
    SahteWhisper.segmentler = []
    pipeline.run(str(ortam.ses))
    assert ortam.cagrilar.vad == [6 * SR]


def test_islemciye_dusunce_vad_tekrar_calismaz(ortam, monkeypatch):
    # Pencereler bir kez planlanır; ekran kartı hatasından sonra işlemciyle yeniden
    # başlarken aynı pencereler kullanılır (VAD saatlerce sürebilir).
    monkeypatch.setattr(pipeline, "PENCERE_SN", 3)
    monkeypatch.setattr(pipeline, "PENCERE_ESNEKLIK_SN", 0)
    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: True)

    class IkinciPencerede(SahteWhisper):
        def transcribe(self, audio, **kw):
            if self.device == "cuda" and any(k[0] == "transcribe" for k in SahteWhisper.kayit):
                raise RuntimeError("cuDNN failed with status CUDNN_STATUS_NOT_INITIALIZED")
            return super().transcribe(audio, **kw)

    monkeypatch.setattr(pipeline, "WhisperModel", IkinciPencerede)
    SahteWhisper.segmentler = []
    sonuc = pipeline.run(str(ortam.ses))
    assert sonuc["device"] == "cpu"
    assert ortam.cagrilar.vad == [6 * SR]  # bir kez
    transcribe = [len(k[1]) for k in SahteWhisper.kayit if k[0] == "transcribe"]
    # Ekran kartında 1 pencere bitti (2.si hata verdi, kaydedilmedi), işlemcide 2 pencere;
    # işlemcide de aynı (bir kez planlanmış) pencereler kullanılır.
    assert transcribe == [3 * SR, 3 * SR, 3 * SR]


# ---------------------------------------------------------------------------
# Sessizlik yoksa: en sessiz 0,25 sn'lik karede kesim
# ---------------------------------------------------------------------------

def gurultu(saniye, genlik=0.5):
    """Her yerde aynı yükseklikte (RMS) +/- dalgalanan sahte ses."""
    ses = np.full(int(saniye * SR), genlik, dtype=np.float32)
    ses[1::2] *= -1
    return ses


def test_en_sessiz_nokta_hedefin_yakinindaki_en_sessiz_kare():
    ses = gurultu(60)
    ses[int(33.375 * SR):int(33.625 * SR)] *= 0.1  # hedef 30 sn; sessiz kare 33,5 sn ortalı
    ses[int(45.375 * SR):int(45.625 * SR)] = 0      # daha sessiz ama ±10 sn'nin dışında
    assert pipeline.en_sessiz_nokta(ses, SR, 30.0) == pytest.approx(33.5)


def test_en_sessiz_nokta_esitlikte_hedefe_en_yakin():
    ses = gurultu(60)
    assert pipeline.en_sessiz_nokta(ses, SR, 30.0) == pytest.approx(30.0)
    ses[int(27.875 * SR):int(28.125 * SR)] = 0  # hedeften 2 sn önce
    ses[int(31.875 * SR):int(32.125 * SR)] = 0  # hedeften 2 sn sonra
    assert pipeline.en_sessiz_nokta(ses, SR, 30.0) == pytest.approx(28.0)
    ses[int(30.875 * SR):int(31.125 * SR)] = 0  # hedeften 1 sn sonra: daha yakın
    assert pipeline.en_sessiz_nokta(ses, SR, 30.0) == pytest.approx(31.0)


def test_en_sessiz_nokta_kaydin_disina_tasmaz():
    ses = gurultu(12)
    ses[: int(0.25 * SR)] = 0  # kaydın en başı sessiz ama kare taşmadan sığmıyor
    nokta = pipeline.en_sessiz_nokta(ses, SR, 3.0)
    assert 0.125 <= nokta <= 12 - 0.125
    assert pipeline.en_sessiz_nokta(ses, SR, 3.0, arama_sn=1) == pytest.approx(3.0)


def test_sessizlik_yoksa_en_sessiz_karede_kesilir(ortam, monkeypatch):
    monkeypatch.setattr(pipeline, "PENCERE_SN", 3)
    monkeypatch.setattr(pipeline, "PENCERE_ESNEKLIK_SN", 0.5)
    monkeypatch.setattr(pipeline, "ZORLA_KESIM_ARAMA_SN", 1)
    ses = gurultu(6)
    ses[int(3.625 * SR):int(3.875 * SR)] = 0  # hedef 3 sn; en sessiz kare 3,75 sn ortalı
    monkeypatch.setattr(pipeline, "decode_audio", lambda f, sampling_rate=16000: ses)

    def hep_konusma(audio, vad_options=None, **kw):  # hiç sessizlik yok
        return [{"start": 0, "end": len(audio)}]

    monkeypatch.setattr(pipeline, "get_speech_timestamps", hep_konusma)
    SahteWhisper.segmentler = []
    pipeline.run(str(ortam.ses))
    transcribe = [len(k[1]) for k in SahteWhisper.kayit if k[0] == "transcribe"]
    assert transcribe == [int(3.75 * SR), 6 * SR - int(3.75 * SR)]


# ---------------------------------------------------------------------------
# Pencere sınırında aynı kelime iki kez yazılmaz
# ---------------------------------------------------------------------------

def test_pencere_sinirinda_tekrar_eden_kelime_bir_kez_yazilir(ortam, monkeypatch):
    monkeypatch.setattr(pipeline, "PENCERE_SN", 3)
    monkeypatch.setattr(pipeline, "PENCERE_ESNEKLIK_SN", 0)
    SahteWhisper.pencere_segmentleri = [
        # Whisper son kelimenin bitişini pencerenin sonundan (3 sn) biraz ileri verebilir.
        [whisper_segmenti(0.0, 3.2, [kelime(" Merhaba", 0.0, 1.0), kelime(" hocam", 2.5, 3.2)])],
        # İkinci pencere aynı kelimeyle başlıyor (3,0 sn < 3,2 - 0,05).
        [whisper_segmenti(0.0, 2.0, [kelime(" Hocam,", 0.0, 0.4), kelime(" nasılsınız?", 0.5, 1.5)])],
    ]
    sonuc = pipeline.run(str(ortam.ses))
    from core import to_txt
    metin = to_txt(sonuc["segments"])
    assert "hocam" in metin.lower() and metin.lower().count("hocam") == 1
    assert "nasılsınız?" in metin
    # Tutulan kelime önceki pencereninkidir (zamanı 2,5 sn'de başlar).
    kelimeler = [w for seg in sonuc["segments"] for w in seg["words"]]
    assert [w["text"] for w in kelimeler] == ["Merhaba", "hocam", "nasılsınız?"]
    assert kelimeler[1]["start"] == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# Whisper modeli indirilemezse
# ---------------------------------------------------------------------------

def _ag_hatalari():
    import requests
    from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled
    return [
        LocalEntryNotFoundError("Cannot find an appropriate cached snapshot folder"),
        requests.exceptions.ConnectionError("Max retries exceeded"),
        http_hatasi(HfHubHTTPError, 503),
        OfflineModeIsEnabled("offline"),
    ]


@pytest.mark.parametrize("hata", _ag_hatalari(), ids=lambda h: type(h).__name__)
@pytest.mark.parametrize("cuda", [False, True])
def test_whisper_modeli_indirilemezse_turkce_internet_mesaji(ortam, monkeypatch, capsys,
                                                             hata, cuda):
    monkeypatch.setattr(pipeline.torch.cuda, "is_available", lambda: cuda)

    def indiremeyen(*a, **kw):
        raise hata
    monkeypatch.setattr(pipeline, "WhisperModel", indiremeyen)
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.ses))
    mesaj = str(e.value)
    assert mesaj == pipeline.MESAJ_MODEL_INDIRILEMEDI
    assert "nternet bağlantı" in mesaj and "3 GB" in mesaj
    assert type(hata).__name__ in capsys.readouterr().err  # ayrıntı konsolda


def test_torchcodec_uyarisi_yeni_satirla_baslasa_da_gizlenir():
    import warnings
    with warnings.catch_warnings(record=True) as kayit:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", message=pipeline.TORCHCODEC_UYARISI)
        warnings.warn("\ntorchcodec is not installed correctly so built-in audio decoding will fail.")
        warnings.warn("başka bir uyarı")
    assert [str(w.message) for w in kayit] == ["başka bir uyarı"]


# ---------------------------------------------------------------------------
# Akış
# ---------------------------------------------------------------------------

def test_tam_akis_konusmacilar_ve_cagri_parametreleri(ortam):
    sonuc = pipeline.run(str(ortam.ses), language="en", num_speakers=2)
    assert sonuc["duration"] == 6.0

    _, audio, kw = next(k for k in SahteWhisper.kayit if k[0] == "transcribe")
    assert isinstance(audio, np.ndarray)
    assert kw == {"language": "en", "word_timestamps": True, "vad_filter": True, "beam_size": 5,
                  "condition_on_previous_text": False}

    _, girdi, kw = next(k for k in SahtePyannote.kayit if k[0] == "call")
    assert girdi["sample_rate"] == SR
    assert tuple(girdi["waveform"].shape) == (1, 6 * SR)  # (kanal, zaman)
    assert kw["num_speakers"] == 2

    # SPEAKER_01 ilk konuştuğu için Kişi 1 olur (exclusive çıktı kullanılır).
    from core import to_txt
    assert to_txt(sonuc["segments"]) == (
        "[00:00] Kişi 1: Merhaba arkadaşlar.\n[00:03] Kişi 2: Selam hocam."
    )


def test_kisi_sayisi_verilmezse_pyannoteye_gecirilmez(ortam):
    pipeline.run(str(ortam.ses))
    _, _, kw = next(k for k in SahtePyannote.kayit if k[0] == "call")
    assert "num_speakers" not in kw


def test_sessiz_kayit_bos_segment_ve_diarization_calismaz(ortam):
    SahteWhisper.segmentler = []
    olaylar, progress = mesajlar_topla()
    sonuc = pipeline.run(str(ortam.ses), progress=progress)
    assert sonuc["segments"] == []
    assert SahtePyannote.kayit == []
    assert olaylar[-1] == (1.0, "Tamamlandı.")


def test_ilerleme_sirali_ve_araliklarda(ortam):
    olaylar, progress = mesajlar_topla()
    pipeline.run(str(ortam.ses), progress=progress)
    oranlar = [o for o, _ in olaylar]
    assert oranlar == sorted(oranlar)  # geri gitmez
    assert all(0.0 <= o <= 1.0 for o in oranlar)
    whisper = [o for o, m in olaylar if m == "Konuşma metne dökülüyor…"]
    assert whisper and max(whisper) <= 0.70
    assert pytest.approx(5.0 / 6.0 * 0.70) in whisper  # son segment bitişi / süre
    assert whisper[-1] == pytest.approx(0.70)  # pencere bitince %70
    ayirma = [o for o, m in olaylar if m == "Konuşmacılar ayırt ediliyor…"]
    assert ayirma and min(ayirma) >= 0.70 and max(ayirma) <= 0.95
    assert olaylar[-1] == (1.0, "Tamamlandı.")


def test_kumeleme_oncesi_gruplama_mesaji(ortam):
    olaylar, progress = mesajlar_topla()
    pipeline.run(str(ortam.ses), progress=progress)
    mesajlar = [m for _, m in olaylar]
    assert mesajlar.count(pipeline.MESAJ_GRUPLAMA) == 1
    assert pipeline.MESAJ_GRUPLAMA == "Konuşmacılar gruplanıyor…"
    i = mesajlar.index(pipeline.MESAJ_GRUPLAMA)
    # Gömmeler bittiğinde (%93) gelir; ilerleme geri gitmez.
    assert olaylar[i][0] == pytest.approx(0.93)
    assert [o for o, _ in olaylar] == sorted(o for o, _ in olaylar)


def test_gruplama_mesaji_sadece_toplam_bilgisi_yokken(ortam):
    # total=0 (sayı, ama sıfır) bir ilerleme çağrısıdır; gömmeler bitmedi.
    # Gruplama mesajı sadece total hiç verilmeyince (None) gelmeli.
    SahtePyannote.sifir_toplamli_gomme = True
    olaylar, progress = mesajlar_topla()
    pipeline.run(str(ortam.ses), progress=progress)
    mesajlar = [m for _, m in olaylar]
    assert mesajlar.count(pipeline.MESAJ_GRUPLAMA) == 1
    i = mesajlar.index(pipeline.MESAJ_GRUPLAMA)
    assert olaylar[i][0] == pytest.approx(0.93)


def test_turkce_karakterli_yol_dosya_nesnesiyle_okunur(ortam):
    pipeline.run(str(ortam.ses))
    adi, sr = ortam.cagrilar.decode[0]
    assert adi == str(ortam.ses) and sr == SR


def test_dosya_yoksa_turkce_hata(ortam):
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.tmp / "yok böyle bir dosya.mp4"))
    assert "bulunamadı" in str(e.value)


@pytest.mark.parametrize("hata", [
    # bozuk/ses-video olmayan dosya
    lambda: __import__("av").error.InvalidDataError(1094995529, "Invalid data"),
    # dosyada ses kanalı yok (ör. sessiz ekran kaydı): decode_audio IndexError verir
    lambda: IndexError("tuple index out of range"),
])
def test_okunamayan_dosya_turkce_hata(ortam, monkeypatch, hata):
    def bozuk(f, sampling_rate=16000):
        raise hata()
    monkeypatch.setattr(pipeline, "decode_audio", bozuk)
    with pytest.raises(pipeline.KullaniciHatasi) as e:
        pipeline.run(str(ortam.ses))
    assert "okunamadı" in str(e.value)


def test_gercek_ses_okuma_turkce_adli_sessiz_wav(ortam, monkeypatch):
    """decode_audio sahte DEĞİL: Türkçe karakterli/boşluklu adlı gerçek bir WAV okunur.
    (av 19 ile faster-whisper 1.2.1 burada TypeError verir; requirements.txt av<19.)"""
    import wave

    from faster_whisper import decode_audio
    monkeypatch.setattr(pipeline, "decode_audio", decode_audio)
    wav = ortam.tmp / "Ders kaydı ğüşiöç.wav"
    with wave.open(str(wav), "wb") as w:  # 2 sn, 44.1 kHz stereo sessizlik
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(b"\x00\x00" * 2 * 44100 * 2)
    SahteWhisper.segmentler = []  # sessiz kayıtta Whisper kelime bulamaz
    sonuc = pipeline.run(str(wav))
    _, audio, _ = next(k for k in SahteWhisper.kayit if k[0] == "transcribe")
    assert audio.dtype == np.float32 and audio.shape == (2 * SR,)  # 16 kHz tek kanal
    assert sonuc == {"segments": [], "device": "cpu", "duration": 2.0}


# ---------------------------------------------------------------------------
# Komut satırı (transkript.py)
# ---------------------------------------------------------------------------

def cli_segmentleri():
    return [
        {"speaker": 0, "start": 0.0, "end": 2.0, "text": "Merhaba, nasılsınız?", "words": []},
        {"speaker": 1, "start": 3.0, "end": 5.5, "text": "İyiyim, şükran.", "words": []},
    ]


def test_cli_turkce_dosya_adi_ile_txt_ve_srt_yazar(tmp_path, monkeypatch, capsys):
    girdi = tmp_path / "Ders kayıtları" / TURKCE_AD
    girdi.parent.mkdir()
    girdi.write_bytes(b"x")
    cagri = {}

    def sahte_run(path, language="tr", num_speakers=None, model="large-v3", progress=None):
        cagri.update(path=path, language=language, num_speakers=num_speakers, model=model)
        progress(0.5, "Konuşma metne dökülüyor…")
        progress(1.0, "Tamamlandı.")
        return {"segments": cli_segmentleri(), "device": "cuda", "duration": 5.5}

    monkeypatch.setattr(transkript.pipeline, "run", sahte_run)
    kod = transkript.main([str(girdi), "--kisi", "2", "--model", "large-v3-turbo"])
    assert kod == 0
    assert cagri == {"path": str(girdi), "language": "tr", "num_speakers": 2,
                     "model": "large-v3-turbo"}

    txt = girdi.parent / "10. Hafta-…Toplantı Kaydı-transkript.txt"
    srt = girdi.parent / "10. Hafta-…Toplantı Kaydı-transkript.srt"
    assert txt.read_bytes().decode("utf-8") == (
        "[00:00] Kişi 1: Merhaba, nasılsınız?\n[00:03] Kişi 2: İyiyim, şükran."
    )
    assert srt.read_bytes().decode("utf-8").startswith(
        "1\n00:00:00,000 --> 00:00:02,000\nKişi 1: Merhaba, nasılsınız?\n"
    )
    cikti = capsys.readouterr().out
    assert "%50" in cikti and "%100" in cikti
    assert str(txt) in cikti


def test_cli_cikti_klasoru_ve_dil(tmp_path, monkeypatch):
    girdi = tmp_path / "şarkı.m4a"
    girdi.write_bytes(b"x")
    hedef = tmp_path / "çıktılar"
    cagri = {}

    def sahte_run(path, language="tr", num_speakers=None, model="large-v3", progress=None):
        cagri.update(language=language, num_speakers=num_speakers, model=model)
        return {"segments": cli_segmentleri(), "device": "cpu", "duration": 5.5}

    monkeypatch.setattr(transkript.pipeline, "run", sahte_run)
    assert transkript.main([str(girdi), "--dil", "en", "--cikti", str(hedef)]) == 0
    assert cagri == {"language": "en", "num_speakers": None, "model": "large-v3"}
    assert (hedef / "şarkı-transkript.txt").exists()
    assert (hedef / "şarkı-transkript.srt").exists()


def test_cli_kullanici_hatasinda_cikis_kodu_1(tmp_path, monkeypatch, capsys):
    girdi = tmp_path / "kayıt.mp4"
    girdi.write_bytes(b"x")

    def hatali_run(*a, **kw):
        raise transkript.pipeline.KullaniciHatasi("Hugging Face token'ı bulunamadı.")

    monkeypatch.setattr(transkript.pipeline, "run", hatali_run)
    assert transkript.main([str(girdi)]) == 1
    assert "Hugging Face token'ı bulunamadı." in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [girdi]  # dosya yazılmadı


def test_cli_sessiz_kayit_konusma_bulunamadi(tmp_path, monkeypatch, capsys):
    girdi = tmp_path / "sessiz.wav"
    girdi.write_bytes(b"x")
    monkeypatch.setattr(transkript.pipeline, "run",
                        lambda *a, **kw: {"segments": [], "device": "cpu", "duration": 3.0})
    assert transkript.main([str(girdi)]) == 0
    assert "Konuşma bulunamadı." in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == [girdi]


def test_cli_gecersiz_model_reddedilir(tmp_path):
    with pytest.raises(SystemExit) as e:
        transkript.main([str(tmp_path / "a.mp4"), "--model", "tiny"])
    assert e.value.code == 2


def test_cli_cikti_klasorune_yazilamazsa_ciktilar_klasorune_yazar(tmp_path, monkeypatch, capsys,
                                                                   gecici_cikti_klasoru):
    girdi = tmp_path / "kayıt.mp4"
    girdi.write_bytes(b"x")
    engel = tmp_path / "dosya"
    engel.write_text("x")
    monkeypatch.setattr(transkript.pipeline, "run",
                        lambda *a, **kw: {"segments": cli_segmentleri(), "device": "cpu",
                                          "duration": 5.5})
    assert transkript.main([str(girdi), "--cikti", str(engel / "alt")]) == 0
    txt = gecici_cikti_klasoru / "kayıt-transkript.txt"
    assert txt.read_text(encoding="utf-8").startswith("[00:00] Kişi 1:")
    cikti = capsys.readouterr()
    assert "yazılamadı" in cikti.err and str(txt) in cikti.out


def test_cli_hicbir_yere_yazilamazsa_metni_ekrana_basar(tmp_path, monkeypatch, capsys):
    import core
    girdi = tmp_path / "kayıt.mp4"
    girdi.write_bytes(b"x")
    engel = tmp_path / "dosya"
    engel.write_text("x")
    monkeypatch.setattr(core, "CIKTI_KLASORU", engel / "ciktilar")
    monkeypatch.setattr(transkript.pipeline, "run",
                        lambda *a, **kw: {"segments": cli_segmentleri(), "device": "cpu",
                                          "duration": 5.5})
    assert transkript.main([str(girdi), "--cikti", str(engel / "alt")]) == 1
    cikti = capsys.readouterr()
    assert "kaydedilemedi" in cikti.err
    assert "[00:00] Kişi 1: Merhaba, nasılsınız?" in cikti.out


def test_cli_bellek_hatasi_turkce_cikis_kodu_1(tmp_path, monkeypatch, capsys):
    girdi = tmp_path / "kayıt.mp4"
    girdi.write_bytes(b"x")

    def dolu(*a, **kw):
        raise MemoryError()
    monkeypatch.setattr(transkript.pipeline, "run", dolu)
    assert transkript.main([str(girdi)]) == 1
    assert pipeline.MESAJ_BELLEK in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Komut satırı mesajları Türkçe
# ---------------------------------------------------------------------------

INGILIZCE = ("usage:", "error:", "options", "positional arguments", "show this help",
             "required", "invalid", "unrecognized", "expected one argument", "choose from")


def _hata_ciktisi(capsys, argv):
    with pytest.raises(SystemExit) as e:
        transkript.main(argv)
    assert e.value.code == 2
    return capsys.readouterr().err


def test_cli_yardim_turkce(capsys):
    with pytest.raises(SystemExit) as e:
        transkript.main(["--help"])
    assert e.value.code == 0
    cikti = capsys.readouterr().out
    assert cikti.startswith("kullanım: ")
    assert "seçenekler:" in cikti and "zorunlu argümanlar:" in cikti
    assert "Bu yardım metnini gösterir ve çıkar." in cikti
    assert not any(parca in cikti for parca in INGILIZCE), cikti


@pytest.mark.parametrize("argv,beklenen", [
    ([], "şu argümanlar eksik: girdi"),
    (["a.mp4", "--model", "tiny"], "--model: geçersiz seçim: 'tiny' (seçenekler: "),
    (["a.mp4", "--kisi", "iki"], "--kisi: geçersiz tam sayı: 'iki'"),
    (["a.mp4", "fazla"], "tanınmayan argümanlar: fazla"),
    (["a.mp4", "--dil"], "--dil: bir değer bekleniyor"),
    (["a.mp4", "--kisi", "0"], "--kisi en az 1 olmalı"),
])
def test_cli_hata_mesajlari_turkce(capsys, argv, beklenen):
    cikti = _hata_ciktisi(capsys, argv)
    assert cikti.startswith("kullanım: ")
    assert f"hata: {beklenen}" in cikti
    assert not any(parca in cikti for parca in INGILIZCE), cikti


def test_cli_bilinmeyen_hata_metni_aynen_gecer(capsys):
    # Çevirisi olmayan bir argparse mesajı kaybolmaz, olduğu gibi yazılır.
    p = transkript.TurkceArgumentParser(prog="transkript.py")
    with pytest.raises(SystemExit):
        p.error("something new")
    assert "hata: something new" in capsys.readouterr().err
