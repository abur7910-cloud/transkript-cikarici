"""Model akışı: ses dosyası -> Whisper (metin) -> pyannote (kim konuştu) -> segmentler.

Kısaca ne oluyor?
  1. Ses/video dosyası 16 kHz tek kanallı sayı dizisine çevrilir (faster-whisper'ın
     decode_audio'su, ayrıca ffmpeg kurmaya gerek yok).
  2. Whisper konuşmayı kelime kelime, zamanlarıyla metne döker. Uzun kayıtlar
     (30 dakikadan uzun) RAM yetsin diye ~25 dakikalık parçalara (pencerelere)
     bölünür; parçalar sessizliklerden kesilir (core.plan_windows).
  3. Whisper bellekten çıkarılır (8 GB ekran kartı belleği ikisine birden yetmeyebilir).
  4. pyannote "hangi saniyede kim konuşuyor" bilgisini çıkarır.
  5. core.py kelimeleri konuşmacılarla eşler, Kişi 1/2… diye numaralar, paragraflara böler.

Ses dosyası hiçbir sunucuya gönderilmez; internet sadece modelleri ilk kez indirmek için
kullanılır.
"""

import gc
import math
import os
import sys
import traceback
import warnings
from pathlib import Path
from typing import Callable

# pyannote varsayılan olarak kullanım istatistiği (dosya süresi, kişi sayısı) gönderir.
# "Yerel araçtan sadece model indirilir" kuralı için bunu pyannote yüklenmeden ÖNCE kapatıyoruz.
os.environ["PYANNOTE_METRICS_ENABLED"] = "false"

# torch'u faster_whisper'dan önce içe aktarıyoruz: Windows'ta torch'un getirdiği CUDA
# kütüphaneleri (cuBLAS/cuDNN) böylece önceden yüklenir ve CTranslate2 onları bulabilir.
import numpy as np  # noqa: E402
import torch  # noqa: E402
from dotenv import dotenv_values  # noqa: E402
from faster_whisper import WhisperModel, decode_audio  # noqa: E402
from faster_whisper.vad import VadOptions, get_speech_timestamps  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from huggingface_hub.errors import (  # noqa: E402
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
)

import av  # noqa: E402  (faster-whisper'ın ses çözmek için kullandığı kütüphane)

from core import (  # noqa: E402
    WINDOW_SEC,
    WINDOW_SLACK_SEC,
    assign_speakers,
    drop_boundary_duplicates,
    plan_windows,
    renumber_speakers,
    speech_gaps,
    split_paragraphs,
)

# Bütün modeller 16 000 örnek/saniye ses bekler.
SAMPLE_RATE = 16000

# Konuşmacı ayırma modeli. Bu depodaki config.yaml, segmentation/embedding/plda
# parçalarını AYNI deponun alt klasörlerinden yükler (pyannote/audio/pipelines/
# speaker_diarization.py), yani şartları kabul edilecek tek sayfa budur.
PYANNOTE_MODELI = "pyannote/speaker-diarization-community-1"
PYANNOTE_SAYFASI = f"https://huggingface.co/{PYANNOTE_MODELI}"

# Token'ın yazılacağı dosya: bu dosyanın yanındaki .env (yerel-arac/.env).
ENV_DOSYASI = Path(__file__).resolve().parent / ".env"

# İlerleme oranlarının paylaşımı: metne dökme %0–70, konuşmacı ayırma %70–95.
WHISPER_PAYI = 0.70
AYIRMA_BITIS = 0.95

# Uzun kayıt pencereleri (saniye): hedef 25 dk, kesim noktası ±5 dk içinde aranır.
# Bu süreden kısa kayıtlar hiç bölünmez. (Testler bunları küçültür.)
PENCERE_SN = WINDOW_SEC
PENCERE_ESNEKLIK_SN = WINDOW_SLACK_SEC
# Sessizlikleri bulan VAD da işlediği sesin kopyalarını çıkarır; 3 saatlik kayıtta
# bu ~1,5 GB eder. Bu yüzden VAD'ı da 30 dakikalık dilimler hâlinde çalıştırırız.
VAD_DILIM_SN = 30 * 60
# Dilimler bu kadar (saniye) üst üste biner. Böylece dilim sınırının (30:00, 60:00…)
# üzerinden süren konuşma iki dilimde de görülür ve sınırda sahte bir "sessizlik"
# oluşmaz (Silero yeni dilimin başındaki konuşmayı biraz geç başlatabilir).
VAD_ORTUSME_SN = 5
# Kesim aralığında hiç sessizlik yoksa: hedefin ±ZORLA_KESIM_ARAMA_SN saniyesindeki
# ZORLA_KESIM_CERCEVE_SN'lik karelerden en sessiz olanın (en düşük RMS) ortasından kesilir.
ZORLA_KESIM_ARAMA_SN = 10
ZORLA_KESIM_CERCEVE_SN = 0.25

# pyannote'un torchcodec uyarısını yakalayan kalıp. Uyarı metni "\n" (yeni satır)
# ile başlar; "." yeni satırı tutmadığı için başına (?s) koyuyoruz.
TORCHCODEC_UYARISI = r"(?s).*torchcodec"

# Kullanıcıya gösterilen sabit mesajlar.
MESAJ_CPU = "Ekran kartı bulunamadı, işlemciyle devam ediliyor…"
MESAJ_GPU_YEDEK = "Ekran kartı çalıştırılamadı, işlemciyle devam ediliyor (bu çok daha yavaştır)…"
MESAJ_PARCALAMA = "Uzun kayıt parçalara bölünüyor…"
MESAJ_METIN = "Konuşma metne dökülüyor…"
MESAJ_AYIRMA = "Konuşmacılar ayırt ediliyor…"
MESAJ_GRUPLAMA = "Konuşmacılar gruplanıyor…"
MESAJ_BITTI = "Tamamlandı."
MESAJ_HUB_ULASILAMIYOR = "Hugging Face'e şu an ulaşılamıyor, biraz sonra tekrar dene."
MESAJ_BELLEK = (
    "Bellek yetmedi, işlem durdu. Şunları deneyin:\n"
    "  1. Ekran kartını kullanan diğer programları ve oyunları kapatın "
    "(tarayıcıyı da kapatmak yardımcı olur).\n"
    "  2. \"Hızlı (large-v3-turbo)\" modelini seçin.\n"
    "  3. Yine olmazsa dosyayı daha kısa parçalara bölüp ayrı ayrı işleyin."
)
MESAJ_MODEL_INDIRILEMEDI = (
    "Whisper modeli indirilemedi. İnternet bağlantınızı kontrol edip yeniden deneyin.\n"
    "İlk çalıştırmada model için yaklaşık 3 GB indirilir; sonraki çalıştırmalarda "
    "internet gerekmez."
)
MESAJ_METIN_HATASI = (
    "Konuşma metne dökülürken bir hata oluştu ve işlem durdu.\n"
    "Hatanın ayrıntısı siyah komut penceresinde yazıyor. Bilgisayarı yeniden başlatıp "
    "tekrar deneyin; sorun sürerse README.md içindeki \"Sorun giderme\" bölümüne bakın."
)


class KullaniciHatasi(Exception):
    """Kullanıcının düzeltebileceği sorunlar (token yok, dosya yok…).
    Mesajı Türkçedir ve doğrudan ekrana basılır; program çökmeden durur."""


def token_hata_mesaji(neden: str = "Hugging Face token'ı bulunamadı.") -> str:
    """Token / model şartı sorunlarında gösterilecek, adım adım Türkçe yardım metni."""
    return (
        f"{neden}\n"
        "Konuşmacı ayırma modeli (pyannote) indirilebilmesi için şunları yapın:\n"
        "  1. https://huggingface.co/settings/tokens adresinde oturum açın ve\n"
        "     \"Create new token\" ile türü \"Read\" olan bir token oluşturun (hf_ ile başlar).\n"
        "  2. yerel-arac klasöründe .env adlı bir dosya açıp içine tek satır yazın:\n"
        "     HF_TOKEN=hf_...   (hf_... yerine kendi token'ınız)\n"
        f"  3. {PYANNOTE_SAYFASI} sayfasında aynı hesapla\n"
        "     istenen bilgileri doldurup \"Agree and access repository\" düğmesine basın.\n"
        "Sonra işlemi yeniden başlatın."
    )


# ---------------------------------------------------------------------------
# Yardımcı fonksiyonlar
# ---------------------------------------------------------------------------

def _token_oku() -> str:
    """HF_TOKEN'ı önce yerel-arac/.env dosyasından, yoksa ortam değişkeninden okur."""
    token = None
    if ENV_DOSYASI.is_file():
        token = dotenv_values(ENV_DOSYASI, encoding="utf-8").get("HF_TOKEN")
    if not token:
        token = os.environ.get("HF_TOKEN")
    token = (token or "").strip()
    if not token:
        raise KullaniciHatasi(token_hata_mesaji())
    if not token.startswith("hf_"):
        # pyannote "hf_" ile başlamayan token'ı hiç göndermez (utils/hf_hub.py), o yüzden
        # kullanıcıya anlaşılmaz bir hata yerine burada açıkça söylüyoruz.
        raise KullaniciHatasi(token_hata_mesaji(
            "HF_TOKEN geçersiz görünüyor: Hugging Face token'ları \"hf_\" ile başlar."))
    return token


def bellek_hatasi_mi(hata: BaseException) -> bool:
    """Hata "bellek yetmedi" mi? (RAM ya da ekran kartı belleği)
    - MemoryError: Python'un RAM'i bitti.
    - torch.cuda.OutOfMemoryError: pyannote ekran kartı belleğini doldurdu.
    - CTranslate2 (Whisper) ekran kartı belleği bitince RuntimeError verir:
      "CUDA failed with error out of memory". C++ tarafında RAM bitince "bad_alloc"."""
    if isinstance(hata, (MemoryError, torch.cuda.OutOfMemoryError)):
        return True
    metin = str(hata).lower()
    return isinstance(hata, RuntimeError) and ("out of memory" in metin or "bad_alloc" in metin)


def _cuda_sorunu_mu(hata: BaseException) -> bool:
    """Hata "ekran kartı kütüphaneleri çalışmıyor" gibi mi görünüyor?
    Örnekler: "Library cublas64_12.dll is not found", "CUBLAS_STATUS_NOT_SUPPORTED",
    "cuDNN failed…", "CUDA failed with error CUDA driver version is insufficient…"."""
    metin = str(hata).lower()
    return any(parca in metin for parca in ("cuda", "cublas", "cudnn", ".dll", "libcu"))


def _ayrintiyi_yaz(hata: BaseException) -> None:
    """Hatanın İngilizce teknik ayrıntısını sadece konsola (siyah pencereye) yazar.
    Ekranda Türkçe mesaj görünür; ayrıntı, sorun bildirirken işe yarar."""
    print("\n[Ayrıntı] Hata bildirirken aşağıdaki satırları paylaşabilirsiniz:",
          file=sys.stderr)
    traceback.print_exception(hata, file=sys.stderr)


def _durum_kodu(hata: Exception) -> int | None:
    """HTTP hatasının durum kodu (401, 403, 500…); bilinmiyorsa None."""
    return getattr(getattr(hata, "response", None), "status_code", None)


def _hub_hatasini_cevir(hata: Exception) -> KullaniciHatasi:
    """Hugging Face indirme hatalarını Türkçe KullaniciHatasi'na çevirir."""
    if isinstance(hata, LocalEntryNotFoundError):
        # İnternet yok ve model daha önce hiç indirilmemiş.
        return KullaniciHatasi(
            "Konuşmacı ayırma modeli indirilemedi. İnternet bağlantınızı kontrol edip "
            "yeniden deneyin (model sadece ilk seferde indirilir).")
    # Token/şart sorunu sadece şu durumlarda: 401 (token geçersiz), 403 ya da
    # GatedRepoError (şartlar kabul edilmemiş), RepositoryNotFoundError (Hugging Face
    # izni olmayan kullanıcıya kilitli modeli "bulunamadı" diye gösterir).
    if (isinstance(hata, (GatedRepoError, RepositoryNotFoundError))
            or _durum_kodu(hata) in (401, 403)):
        return KullaniciHatasi(token_hata_mesaji(
            "Hugging Face modele erişim izni vermedi: token geçersiz olabilir ya da "
            "model sayfasındaki şartlar henüz kabul edilmemiş olabilir."))
    # 500'lü hatalar (sunucu sorunu), 429 (çok fazla istek) ve diğerleri: token'la
    # ilgisi yok; kullanıcıyı boşuna token'ı değiştirmeye yönlendirmeyelim.
    return KullaniciHatasi(MESAJ_HUB_ULASILAMIYOR)


def _erisimi_kontrol_et(token: str) -> None:
    """Saatlerce metne döküp en sonda hata vermemek için, token'ın ve şart kabulünün
    çalıştığını EN BAŞTA küçük config.yaml dosyasını indirerek deneriz.
    (Dosya önbelleğe alınır; sonraki çalıştırmalarda çok hızlıdır.)"""
    try:
        hf_hub_download(PYANNOTE_MODELI, "config.yaml", token=token)
    except (HfHubHTTPError, LocalEntryNotFoundError) as hata:
        raise _hub_hatasini_cevir(hata) from hata


def _ag_hatasi_siniflari() -> tuple:
    """Model indirirken çıkabilecek ağ/Hugging Face hatalarının sınıfları.
    - LocalEntryNotFoundError: internet yok ve model daha önce hiç indirilmemiş.
    - HfHubHTTPError: Hugging Face sunucusu hata döndürdü (500, 503…).
    - ConnectionError: Python'un bağlantı hatası (OfflineModeIsEnabled da bunun türüdür).
    - requests / httpx bağlantı hataları: indirme yarıda kesilirse ham olarak gelebilir
      (huggingface_hub sürümüne göre biri ya da öteki kullanılır)."""
    siniflar = [LocalEntryNotFoundError, HfHubHTTPError, ConnectionError]
    try:
        import requests
        siniflar.append(requests.exceptions.ConnectionError)
    except ImportError:
        pass
    try:
        import httpx
        siniflar.append(httpx.TransportError)
    except ImportError:
        pass
    return tuple(siniflar)


AG_HATALARI = _ag_hatasi_siniflari()


def _whisper_modelini_ac(model, device, compute_type):
    """WhisperModel'i açar (ilk seferde Hugging Face'ten ~3 GB indirir).
    İndirme ağ yüzünden olmazsa İngilizce hata yerine Türkçe KullaniciHatasi verir."""
    try:
        return WhisperModel(model, device=device, compute_type=compute_type)
    except AG_HATALARI as hata:
        _ayrintiyi_yaz(hata)
        raise KullaniciHatasi(MESAJ_MODEL_INDIRILEMEDI) from hata


def _pyannote_pipeline_sinifi():
    """pyannote'un Pipeline sınıfını sadece gerektiğinde içe aktarır (yüklemesi yavaştır).
    Windows'ta ffmpeg yoksa torchcodec İngilizce bir uyarı basar; sesi zaten bellekte
    (waveform olarak) verdiğimiz için o uyarı bizi ilgilendirmez, gizliyoruz."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=TORCHCODEC_UYARISI)
        from pyannote.audio import Pipeline
    return Pipeline


def en_sessiz_nokta(audio, sample_rate: int, hedef: float,
                    arama_sn: float = ZORLA_KESIM_ARAMA_SN,
                    cerceve_sn: float = ZORLA_KESIM_CERCEVE_SN) -> float:
    """Hedefin ±arama_sn saniyesi içinde sesin en kısık olduğu anı (saniye) bulur.

    Ses, ortası hedef + k * cerceve_sn olan cerceve_sn'lik karelere bölünür
    (k = ..., -1, 0, 1, ...). Her karenin RMS'i (ses yüksekliğinin ortalaması)
    hesaplanır; en düşük RMS'li karenin ortası döner. Eşitlikte hedefe en yakın kare
    seçilir (tamamen sessiz ya da düz seste sonuç hedefin kendisidir). Kaydın dışına
    taşan kareler atlanır; hiç kare sığmazsa hedef döner.
    """
    yarim = cerceve_sn / 2
    adim_sayisi = int(round(arama_sn / cerceve_sn))
    sure = len(audio) / sample_rate
    en_iyi, en_iyi_rms, en_iyi_uzaklik = hedef, math.inf, math.inf
    for k in range(-adim_sayisi, adim_sayisi + 1):
        orta = hedef + k * cerceve_sn
        if orta - yarim < 0 or orta + yarim > sure:
            continue  # kare kaydın dışına taşıyor
        kare = audio[int(round((orta - yarim) * sample_rate)):
                     int(round((orta + yarim) * sample_rate))]
        # float64: uzun karelerde toplam taşmasın / yuvarlama hatası olmasın.
        rms = float(np.sqrt(np.mean(np.square(kare, dtype=np.float64))))
        uzaklik = abs(k)
        if rms < en_iyi_rms or (rms == en_iyi_rms and uzaklik < en_iyi_uzaklik):
            en_iyi, en_iyi_rms, en_iyi_uzaklik = orta, rms, uzaklik
    return en_iyi


def _pencereleri_planla(audio, duration, progress) -> list[tuple[float, float]]:
    """Kaydı metne dökülecek pencerelere böler: [(başlangıç_sn, bitiş_sn), ...].
    Kısa kayıt tek penceredir. Uzun kayıtta önce VAD (konuşma algılayıcı, Silero)
    ile sessizlikleri buluruz; core.plan_windows kesim noktalarını onlardan seçer.
    Kesim aralığında sessizlik yoksa en sessiz 0,25 sn'lik karenin ortasından keser."""
    if duration <= PENCERE_SN + PENCERE_ESNEKLIK_SN:
        return [(0, duration)]
    progress(0.0, MESAJ_PARCALAMA)
    # min_silence_duration_ms=1000: en az ~1 sn'lik sessizlikler aday olur
    # (varsayılan 2 sn; kesintisiz konuşulan derslerde aday az kalmasın).
    secenekler = VadOptions(min_silence_duration_ms=1000)
    konusmalar = []
    dilim = int(VAD_DILIM_SN * SAMPLE_RATE)  # bir dilimdeki örnek sayısı
    ortusme = int(VAD_ORTUSME_SN * SAMPLE_RATE)  # dilimlerin üst üste bindiği örnek sayısı
    bas = 0
    while True:
        # Dilim, bir sonraki dilimin ilk `ortusme` örneğini de içerir.
        son = bas + dilim + ortusme
        # VAD örnek numaralarını dilimin başına göre verir; dilim başını ekleriz.
        for k in get_speech_timestamps(audio[bas:son], secenekler):
            konusmalar.append({"start": k["start"] + bas, "end": k["end"] + bas})
        if son >= len(audio):
            break  # bu dilim kaydın sonuna ulaştı
        bas += dilim
    # Üst üste binen yerlerdeki konuşmalar speech_gaps içinde birleştirilir.
    sessizlikler = speech_gaps(konusmalar, SAMPLE_RATE, duration)
    return plan_windows(duration, sessizlikler, PENCERE_SN, PENCERE_ESNEKLIK_SN,
                        forced_cut=lambda hedef: en_sessiz_nokta(audio, SAMPLE_RATE, hedef))


def _whisper_ile_kelimeler(audio, duration, language, model, device, compute_type,
                           progress, durum) -> list[dict]:
    """Whisper'ı yükler, sesi pencere pencere metne döker ve kelime listesi döndürür.
    Model bu fonksiyonun içinde kalır; fonksiyon bitince bellekten bırakılabilir.
    durum["segment_geldi"]: en az bir segment üretildi mi (hata yönetimi için).
    durum["pencereler"]: pencereler bir kez planlanır; işlemciye düşüp bu fonksiyon
    yeniden çağrılınca VAD (uzun kayıtta dakikalar sürer) tekrar çalışmaz."""
    if durum.get("pencereler") is None:
        durum["pencereler"] = _pencereleri_planla(audio, duration, progress)
    whisper = _whisper_modelini_ac(model, device, compute_type)
    words = []
    for bas, son in durum["pencereler"]:
        # Pencerenin sesi. Bu bir "görünüm"dür (kopya değil), ek RAM harcamaz.
        parca = audio[int(bas * SAMPLE_RATE):int(son * SAMPLE_RATE)]
        # transcribe bir "jeneratör" döndürür: segmentler biz döngüde istedikçe üretilir,
        # bu yüzden ilerlemeyi her segmentte güncelleyebiliriz.
        # condition_on_previous_text=False: Whisper önceki cümleyi ipucu olarak
        # kullanmaz. Uzun kayıtlarda bu ipucu bazen aynı cümlenin sonsuza kadar
        # tekrarlanmasına ("tekrar döngüsü") yol açar; kapatınca bu olmaz.
        segments, _info = whisper.transcribe(
            parca, language=language, word_timestamps=True, vad_filter=True, beam_size=5,
            condition_on_previous_text=False,
        )
        pencere_kelimeleri = []
        for seg in segments:
            durum["segment_geldi"] = True
            for w in seg.words or []:
                # Whisper kelimelerin başına boşluk koyar (" Merhaba"); kırpıyoruz.
                # Zamanlar pencerenin başına göredir; pencere başlangıcını ekleriz.
                pencere_kelimeleri.append({"text": w.word.strip(), "start": w.start + bas,
                                           "end": w.end + bas})
            progress(min((bas + seg.end) / duration, 1.0) * WHISPER_PAYI, MESAJ_METIN)
        # Pencere sınırında önceki pencerenin son kelimesi yeniden yazıldıysa atılır.
        words.extend(drop_boundary_duplicates(words, pencere_kelimeleri))
        # Pencere bitti: ilerleme pencerenin sonuna gelir (sessiz pencerede de ilerler).
        progress(min(son / duration, 1.0) * WHISPER_PAYI, MESAJ_METIN)
        # Pencerenin hesap dizilerini (log-mel vb.) bir sonraki pencereden önce bırak.
        del segments, parca
        gc.collect()
    # Modeli açıkça siliyoruz ki ekran kartı belleği pyannote'a kalsın.
    del whisper
    return words


def _metne_dok(audio, duration, language, model, device, compute_type, progress):
    """Metne dökme adımı ve hata yönetimi. Döndürür: (kelimeler, kullanılan_cihaz).

    Ekran kartı (CUDA) kütüphaneleri çalışmazsa işlemciye düşeriz, ama SADECE
    hiç segment üretilmeden önce ve hata gerçekten CUDA/cuBLAS/cuDNN/DLL sorunu
    gibi görünüyorsa. Saatler sonra çıkan bir hatada işlemciyle sessizce baştan
    başlamak (çok daha yavaş) yerine durup Türkçe hata veririz."""
    durum = {"segment_geldi": False}
    while True:
        try:
            words = _whisper_ile_kelimeler(audio, duration, language, model, device,
                                           compute_type, progress, durum)
            return words, device
        except KullaniciHatasi:
            raise
        except Exception as hata:  # noqa: BLE001 - aşağıda tek tek ayırıyoruz
            if bellek_hatasi_mi(hata):
                raise  # run() bunu bellek mesajına çevirir
            _ayrintiyi_yaz(hata)
            if not (device == "cuda" and not durum["segment_geldi"] and _cuda_sorunu_mu(hata)):
                raise KullaniciHatasi(MESAJ_METIN_HATASI) from hata
        # Buraya sadece işlemciye düşerken gelinir (except bloğunun dışında ki
        # hata nesnesi bırakılsın ve gc.collect eski modeli gerçekten silebilsin).
        device, compute_type = "cpu", "int8"
        gc.collect()
        progress(0.0, MESAJ_GPU_YEDEK)


def _konusmacilari_ayir(audio, num_speakers, token, device, progress) -> list[dict]:
    """pyannote ile "kim, ne zaman konuştu" listesini (turn'leri) çıkarır."""
    Pipeline = _pyannote_pipeline_sinifi()
    try:
        diarizer = Pipeline.from_pretrained(PYANNOTE_MODELI, token=token)
    except (HfHubHTTPError, LocalEntryNotFoundError) as hata:
        raise _hub_hatasini_cevir(hata) from hata
    if diarizer is None:  # from_pretrained indiremezse None da dönebilir (core/pipeline.py)
        raise KullaniciHatasi(token_hata_mesaji("Konuşmacı ayırma modeli yüklenemedi."))
    if device == "cuda":
        diarizer.to(torch.device("cuda"))

    # pyannote'un iç adımları için ilerleme payları (hook çağrıları
    # pipelines/speaker_diarization.py içindeki sırayla gelir).
    adim_araliklari = {
        "segmentation": (0.70, 0.80),
        "speaker_counting": (0.80, 0.80),
        "embeddings": (0.80, 0.93),
        "discrete_diarization": (0.93, AYIRMA_BITIS),
    }
    son_oran = [WHISPER_PAYI]  # ilerleme hiç geri gitmesin diye son değeri tutarız

    def hook(step_name, step_artifact, file=None, total=None, completed=None):
        bas, son = adim_araliklari.get(step_name, (son_oran[0], son_oran[0]))
        if total:  # uzun adımlar "kaçta kaç bitti" bilgisini de verir
            kesir = min(max(completed / total, 0.0), 1.0)
        else:
            kesir = 1.0
        oran = max(son_oran[0], bas + (son - bas) * kesir)
        son_oran[0] = oran
        # "total is None": pyannote gömmeler bitince hook'u total'sız çağırır
        # (speaker_diarization.py: hook("embeddings", embeddings)). total=0 ise
        # bu sadece "0 grupluk" bir ilerleme çağrısıdır; gömmeler bitmiş sayılmaz.
        if step_name == "embeddings" and total is None:
            # Toplam bilgisi olmayan "embeddings" çağrısı: gömmeler bitti, hemen
            # ardından kümeleme (clustering) başlar. Kümelemenin kendi hook'u yok;
            # uzun kayıtta çubuk %93'te uzun süre durur, ne olduğunu yazalım.
            progress(oran, MESAJ_GRUPLAMA)
        else:
            progress(oran, MESAJ_AYIRMA)

    # Sesi dosya yolu yerine bellekteki dalga biçimi olarak veriyoruz: (kanal, zaman).
    girdi = {"waveform": torch.from_numpy(audio)[None], "sample_rate": SAMPLE_RATE}
    ek = {"num_speakers": num_speakers} if num_speakers else {}
    progress(WHISPER_PAYI, MESAJ_AYIRMA)
    output = diarizer(girdi, hook=hook, **ek)

    # pyannote 4.x DiarizeOutput döndürür. "exclusive_speaker_diarization" üst üste
    # konuşmaları içermez ve tam olarak metinle eşlemek için hazırlanmıştır.
    # (Eski "legacy" ayarında doğrudan Annotation döner; onu da destekliyoruz.)
    annotation = getattr(output, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = getattr(output, "speaker_diarization", output)
    return [
        {"speaker": label, "start": turn.start, "end": turn.end}
        for turn, _track, label in annotation.itertracks(yield_label=True)
    ]


# ---------------------------------------------------------------------------
# Ana fonksiyon
# ---------------------------------------------------------------------------

def run(path: str, language: str = "tr", num_speakers: int | None = None,
        model: str = "large-v3",
        progress: Callable[[float, str], None] | None = None) -> dict:
    """Bir ses/video dosyasını konuşmacılı transkripte çevirir.

    Döndürür: {"segments": [...], "device": "cuda" | "cpu", "duration": saniye}
    Kayıtta konuşma yoksa segments boş listedir (çağıran "Konuşma bulunamadı." der).
    Kullanıcının düzeltebileceği sorunlarda (bellek yetmemesi dahil) KullaniciHatasi
    fırlatır.
    """
    try:
        return _calistir(path, language, num_speakers, model, _artan(progress))
    except KullaniciHatasi:
        raise
    except Exception as hata:  # noqa: BLE001 - sadece bellek hatalarını çeviriyoruz
        if bellek_hatasi_mi(hata):
            _ayrintiyi_yaz(hata)
            raise KullaniciHatasi(MESAJ_BELLEK) from hata
        raise


def _artan(progress):
    """İlerleme hiç geri gitmesin: verilen orandan şimdiye kadarki en büyüğünü gönderir
    (ör. işlemciye düşünce %0 yerine kaldığı yerde durur)."""
    progress = progress or (lambda oran, mesaj: None)  # verilmediyse hiçbir şey yapma
    en_yuksek = [0.0]

    def sar(oran, mesaj):
        en_yuksek[0] = max(en_yuksek[0], oran)
        progress(en_yuksek[0], mesaj)
    return sar


def _calistir(path, language, num_speakers, model, progress) -> dict:
    """run()'ın asıl işi; run() bunu hata yönetimiyle sarar."""
    if not os.path.isfile(path):
        raise KullaniciHatasi(f"Dosya bulunamadı: {path}")

    # Token'ı ve model şartlarını en başta kontrol et (uzun işlemden sonra hata olmasın).
    token = _token_oku()
    _erisimi_kontrol_et(token)

    # 1) Sesi oku. Dosyayı Python ile açıp nesne olarak veriyoruz; böylece Türkçe
    #    karakter veya boşluk içeren yollar Windows'ta da sorunsuz okunur.
    progress(0.0, "Ses dosyası okunuyor…")
    try:
        with open(path, "rb") as f:
            audio = decode_audio(f, sampling_rate=SAMPLE_RATE)
    except (av.FFmpegError, IndexError) as hata:  # IndexError: dosyada ses kanalı yok
        raise KullaniciHatasi(
            f"Dosya okunamadı ya da içinde ses yok: {path}\n"
            "Sesi olan bir ses veya video dosyası seçtiğinizden emin olun."
        ) from hata
    duration = len(audio) / SAMPLE_RATE

    # 2) Cihaz seçimi: ekran kartı varsa float16, yoksa işlemcide int8.
    #    (int8_float16 RTX 50 serisinde cuBLAS hatası verdiği için hiç kullanılmaz.)
    if torch.cuda.is_available():
        device, compute_type = "cuda", "float16"
    else:
        device, compute_type = "cpu", "int8"
        progress(0.0, MESAJ_CPU)

    # 3) Metne dökme (ekran kartı çalışmazsa _metne_dok işlemciye düşebilir).
    words: list[dict] = []
    if duration > 0:
        words, device = _metne_dok(audio, duration, language, model, device,
                                   compute_type, progress)

    # Whisper modelini bellekten tamamen bırak (16 GB RAM / 8 GB ekran kartı belleği).
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Hiç kelime yoksa (sessiz kayıt) konuşmacı ayırmaya gerek yok.
    if not words:
        progress(1.0, MESAJ_BITTI)
        return {"segments": [], "device": device, "duration": duration}

    # 4) Konuşmacı ayırma. Whisper ekran kartında çalışamadıysa pyannote yine de
    #    ekran kartını deneyebilir; torch ile CTranslate2 ayrı kütüphanelerdir.
    ayirma_cihazi = "cuda" if torch.cuda.is_available() else "cpu"
    turns = _konusmacilari_ayir(audio, num_speakers, token, ayirma_cihazi, progress)

    # 5) Kelime-konuşmacı eşleme, ilk konuşana göre numaralama, paragraflara bölme.
    segments = split_paragraphs(renumber_speakers(assign_speakers(words, turns)))
    progress(1.0, MESAJ_BITTI)
    return {"segments": segments, "device": device, "duration": duration}
