"""Komut satırından konuşmacılı transkript.

Örnek:
    python transkript.py "10. Hafta Toplantı Kaydı.mp4" --dil tr --kisi 2

Çıktı olarak girdinin yanına (ya da --cikti klasörüne) iki dosya yazar:
    <girdi adı>-transkript.txt   ->  [mm:ss] Kişi 1: metin
    <girdi adı>-transkript.srt   ->  altyazı dosyası
O klasöre yazılamazsa (izin yok, disk dolu…) yerel-arac/ciktilar/ klasörüne yazar;
oraya da yazılamazsa metni ekrana basar ki saatlerce süren iş boşa gitmesin.

Çıkış kodları: 0 = tamam, 1 = hata (dosyalar kaydedilemediyse de 1),
2 = komut satırı seçenekleri yanlış.
"""

import argparse
import re
import sys
from pathlib import Path

import core
import pipeline
from core import to_srt, to_txt


# ---------------------------------------------------------------------------
# Türkçe argparse
# ---------------------------------------------------------------------------
# argparse'ın kendi metinleri ("usage:", "error:", "options"…) İngilizcedir.
# Yardım ekranını ve hata mesajlarını Türkçeye çeviren küçük bir alt sınıf kullanıyoruz.

# argparse'ın tür adları -> Türkçe ("invalid int value" -> "geçersiz tam sayı").
TUR_ADLARI = {"int": "tam sayı", "float": "ondalık sayı"}


def _ic_mesaji_cevir(mesaj: str) -> str:
    """Bir seçeneğe ait hata metnini çevirir ("invalid choice: …" gibi)."""
    m = re.fullmatch(r"invalid choice: (.*) \(choose from (.*)\)", mesaj, re.S)
    if m:
        return f"geçersiz seçim: {m[1]} (seçenekler: {m[2]})"
    m = re.fullmatch(r"invalid (\w+) value: (.*)", mesaj, re.S)
    if m:
        tur = TUR_ADLARI.get(m[1])
        return f"geçersiz {tur}: {m[2]}" if tur else f"geçersiz {m[1]} değeri: {m[2]}"
    if mesaj == "expected one argument":
        return "bir değer bekleniyor"
    m = re.fullmatch(r"ambiguous option: (.*) could match (.*)", mesaj, re.S)
    if m:
        return f"belirsiz seçenek: {m[1]} (şunlardan biri olabilir: {m[2]})"
    return mesaj


def hata_mesajini_cevir(mesaj: str) -> str:
    """argparse'ın İngilizce hata metnini Türkçeye çevirir.
    Tanınmayan metinler (ör. bizim yazdığımız Türkçe mesajlar) olduğu gibi kalır."""
    m = re.fullmatch(r"the following arguments are required: (.*)", mesaj, re.S)
    if m:
        return f"şu argümanlar eksik: {m[1]}"
    m = re.fullmatch(r"unrecognized arguments: (.*)", mesaj, re.S)
    if m:
        return f"tanınmayan argümanlar: {m[1]}"
    # "argument --kisi: invalid int value: 'x'" -> "--kisi: geçersiz tam sayı: 'x'"
    m = re.fullmatch(r"argument (.+?): (.*)", mesaj, re.S)
    if m:
        return f"{m[1]}: {_ic_mesaji_cevir(m[2])}"
    return mesaj


class TurkceYardimBicimi(argparse.HelpFormatter):
    """Yardım ekranının ilk satırı "usage:" yerine "kullanım:" ile başlar."""

    def add_usage(self, usage, actions, groups, prefix=None):
        if prefix is None:
            prefix = "kullanım: "
        return super().add_usage(usage, actions, groups, prefix)


class TurkceArgumentParser(argparse.ArgumentParser):
    """Başlıkları, -h açıklamasını ve hata mesajlarını Türkçe olan ArgumentParser."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("formatter_class", TurkceYardimBicimi)
        # Hazır -h seçeneğinin açıklaması İngilizce; kapatıp Türkçesini ekliyoruz.
        kwargs["add_help"] = False
        super().__init__(*args, **kwargs)
        # Bölüm başlıkları ("positional arguments" / "options").
        self._positionals.title = "zorunlu argümanlar"
        self._optionals.title = "seçenekler"
        self.add_argument("-h", "--help", action="help", default=argparse.SUPPRESS,
                          help="Bu yardım metnini gösterir ve çıkar.")

    def error(self, message):
        """Hatalı kullanımda: kullanım satırı + Türkçe hata, çıkış kodu 2."""
        self.print_usage(sys.stderr)
        self.exit(2, f"{self.prog}: hata: {hata_mesajini_cevir(message)}\n")


def argumanlari_oku(argv):
    """Komut satırı seçeneklerini tanımlar ve okur."""
    p = TurkceArgumentParser(
        description="Ses/video dosyasından konuşmacılı transkript (.txt ve .srt) üretir."
    )
    p.add_argument("girdi", help="Ses veya video dosyasının yolu")
    p.add_argument("--dil", default="tr", help="Konuşmanın dili (varsayılan: tr)")
    p.add_argument("--kisi", type=int, default=None,
                   help="Konuşan kişi sayısı (biliniyorsa; boş bırakılırsa tahmin edilir)")
    p.add_argument("--model", default="large-v3", choices=["large-v3", "large-v3-turbo"],
                   help="large-v3 (en doğru, varsayılan) ya da large-v3-turbo (daha hızlı)")
    p.add_argument("--cikti", default=None,
                   help="Çıktı klasörü (varsayılan: girdi dosyasının bulunduğu klasör)")
    args = p.parse_args(argv)
    if args.kisi is not None and args.kisi < 1:
        p.error("--kisi en az 1 olmalı")
    return args


class YuzdeGosterici:
    """İlerlemeyi tek satırda "%45  Konuşma metne dökülüyor…" diye gösterir.
    "\\r" imleci satır başına alır, böylece aynı satır güncellenir.
    Mesaj değişince yeni satıra geçeriz ki önceki mesaj (ör. işlemci uyarısı) kaybolmasın."""

    def __init__(self):
        self.son_mesaj = None

    def __call__(self, oran: float, mesaj: str):
        if self.son_mesaj is not None and mesaj != self.son_mesaj:
            print()  # yeni mesaj -> yeni satır
        self.son_mesaj = mesaj
        satir = f"%{round(oran * 100)}  {mesaj}"
        # ljust: önceki daha uzun satırın artıkları görünmesin diye boşlukla doldurur.
        print("\r" + satir.ljust(70), end="", flush=True)

    def bitir(self):
        if self.son_mesaj is not None:
            print()


def main(argv=None) -> int:
    args = argumanlari_oku(argv)
    girdi = Path(args.girdi)
    klasor = Path(args.cikti) if args.cikti else girdi.parent

    gosterici = YuzdeGosterici()
    try:
        sonuc = pipeline.run(str(girdi), language=args.dil, num_speakers=args.kisi,
                             model=args.model, progress=gosterici)
    except pipeline.KullaniciHatasi as hata:
        gosterici.bitir()
        print(str(hata), file=sys.stderr)
        return 1
    except Exception as hata:  # noqa: BLE001 - bellek hatasını Türkçe söyleriz
        if not pipeline.bellek_hatasi_mi(hata):
            raise  # beklenmeyen hata: Python'un ayrıntılı çıktısı görünsün
        gosterici.bitir()
        print(pipeline.MESAJ_BELLEK, file=sys.stderr)
        return 1
    gosterici.bitir()

    if not sonuc["segments"]:
        print("Konuşma bulunamadı.")
        return 0

    metin = to_txt(sonuc["segments"])
    srt = to_srt(sonuc["segments"])
    # Dosya adları: "<girdi adı (uzantısız)>-transkript.txt/.srt" (core.write_outputs).
    try:
        txt_yolu, srt_yolu = core.write_outputs(klasor, girdi.stem, metin, srt)
    except OSError as hata:
        print(f"{klasor} klasörüne yazılamadı. {core.CIKTI_KLASORU} klasörüne yazılıyor…\n"
              f"[Ayrıntı] {hata}", file=sys.stderr)
        try:
            # Burada üstüne yazmayız: aynı adlı eski bir sonuç varsa "(2)" eki alır.
            txt_yolu, srt_yolu = core.write_outputs(core.CIKTI_KLASORU, girdi.stem,
                                                    metin, srt, unique=True)
        except OSError:
            print("Dosyalar hiçbir yere kaydedilemedi (disk dolu ya da izin yok olabilir). "
                  "Transkript aşağıda; kopyalayıp bir dosyaya yapıştırabilirsiniz.",
                  file=sys.stderr)
            print(metin)
            return 1

    print(f"Kaydedildi:\n  {txt_yolu}\n  {srt_yolu}")
    return 0


if __name__ == "__main__":
    # Windows konsolu bazı karakterleri gösteremezse program çökmesin, "?" yazsın.
    for akim in (sys.stdout, sys.stderr):
        if hasattr(akim, "reconfigure"):
            akim.reconfigure(errors="replace")
    sys.exit(main())
