"""Gradio arayüzü: tarayıcıda açılan, Türkçe, yerel transkript ekranı.

Çalıştırma: baslat.bat (ya da `python app.py`). Sayfa sadece bu bilgisayarda
(127.0.0.1) açılır; ses dosyanız hiçbir yere gönderilmez.

Bu dosya sadece "ekran" işini yapar: dosyayı alır, pipeline.run'ı çağırır,
sonucu core.to_txt / to_srt ile metne çevirir ve indirilebilir dosya yapar.
Sonuç ayrıca her zaman yerel-arac/ciktilar/ klasörüne kaydedilir (tarayıcı
sekmesi kapansa da kaybolmasın diye).
"""

import html
import os
import tempfile
from pathlib import Path

# Gradio varsayılan olarak kullanım istatistiği gönderir (api.gradio.app).
# "Yerel araçtan sadece model indirilir" kuralı için gradio içe aktarılmadan
# ÖNCE kapatıyoruz. setdefault: kullanıcı kendisi ayarladıysa ona dokunmaz.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

import core  # noqa: E402
import pipeline  # noqa: E402
from core import to_srt, to_txt  # noqa: E402

# Ekrandaki Türkçe seçenek adı -> modelin beklediği kod.
DILLER = {
    "Türkçe": "tr",
    "İngilizce": "en",
    "Almanca": "de",
    "Fransızca": "fr",
    "Arapça": "ar",
}
MODELLER = {
    "Doğru (large-v3)": "large-v3",
    "Hızlı (large-v3-turbo)": "large-v3-turbo",
}
KISI_SECENEKLERI = ["Otomatik"] + [str(n) for n in range(1, 9)]

YAZI_YOK = "Konuşma bulunamadı."
MESAJ_BEKLENMEYEN = ("Beklenmeyen bir hata oluştu. Ayrıntı siyah pencerede yazıyor; "
                     "ekran görüntüsünü gönder.")


def isle(dosya, dil, model, kisi, progress=gr.Progress()):
    """Eski/basit arayüz: (durum, tam metin, .txt dosyası, .srt dosyası) döndürür.
    Hata olursa dosyalar None olur ve nedeni "durum" kutusunda Türkçe yazar.
    Asıl işi _isle yapar; ekran (isle_arayuz) ondan daha fazla bilgi alır."""
    s = _isle(dosya, dil, model, kisi, progress)
    return s["durum"], s["metin"], s["txt"], s["srt"]


def _bos_sonuc(durum: str) -> dict:
    """Hata ya da boş sonuç: sadece durum mesajı dolu."""
    return {"durum": durum, "metin": "", "txt": None, "srt": None,
            "segments": [], "ad": None, "kalici": None}


def _isle(dosya, dil, model, kisi, progress) -> dict:
    """"Başlat"ın asıl işi. Döndürür: durum, metin, txt, srt (indirme dosyaları),
    segments (isim değiştirme ve tıklanabilir metin için), ad (dosya adı kökü) ve
    kalici (ciktilar/ klasöründeki .txt/.srt yolları ya da None)."""
    # progress parametresinin varsayılanı gr.Progress(): Gradio bunu görünce ilerleme
    # çubuğunu otomatik gösterir. Testlerde yerine sahte bir fonksiyon verilebilir.
    if not dosya:
        return _bos_sonuc("Önce bir ses veya video dosyası seçin.")

    # pipeline "oran, mesaj" ile çağırır; Gradio'nun progress(oran, desc=mesaj) biçimine çeviririz.
    def ilerleme(oran, mesaj):
        progress(oran, desc=mesaj)

    kisi_sayisi = None if kisi in (None, "Otomatik") else int(kisi)
    try:
        sonuc = pipeline.run(
            dosya,
            language=DILLER.get(dil, "tr"),
            num_speakers=kisi_sayisi,
            model=MODELLER.get(model, "large-v3"),
            progress=ilerleme,
        )
    except pipeline.KullaniciHatasi as hata:
        # Kullanıcının düzeltebileceği sorun: mesaj zaten Türkçe ve adım adım.
        return _bos_sonuc(str(hata))
    except Exception as hata:  # noqa: BLE001 - arayüz hiçbir durumda çökmemeli
        if pipeline.bellek_hatasi_mi(hata):  # pipeline çevirmediyse bile Türkçe söyle
            return _bos_sonuc(pipeline.MESAJ_BELLEK)
        # Ekranda sadece Türkçe mesaj; İngilizce teknik ayrıntı (hata türü, metni ve
        # nerede çıktığı) sadece siyah pencereye (stderr) yazılır.
        pipeline._ayrintiyi_yaz(hata)
        return _bos_sonuc(MESAJ_BEKLENMEYEN)

    segmentler = sonuc["segments"]
    if not segmentler:
        return _bos_sonuc(YAZI_YOK)

    metin = to_txt(segmentler)
    srt = to_srt(segmentler)
    # Dosya adı yüklenen dosyanın adından türer (Türkçe karakter/boşluk sorun değil).
    ad = Path(dosya).stem or "transkript"
    cihaz = "ekran kartıyla" if sonuc["device"] == "cuda" else "işlemciyle"
    satirlar = [f"Tamamlandı ({cihaz})."]

    # 1) İndirme düğmeleri için geçici klasör. Gradio sadece izin verdiği klasörlerdeki
    #    dosyaları sunar; geçici klasör bunlardan biridir.
    txt_yolu = srt_yolu = None
    try:
        klasor = Path(tempfile.mkdtemp(prefix="transkript_"))
        txt_yolu = klasor / f"{ad}.txt"
        srt_yolu = klasor / f"{ad}.srt"
        txt_yolu.write_text(metin, encoding="utf-8", newline="\n")
        srt_yolu.write_text(srt, encoding="utf-8", newline="\n")
    except OSError as hata:  # disk dolu, izin yok…
        print(f"[Ayrıntı] Geçici dosya yazılamadı: {hata}")
        txt_yolu = srt_yolu = None

    # 2) Kalıcı kopya: yerel-arac/ciktilar/<ad>-transkript.txt/.srt. Aynı adlı dosya
    #    varsa üstüne yazmaz, "(2)" gibi bir ek alır.
    kalici_kaydedildi = False
    kalici = None
    try:
        kalici_txt, kalici_srt = core.write_outputs(core.CIKTI_KLASORU, ad, metin, srt,
                                                    unique=True)
        satirlar.append(f"Dosyalar kaydedildi:\n  {kalici_txt}\n  {kalici_srt}")
        kalici_kaydedildi = True
        kalici = (kalici_txt, kalici_srt)
    except OSError as hata:
        print(f"[Ayrıntı] ciktilar klasörüne yazılamadı: {hata}")
        satirlar.append(f"Dosyalar {core.CIKTI_KLASORU} klasörüne kaydedilemedi.")

    if txt_yolu is None and kalici_kaydedildi:
        satirlar.append("İndirme düğmeleri hazırlanamadı; dosyaları yukarıdaki yoldan açabilirsiniz.")
    elif txt_yolu is None:
        satirlar.append("İndirme dosyaları da kaydedilemedi; metni aşağıdan kopyalayın.")
    else:
        satirlar.append("Aşağıdan kopyalayabilir ya da dosya olarak indirebilirsiniz.")
    return {"durum": "\n".join(satirlar), "metin": metin,
            "txt": str(txt_yolu) if txt_yolu else None,
            "srt": str(srt_yolu) if srt_yolu else None,
            "segments": segmentler, "ad": ad, "kalici": kalici}


# ---------------------------------------------------------------------------
# Video oynatıcı, tıklanabilir transkript ve isim değiştirme
# ---------------------------------------------------------------------------

VIDEO_UZANTILARI = {".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi"}


def medya_guncelle(dosya):
    """Dosya seçilince oynatıcıyı gösterir: video ise video oynatıcı, değilse ses oynatıcı.
    Döndürür: (video güncellemesi, ses güncellemesi)."""
    if not dosya:
        return gr.update(value=None, visible=False), gr.update(value=None, visible=False)
    if Path(dosya).suffix.lower() in VIDEO_UZANTILARI:
        return gr.update(value=dosya, visible=True), gr.update(value=None, visible=False)
    return gr.update(value=None, visible=False), gr.update(value=dosya, visible=True)


def transkript_html(segments: list[dict], names: dict | None = None) -> str:
    """Tıklanabilir transkript. Her satır data-start (saniye) taşır; sayfadaki küçük
    JavaScript (TIKLAMA_JS) tıklanan satırın saniyesine oynatıcıyı sardırır.
    Metin html.escape ile kaçışlanır (konuşma içindeki < > & işaretleri sayfayı bozmasın)."""
    if not segments:
        return ""
    satirlar = []
    for seg in segments:
        ad = html.escape(core._speaker_name(seg["speaker"], names))
        satirlar.append(
            f'<div class="tr-satir" data-start="{float(seg["start"]):.2f}" '
            f'title="Videoda bu ana git">'
            f'<span class="tr-zaman">[{core.format_clock(seg["start"])}]</span> '
            f'<b class="tr-kisi tr-k{int(seg["speaker"]) % 6}">{ad}:</b> '
            f'{html.escape(seg["text"])}</div>')
    return '<div class="tr-liste">' + "".join(satirlar) + "</div>"


def kisi_secenekleri(segments: list[dict], names: dict | None = None) -> list[str]:
    """İsim değiştirme listesi: "Kişi 1", "Kişi 2"… (ya da verilmiş adlar), konuşma sırasıyla."""
    sirali = sorted({int(s["speaker"]) for s in segments})
    return [core._speaker_name(k, names) for k in sirali]


def isle_arayuz(dosya, dil, model, kisi, progress=gr.Progress()):
    """Ekrandaki "Başlat". Döndürür: durum, metin, txt, srt, tıklanabilir metin (HTML),
    isim listesi güncellemesi ve sonraki adımlar için saklanan durum (gr.State)."""
    s = _isle(dosya, dil, model, kisi, progress)
    durum_bilgisi = {"segments": s["segments"], "names": {}, "ad": s["ad"],
                     "kalici": s["kalici"]}
    secenekler = kisi_secenekleri(s["segments"])
    return (s["durum"], s["metin"], s["txt"], s["srt"], transkript_html(s["segments"]),
            gr.update(choices=secenekler, value=secenekler[0] if secenekler else None),
            durum_bilgisi)


def ad_degistir(durum_bilgisi, secilen, yeni_ad):
    """Bir konuşmacının adını değiştirir; metni, tıklanabilir metni ve .txt/.srt
    dosyalarını (indirme ve ciktilar/ kopyası) yeniden yazar.
    Boş ad verilirse varsayılan "Kişi N"ye döner."""
    bos = (gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), durum_bilgisi)
    if not durum_bilgisi or not durum_bilgisi.get("segments") or not secilen:
        return ("Önce bir kayıt işleyin.",) + bos
    segments = durum_bilgisi["segments"]
    names = dict(durum_bilgisi.get("names") or {})
    # Seçilen görünen ad hangi konuşmacıya ait? (ad daha önce değiştirilmiş olabilir)
    hedef = next((k for k in sorted({int(x["speaker"]) for x in segments})
                  if core._speaker_name(k, names) == secilen), None)
    if hedef is None:
        return ("Konuşmacı bulunamadı; listeden yeniden seçin.",) + bos
    yeni_ad = (yeni_ad or "").strip()
    if yeni_ad:
        names[hedef] = yeni_ad
    else:
        names.pop(hedef, None)  # boş: "Kişi N"ye geri dön
    yeni_durum = dict(durum_bilgisi, names=names)

    metin, srt = to_txt(segments, names), to_srt(segments, names)
    ad = durum_bilgisi.get("ad") or "transkript"
    txt_yolu = srt_yolu = None
    try:
        klasor = Path(tempfile.mkdtemp(prefix="transkript_"))
        txt_yolu, srt_yolu = klasor / f"{ad}.txt", klasor / f"{ad}.srt"
        txt_yolu.write_text(metin, encoding="utf-8", newline="\n")
        srt_yolu.write_text(srt, encoding="utf-8", newline="\n")
    except OSError as hata:
        print(f"[Ayrıntı] Geçici dosya yazılamadı: {hata}")
        txt_yolu = srt_yolu = None
    mesaj = "Ad değiştirildi."
    kalici = durum_bilgisi.get("kalici")
    if kalici:
        try:  # ciktilar/ klasöründeki bu kaydın dosyalarını da güncelle
            Path(kalici[0]).write_text(metin, encoding="utf-8", newline="\n")
            Path(kalici[1]).write_text(srt, encoding="utf-8", newline="\n")
            mesaj += f" Dosyalar güncellendi:\n  {kalici[0]}\n  {kalici[1]}"
        except OSError as hata:
            print(f"[Ayrıntı] ciktilar güncellenemedi: {hata}")
            mesaj += " ciktilar klasöründeki dosyalar güncellenemedi."
    secenekler = kisi_secenekleri(segments, names)
    yeni_secim = core._speaker_name(hedef, names)
    return (mesaj, metin, str(txt_yolu) if txt_yolu else None,
            str(srt_yolu) if srt_yolu else None, transkript_html(segments, names),
            gr.update(choices=secenekler, value=yeni_secim), yeni_durum)


# Sayfaya eklenen küçük JavaScript: transkriptte bir satıra tıklanınca sayfadaki
# video/ses oynatıcıyı o saniyeye sarar ve oynatır. Metin seçerken (sürükleyerek)
# atlamaz. Gradio bunu launch(head=...) ile sayfanın <head> kısmına koyar.
TIKLAMA_JS = """
<script>
document.addEventListener("click", function (e) {
  var satir = e.target.closest && e.target.closest(".tr-satir");
  if (!satir) return;
  if (window.getSelection && String(window.getSelection())) return;
  var t = parseFloat(satir.getAttribute("data-start"));
  if (!isFinite(t)) return;
  var oynatici = null;
  ["tr-video", "tr-ses"].some(function (id) {
    var kutu = document.getElementById(id);
    var m = kutu && kutu.querySelector("video, audio");
    if (m && kutu.offsetParent !== null) { oynatici = m; return true; }
    return false;
  });
  if (!oynatici) oynatici = document.querySelector("video, audio");
  if (!oynatici) return;
  oynatici.currentTime = t;
  var p = oynatici.play && oynatici.play();
  if (p && p.catch) p.catch(function () {});
  oynatici.scrollIntoView({ block: "nearest", behavior: "smooth" });
});
</script>
"""

STIL = """
.tr-liste { max-height: 520px; overflow-y: auto; line-height: 1.55; }
.tr-satir { padding: 6px 8px; border-radius: 6px; cursor: pointer; }
.tr-satir:hover { background: rgba(127,127,127,0.15); }
.tr-zaman { opacity: 0.65; font-variant-numeric: tabular-nums; }
.tr-k0 { color: #3b82f6; } .tr-k1 { color: #e11d48; } .tr-k2 { color: #16a34a; }
.tr-k3 { color: #d97706; } .tr-k4 { color: #9333ea; } .tr-k5 { color: #0891b2; }
"""


def build_app() -> gr.Blocks:
    """Ekranı kurar ama başlatmaz (testlerde bu fonksiyon çağrılır)."""
    with gr.Blocks(title="Konuşmacılı Transkript") as demo:
        gr.Markdown(
            "# Konuşmacılı Transkript\n"
            "Ses veya video dosyanızı seçin; konuşma metne dökülür ve konuşanlar "
            "**Kişi 1, Kişi 2…** diye ayrılır. Her şey bu bilgisayarda çalışır."
        )
        durum_bilgisi = gr.State(None)  # son sonucun segmentleri, adlar, dosya yolları
        with gr.Row():
            with gr.Column():
                dosya = gr.File(label="Ses veya video dosyası",
                                file_types=["audio", "video"], type="filepath")
                # Seçilen dosyanın oynatıcısı (video ya da ses). Transkriptte bir satıra
                # tıklayınca bu oynatıcı o saniyeye atlar.
                video = gr.Video(label="Video", visible=False, interactive=False,
                                 elem_id="tr-video")
                ses = gr.Audio(label="Ses", visible=False, interactive=False,
                               type="filepath", elem_id="tr-ses")
                dil = gr.Dropdown(list(DILLER), value="Türkçe", label="Konuşma dili")
                model = gr.Dropdown(list(MODELLER), value="Doğru (large-v3)",
                                    label="Model (Doğru daha yavaş ama daha isabetli)")
                kisi = gr.Dropdown(KISI_SECENEKLERI, value="Otomatik", label="Kişi sayısı")
                baslat = gr.Button("Başlat", variant="primary")
            with gr.Column():
                durum = gr.Textbox(label="Durum", interactive=False, lines=5)
                gr.Markdown("**Transkript** — bir satıra tıklayınca video o ana gider.")
                tiklanabilir = gr.HTML()
                with gr.Row():
                    kisi_sec = gr.Dropdown([], label="Konuşmacı", scale=2)
                    yeni_ad = gr.Textbox(label="Yeni ad (boş bırakırsan Kişi N olur)",
                                         placeholder="ör. Hoca", scale=3)
                    ad_dugme = gr.Button("Adı değiştir", scale=1)
                metin = gr.Textbox(label="Düz metin (kopyalamak için)", lines=8,
                                   interactive=False, buttons=["copy"])
                with gr.Row():
                    txt_dosyasi = gr.File(label=".txt indir", interactive=False)
                    srt_dosyasi = gr.File(label=".srt indir", interactive=False)

        dosya.change(medya_guncelle, inputs=[dosya], outputs=[video, ses])
        baslat.click(
            isle_arayuz,
            inputs=[dosya, dil, model, kisi],
            outputs=[durum, metin, txt_dosyasi, srt_dosyasi, tiklanabilir, kisi_sec,
                     durum_bilgisi],
            # İlerleme çubuğu sadece "Durum" kutusunda görünsün; yoksa Gradio her çıktı
            # kutusunun üstüne ayrı bir çubuk çizer ve küçük kutularda yazılar üst üste biner.
            show_progress_on=[durum],
        )
        ad_degistir_args = dict(
            fn=ad_degistir,
            inputs=[durum_bilgisi, kisi_sec, yeni_ad],
            outputs=[durum, metin, txt_dosyasi, srt_dosyasi, tiklanabilir, kisi_sec,
                     durum_bilgisi],
            show_progress="hidden",  # ad değiştirmek anlık; çubuğa gerek yok
        )
        ad_dugme.click(**ad_degistir_args)
        yeni_ad.submit(**ad_degistir_args)  # Enter'a basınca da değiştirir
    return demo


if __name__ == "__main__":
    # Sadece bu bilgisayardan erişilir (127.0.0.1) ve tarayıcı kendiliğinden açılır.
    # head: satıra tıklayınca videoyu saran küçük betik; css: transkript satırlarının görünümü.
    build_app().queue().launch(server_name="127.0.0.1", inbrowser=True,
                               head=TIKLAMA_JS, css=STIL)
