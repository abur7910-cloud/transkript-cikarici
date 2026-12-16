# Konuşmacılı Transkript v2 — Yerel araç + web iyileştirmeleri

Tarih: 14 Aralık 2026 · Sahibi: Buğra · Önceki tasarım: `docs/tasarim.md`

## Neden
İlk sürüm çalışıyor (1:38'lik klipte GPU ile doğru Türkçe metin). Ama Buğra birkaç saatlik
ders/toplantı kayıtları işleyecek; tarayıcıda bu yavaş ve riskli (bellek, çökünce her şey kaybolur).
Arkadaşlar web sitesini kullanmaya devam edecek.

## Bölüm A — Yerel Python aracı (sadece Buğra'nın laptopu)
Donanım: Acer Nitro, Intel Core 7 240H, RTX 5070 Laptop (Blackwell, sm_120), 16 GB RAM, Windows 11.

### Hedefler
- Birkaç saatlik video/ses dosyasını RTX 5070 ile işler; boyut/süre sınırı yok.
- Çıktı: web sürümüyle aynı biçimde `[mm:ss] Kişi N: metin` .txt ve .srt; Kişi 1 = ilk konuşan.
- Uzun konuşmalar ~30 sn'lik paragraflara (cümle sonunda) bölünür.
- İki kullanım: `baslat.bat` çift tıkla → tarayıcıda yerel Gradio sayfası (sürükle-bırak, dil,
  kişi sayısı, Başlat, ilerleme, .txt/.srt indir); ve komut satırı
  `python transkript.py video.mp4 --dil tr --kisi 2`.
- Kurulum `kur.bat` ile: `.venv` oluşturur, PyTorch cu128 + paketleri kurar.
- Türkçe, adım adım README (neden'leriyle): Python 3.11/3.12 kurulumu, HF token, iki model
  sayfasında şartları kabul, `kur.bat`, `baslat.bat`, sorun giderme.

### Hedef dışı
- Arkadaşların kullanması (onlar web sitesini kullanır), kurulum sihirbazı/exe paketleme.

### Kısıtlar ve kararlar
- PyTorch ≥ 2.7 ve CUDA 12.8 (cu128) wheel'leri — Blackwell desteği bunlarla geliyor.
- faster-whisper (CTranslate2 ≥ 4.5), model `large-v3` (varsayılan) / `large-v3-turbo` (hızlı),
  `compute_type="float16"` — RTX 50'de int8_float16 cuBLAS hatası veriyor.
- Konuşmacı ayırma: pyannote.audio 4.x, `pyannote/speaker-diarization-community-1`
  (HF token + model şartlarını kabul gerekir). Ses pyannote'a tensör olarak verilir
  (ffmpeg/torchaudio bağımlılığı olmasın). Kişi sayısı biliniyorsa `num_speakers`.
- Ses çözme faster-whisper'ın `decode_audio` (PyAV) ile; ayrı ffmpeg kurulumu gerekmez.
- Kelime düzeyinde zaman damgası (`word_timestamps=True`), VAD filtresi açık (sessizlik atlanır).
- Kelime→konuşmacı eşleme ve paragraf bölme saf Python fonksiyonları, pytest ile test edilir.
- HF token `.env` dosyasından (`HF_TOKEN=...`) okunur; yoksa Türkçe, ne yapılacağını söyleyen hata.
- CUDA yoksa işlemciye düşer (int8) ve bunu açıkça söyler.

## Bölüm B — Web sitesi iyileştirmeleri (arkadaşlar için)
1. **Sessizliği atlama:** Önce pyannote segmentation ile konuşma bölgeleri bulunur
   (kısa boşluklar birleştirilir, kenarlara pay eklenir); Whisper sadece bu bölgeleri birleştirilmiş
   sesle işler; zaman damgaları orijinal zamana geri çevrilir.
2. **Paragraf bölme:** Aynı konuşmacının segmenti ~30 sn'yi geçince cümle sonunda (. ? !) bölünür;
   her paragraf kendi zaman damgasını taşır.
3. **Ara sonuçlar:** Yazıya dökme ilerledikçe metin ekranda görünür (konuşmacı etiketi en sonda
   gelir). Ara sonuç tarayıcıda (IndexedDB) dosya adı+boyutuna göre saklanır; sekme kapanırsa aynı
   dosya yeniden seçildiğinde "Önceki yarım kalan sonuç bulundu" ile gösterilir.
4. **Kalan süre tahmini:** Parça başına geçen süreden "~N dk kaldı".
5. **Çok çekirdek (işlemci modu):** coi-serviceworker ile cross-origin isolation (COEP
   `credentialless`); izolasyon sağlanırsa ONNX wasm iş parçacığı sayısı çekirdek sayısına çıkar;
   sağlanmazsa bugünkü gibi tek çekirdek — site asla bozulmamalı.

## Anti-hedefler
- Çalışan web sitesinin bozulması (özellikle 5. madde model indirmeyi engellememeli).
- Yerel aracın Buğra'nın diğer Python kurulumlarını bozması (her şey `.venv` içinde).
