# Konuşmacılı Transkript Uygulaması — Tasarım

Tarih: 14 Aralık 2026 · Sahibi: Buğra

## Amaç ve neden
Bir video (ya da ses) dosyası yüklenince içindeki konuşmayı yazıya döken ve farklı sesleri
"Kişi 1, Kişi 2…" diye ayıran bir web uygulaması. Buğra ve arkadaşları sabit bir linkten
kullanacak. İşlem **Buğra'nın bilgisayarında yapılmayacak**, kimse para ödemeyecek, kimse bir şey kurmayacak.

## Hedefler
- Linki açan herkes video/ses dosyasını sürükleyip bırakarak transkript alabilsin.
- Çıktı: zaman damgalı, konuşmacı etiketli metin. Örnek: `[00:03] Kişi 1: Merhaba…`
- Uzun videolarda da aynı ses baştan sona aynı etiketi taşısın (Kişi 1 hep Kişi 1 kalsın).
- Kopyala butonu ile .txt ve .srt (altyazı) olarak indirme.
- Varsayılan dil Türkçe. Dil açılır listeden seçilir (Türkçe, İngilizce, Almanca, Fransızca, Arapça); kütüphane dili otomatik algılayamadığı için "otomatik algıla" seçeneği yoktur.
- Arayüz Türkçe.

## Hedef dışı
- Kullanıcı hesabı, giriş ekranı, transkriptleri sunucuda saklama.
- Konuşmacılara gerçek isim tahmin ettirmek (kullanıcı etiketleri sonradan elle değiştirebilir, aşağıda).
- Telefonda iyi performans garantisi (çalışır ama yavaş olabilir).

## Başarısızlık sayılacak durumlar (anti-hedefler)
- Videonun herhangi bir sunucuya gönderilmesi.
- Model indirilirken ya da işlerken ekranın donup ne olduğunun anlaşılmaması.
- Kurulum, token, hesap istemesi.

## Kısıtlar
- Tüm yapay zeka işlemi kullanıcının tarayıcısında çalışır (Transformers.js + ONNX Runtime Web).
- Barındırma: GitHub Pages (statik site, ücretsiz). Claude artifact'ı kullanılamaz çünkü
  orada dışarıdan model indirmek engelli.
- İlk açılışta modeller indirilir (yüzlerce MB), tarayıcı önbelleğe alır.
- WebGPU varsa (Chrome/Edge) GPU, yoksa WASM (işlemci) ile yavaş ama çalışır.

## Değerlendirilen yaklaşımlar
1. **Buğra'nın laptopunda Gradio + paylaşım linki** — en kaliteli ve bedava, ama Buğra'nın
   bilgisayarını kullanıyor. Elendi.
2. **Google Colab defteri** — bedava, GPU'lu, kaliteli; ama her kullanımda kurulum ve
   Hugging Face token gerekiyor. Elendi (arkadaşlar uğraşmasın).
3. **Hugging Face Spaces ücretsiz CPU** — sabit link ama çok yavaş. Elendi.
4. **Ücretli API (AssemblyAI vb.)** — para + sunucu gerekiyor. Elendi.
5. **Tarayıcıda çalışan statik web uygulaması (SEÇİLEN)** — bedava, sunucusuz, kurulumsuz,
   gizli. Bedeli: hız kullanıcının cihazına bağlı, modeller tam sürümden küçük.

## Nasıl çalışır (seçilen yaklaşım)
1. Kullanıcı dosyayı bırakır → tarayıcı sesi videodan ayırır, 16 kHz mono'ya çevirir.
2. **Yazıya dökme:** Whisper (çok dilli) kelime düzeyinde zaman damgalarıyla.
3. **Kimin konuştuğu:** pyannote segmentation-3.0 sesi konuşma parçalarına böler;
   her parçadan bir "ses izi" (WeSpeaker gömme vektörü) çıkarılır ve benzer ses izleri
   kümelenir → uzun videoda da tutarlı Kişi 1/2/3 etiketleri.
4. Kelimeler zamanlarına göre konuşmacılara atanır, aynı kişinin ardışık cümleleri birleştirilir.
5. Ağır işler bir Web Worker'da yapılır; arayüz donmaz, ilerleme yüzdesi gösterilir.

## Ekran
```
┌─────────────────────────────────────────────┐
│  Konuşmacılı Transkript                      │
│  [ Videoyu buraya sürükle ya da seç ]        │
│  Dil: [Türkçe ▾]  Kalite: [Dengeli ▾]        │
│  Kişi sayısı: [Otomatik ▾]   [ Başlat ]      │
│  ▓▓▓▓▓▓▓░░░ Yazıya dökülüyor… %62            │
├─────────────────────────────────────────────┤
│  [00:03] Kişi 1: Merhaba, bugün…             │
│  [00:07] Kişi 2: Tamam, önce…                │
│  [Kopyala] [.txt indir] [.srt indir]         │
└─────────────────────────────────────────────┘
```
- Kalite seçenekleri: Hızlı (whisper-base), Dengeli (whisper-small, varsayılan),
  En doğru (whisper-large-v3-turbo, güçlü ekran kartı ister).
- Kişi sayısı biliniyorsa seçilir, kümeleme daha isabetli olur.
- Etiket yeniden adlandırma: "Kişi 1" üzerine tıklayıp "Ahmet" yazınca tüm metinde değişir.
- Video oynatıcı: transkriptte bir satıra tıklayınca video o saniyeye atlar.

## Teknik kararlar (Claude'un kararı)
- Sade HTML + JavaScript (derleme adımı yok), Transformers.js CDN'den, sürümü sabitlenmiş.
  Böylece Buğra dosyaları GitHub'a yükleyince doğrudan çalışır.
- Dosya yapısı: `index.html`, `style.css`, `app.js` (arayüz), `worker.js` (modeller),
  `diarize.js` (kümeleme), `README.md` (kurulum ve GitHub Pages adımları, Türkçe).
- Her dosyada Buğra'nın öğrenebilmesi için açıklayıcı Türkçe yorumlar.

## Bilinen sınırlar
- Üst üste konuşmalar ve çok benzer sesler karışabilir.
- Çok uzun videolar (1 saat+) tarayıcı belleğini zorlayabilir; uyarı gösterilir.
- Türkçe doğruluk "Dengeli"de iyi, "Hızlı"da belirgin şekilde düşer.

## Yapan kişiye bırakılanlar
- Kümeleme eşik değerinin Türkçe örneklerle ayarlanması.
- WeSpeaker modelinin ONNX Runtime Web ile doğrudan mı yoksa Transformers.js üzerinden mi yükleneceği.
