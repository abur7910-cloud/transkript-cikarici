# Konuşmacılı Transkript

Bir video ya da ses dosyasını tarayıcıya bırakırsın; program konuşmayı yazıya döker ve her cümlenin başına kimin konuştuğunu yazar (`[00:03] Kişi 1: Merhaba…`). Sonucu kopyalayabilir, `.txt` ya da `.srt` (altyazı) olarak indirebilir, `Kişi 1` gibi etiketleri gerçek isimlerle değiştirebilirsin. Her şey senin tarayıcında çalışır; sunucu yoktur.

## Nasıl çalışır?

1. **Whisper** (`worker.js`): konuşmayı kelime kelime, zaman damgalarıyla metne döker.
2. **pyannote segmentation** (`worker.js`): sesi 10 saniyelik pencerelerde tarar ve "şu saniyeler arasında biri konuşuyor" aralıklarını bulur.
3. **WeSpeaker** (`worker.js`): her aralıktan, o kişinin sesini temsil eden bir sayı dizisi (ses izi) çıkarır.
4. **Kümeleme** (`lib/cluster.js`): birbirine benzeyen ses izleri aynı kişiye gruplanır. Numaralar ilk konuşana göre verilir (`lib/align.js`).
5. **Eşleme** (`lib/align.js`): her kelime, zamanı denk gelen konuşmacıya atanır; peş peşe aynı kişinin kelimeleri satırlara birleşir.

Diğer dosyalar: `index.html` + `style.css` (arayüz), `app.js` (dosya seçme, ses çözme, ekrana yazdırma, indirme), `lib/wave.js` (ses dalgasının hesabı), `lib/ornek.js` (açılıştaki örnek sonuç), `lib/format.js` (zaman ve `.srt` biçimi), `lib/audio-helpers.js` (ses yardımcıları), `lib/store.js` (sonucu tarayıcıda saklama), `test/` (testler).

**Ses dalgası:** İş sürerken soldan sağa koyulaşır, bitince her yeri o an konuşan kişinin rengine boyanır. Dalgaya tıklayınca video o ana gider.

Modeller ve kütüphane internetten (jsDelivr ve Hugging Face) indirilir; bu yüzden ilk çalıştırmada internet gerekir.

## Kendi bilgisayarında, ekran kartıyla: yerel araç

Saatlerce süren ders/toplantı kayıtları tarayıcıda çok yavaş işlenir. NVIDIA ekran kartı olan bir Windows bilgisayarın varsa, aynı işi bilgisayarında çok daha hızlı yapan **yerel aracı** kurabilirsin: [`yerel-arac/`](yerel-arac/) klasörü.

- **Ne yapar:** Web sitesiyle aynı çıktı (`[mm:ss] Kişi N: metin`, `.txt` / `.srt`), video oynatıcı, satıra tıklayınca o ana atlama, isim değiştirme. Uzun kayıtları parça parça işler; boyut/süre sınırı yoktur.
- **Ne gerekir:** Windows 10/11, NVIDIA ekran kartı (RTX 30/40/50 serisi önerilir; yoksa işlemciyle de çalışır ama yavaştır), Python 3.12, ücretsiz bir Hugging Face hesabı ve ~10 GB boş disk.
- **Gizlilik:** Ses/video dosyan bilgisayarından çıkmaz; internet sadece ilk çalıştırmada modelleri indirmek için kullanılır.

**Kurulum özeti** (ayrıntılı ve adım adım anlatım: [`yerel-arac/README.md`](yerel-arac/README.md)):
1. Bu sayfada yeşil **Code → Download ZIP** ile projeyi indir, içindeki `yerel-arac` klasörünü `C:\yerel-arac` gibi **OneDrive dışında** bir yere koy.
2. python.org'dan **Python 3.12** kur ("Add python.exe to PATH" işaretli).
3. Hugging Face'te [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) sayfasında şartları kabul et ve [Settings → Tokens](https://huggingface.co/settings/tokens) sayfasından **Read** türünde bir token oluştur. Token herkesin kendine aittir; başkasıyla paylaşma.
4. `kur.bat`'a çift tıkla (birkaç GB indirir). Açılan `.env` dosyasına `HF_TOKEN=` satırından sonra kendi token'ını yapıştır.
5. `baslat.bat`'a çift tıkla; araç tarayıcıda açılır.

## Yerelde çalıştırma

`index.html` dosyasına çift tıklayıp açmak **çalışmaz**. Sebep: model işlemleri bir "module worker" içinde yürür ve tarayıcılar bunu `file://` ile açılan sayfalarda engeller. Sayfayı küçük bir yerel sunucu üzerinden açman gerekir. Üç yol var:

**Windows ve Python varsa (en kolayı):** `dene.bat` dosyasına çift tıkla. Siteyi sadece bu bilgisayarda açan küçük bir sunucu başlatır; işin bitince siyah pencereyi kapat.

**A) VS Code "Live Server" eklentisi**
1. VS Code'da Extensions (Ctrl+Shift+X) → "Live Server" (Ritwick Dey) → Install.
2. Proje klasörünü VS Code'da aç (File → Open Folder).
3. `index.html` dosyasına sağ tıkla → **Open with Live Server**. Tarayıcı `http://127.0.0.1:5500` adresinde açılır.

**B) `npx serve .`**
1. [Node.js](https://nodejs.org) kurulu olmalı (LTS sürümü).
2. VS Code'da Terminal → New Terminal; proje klasöründeyken `npx serve .` yaz.
3. Terminalde yazan adresi (genelde `http://localhost:3000`) Chrome ya da Edge'de aç.

## GitHub Pages'e yükleme

Pages, dosyalarını internete ücretsiz sunar; böylece arkadaşların sadece bir linkle kullanabilir. Önce GitHub'da yeni bir **public** repo oluştur (ör. `transkript`).

**Yol 1: Git bilmeden (web sitesinden)**
1. Repo sayfasında **Add file → Upload files**.
2. `index.html`, `style.css`, `app.js`, `worker.js`, `coi-serviceworker.js` dosyalarını ve `lib` klasörünü sürükle-bırak (klasör de sürüklenebilir). `docs`, `test` ve `package.json` isteğe bağlıdır.
3. **Commit changes** düğmesine bas.

**Yol 2: Git komutlarıyla**
```
git init
git add .
git commit -m "ilk sürüm"
git branch -M main
git remote add origin https://github.com/<kullanıcı-adı>/<repo-adı>.git
git push -u origin main
```
(`.gitignore` dosyası `node_modules/` ve `.superpowers/` klasörlerini zaten dışarıda bırakır.)

**Pages'i açma (iki yolda da aynı)**
1. Repo → **Settings → Pages**.
2. **Source:** `Deploy from a branch`.
3. **Branch:** `main`, klasör `/ (root)` → **Save**.
4. 1–2 dakika sonra adres hazır olur:
   `https://<kullanıcı-adı>.github.io/<repo-adı>/`

Pages adresi `https://` olduğu için module worker sorunsuz çalışır.

## Testleri çalıştırma

Saf mantık kısımları (zaman biçimi, kümeleme, kelime–konuşmacı eşleme, ses dalgası hesabı) Node ile test edilir. Node 18 ya da üstü gerekir (`node --version` ile bak). Proje klasöründe:

```
npm test
```

Tüm testler geçmeli. Yapay zekâ modelleri ve arayüz bu testlerin kapsamında değildir; onlar aşağıdaki kontrol listesiyle elle denenir.

## Kalite seçenekleri ve beklentiler

| Seçenek | Model | Ne zaman? |
|---|---|---|
| Hızlı | whisper-base | Zayıf bilgisayar, hızlı deneme; hatalar daha çok |
| Dengeli (varsayılan) | whisper-small | Çoğu durumda iyi denge |
| En doğru | whisper-large-v3-turbo | Güçlü ekran kartı (WebGPU) ister; zayıf makinede çok yavaş olabilir |

- **WebGPU** (ekran kartı hızlandırması) Chrome ve Edge'de var; varsa program otomatik kullanır, yoksa işlemciye (wasm) döner ve daha yavaş çalışır.
- **Telefonda** hem bellek hem hız sorunu yaşanır; bilgisayar önerilir.
- **İlk açılışta yüzlerce MB** model iner (seçilen kaliteye göre değişir). Sonra tarayıcı önbelleğinden gelir, yeniden inmez. İnerken sayfayı kapatma.

## İlk deneme kontrol listesi

Bu kısmı kendi bilgisayarında, Chrome ya da Edge'de, yerel sunucuyla (yukarıdaki A veya B) sırayla dene. İki kişinin konuştuğu kısa (1–2 dk) bir video kullan.

1. Sayfa açılıyor, dil "Türkçe", kalite "Dengeli" görünüyor.
2. Videoyu seç, **Başlat**'a bas. "Modeller indiriliyor… %" yazısı çıkıyor ve yüzde ilerliyor.
3. İndirme bitince aşama metinleri değişiyor, ses dalgası soldan sağa koyulaşıyor.
4. Sonuçta en az iki farklı etiket (`Kişi 1`, `Kişi 2`) görünüyor ve genelde doğru kişide.
5. Bir satıra ya da ses dalgasına tıklayınca video o saniyeye atlıyor ve oynuyor.
6. `.srt` indir; dosya iniyor ve not defterinde açınca zamanlı, etiketli altyazı görünüyor.
7. "Konuşan sayısı" **Bilmiyorum** iken iki kişilik videoda tam 2 etiket çıkıyor (`Kişi 1`, `Kişi 2`; `Kişi 3` yok).
8. WebGPU'suz bir tarayıcıda (ör. Firefox) ya da ekran kartı olmayan bir bilgisayarda da sonuç geliyor ve altta "Kullanılan cihaz: İşlemci." yazıyor (daha yavaş olabilir).
9. Kalite **En doğru** seçiliyken model ekran kartında yükleniyor: hata vermeden bitiyor ve altta "Kullanılan cihaz: GPU." yazıyor. ("Ekran kartı kullanılamadı, işlemciyle devam ediliyor…" çıkarsa bunu da not et.)

**Bir adım başarısız olursa:** tarayıcıda **F12** → **Console** sekmesini aç, kırmızı hata satırının metnini kopyala ve hangi adımda takıldığını yazarak bildir.

## Bilinen sınırlar

- **Üst üste konuşma:** iki kişi aynı anda konuştuğunda o kısım atlanır ya da yanlış kişiye yazılabilir.
- **Benzer sesler:** sesleri çok benzeyen kişiler (ör. iki erkek kardeş) tek kişi sayılabilir. "Konuşan sayısı" listesinden doğru sayıyı seçmek yardımcı olur.
- **Tek kişilik kayıt:** kısa bir bölüm ayrı kişi sanılıp "Kişi 2" çıkabilir. "Konuşan sayısı"nı **1** seçersen herkes tek kişi sayılır.
- **Uzun kayıtlar:** 1 saatten uzun dosyalarda tarayıcı belleği yetmeyebilir; uyarı çıkar ama engellenmez.
- **Dosya boyutu:** 1,5 GB'tan büyük dosyalar hiç açılmaz (tamamı belleğe okunduğu için sekme çökebilir). Böyle bir videonun sesini ayrı bir MP3/M4A dosyasına çıkarıp onu yükle.
- **Ekran kartı yoksa yavaş:** WebGPU yoksa (ya da ekran kartı hata verirse) işlem işlemcide yapılır. Chrome ve Edge'de işlemcinin birden çok çekirdeği kullanılır (aşağıdaki "Çok çekirdek" bölümü); Safari, Firefox ve iPhone/iPad'deki tüm tarayıcılarda tek çekirdek kullanılır. Uzun videolarda bu yine de yavaş olabilir.
- **Dil otomatik algılanmaz:** kütüphane dili kendisi bulamadığı için dili listeden (Türkçe, İngilizce, Almanca, Fransızca, Arapça) sen seçmelisin. Yanlış dil seçersen yazı anlamsız çıkar.

## Çok çekirdek (coi-serviceworker.js)

İşlemcide birden çok çekirdek kullanmak için tarayıcı, sayfanın "cross-origin isolated" (yalıtılmış) olmasını ister; bunun için sunucunun iki özel başlık (COOP/COEP) göndermesi gerekir ve GitHub Pages bunu yapamaz. Bu yüzden `coi-serviceworker.js` (MIT lisanslı `coi-serviceworker` paketi) bir service worker kurup bu başlıkları sayfaya kendisi ekler (`credentialless` modunda, böylece jsDelivr ve Hugging Face indirmeleri eskisi gibi çalışır); ilk ziyarette sayfa bu yüzden bir kez kendiliğinden yenilenir. Sadece Chromium tabanlı tarayıcılarda (Chrome, Edge…) devreye girer; iPhone ve iPad'de (oradaki Chrome ve Edge de Apple'ın WebKit motorunu kullandığı için) hiç kurulmaz. Masaüstünde en fazla 8, telefonda en fazla 4 çekirdek kullanılır; olmazsa site tek çekirdekle çalışmaya devam eder ve altta "Kullanılan cihaz: İşlemci." yazar (çok çekirdekte "İşlemci (8 çekirdek)" gibi). Bir sorun çıkarsa adresin sonuna `?coi=0` ekleyerek açabilirsin (ör. `https://<kullanıcı-adı>.github.io/<repo-adı>/?coi=0`): service worker kurulmaz, kuruluysa kaldırılır. Bu ayar sadece o ziyaret içindir: adresi `?coi=0` olmadan açınca service worker yeniden kurulur. Bu yüzden sorun yaşayan arkadaşlarına siteyi hep `?coi=0` ile biten bağlantıdan açmalarını söyle (yer imini de o bağlantıyla kaydetsinler). GitHub Pages'e yüklerken `coi-serviceworker.js` dosyasını da yüklemeyi unutma.

- **Yerel değişiklik:** `coi-serviceworker.js`, paketin orijinal hâlinden tek satırla ayrılır: `let coepCredentialless = true;` (pakette `false`). Paketi yeni bir sürüme güncellersen bu satırı yeniden `true` yapmalısın; dosyanın başındaki açıklama nedenini anlatır.
- **Geri alma:** Çok çekirdeği tamamen kapatmak istersen `coi-serviceworker.js` dosyasını **asla silme**. Ziyaretçilerin tarayıcısında kurulu kalan service worker silinen dosyayı bulamayınca kendini güncelleyemez ve eski hâliyle çalışmaya devam eder. Onun yerine dosyanın içeriğini kendini kaldıran küçük bir "boş" sürümle değiştir, örneğin:

  ```js
  // Kendini kaldıran service worker: eski kurulumları temizler.
  self.addEventListener("install", () => self.skipWaiting());
  self.addEventListener("activate", () => {
    self.registration.unregister().then(() => self.clients.matchAll()).then((clients) => {
      clients.forEach((client) => client.navigate(client.url));
    });
  });
  ```

  Bu durumda `index.html` içindeki `coi-serviceworker.js` betiğini de kaldır ki yeniden kurulmasın.

## Gizlilik

Video ve ses dosyan cihazından hiçbir yere gönderilmez; işlem tamamen tarayıcında olur. Tek ağ trafiği, kütüphanenin ve modellerin CDN/Hugging Face'ten indirilmesidir.
