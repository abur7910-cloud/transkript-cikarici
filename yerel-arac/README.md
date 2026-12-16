# Konuşmacılı Transkript — Yerel Araç (Windows + NVIDIA ekran kartı)

Uzun ses/video kayıtlarını bilgisayarınızda metne döker ve konuşanları **Kişi 1, Kişi 2…** diye ayırır.
Ses dosyanız hiçbir yere gönderilmez; internet sadece modelleri ilk kez indirmek için kullanılır.

Çıktı satırları şöyledir: `[05:12] Kişi 1: Merhaba, toplantıyı başlatalım.` (kayıt bir saati geçerse `[1:05:12]`).

## 1. Python 3.12 kurun

1. https://www.python.org/downloads/ adresinden **Python 3.12** indirin.
2. Kurulumun ilk ekranında **"Add python.exe to PATH"** kutusunu işaretleyin. *(Neden: `kur.bat` Python'u bulabilsin diye.)*
3. **"py launcher"** kutusu işaretli kalsın (varsayılan olarak işaretlidir; "Customize installation" derseniz kaldırmayın). *(Neden: `kur.bat` Python'u `py` komutuyla çalıştırır.)*
4. "Install Now" ile kurun.

Python 3.11 de çalışır; `kur.bat` önce 3.12'yi, yoksa 3.11'i kullanır.

> **Microsoft Store'daki Python'u kullanmayın.** Store sürümünde `py` başlatıcısı yoktur; `kur.bat` o zaman `python` komutunu dener (sadece 3.11 ya da 3.12 ise kabul eder), ama araç Store sürümüyle denenmedi. Python'u mutlaka python.org'dan kurun.

> **Klasörü OneDrive dışında tutun.** Kurulumla oluşan `.venv` klasörü birkaç GB'tır; klasör OneDrive'a eşitlenen bir yerdeyse (ör. Masaüstü ya da Belgeler OneDrive'a bağlıysa) OneDrive bunu yüklemeye çalışır ve kurulum yavaşlar ya da bozulabilir. `yerel-arac` klasörünü örneğin `C:\transkript\yerel-arac` gibi bir yere koyun.

## 2. Hugging Face hesabı, token ve model şartı

Konuşmacıları ayıran model (pyannote) "kilitli" bir modeldir: indirmek için ücretsiz bir hesap ve şartların kabulü gerekir.

1. https://huggingface.co adresinde ücretsiz hesap açın.
2. https://huggingface.co/settings/tokens adresinde **Create new token** deyin, türü **Read** seçin, token'ı kopyalayın (`hf_` ile başlar).
3. Şu sayfaya aynı hesapla girin ve formu doldurup **"Agree and access repository"** düğmesine basın:
   https://huggingface.co/pyannote/speaker-diarization-community-1
   *(Kabul edilmesi gereken tek sayfa budur; başka bir modele gerek yok.)*

## 3. Kurulum: `kur.bat`

`kur.bat` dosyasına çift tıklayın. Bir kez çalıştırmanız yeter; internet hızınıza göre 10–20 dakika sürebilir ve birkaç GB indirir.

- `.venv` adlı sanal ortam açar (paketler bilgisayarınızı kirletmez, sadece bu klasörde durur).
- RTX ekran kartı için gereken **CUDA 12.8'li PyTorch'u** kurar, sonra diğer paketleri kurar.
- Sonunda ekran kartınızın adını yazar (ör. `NVIDIA GeForce RTX 5070 Laptop GPU`). "EKRAN KARTI BULUNAMADI" yazarsa aşağıdaki sorun giderme bölümüne bakın.
- `.env` dosyasını oluşturup Not Defteri'nde açar. `HF_TOKEN=` yazısının hemen sonuna token'ınızı yapıştırın (boşluk bırakmayın), kaydedin:

  ```
  HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxx
  ```

## 4. Kullanım

### Arayüz ile: `baslat.bat`

`baslat.bat` dosyasına çift tıklayın; tarayıcınızda bir sayfa açılır (sadece bu bilgisayardan erişilir).
Dosyayı seçin, dili (varsayılan Türkçe), modeli ve gerekiyorsa kişi sayısını seçip **Başlat**'a basın.
Bittiğinde metin ekranda görünür; kopyalayabilir ya da `.txt` / `.srt` olarak indirebilirsiniz.
Kapatmak için siyah pencereyi kapatın.

- **Oynatıcı:** dosyayı seçince sol tarafta video (ses dosyasında ses) oynatıcısı açılır.
- **Satıra tıklama:** transkriptte bir satıra tıklayınca oynatıcı o saniyeye gider ve oynatır (metni sürükleyerek seçerken atlamaz).
- **İsim değiştirme:** "Konuşmacı" listesinden kişiyi seçin, "Yeni ad" kutusuna adı yazıp **Adı değiştir**'e (ya da Enter'a) basın. Metin, indirilen dosyalar ve `ciktilar` klasöründeki dosyalar güncellenir. Kutuyu boş bırakıp basarsanız ad "Kişi N"ye döner.
- **Masaüstü kısayolu:** `baslat.bat`'a sağ tıklayın → **Diğer seçenekleri göster → Gönder → Masaüstü (kısayol oluştur)**.

Gradio dosyanın bir kopyasını geçici klasöre alır; diskte en az video boyutu kadar boş yer olsun.

**Sonuçlar nereye kaydedilir?** Arayüz her sonucu ayrıca `yerel-arac\ciktilar\` klasörüne `<dosya adı>-transkript.txt` ve `.srt` olarak kaydeder (aynı adlı dosya varsa üstüne yazmaz, `(2)` gibi bir ek alır). Dosyaların tam yolu "Durum" kutusunda yazar. Tarayıcı sekmesi kapansa bile sonuç kaybolmaz.

**Uzun kayıtlarda (bir saatten uzun):** iş saatler sürebilir. Bu sırada
- dizüstü bilgisayarı **şarja takılı** tutun,
- **Ayarlar → Sistem → Güç** (Windows 11'de "Güç ve pil") bölümünde **"Ekran ve uyku"** altındaki uyku ayarlarını **"Hiçbir zaman"** yapın (iş bitince eski hâline getirebilirsiniz). Bilgisayar uykuya geçerse işlem durur.
- 30 dakikadan uzun kayıtlar bellek yetsin diye kendiliğinden ~25 dakikalık parçalara bölünerek işlenir; ilerleme çubuğu parçalar boyunca ilerler.

- **Doğru (large-v3):** daha isabetli, daha yavaş. **Hızlı (large-v3-turbo):** daha hızlı, biraz daha az isabetli.
- **Kişi sayısı:** kaç kişinin konuştuğunu biliyorsanız seçmek sonucu iyileştirir; bilmiyorsanız "Otomatik".

### Komut satırı ile

Klasörde bir komut istemi açıp (adres çubuğuna `cmd` yazın) çalıştırın. Dosya adında boşluk veya Türkçe karakter varsa tırnak içine alın:

```
.venv\Scripts\python transkript.py "10. Hafta-Toplantı Kaydı.mp4" --dil tr --kisi 3 --model large-v3
```

Seçenekler: `--dil` (tr, en, de, fr, ar…), `--kisi` (kişi sayısı), `--model` (`large-v3` ya da `large-v3-turbo`), `--cikti` (çıktı klasörü; varsayılan girdi dosyasının klasörü). Ayrıntı için: `.venv\Scripts\python transkript.py --help`

Çıktı klasörüne yazılamazsa (izin yok, disk dolu…) dosyalar `yerel-arac\ciktilar\` klasörüne yazılır; oraya da yazılamazsa metin pencereye basılır.

## İlk çalıştırmada model indirilir

İlk transkriptte Whisper large-v3 (yaklaşık **3 GB**) ve pyannote modelleri indirilir; ilk iş bu yüzden uzun sürer, ilerleme çubuğu bir süre durmuş gibi görünebilir. Sonraki çalıştırmalarda tekrar indirilmez ve internet gerekmez.

## Sorun giderme

| Belirti | Neden / çözüm |
|---|---|
| `kur.bat` "Python bulunamadı" der | Python kurulmamış ya da kurarken "Add python.exe to PATH" işaretlenmemiş. Python'u kaldırıp 1. adımdaki gibi yeniden kurun, sonra `kur.bat`'ı çalıştırın. |
| "Önce kur.bat'ı çalıştırın" | `.venv` klasörü yok; `kur.bat`'ı bir kez çalıştırın. |
| 401 / "erişim izni vermedi" | Token yanlış ya da model şartları kabul edilmemiş. 2. adımdaki sayfada **Agree and access repository**'ye bastığınızdan ve `.env` içindeki token'ın doğru olduğundan emin olun. |
| "HF_TOKEN bulunamadı" | `.env` dosyası yok ya da `HF_TOKEN=` satırı boş. `yerel-arac` klasöründeki `.env` dosyasına token'ı yazın. |
| `sm_120` uyarısı ("not compatible with the current PyTorch installation") | RTX 50 serisi CUDA 12.8'li PyTorch ister; işlemci sürümü ya da eski torch kurulmuş. `.venv` klasörünü silip `kur.bat`'ı yeniden çalıştırın. |
| `CUBLAS_STATUS_NOT_SUPPORTED` | RTX 50 serisinde `int8_float16` hesaplama türü bu hatayı verir. Bu araç ekran kartında yalnızca `float16` kullanır; hatayı yine de görürseniz `kur.bat`'ı yeniden çalıştırarak paketleri güncelleyin. |
| "Ekran kartı bulunamadı, işlemciyle devam ediliyor" | Büyük ihtimalle PyTorch'un işlemci sürümü kurulu. `kur.bat`'ı yeniden çalıştırın; işlemci sürümünü fark edip ekran kartı sürümüyle değiştirir. Elle kontrol: `yerel-arac` klasöründe cmd açıp `.venv\Scripts\python -c "import torch;print(torch.__version__, torch.cuda.is_available())"` yazın; `+cu128 True` görmelisiniz. Yine olmazsa NVIDIA sürücüsünü güncelleyin. |
| "Dosya okunamadı ya da içinde ses yok" | Dosya bozuk ya da ses kanalı yok. Başka bir oynatıcıda sesi olduğunu kontrol edin. |
| "Konuşma bulunamadı." | Kayıt sessiz ya da konuşma algılanamadı. |
| Tek kişinin konuştuğu kayıtta "Kişi 1" ve "Kişi 2" çıkıyor | Otomatik modda kısa bir bölüm ayrı kişi sanılabilir. Kaç kişi konuştuğunu biliyorsanız **Kişi sayısı**'nı seçin (tek kişi için 1). |
| Satıra tıklayınca video atlamıyor | Sayfayı yenileyin (F5). Ses dosyalarında oynatıcı farklı çalıştığı için atlama her tarayıcıda çalışmayabilir; videolarda çalışır. |
| "Bellek yetmedi" (out of memory) | Ekran kartını kullanan diğer programları ve oyunları (tarayıcıyı da) kapatın, **Hızlı** modeli seçin; yine olmazsa dosyayı daha kısa parçalara bölüp ayrı ayrı işleyin. |
| "Hugging Face'e şu an ulaşılamıyor" | Hugging Face sunucusu geçici olarak cevap vermiyor; token'ınızla ilgisi yok. Biraz sonra tekrar deneyin. |
| "Konuşma metne dökülürken bir hata oluştu" | Siyah komut penceresindeki `[Ayrıntı]` satırları hatanın nedenini yazar. Bilgisayarı yeniden başlatıp tekrar deneyin; sorun bildirirken o satırları paylaşın. |
| `py` bulunamıyor / "Python bulunamadı" (Python kurulu olduğu hâlde) | Python Microsoft Store'dan kurulmuş ya da sürümü 3.11/3.12 dışında olabilir (`py` yoksa `kur.bat` `python` komutunu dener ve sadece 3.11/3.12'yi kabul eder). Python 3.12'yi python.org'dan kurun ("py launcher" işaretli kalsın). |
