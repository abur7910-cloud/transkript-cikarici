# Konuşmacılı Transkript — Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tarayıcıda çalışan, video/ses dosyasından konuşmacı etiketli transkript çıkaran statik web uygulaması.

**Architecture:** Statik HTML/JS (derleme yok). Arayüz `app.js`'te, ağır modeller bir modül Web Worker'da (`worker.js`). Saf mantık (zaman biçimi, kümeleme, kelime–konuşmacı eşleme) `lib/` altında, Node'da `node:test` ile test edilir.

**Tech Stack:** `@huggingface/transformers@4.3.2` (jsDelivr CDN, ESM), Whisper ONNX (`onnx-community/whisper-base_timestamped|small_timestamped|large-v3-turbo_timestamped`), `onnx-community/pyannote-segmentation-3.0`, `onnx-community/wespeaker-voxceleb-resnet34-LM`, Node 18+ test runner.

**Spec:** `docs/tasarim.md`

## Global Constraints
- Hiçbir ses/video verisi sunucuya gönderilmez; tek ağ trafiği CDN'den kütüphane ve HF'den model indirmesi.
- Transformers.js sürümü `4.3.2` olarak sabit.
- Arayüz metinleri Türkçe; etiketler `Kişi 1`, `Kişi 2`… (ilk konuşana göre numaralanır).
- Varsayılan dil `turkish`, varsayılan kalite `Dengeli` (whisper-small).
- WebGPU varsa `device: 'webgpu'`, yoksa `'wasm'`.
- Her dosyada Türkçe açıklayıcı yorumlar (kullanıcı yeni başlayan).

## Review Focus
- Hiç konuşma olmayan dosya → "Konuşma bulunamadı" mesajı, çökme yok (Task 2 testi).
- Tek kişilik kayıt → herkes `Kişi 1` (Task 3 testi: tüm gömmeler benzer → tek küme).
- Hiçbir konuşmacı aralığına düşmeyen kelime → en yakın aralığın konuşmacısı (Task 2 testi).
- Kullanıcı kişi sayısını gerçek küme sayısından fazla seçerse → en fazla gömme sayısı kadar küme (Task 3 testi).
- Desteklenmeyen/bozuk dosya → anlaşılır Türkçe hata, arayüz kullanılabilir kalır (Task 5 elle kontrol).

---

### Task 1: Biçimlendirme yardımcıları
**Files:** Create `lib/format.js`, `test/format.test.js`, `package.json` (`"type":"module"`, `"test":"node --test"`)

**Produces:**
- `formatClock(sec:number) -> string` → `"01:02"` ya da saat varsa `"1:02:03"`
- `formatSrtTime(sec) -> string` → `"00:01:02,500"`
- `toTxt(segments, names) -> string` — her satır `[mm:ss] Ad: metin`
- `toSrt(segments, names) -> string` — numaralı SRT blokları, metin `Ad: metin`
- `Segment = {speaker:number, start:number, end:number, text:string}`; `names: Record<number,string>` yoksa `Kişi ${speaker+1}`

- [ ] Test: `formatClock(62)==="01:02"`, `formatClock(3723)==="1:02:03"`, `formatSrtTime(62.5)==="00:01:02,500"`, `toTxt([{speaker:0,start:3,end:5,text:"Merhaba"}],{})==="[00:03] Kişi 1: Merhaba"`, `toSrt` ilk bloğu `"1\n00:00:03,000 --> 00:00:05,000\nKişi 1: Merhaba\n"`, isim verilirse `names={0:"Ahmet"}` → `"Ahmet: Merhaba"`.
- [ ] `npm test` → FAIL; uygula; `npm test` → PASS.

### Task 2: Kelimeleri konuşmacılara eşleme
**Files:** Create `lib/align.js`, `test/align.test.js`

**Produces:**
- `assignSpeakers(words, turns) -> Segment[]`
  - `words: {text:string,start:number,end:number}[]` (Whisper kelime zaman damgaları)
  - `turns: {speaker:number,start:number,end:number}[]`
  - Her kelime, orta noktasıyla en çok örtüşen turn'ün konuşmacısını alır; hiçbiriyle örtüşmüyorsa zamanca en yakın turn'ünkini. Turn yoksa herkes konuşmacı 0.
  - Aynı konuşmacının ardışık kelimeleri tek segmentte birleşir; aradaki sessizlik > 2 sn ise yeni segment. Metin `trim()`'lenir, boşluklar tekleşir.
  - `words` boşsa `[]`.

- [ ] Testler: iki konuşmacı basit ayrım; boşlukta kalan kelime en yakın turn'e; turn listesi boş → tek konuşmacı; 3 sn sessizlik → iki segment; boş giriş → `[]`.
- [ ] FAIL → uygula → PASS.

### Task 3: Ses izi kümeleme
**Files:** Create `lib/cluster.js`, `test/cluster.test.js`

**Produces:**
- `cosineSim(a:Float32Array|number[], b) -> number`
- `clusterEmbeddings(embs:number[][], {numSpeakers?:number, threshold?:number=0.3, weights?:number[], minWeight?:number}) -> number[]` (otomatikte toplam ağırlığı `minWeight`'in altındaki kümeler en benzer büyük kümeye katılır; worker parça sürelerini ve 2,5 sn verir)
  - Ortalama bağlantılı (average-linkage) aglomeratif kümeleme, kosinüs benzerliği.
  - `numSpeakers` verilirse `min(numSpeakers, embs.length)` kümeye kadar birleştir; verilmezse en yüksek benzerlik `< threshold` olunca dur.
  - Dönen etiketler ilk görünme sırasına göre 0,1,2… yeniden numaralanır.
  - `embs` boşsa `[]`.

- [ ] Testler: iki belirgin grup (`[1,0]` civarı ve `[0,1]` civarı) → `[0,0,1,1]` ya da sırası korunarak; hepsi benzer → hep 0; `numSpeakers:5` ve 3 gömme → en çok 3 farklı etiket; `numSpeakers:2` zorlaması; boş → `[]`; ilk görünme sırası (`[[0,1],[1,0]]` → `[0,1]`).
- [ ] FAIL → uygula → PASS.

### Task 4: Model worker'ı
**Files:** Create `worker.js` (modül worker)

**Consumes:** `assignSpeakers` (Task 2), `clusterEmbeddings` (Task 3).

**Mesaj protokolü:**
- Gelen: `{type:'run', audio:Float32Array /*16 kHz mono*/, language:string|null, quality:'fast'|'balanced'|'best', numSpeakers:number|null}`
- Giden: `{type:'status', stage:'download'|'transcribe'|'diarize'|'done', progress:0..1, text:string}`, `{type:'result', segments:Segment[], device:'webgpu'|'wasm'}`, `{type:'error', message:string}`

**Yaklaşım:**
1. Cihaz: `navigator.gpu?.requestAdapter()` başarılıysa webgpu. Whisper dtype webgpu'da `{encoder_model:'fp32', decoder_model_merged:'q4'}` ("En doğru"da kodlayıcı `shader-f16` varsa `fp16`, yoksa `q8`), wasm'da `'q8'`. WebGPU'da yükleme ya da metne dökme hata verirse bir kez wasm + q8 ile yeniden denenir ve worker'ın geri kalanında wasm kullanılır.
2. Whisper: `pipeline('automatic-speech-recognition', id, {device, dtype, progress_callback})`, çağrı `{language, task:'transcribe', return_timestamps:'word', chunk_length_s:30, stride_length_s:5}` → `chunks` kelimelere dönüştürülür.
3. Bölütleme: sesi 10 sn pencerelerle (5 sn kaydırma değil, örtüşmesiz yeterli) `AutoModelForAudioFrameClassification` + `processor.post_process_speaker_diarization` ile çalıştır; çıkan parçaların sadece zaman aralıklarını kullan (pencere içi id'ler küresel değil). 0.4 sn'den kısa parçaları at.
4. Her parça için ses dilimi → `AutoModel` wespeaker + `AutoFeatureExtractor` → gömme vektörü. 1.5 sn'den uzun parçalar ortadaki 3 sn ile sınırlanır.
5. `clusterEmbeddings` → turn listesi → `assignSpeakers` → `result`.
6. Modeller ilk yüklemeden sonra worker içinde tutulur (ikinci dosyada yeniden indirilmez).
7. Kelime yoksa `result` boş `segments` ile döner (arayüz "Konuşma bulunamadı" der).

- [ ] Elle doğrulama (Task 6'da tarayıcıda).

### Task 5: Arayüz
**Files:** Create `index.html`, `style.css`, `app.js`

**Consumes:** worker protokolü (Task 4), `toTxt`, `toSrt`, `formatClock` (Task 1).

**Davranış (tasarımdaki ekran):**
- Sürükle-bırak + dosya seçici (`video/*,audio/*`); seçilince sağda/üstte `<video>` önizleme (`URL.createObjectURL`).
- Ses çözme: `new AudioContext({sampleRate:16000}).decodeAudioData(arrayBuffer)` → kanalların ortalaması → mono `Float32Array`. Hata → "Bu dosyanın sesi okunamadı. MP4, MP3, WAV, WebM deneyin." Süre > 60 dk → uyarı (engel değil).
- Seçimler: dil (`turkish` varsayılan, `english`, `german`, `french`, `arabic`; "Otomatik" yok — kütüphane dili kendisi algılayamaz), kalite (Hızlı/Dengeli/En doğru), kişi sayısı (Otomatik, 2–6).
- İlerleme çubuğu + aşama metni; çalışırken Başlat devre dışı.
- Sonuç listesi: her segment satırı `[mm:ss] Ad: metin`; konuşmacıya göre renk; satıra tıklayınca `video.currentTime = start` ve oynat.
- Ad değiştirme: ada tıklayınca satır içi metin kutusu; Enter → `names[speaker]` güncellenir, tüm liste yeniden çizilir.
- Kopyala (`navigator.clipboard.writeText(toTxt)`), `.txt` ve `.srt` indir (`Blob` + `<a download>`).
- Alt bilgi: "Dosyan bilgisayarından çıkmaz; her şey tarayıcında çalışır." ve kullanılan cihaz (GPU/İşlemci).
- Tüm metin `textContent` ile basılır (XSS yok).

- [ ] Elle doğrulama Task 6'da.

### Task 6: README + uçtan uca deneme
**Files:** Create `README.md`

- [ ] README (Türkçe): ne işe yarar; yerelde deneme (`npx serve .` ya da VS Code Live Server); GitHub'a yükleme ve Pages açma adımları (Settings → Pages → Branch: main / root); sınırlar.
- [ ] `npm test` → tüm testler PASS.
- [ ] Yerel sunucuda Chrome ile kısa iki kişilik bir videoda dene: modeller iner, ilerleme ilerler, en az iki farklı `Kişi` etiketi çıkar, satıra tıklayınca video atlar, .srt iner.
