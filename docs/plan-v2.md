# Konuşmacılı Transkript v2 — Uygulama Planı

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Buğra'nın uzun kayıtları için RTX 5070'te çalışan yerel Python aracı + web sitesine sessizlik atlama, paragraf bölme, ara sonuç, kalan süre ve çok çekirdek.

**Architecture:** Yerel araç `yerel-arac/` klasöründe: saf mantık `core.py` (pytest), model akışı `pipeline.py`, arayüz `app.py` (Gradio) ve CLI `transkript.py`, Windows betikleri `kur.bat`/`baslat.bat`. Web değişiklikleri mevcut `lib/*.js`, `worker.js`, `app.js`, `index.html` üzerinde; saf mantık `node --test` ile test edilir.

**Tech Stack:** Python 3.11/3.12, torch ≥ 2.7 (cu128 index `https://download.pytorch.org/whl/cu128`), faster-whisper 1.2.x (ctranslate2 ≥ 4.5), pyannote.audio 4.x (`pyannote/speaker-diarization-community-1`), gradio 6.x, pytest. Web: mevcut @huggingface/transformers 4.3.2, coi-serviceworker (npm, MIT).

**Spec:** `docs/tasarim-v2.md` (ve önceki `docs/tasarim.md`)

## Global Constraints
- Kullanıcıya görünen her metin Türkçe; etiketler `Kişi 1`, `Kişi 2`… ilk konuşana göre.
- Çıktı satır biçimi her iki üründe aynı: `[mm:ss] Ad: metin` (saat varsa `h:mm:ss`), SRT `HH:MM:SS,mmm`.
- Paragraf bölme: aynı konuşmacının segmenti 30 sn'yi geçince bir sonraki cümle sonunda (`.`, `?`, `!`, `…`) yeni paragraf; cümle sonu yoksa 45 sn'de zorla böl.
- faster-whisper `compute_type="float16"` (CUDA), CPU'da `"int8"`. int8_float16 YASAK (RTX 50 cuBLAS hatası).
- Yerel araçta ses dosyası hiçbir sunucuya gönderilmez; sadece model indirme.
- Her dosyada yeni başlayan biri için Türkçe açıklayıcı yorumlar.
- Çalışan web sitesi bozulmamalı: COI/çok çekirdek sağlanamazsa sessizce tek çekirdeğe döner.

## Review Focus
- Video/ses dosyası adı Türkçe karakter veya boşluk içerir (`10. Hafta-…Toplantı Kaydı.mp4`) → yerel araç ve .bat sorunsuz (P2/P3 testleri).
- HF token yok veya model şartları kabul edilmemiş → yerel araç Türkçe, adım söyleyen hata; çökmez (P2 testi).
- CUDA yok/çalışmıyor → yerel araç işlemciye düşer ve bunu söyler (P2 testi).
- Tamamen sessiz kayıt → her iki üründe "Konuşma bulunamadı" (P1/W2 testleri).
- Konuşma bölgesi tespit edilemezse (segmentation boş) web sitesi tüm sesi işlemeye döner, hiçbir kelime kaybolmaz (W2 testi).

---

### Task P1: Yerel araç — saf mantık
**Files:** Create `yerel-arac/core.py`, `yerel-arac/tests/test_core.py`, `yerel-arac/requirements-dev.txt` (`pytest`)

**Produces (core.py):**
- `format_clock(sec: float) -> str`, `format_srt_time(sec: float) -> str` — web `lib/format.js` ile aynı çıktı.
- `Word = dict(text:str, start:float, end:float)`, `Turn = dict(speaker:int|str, start:float, end:float)`, `Segment = dict(speaker:int, start:float, end:float, text:str)`.
- `assign_speakers(words: list[Word], turns: list[Turn]) -> list[Segment]` — web `assignSpeakers` kuralları (orta nokta içeren turn, çoklu ise en çok örtüşen, yoksa en yakın; turn yoksa 0; >2 sn sessizlikte yeni segment; metin boşlukları tekleşir).
- `renumber_speakers(segments) -> list[Segment]` — ilk görünme sırasına göre 0,1,2…; pyannote etiketleri (`"SPEAKER_03"`) de kabul.
- `split_paragraphs(segments, soft_sec=30, hard_sec=45) -> list[Segment]` — Global Constraints kuralı; bölünen parçalar kelime zamanlarını korur (bu yüzden segmentler iç kelime listesi `words` taşır; çıktıda `words` korunabilir).
- `to_txt(segments, names=None) -> str`, `to_srt(segments, names=None) -> str`.

- [ ] Test-first: web testlerindeki eşdeğer vakalar (format, assign, renumber) + paragraf: 70 sn tek konuşmacı, cümle sonları 20/35/50/65 sn → bölünme 35 ve 65'te; cümle sonu yok → 45'te zorla; boş girdi → `[]`.
- [ ] `cd yerel-arac && python -m pytest -q` → PASS. Commit.

### Task P2: Yerel araç — model akışı ve CLI
**Files:** Create `yerel-arac/pipeline.py`, `yerel-arac/transkript.py`, `yerel-arac/requirements.txt`, `yerel-arac/tests/test_pipeline.py`
**Consumes:** P1 fonksiyonları.

**Produces:**
- `run(path: str, language: str = "tr", num_speakers: int | None = None, model: str = "large-v3", progress: Callable[[float, str], None] | None = None) -> dict(segments, device, duration)`.
  1. `decode_audio(path, sampling_rate=16000)`; süre hesapla.
  2. Cihaz: `torch.cuda.is_available()` → `cuda`/float16, değilse `cpu`/int8 ve `progress(…, "Ekran kartı bulunamadı, işlemciyle devam ediliyor…")`.
  3. `WhisperModel(model, device, compute_type)`; `transcribe(audio, language=…, word_timestamps=True, vad_filter=True, beam_size=5)`; segment jeneratörü tüketilirken `progress(seg.end/duration*0.7, "Konuşma metne dökülüyor…")`.
  4. Whisper modelini bellekten bırak (`del` + `torch.cuda.empty_cache()`), sonra pyannote `Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token=HF_TOKEN)` → `.to(torch.device("cuda"))`; girdi `{"waveform": torch.from_numpy(audio)[None], "sample_rate": 16000}`; `num_speakers` verilmişse geçir; çıktıdan turn listesi (4.x API'sini kaynakta doğrula: `output.speaker_diarization` vs `itertracks`).
  5. `assign_speakers` → `renumber_speakers` → `split_paragraphs`.
- HF token: `.env` (`HF_TOKEN=`) veya ortam değişkeni. Yoksa/401/403 → `HataMesaji` (Türkçe: token nasıl alınır, hangi iki sayfada "Agree" denir, linkleriyle).
- `transkript.py`: argparse `girdi`, `--dil` (tr), `--kisi`, `--model` (`large-v3`|`large-v3-turbo`), `--cikti` klasörü (varsayılan girdinin yanı). `.txt` ve `.srt` yazar (UTF-8), terminalde yüzde gösterir.
- `requirements.txt`: faster-whisper, pyannote.audio, gradio, python-dotenv (torch ayrı, cu128 index ile `kur.bat`'ta).

- [ ] Test-first (mock'larla, gerçek model yok): token yok → Türkçe hata; CUDA yok → cpu/int8 ve mesaj; Türkçe karakterli dosya adı ile CLI çıktı dosya adları doğru; sessiz kayıt (whisper boş) → boş segment, diarization çağrılmaz.
- [ ] pytest PASS, `python -m py_compile` tüm dosyalar. Commit.

### Task P3: Yerel araç — arayüz, betikler, rehber
**Files:** Create `yerel-arac/app.py`, `yerel-arac/kur.bat`, `yerel-arac/baslat.bat`, `yerel-arac/.env.ornek`, `yerel-arac/README.md`
**Consumes:** `pipeline.run`, `core.to_txt/to_srt`.

- `app.py`: Gradio Blocks, Türkçe: dosya yükleme (video/ses), dil (Türkçe varsayılan + İngilizce/Almanca/Fransızca/Arapça), model (Doğru=large-v3 / Hızlı=large-v3-turbo), kişi sayısı (Otomatik, 1–8), Başlat, `gr.Progress`, sonuç metni (`[mm:ss] Kişi N: …`), .txt ve .srt indirme dosyaları. `demo.launch(inbrowser=True)` sadece 127.0.0.1.
- `kur.bat`: Python var mı kontrol (yoksa Türkçe mesaj + python.org linki), `py -3.12 -m venv .venv` (yoksa `py -3.11`), pip upgrade, `pip install torch --index-url https://download.pytorch.org/whl/cu128`, `pip install -r requirements.txt`, sonunda `python -c "import torch;print(torch.cuda.get_device_name(0))"` ile kartı göster; `.env` yoksa `.env.ornek`'ten kopyala ve Not Defteri'nde aç.
- `baslat.bat`: `.venv\Scripts\python app.py`; `.venv` yoksa "Önce kur.bat'ı çalıştır".
- `README.md` Türkçe, adım adım, nedenleriyle: Python 3.12 kurulumu ("Add to PATH"), HF hesabı + token (Read), iki sayfada şartları kabul (speaker-diarization-community-1 ve gerekiyorsa bağlı segmentation modeli — kaynakta doğrula), `kur.bat`, `baslat.bat`, komut satırı kullanımı, ilk çalıştırmada model indirme (~3 GB), sorun giderme (sm_120 uyarısı → cu128 torch; CUBLAS_STATUS_NOT_SUPPORTED → float16; 401 → şartlar kabul edilmemiş).
- [ ] `python -m py_compile app.py`; app'i mock pipeline ile import edip Blocks oluşturulabildiğini doğrula (launch etmeden). Commit.

### Task W1: Web — paragraf bölme
**Files:** Modify `lib/align.js`, `test/align.test.js`, `worker.js`
- `assignSpeakers` segmentlerine iç `words` ekle (çıktı sözleşmesi bozulmadan; format/UI ek alanı yok sayar).
- `splitParagraphs(segments, {softSec=30, hardSec=45}) -> Segment[]` — Global Constraints kuralı.
- worker: `renumberSpeakers` sonrası `splitParagraphs`; result'ta `words` gönderilmez (postMessage boyutu).
- [ ] Test-first; `npm test` PASS. Commit.

### Task W2: Web — sessizliği atlama
**Files:** Modify `lib/audio-helpers.js`, `test/audio-helpers.test.js`, `worker.js`
- `speechRegions(parts, {mergeGapSec=1.0, padSec=0.3, totalSec}) -> {start,end}[]` (sıralı, birleşik, sınırlar içinde).
- `buildCompacted(regions, sampleRate) -> {totalSamples, map}` ve `toOriginalTime(t, map) -> number` (birleştirilmiş sesteki zamanı orijinale çevirir).
- worker akışı: segmentation (tüm pencereler, mevcut kod) → konuşma bölgeleri → birleştirilmiş Float32Array → Whisper → kelime zamanlarını `toOriginalTime` ile çevir → mevcut embedding/kümeleme (aynı segmentation parçaları tekrar kullanılır, ikinci kez çalıştırılmaz).
- Bölge yoksa: tüm sesi işle (fallback). İlerleme yüzdeleri yeni sıraya göre (segmentation %0–15, whisper %15–85, embedding+kümeleme %85–100).
- [ ] Test-first (helpers); `node --check worker.js`; `npm test`. Commit.

### Task W3: Web — ara sonuç, saklama, kalan süre
**Files:** Create `lib/store.js`; Modify `worker.js`, `app.js`, `index.html`, `style.css`, `lib/audio-helpers.js` (+tests)
- worker her Whisper parçası bitince `{type:'partial', text, upTo}` gönderir (orijinal zamanlı kelimeler birleştirilmiş metin).
- `etaSeconds(doneUnits, totalUnits, elapsedSec) -> number|null` (helpers, testli; <2 birim → null).
- app.js: ara metni "Konuşmacılar en sonda belirlenecek" notuyla gösterir; ilerleme satırında "~N dk kaldı".
- `lib/store.js`: IndexedDB `transkript` DB; anahtar `${file.name}|${file.size}`; `saveResult(key, {segments, names, savedAt})`, `loadResult(key)`, `savePartial`, try/catch, yoksa sessizce çalışmaz. Dosya seçilince kayıtlı sonuç varsa "Bu dosyanın önceki sonucu bulundu — Göster" butonu.
- [ ] Testler (eta); `node --check`; `npm test`. Commit.

### Task W4: Web — çok çekirdek (cross-origin isolation)
**Files:** Add `coi-serviceworker.js` (npm `coi-serviceworker` paketinin dağıtım dosyası, lisans başlığı korunur), Modify `index.html`, `worker.js`, `README.md`
- `index.html` ilk script olarak `coi-serviceworker.js` (credentialless modu, paket dokümanına göre ayarla).
- worker: `self.crossOriginIsolated` ise `env.backends.onnx.wasm.numThreads = Math.min(navigator.hardwareConcurrency||4, 8)`, değilse 1. Durum mesajında belirtme yok; footer'a "İşlemci (N çekirdek)".
- Model indirme (huggingface.co, cdn-lfs) ve jsDelivr modül importu COEP credentialless altında çalışmalı — paket/kaynak belgelerinden doğrula; risk varsa raporla.
- README: değişikliği bir cümleyle açıkla.
- [ ] `node --check`; `npm test`. Commit.
