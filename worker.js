// Model worker'ı: ağır yapay zekâ modellerini arayüzden ayrı bir iş parçacığında
// (Web Worker) çalıştırır, böylece sayfa donmaz.
// Sayfa bu dosyayı şöyle başlatır: new Worker('./worker.js', { type: 'module' })
//
// Adımlar:
//   1) Modelleri indir/yükle (Whisper + pyannote bölütleme + WeSpeaker ses izi)
//   2) Sesi 10 sn pencerelerde bölütle → "burada biri konuşuyor" aralıkları
//   3) Sessizliği at: konuşma bölgelerini arka arkaya ekleyip kısa bir ses yap
//   4) Whisper ile bu kısa sesi kelime zamanlarıyla metne dök, zamanları
//      orijinal dosyanın zamanına geri çevir
//   5) 2. adımdaki aralıklardan ses izi (gömme) çıkar, benzerleri kümele → kim konuşuyor
//   6) Kelimeleri konuşmacılara eşle → Segment listesi
//
// İlerleme çubuğu (indirmeden sonra) tek bir 0..1 değer olarak ilerler:
//   bölütleme %0–15, metne dökme %15–85, ses izi + kümeleme %85–100.
//
// Mesajlar:
//   Gelen: { type:'run', runId, audio:Float32Array (16 kHz mono), language, quality, numSpeakers }
//   Giden (hepsinde runId: hangi işe ait olduğu; sayfa eski işlerin mesajlarını yok sayar):
//          { type:'status', stage, progress (0..1 ya da null = bilinmiyor), text,
//            eta (kalan saniye ya da null = tahmin yok) }
//          { type:'partial', text, upTo } — her Whisper parçası bitince o ana
//            kadarki metin (konuşmacısız); upTo: metnin ulaştığı yer (orijinal sn)
//          { type:'result', segments, device, threads } — threads: işlemcide
//            (wasm) kullanılan çekirdek sayısı (tek çekirdekte 1)
//          { type:'error', message }
// Ses hiçbir sunucuya gönderilmez; ağ trafiği sadece kütüphane ve model indirmesidir.

import {
  pipeline,
  AutoProcessor,
  AutoModelForAudioFrameClassification,
  AutoModel,
  AutoFeatureExtractor,
  env,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
import { assignSpeakers, renumberSpeakers, splitParagraphs } from "./lib/align.js";
import { clusterEmbeddings } from "./lib/cluster.js";
import {
  makeWindows,
  cropMiddle,
  chunksToWords,
  countAsrChunks,
  speechRegions,
  buildCompacted,
  mapWordTimes,
  planAsrInput,
  toOriginalTime,
  etaSeconds,
  diarizeEtaSeconds,
  diarizeStartEstimate,
  makeDownloadProgress,
  wasmThreadCount,
  asrChunkSpan,
  keepChunkTokens,
} from "./lib/audio-helpers.js";

// Modeller sadece Hugging Face'ten indirilsin (sitede yerel model klasörü yok).
env.allowLocalModels = false;

// İşlemcide (wasm) kaç iş parçacığı (çekirdek) kullanılsın?
// Birden çok çekirdek için tarayıcının paylaşılan belleğe (SharedArrayBuffer)
// izin vermesi gerekir; bu sadece sayfa "cross-origin isolated" iken olur.
// GitHub Pages bunun için gereken başlıkları gönderemez; coi-serviceworker.js
// (index.html'de) bu başlıkları ekler. Ekleyemezse (ör. Safari, Firefox ya da
// ?coi=0) self.crossOriginIsolated false olur ve bugünkü gibi tek çekirdek
// kullanılır. Masaüstünde en fazla 8 (daha fazlası belirgin hız kazandırmaz,
// belleği artırır), telefonda en fazla 4 (bkz. wasmThreadCount).
// Telefon mu? Chromium userAgentData.mobile'ı verir; vermeyen tarayıcılarda
// kullanıcı aracısı (userAgent) metninde "Android" aranır.
// Bu ayar ilk model yüklenmeden ÖNCE yapılmalı; ONNX Runtime onu bir kez okur.
// (env.backends.onnx.wasm, ONNX Runtime'ın kendi ayar nesnesinin aynısıdır.)
const onnxWasm = env.backends?.onnx?.wasm;
if (onnxWasm) {
  onnxWasm.numThreads = wasmThreadCount({
    isolated: self.crossOriginIsolated,
    cores: navigator.hardwareConcurrency,
    mobile: Boolean(navigator.userAgentData?.mobile) || /Android/.test(navigator.userAgent ?? ""),
  });
}

// Gerçekte kullanılan çekirdek sayısı. ONNX Runtime çok çekirdeği
// başlatamazsa ayarı kendisi 1'e indirir; bu yüzden sonuçta onu okuruz.
function wasmThreads() {
  return onnxWasm?.numThreads ?? 1;
}

// --- Sabitler ---------------------------------------------------------------

const SAMPLE_RATE = 16000; // sayfa sesi 16 kHz mono gönderir

// Kalite seçeneği → Whisper modeli.
// "_timestamped" sürümleri kelime zamanları için gereken dikkat (attention)
// çıktılarını da verir; normal sürümlerle return_timestamps:'word' hata verir.
const WHISPER_MODELS = {
  fast: "onnx-community/whisper-base_timestamped",
  balanced: "onnx-community/whisper-small_timestamped",
  best: "onnx-community/whisper-large-v3-turbo_timestamped",
};

const SEGMENTATION_MODEL = "onnx-community/pyannote-segmentation-3.0";
const EMBEDDING_MODEL = "onnx-community/wespeaker-voxceleb-resnet34-LM";

const WINDOW_SEC = 10; // bölütleme pencere uzunluğu
const MIN_PART_SEC = 0.4; // bundan kısa konuşma parçaları atılır (ses izi güvenilmez)
const MAX_EMBED_SEC = 3; // ses izi için en fazla ortadaki 3 sn kullanılır

// Whisper sesi 30 sn'lik parçalarda işler; parçalar iki yanda 5 sn örtüşür.
const CHUNK_SEC = 30;
const STRIDE_SEC = 5;

// Otomatik kişi sayısında: toplam konuşması 2,5 sn'den az olan "kişi"
// gerçek bir konuşmacı sayılmaz, en benzer konuşmacıya katılır.
const MIN_SPEAKER_SEC = 2.5;

// İlerleme çubuğunda her adımın payı (0..1 arası başlangıç ve bitiş).
const BAND_SEGMENT = [0, 0.15];
const BAND_TRANSCRIBE = [0.15, 0.85];
const BAND_EMBED = [0.85, 1];

// Sessizliği atlarken: aradaki boşluk bundan kısaysa iki konuşma tek bölge olur,
// her bölgenin iki yanına da bu kadar pay eklenir (saniye).
const REGION_MERGE_GAP_SEC = 1.0;
const REGION_PAD_SEC = 0.3;

const GPU_FAILED_TEXT = "Ekran kartı kullanılamadı, işlemciyle devam ediliyor…";
const DOWNLOAD_TEXT = "Modeller indiriliyor…";
const CPU_DOWNLOAD_TEXT = "İşlemci modeli indiriliyor…";
const UNKNOWN_QUALITY_TEXT = "Bilinmeyen kalite seçimi.";

// pyannote-segmentation-3.0 her kare için 7 sınıftan birini seçer
// ("powerset"): 0 = kimse konuşmuyor, 1–3 = tek kişi, 4–6 = iki kişi üst üste.
// Sınıf 0 sessizliktir; onu konuşma parçası saymayız.
// Sınıf 4 ve üstü üst üste konuşmadır: yine konuşmadır (sessizlik atlanırken
// korunur) ama içinde iki ses karıştığı için ses izi güvenilmez; ses izi
// çıkarırken onları atarız. (Bu numaralandırma modelin "powerset"
// düzenine dayanan bir varsayımdır; kütüphane sınıf adlarını bize vermez.)
const NO_SPEECH_CLASS = 0;
const FIRST_OVERLAP_CLASS = 4;

// --- Yardımcılar ------------------------------------------------------------

// Süren işin numarası (sayfa her "Başlat"ta yeni bir numara gönderir).
// Aynı anda tek iş çalıştığı için tek bir değişken yeter.
let currentRunId = null;

// Sayfaya mesaj gönderir; mesaja süren işin numarasını (runId) ekler.
function post(message) {
  self.postMessage({ ...message, runId: currentRunId });
}

// Sayfaya durum mesajı gönderir. eta: kalan süre (sn); metne dökme ve
// konuşmacı ayrımı sırasında bilinir, diğer adımlarda null (arayüz gizler).
function postStatus(stage, progress, text, eta = null) {
  post({ type: "status", stage, progress, text, eta });
}

// Yüzde metni: 0.437 → "%44"
function percent(x) {
  return `%${Math.round(x * 100)}`;
}

// Bir adımın kendi ilerlemesini (0..1) çubuktaki payına çevirir.
// Örnek: metne dökme payı [0.15, 0.85]; adımın yarısı → 0.5.
function inBand([from, to], fraction) {
  return from + (to - from) * Math.min(1, Math.max(0, fraction));
}

// WebGPU (ekran kartı) kullanılabiliyor mu, ve yarım hassasiyetli (fp16)
// hesap destekleniyor mu ("shader-f16" özelliği)? Sonuç bir kez hesaplanır.
// Dönüş: { device: 'webgpu' | 'wasm', fp16: boolean }
let gpuInfoPromise = null;
function getGpuInfo() {
  gpuInfoPromise ??= (async () => {
    try {
      const adapter = await navigator.gpu?.requestAdapter();
      if (!adapter) return { device: "wasm", fp16: false };
      return { device: "webgpu", fp16: adapter.features.has("shader-f16") };
    } catch {
      return { device: "wasm", fp16: false };
    }
  })();
  return gpuInfoPromise;
}

// Ekran kartı bir kez hata verdiyse worker kapanana kadar işlemci kullanılır.
let gpuFailed = false;
async function getDevice() {
  if (gpuFailed) return { device: "wasm", fp16: false };
  return getGpuInfo();
}

// İndirme ilerlemesini "<label> %NN" metniyle gönderen bir progress_callback
// döndürür (hesap: makeDownloadProgress). Her çağrı yeni bir izleyicidir ve
// 0'dan başlar; aynı izleyici gösterdiği yüzdeyi asla düşürmez.
// Ekran kartından işlemciye geçince işlemci modeli için yeni bir izleyici
// (CPU_DOWNLOAD_TEXT) kullanılır; yüzde o yeni metinle 0'dan başlar.
// Ekran kartı bu izleyici varken hata verdiyse (ekran kartı modelini indiren
// ortak izleyici), sonraki olaylarını yok sayarız: yoksa durum metni
// "Modeller indiriliyor…" ile "İşlemci modeli indiriliyor…" arasında gidip gelir.
function makeDownloadTracker(label = DOWNLOAD_TEXT) {
  const progressOf = makeDownloadProgress();
  const gpuFailedAtStart = gpuFailed;
  return (info) => {
    if (gpuFailed && !gpuFailedAtStart) return;
    const progress = progressOf(info);
    if (progress === null) return;
    postStatus("download", progress, `${label} ${percent(progress)}`);
  };
}

// --- Model önbelleği --------------------------------------------------------
// Modeller ilk yüklemeden sonra bu değişkenlerde tutulur; ikinci dosyada
// yeniden indirilmez. Söz (Promise) saklarız ki aynı anda iki kez yüklenmesin.
// Yükleme hata verirse kaydı sileriz ki bir sonraki denemede yeniden denensin.

// Whisper modelleri büyüktür (özellikle "En doğru"); bellekte aynı anda
// sadece BİR tane tutarız: { key: "kalite|cihaz", promise }.
let whisper = null;
let segmentationPromise = null; // Promise<{ processor, model }>
let embeddingPromise = null; // Promise<{ extractor, model }>

// Hata durumunda önbellekten silinen bir söz döndürür.
function cached(promise, forget) {
  return promise.catch((err) => {
    forget();
    throw err;
  });
}

// Whisper dosyalarının sayı hassasiyeti (dtype). Model iki dosyadan oluşur:
// kodlayıcı (encoder, sesi "anlar") ve kod çözücü (decoder, metni yazar).
// - İşlemcide (wasm): hepsi 8 bit ("q8"), küçük ve hızlı.
// - Ekran kartında: kod çözücü 4 bit ("q4"). Kodlayıcı:
//   * "En doğru" (large-v3-turbo) tam hassasiyette (fp32) ~2,5 GB olur;
//     bu yüzden kart destekliyorsa yarım hassasiyet (fp16, ~1,3 GB),
//     desteklemiyorsa 8 bit (q8) kullanırız.
//   * Küçük modellerde (base/small) tam hassasiyet (fp32) sorun değil.
function whisperDtype(quality, device, fp16) {
  if (device !== "webgpu") return "q8";
  let encoder = "fp32";
  if (quality === "best") encoder = fp16 ? "fp16" : "q8";
  return { encoder_model: encoder, decoder_model_merged: "q4" };
}

// Bellekteki Whisper modelini bırakır (ekran kartı belleği dahil).
async function disposeWhisper() {
  const old = whisper;
  whisper = null;
  if (!old) return;
  try {
    const pipe = await old.promise;
    await pipe.dispose?.();
  } catch {
    // Yüklenememiş ya da zaten bırakılmış: yapacak bir şey yok.
  }
}

// İstenen kalite ve cihaz için Whisper'ı yükler. Bellekte başka bir kalite
// (ya da cihaz) varsa önce onu bırakır ki iki büyük model aynı anda durmasın.
async function loadWhisper(quality, device, fp16, progress_callback) {
  const key = `${quality}|${device}`;
  if (whisper?.key === key) return whisper.promise;
  await disposeWhisper();
  const entry = {
    key,
    promise: pipeline("automatic-speech-recognition", WHISPER_MODELS[quality], {
      device,
      dtype: whisperDtype(quality, device, fp16),
      progress_callback,
    }),
  };
  whisper = entry;
  // Yükleme hata verirse kaydı sil ki bir sonraki denemede yeniden denensin.
  entry.promise.catch(() => {
    if (whisper === entry) whisper = null;
  });
  return entry.promise;
}

// Ekran kartı hata verdi: o modeli bırak, bundan sonra hep işlemciyi kullan.
async function switchToCpu() {
  gpuFailed = true;
  await disposeWhisper();
  postStatus("download", null, GPU_FAILED_TEXT);
}

// Whisper'ı yükler; ekran kartında yüklenemezse bir kez işlemcide dener.
// İşlemci modeli ayrı dosyalardır: indirme ilerlemesi yeni bir izleyiciyle
// ("İşlemci modeli indiriliyor…") 0'dan gösterilir.
// Dönüş: { pipe, device } — device gerçekten kullanılan cihazdır.
async function prepareWhisper(quality, progress_callback) {
  const { device, fp16 } = await getDevice();
  try {
    return { pipe: await loadWhisper(quality, device, fp16, progress_callback), device };
  } catch (err) {
    if (device !== "webgpu") throw err;
    await switchToCpu();
    const cpuTrack = makeDownloadTracker(CPU_DOWNLOAD_TEXT);
    return { pipe: await loadWhisper(quality, "wasm", false, cpuTrack), device: "wasm" };
  }
}

// Bölütleme ve ses izi modelleri küçüktür; işlemcide (wasm) tam hassasiyetle
// çalıştırılır. (pyannote ONNX modeli şu an WebGPU'da sorun çıkarıyor,
// Transformers.js'in kendi konuşmacı ayrımı örneği de wasm + fp32 kullanır.)
function loadSegmentation(progress_callback) {
  segmentationPromise ??= cached(
    Promise.all([
      AutoProcessor.from_pretrained(SEGMENTATION_MODEL, { progress_callback }),
      AutoModelForAudioFrameClassification.from_pretrained(SEGMENTATION_MODEL, {
        device: "wasm",
        dtype: "fp32",
        progress_callback,
      }),
    ]).then(([processor, model]) => ({ processor, model })),
    () => (segmentationPromise = null),
  );
  return segmentationPromise;
}

function loadEmbedding(progress_callback) {
  embeddingPromise ??= cached(
    Promise.all([
      AutoFeatureExtractor.from_pretrained(EMBEDDING_MODEL, { progress_callback }),
      AutoModel.from_pretrained(EMBEDDING_MODEL, {
        device: "wasm",
        dtype: "fp32",
        progress_callback,
      }),
    ]).then(([extractor, model]) => ({ extractor, model })),
    () => (embeddingPromise = null),
  );
  return embeddingPromise;
}

// --- Konuşmacı ayrımı -------------------------------------------------------

// Sesi pencerelere bölüp her pencerede "konuşma var" aralıklarını bulur.
// Pencere içindeki konuşmacı numaraları pencereler arasında tutarlı olmadığı
// için sadece zaman aralıklarını kullanırız. Bölütleme bir kez çalışır;
// sonucu hem sessizliği atlamak hem de ses izi çıkarmak için kullanılır.
// Dönüş (saniye cinsinden):
//   speechParts: sessizlik dışındaki TÜM parçalar (üst üste konuşma dahil)
//   embedParts:  ses izi için uygun parçalar (tek kişi, en az MIN_PART_SEC).
//                Tek kişilik hiç parça yoksa (tüm konuşma üst üste) bunun
//                yerine üst üste konuşma parçaları (en az MIN_PART_SEC)
//                kullanılır: ses izi daha az güvenilir olur ama herkesi
//                tek kişi (Kişi 1) saymaktan iyidir.
async function findSpeechParts(audio, seg) {
  const windows = makeWindows(audio.length, SAMPLE_RATE, WINDOW_SEC);
  const speechParts = [];
  const embedParts = [];
  const overlapParts = []; // yedek: üst üste konuşma parçaları
  for (let i = 0; i < windows.length; i++) {
    const w = windows[i];
    // Çok kısa son pencere (ör. 0,1 sn) zaten işe yarar parça veremez.
    if ((w.end - w.start) / SAMPLE_RATE >= MIN_PART_SEC) {
      const slice = audio.subarray(w.start, w.end);
      const inputs = await seg.processor(slice);
      const { logits } = await seg.model(inputs);
      // Dönüş: her ses için [{ id, start, end, confidence }] (pencereye göre saniye)
      const [found] = seg.processor.post_process_speaker_diarization(logits, slice.length);
      const offset = w.start / SAMPLE_RATE; // pencere zamanı → dosya zamanı
      for (const p of found) {
        if (p.id === NO_SPEECH_CLASS) continue;
        const part = { start: offset + p.start, end: offset + p.end };
        speechParts.push(part);
        if (p.end - p.start < MIN_PART_SEC) continue;
        // Üst üste konuşma: ses izi güvenilmez, sadece yedekte tutulur.
        if (p.id >= FIRST_OVERLAP_CLASS) overlapParts.push(part);
        else embedParts.push(part);
      }
    }
    const progress = inBand(BAND_SEGMENT, (i + 1) / windows.length);
    postStatus("segment", progress, `Konuşma aranıyor… ${percent(progress)}`);
  }
  return { speechParts, embedParts: embedParts.length > 0 ? embedParts : overlapParts };
}

// Bir konuşma parçasının ses izi vektörünü (gömme) çıkarır.
async function embedPart(audio, part, emb) {
  const { start, end } = cropMiddle(part.start, part.end, MAX_EMBED_SEC);
  const slice = audio.subarray(
    Math.max(0, Math.floor(start * SAMPLE_RATE)),
    Math.min(audio.length, Math.ceil(end * SAMPLE_RATE)),
  );
  const inputs = await emb.extractor(slice);
  const output = await emb.model(inputs);
  // Kütüphane modelin ONNX çıktılarını adlarıyla döndürür; WeSpeaker'ın tek
  // çıktısı 'embeddings'tir. Ad farklı olursa diye ilk çıktıya düşeriz.
  const tensor = output.embeddings ?? Object.values(output)[0];
  return Array.from(tensor.data);
}

// Bölütlemenin bulduğu parçalardan konuşmacı turn'lerini üretir:
// [{ speaker, start, end }]
// startEta: başlarken kalan süre tahmini (sn ya da null); ilk ölçümler
// gelene kadar bu tahminden geçen süre düşülerek gösterilir. Sonra kalan
// süre biten parça / toplam parçadan hesaplanır (diarizeEtaSeconds).
// Tüm parçalar bitince (kümeleme sürerken) tahmin null'dır (arayüz gizler).
async function diarize(audio, parts, emb, numSpeakers, startEta) {
  if (parts.length === 0) return []; // assignSpeakers herkesi Kişi 1 yapar

  const startedAt = performance.now();
  const embeddings = [];
  for (let i = 0; i < parts.length; i++) {
    embeddings.push(await embedPart(audio, parts[i], emb));
    const progress = inBand(BAND_EMBED, (i + 1) / parts.length);
    const elapsed = (performance.now() - startedAt) / 1000;
    const eta = diarizeEtaSeconds(i + 1, parts.length, elapsed, startEta);
    postStatus("diarize", progress, `Konuşmacılar ayrılıyor… ${percent(progress)}`, eta);
  }

  // Kullanıcı kişi sayısı seçtiyse (1 veya daha fazla tam sayı) onu kullan,
  // yoksa otomatik. Otomatikte her parçanın süresini ağırlık olarak veririz:
  // toplamı çok kısa kalan "kişiler" (ör. tek bir gürültü) en benzer konuşmacıya katılır.
  const options =
    Number.isInteger(numSpeakers) && numSpeakers >= 1
      ? { numSpeakers }
      : { weights: parts.map((p) => p.end - p.start), minWeight: MIN_SPEAKER_SEC };
  const labels = clusterEmbeddings(embeddings, options);
  return parts.map((p, i) => ({ speaker: labels[i], start: p.start, end: p.end }));
}

// --- Metne dökme ------------------------------------------------------------

// Bir parçanın model çıktısından ara metni çıkarır (konuşmacısız).
// Kelime zamanı modunda model.generate { sequences, token_timestamps } döndürür
// (4.3.2 kaynağı: modeling_whisper.js); ikisi de [1, N] boyutlu ve aynı sıradadır.
// Zamanlar parçanın kendi başına göredir. Örtüşme alanındaki parçacıkları
// (asrChunkSpan) ve özel/zaman parçacıklarını atıp kalanları tokenizer ile
// metne çeviririz. Kesin metin değildir (kelime ek yerinde bölünebilir);
// iş bitince asıl sonuç bunun yerine geçer.
function chunkText(pipe, data, span) {
  const ids = data?.sequences?.tolist?.()[0];
  const times = data?.token_timestamps?.tolist?.()[0];
  const tokenizer = pipe.tokenizer;
  const timestampBegin = tokenizer.timestamp_begin; // bu ve üstü zaman parçacığı
  const special = new Set(tokenizer.all_special_ids);
  const kept = keepChunkTokens(ids, times, {
    keepFrom: span.keepFrom,
    keepTo: span.keepTo,
    isText: (id) => id < timestampBegin && !special.has(id),
  });
  if (kept.length === 0) return "";
  return tokenizer.decode(kept, { skip_special_tokens: true }).trim();
}

// Sesi kelime zamanlarıyla metne döker; parça parça ilerleme, kalan süre ve
// ara metin gönderir.
//
// İlerleme nasıl ölçülür? Kütüphanenin ASR hattı (4.3.2) sesi önce 30 sn'lik
// parçalara böler, sonra HER PARÇA İÇİN model.generate'i tam bir kez çağırır.
// (Akış "streamer"ının end() olayı bunun için güvenilir değil: kelime zamanı
// modunda Whisper bir parçayı birkaç turda işleyebilir ve end() her turda gelir.)
// Bu yüzden bu iş süresince model.generate'i saran küçük bir fonksiyon koyarız:
// her çağrı bitince "biten parça" sayısını artırır. Toplam parça sayısını
// countAsrChunks hattın kendi bölme kuralıyla hesaplar.
// İlerleme çubuğun metne dökme payında (%15–85) gösterilir.
//
// Aynı sarmalayıcı, parçanın çıktısını (parçacık numaraları + zamanları)
// tokenizer ile metne çevirip biriktirir ve sayfaya { type:'partial' } gönderir.
// map: birleştirilmiş ses → orijinal zaman haritası (yoksa null); upTo'yu
// orijinal dosyanın zamanına çevirmek için.
// Dönüş: { output (hattın çıktısı), seconds (metne dökmenin sürdüğü süre) }
async function transcribe(pipe, audio, language, map) {
  const total = countAsrChunks(audio.length, SAMPLE_RATE, CHUNK_SEC, STRIDE_SEC);
  let done = 0;
  let partialText = ""; // şimdiye kadarki ara metin
  const startedAt = performance.now(); // kalan süre için başlangıç anı
  const model = pipe.model;
  const hadOwn = Object.prototype.hasOwnProperty.call(model, "generate");
  const original = model.generate;
  model.generate = async function (...args) {
    const result = await original.apply(this, args);
    const index = done; // bu çağrının parça sırası (0'dan)
    done++;
    // Ara metin "olsa iyi olur" bir özelliktir: burada bir şey ters giderse
    // metne dökme durmasın, sadece o parçanın ara metni eksik kalsın.
    try {
      const span = asrChunkSpan(index, audio.length, SAMPLE_RATE, CHUNK_SEC, STRIDE_SEC);
      const text = chunkText(pipe, result, span);
      if (text) partialText = partialText ? `${partialText} ${text}` : text;
      const upTo = map ? toOriginalTime(span.upTo, map) : span.upTo;
      post({ type: "partial", text: partialText, upTo });
    } catch {
      // Ara metin bu parça için atlanır.
    }
    // Hesap bir şekilde şaşarsa bile %100'ü geçmesin.
    const progress = inBand(BAND_TRANSCRIBE, done / total);
    const eta = etaSeconds(done, total, (performance.now() - startedAt) / 1000);
    postStatus("transcribe", progress, `Konuşma metne dökülüyor… ${percent(progress)}`, eta);
    return result;
  };
  try {
    const output = await pipe(audio, {
      language,
      task: "transcribe",
      return_timestamps: "word",
      chunk_length_s: CHUNK_SEC,
      stride_length_s: STRIDE_SEC,
    });
    return { output, seconds: (performance.now() - startedAt) / 1000 };
  } finally {
    // Sarmalayıcıyı kaldır, model eski hâline dönsün.
    if (hadOwn) model.generate = original;
    else delete model.generate;
  }
}

// --- Ana iş -----------------------------------------------------------------

// Hiç konuşma yok: konuşmacı ayrımına gerek yok; arayüz "Konuşma bulunamadı" der.
function postEmptyResult(device) {
  postStatus("done", 1, "Tamamlandı.");
  post({ type: "result", segments: [], device, threads: wasmThreads() });
}

async function run({ audio, language, quality, numSpeakers }) {
  // Bilinmeyen kalite: sessizce başka bir model kullanmak yerine hata ver.
  // (hasOwnProperty: "toString" gibi nesnenin kendi olmayan adları da reddedilsin.)
  if (!Object.prototype.hasOwnProperty.call(WHISPER_MODELS, quality)) {
    post({ type: "error", message: UNKNOWN_QUALITY_TEXT });
    return;
  }

  // 1) Modeller (önbellekteyse anında gelir)
  postStatus("download", 0, "Modeller hazırlanıyor…");
  const track = makeDownloadTracker();
  const [prepared, seg, emb] = await Promise.all([
    prepareWhisper(quality, track),
    loadSegmentation(track),
    loadEmbedding(track),
  ]);
  postStatus("download", 1, "Modeller hazır.");
  let whisperModel = prepared; // { pipe, device }; işlemciye geçilirse değişir

  // 2) Bölütleme: tüm seste "konuşma var" parçaları (bir kez çalışır).
  postStatus("segment", BAND_SEGMENT[0], "Konuşma aranıyor…");
  const { speechParts, embedParts } = await findSpeechParts(audio, seg);

  // 3) Sessizliği atla: konuşma bölgelerini arka arkaya ekleyen kısa ses.
  // planAsrInput karar verir:
  //   'none'    → hiç (ya da 1 sn'den az) konuşma yok: Whisper hiç çalışmaz.
  //               Whisper sessiz seste var olmayan cümleler uydurabilir.
  //   'full'    → bölgeler neredeyse tüm sesi kaplıyor: tüm ses olduğu gibi.
  //   'compact' → sadece konuşma bölgeleri arka arkaya eklenir.
  const totalSec = audio.length / SAMPLE_RATE; // orijinal sesin süresi
  const regions = speechRegions(speechParts, {
    mergeGapSec: REGION_MERGE_GAP_SEC,
    padSec: REGION_PAD_SEC,
    totalSec,
  });
  const plan = planAsrInput(regions, totalSec);
  if (plan === "none") {
    postEmptyResult(whisperModel.device);
    return;
  }
  let map = null; // birleştirilmiş ses → orijinal zaman haritası (yoksa null)
  let asrAudio = audio; // Whisper'a verilecek ses
  if (plan === "compact") {
    const compactPlan = buildCompacted(regions, SAMPLE_RATE);
    // Float32Array bir kez oluşturulur; bölgeler sırayla içine kopyalanır.
    const compacted = new Float32Array(compactPlan.totalSamples);
    for (const m of compactPlan.map) {
      compacted.set(audio.subarray(m.srcStart, m.srcEnd), m.dstStart);
    }
    map = compactPlan.map;
    asrAudio = compacted;
  }

  // 4) Metne dökme (kelime zamanlarıyla). Ekran kartında hata çıkarsa
  // bir kez işlemcide (8 bit) baştan deneriz. İşlemci modeli indirilirken
  // ilerleme "İşlemci modeli indiriliyor…" metniyle 0'dan gösterilir.
  postStatus("transcribe", BAND_TRANSCRIBE[0], "Konuşma metne dökülüyor…");
  let transcribed; // { output, seconds }
  try {
    transcribed = await transcribe(whisperModel.pipe, asrAudio, language, map);
  } catch (err) {
    if (whisperModel.device !== "webgpu") throw err;
    await switchToCpu();
    const pipe = await loadWhisper(quality, "wasm", false, makeDownloadTracker(CPU_DOWNLOAD_TEXT));
    whisperModel = { pipe, device: "wasm" };
    postStatus("transcribe", BAND_TRANSCRIBE[0], "Konuşma metne dökülüyor…");
    transcribed = await transcribe(pipe, asrAudio, language, map);
  }
  // Birleştirilmiş sese artık gerek yok: referansı bırak ki bellek boşalabilsin.
  asrAudio = null;
  const device = whisperModel.device; // gerçekten kullanılan cihaz
  // Kelime zamanları birleştirilmiş sese göredir; orijinal zamana çevir.
  let words = chunksToWords(transcribed.output.chunks);
  if (map) words = mapWordTimes(words, map);
  // Konuşmacı ayrımı için ilk tahmin: metne dökme süresinin %10'u. Kalan süre
  // metne dökme bitince gizlenmesin diye bu adımda da gönderilir.
  const diarizeEta = diarizeStartEstimate(transcribed.seconds);
  postStatus("transcribe", BAND_TRANSCRIBE[1], "Metne dökme bitti.", diarizeEta);

  // Hiç kelime yoksa konuşmacı ayrımına gerek yok; arayüz "Konuşma bulunamadı" der.
  if (words.length === 0) {
    postEmptyResult(device);
    return;
  }

  // 5) Kim ne zaman konuştu (bölütleme parçaları yeniden kullanılır)
  postStatus("diarize", BAND_EMBED[0], "Konuşmacılar ayrılıyor…", diarizeEta);
  const turns = await diarize(audio, embedParts, emb, numSpeakers, diarizeEta);

  // 6) Kelimeleri konuşmacılara eşle; numaraları metinde ilk konuşana göre ver
  // (metni ilk konuşan her zaman "Kişi 1" olsun).
  // Sonra uzun konuşmalar paragraflara bölünür. İç `words` alanını sonuca
  // koymayız (postMessage boyutu küçük kalsın, arayüz zaten kullanmaz):
  // sadece arayüzün kullandığı alanlar kopyalanır.
  const segments = splitParagraphs(renumberSpeakers(assignSpeakers(words, turns))).map(
    ({ speaker, start, end, text }) => ({ speaker, start, end, text }),
  );
  postStatus("done", 1, "Tamamlandı.");
  post({ type: "result", segments, device, threads: wasmThreads() });
}

// Aynı anda tek iş: modeller ve ilerleme mesajları ortak olduğu için
// ikinci bir istek, birincisi bitene kadar reddedilir. Ret mesajı, reddedilen
// isteğin numarasını (runId) taşır; sayfa böylece hangi isteğin reddedildiğini bilir.
let busy = false;

self.onmessage = async (event) => {
  const data = event.data;
  if (!data || data.type !== "run") return;
  if (busy) {
    self.postMessage({
      type: "error",
      runId: data.runId,
      message: "Zaten bir işlem sürüyor, lütfen bitmesini bekleyin.",
    });
    return;
  }
  busy = true;
  currentRunId = data.runId;
  try {
    await run(data);
  } catch (err) {
    post({
      type: "error",
      message: `İşlem sırasında bir hata oluştu: ${err?.message ?? err}`,
    });
  } finally {
    busy = false;
  }
};
