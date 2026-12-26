// Arayüz: dosya seçimi, ses çözme, worker ile konuşma, sonuçları gösterme.
// Ağır yapay zekâ işi worker.js'te yapılır; bu dosya sadece sayfayı yönetir.
//
// Akış:
//   1) Kullanıcı dosya seçer/bırakır → video önizlemesi gösterilir.
//   2) "Başlat" → dosyanın sesi 16 kHz mono'ya çevrilir → worker'a gönderilir.
//   3) Worker durum mesajları yollar → ilerleme çubuğu güncellenir.
//   4) Metne dökme sürerken worker ara metin yollar → soluk, konuşmacısız gösterilir.
//   5) Sonuç gelince satırlar çizilir; ad değiştirme, kopyalama, indirme açılır.
//
// Ses dalgası: ses çözülünce bir kez hesaplanır (lib/wave.js) ve canvas'a çizilir.
// İş sürerken soldan sağa koyulaşır (ilerleme), bitince konuşana göre renklenir.
//
// Saklama (lib/store.js, IndexedDB): bitmiş sonuç (adlarla) ve yarım kalan ara
// metin dosya adı+boyutuna göre saklanır. Aynı dosya yeniden seçilince
// "Göster" düğmesiyle model çalıştırmadan geri getirilebilir.
//
// Güvenlik: dosyadan ya da sonuçtan gelen her metin textContent ile basılır
// (innerHTML kullanılmaz), böylece metindeki "<script>" gibi şeyler çalışmaz.

import { formatClock, toTxt, toSrt, etaText, deviceText } from "./lib/format.js";
import {
  storeKey,
  saveResult,
  loadResult,
  savePartial,
  loadPartial,
  clearPartial,
  longerPartial,
} from "./lib/store.js";
import { computeWave, columnSpeakers, speakerTotals, tickTimes, segmentAt } from "./lib/wave.js";
import { ORNEK } from "./lib/ornek.js";

// --- Sabitler ---------------------------------------------------------------

const SAMPLE_RATE = 16000; // worker 16 kHz mono ses bekler
const LONG_AUDIO_SEC = 60 * 60; // 60 dakikadan uzunsa uyarı göster
const SPEAKER_COLORS = 6; // style.css'teki .sp-0 … .sp-5 renk sayısı
const COPIED_MS = 2000; // "Kopyalandı" yazısı ne kadar kalsın
// Bundan büyük dosyaları belleğe okumayı hiç denemeyiz (1,5 GB).
const MAX_FILE_BYTES = 1.5 * 1024 * 1024 * 1024;

const DECODE_ERROR = "Bu dosyanın sesi okunamadı. MP4, MP3, WAV, WebM deneyin.";
const TOO_BIG_ERROR =
  "Dosya çok büyük (1,5 GB üstü). Videonun sesini ayrı bir MP3/M4A dosyasına çıkarıp onu yükle.";
const MEMORY_ERROR =
  "Dosya bu cihazın belleği için çok büyük. Daha kısa ya da sadece ses içeren bir dosya dene.";
const LONG_WARNING =
  "Bu kayıt 60 dakikadan uzun; tarayıcı belleği zorlanabilir ve işlem uzun sürebilir.";
const WORKER_LOAD_ERROR =
  "Yapay zekâ bileşenleri yüklenemedi. İnternet bağlantını kontrol edip tekrar dene.";
const WORKER_CRASH_ERROR =
  "İşlem sırasında beklenmeyen bir hata oluştu. Sayfayı yenileyip tekrar dene.";

// Ara metin en fazla bu sıklıkla saklanır (tarayıcı diskini yormamak için).
const PARTIAL_SAVE_MS = 10 * 1000;
// Ara metnin üstündeki not: iş sürerken ve yarım kalmış (saklanmış) metinde.
const LIVE_PARTIAL_NOTE = "Kimin konuştuğu en sonda yazılacak.";
const STORED_PARTIAL_NOTE =
  "Yarım kalan sonuç; konuşmacılar belirlenmedi. Tam sonuç için Başlat'a bas (baştan işlenir).";
const SAVED_RESULT_TEXT = "Bu dosyanın önceki sonucu bulundu.";
const STOPPED_TEXT = "Durduruldu.";
const HINT_READY = "Başlat'a basınca metin burada görünür.";
const HINT_RUNNING = "Metin, yazıya döküldükçe burada görünecek.";
const PICK_TEXT = "ya da videoyu, ses kaydını buraya sürükle";

const ARROW_SEEK_SEC = 5; // dalgada ok tuşu videoyu bu kadar saniye kaydırır
const TICK_WIDTH_PX = 90; // dalganın altında iki zaman yazısı arasında en az bu kadar yer

// --- Sayfa öğeleri ----------------------------------------------------------

// Kısa yol: id ile öğe bul
const $ = (id) => document.getElementById(id);

const ui = {
  drop: $("drop"),
  file: $("file"),
  fileName: $("file-name"),
  language: $("language"),
  quality: $("quality"),
  speakers: $("speakers"),
  start: $("start"),
  pick: $("pick"),
  recName: $("rec-name"),
  exports: $("exports"),
  other: $("other"),
  stop: $("stop"),
  wave: $("wave"),
  waveCanvas: $("wave-canvas"),
  playhead: $("playhead"),
  ticks: $("ticks"),
  people: $("people-list"),
  sampleOpen: $("sample-open"),
  sampleCanvas: $("sample-canvas"),
  sampleLines: $("sample-lines"),
  progress: $("progress"),
  stageText: $("stage-text"),
  percent: $("percent"),
  eta: $("eta"),
  bar: $("bar"),
  notice: $("notice"),
  saved: $("saved"),
  savedText: $("saved-text"),
  savedShow: $("saved-show"),
  video: $("video"),
  videoHint: $("video-hint"),
  transcriptHint: $("transcript-hint"),
  partial: $("partial"),
  partialNote: $("partial-note"),
  partialText: $("partial-text"),
  segments: $("segments"),
  copy: $("copy"),
  copyStatus: $("copy-status"),
  downloadTxt: $("download-txt"),
  downloadSrt: $("download-srt"),
  device: $("device"),
};

// --- Uygulama durumu --------------------------------------------------------

const state = {
  file: null, // seçili dosya (File)
  videoUrl: null, // önizleme için geçici adres (URL.createObjectURL)
  running: false, // işlem sürüyor mu?
  segments: null, // worker'dan gelen sonuç: [{ speaker, start, end, text }]
  names: {}, // kullanıcının verdiği adlar: { 0: "Ahmet" }
  // Ara metin: { text, upTo (sn), stored } — stored: işten değil, saklanmış
  // (yarım kalmış) kayıttan geldi. Sonuç gelince yerini sonuca bırakır.
  partial: null,
  // Bu işte gelen ara metinlerden en uzunu (upTo'su en büyük): saklanan budur.
  // Metne dökme baştan başlarsa (ekran kartı → işlemci) kısa ara metin
  // uzununun yerine geçmesin.
  partialToSave: null,
  runId: 0, // süren (ya da son) işin numarası; worker mesajlarında geri gelir
  runKey: null, // süren işin saklama anahtarı (dosya adı|boyut)
  resultKey: null, // ekrandaki sonucun saklama anahtarı (ad değişince yeniden saklanır)
  lastPartialSave: 0, // ara metnin en son saklandığı an (ms)
  savedOffer: null, // "Göster" düğmesinin getireceği kayıt: { key, kind, data }
  sample: false, // ekrandaki sonuç açılıştaki örnek mi? (dosyası ve videosu yoktur)
  wave: null, // ses dalgası: { min, max, duration } (bkz. lib/wave.js) ya da null
  progress: 0, // dalganın ne kadarı koyu çizilsin (0..1)
};

let worker = null; // ilk "Başlat"ta oluşturulur
// Worker'dan en az bir mesaj geldi mi? Gelmeden hata olursa worker dosyası ya
// da kütüphane yüklenememiştir; geldikten sonraki hata iş sırasında çökmedir.
let workerStarted = false;
let copiedTimer = null;

// --- Sayfanın hâli ----------------------------------------------------------

// Hangi bölümler görünsün? Karar burada, gizleme/gösterme style.css'te
// (body[data-view] ve .when-… sınıfları).
function updateView() {
  let view = "bos";
  if (state.running) view = "calisiyor";
  else if (state.segments !== null) view = "bitti";
  else if (state.file) view = "hazir";
  const changed = document.body.dataset.view !== view;
  document.body.dataset.view = view;
  ui.recName.textContent = state.sample ? ORNEK.name : (state.file?.name ?? "");
  ui.other.textContent = state.sample ? "Örneği kapat" : "Başka dosya";
  ui.pick.textContent = state.file ? "Başka dosya seç" : "Dosya seç";
  ui.fileName.textContent = state.file ? state.file.name : PICK_TEXT;
  ui.transcriptHint.textContent = state.running ? HINT_RUNNING : HINT_READY;
  ui.videoHint.hidden = !state.sample;
  // Bölümler değişince dalganın genişliği de değişmiş olabilir.
  if (changed) refreshWave();
}

// --- Mesaj kutusu -----------------------------------------------------------

// Uyarı (sarı) ya da hata (kırmızı) gösterir.
function showNotice(text, isError = false) {
  ui.notice.textContent = text;
  ui.notice.classList.toggle("error", isError);
  ui.notice.hidden = false;
}

function clearNotice() {
  ui.notice.hidden = true;
  ui.notice.textContent = "";
}

// --- Saklanmış sonuçlar -----------------------------------------------------

function hideSavedOffer() {
  state.savedOffer = null;
  ui.saved.hidden = true;
}

// Seçilen dosyanın saklanmış sonucu (ya da yarım kalan ara metni) var mı?
// Varsa "Göster" düğmesiyle birlikte bir not gösterir. Saklama çalışmıyorsa
// (store null döner) hiçbir şey göstermez.
async function checkSaved(file) {
  const key = storeKey(file);
  // Beklerken kullanıcı başka dosya seçmiş ya da işe başlamış olabilir.
  const stillRelevant = () => state.file === file && !state.running && state.segments === null;

  const result = await loadResult(key);
  if (!stillRelevant()) return;
  if (result && Array.isArray(result.segments) && result.segments.length > 0) {
    showSavedOffer({ key, kind: "result", data: result }, SAVED_RESULT_TEXT);
    return;
  }
  const partial = await loadPartial(key);
  if (!stillRelevant()) return;
  if (partial && typeof partial.text === "string" && partial.text) {
    const upTo = Number.isFinite(partial.upTo) ? partial.upTo : 0;
    showSavedOffer(
      { key, kind: "partial", data: partial },
      `Yarım kalan bir sonuç var (${formatClock(upTo)} noktasına kadar).`,
    );
  }
}

function showSavedOffer(offer, text) {
  state.savedOffer = offer;
  ui.savedText.textContent = text;
  ui.saved.hidden = false;
}

// "Göster": saklanmış sonucu (adlarıyla) ya da ara metni modeli çalıştırmadan çizer.
ui.savedShow.addEventListener("click", () => {
  const offer = state.savedOffer;
  if (!offer || state.running) return;
  hideSavedOffer();
  if (offer.kind === "result") {
    state.segments = offer.data.segments;
    state.names = { ...(offer.data.names ?? {}) };
    // Eski sürümde saklanan sonuçlarda dalga yoktur; o zaman düz bloklar çizilir.
    state.wave = offer.data.wave ?? null;
    state.resultKey = offer.key;
    state.partial = null;
  } else {
    state.partial = { text: offer.data.text, upTo: offer.data.upTo, stored: true };
  }
  renderTranscript();
});

// Ara metni en fazla PARTIAL_SAVE_MS'de bir saklar; force ile hemen saklar
// (ör. hata olunca, elimizdeki son metin kaybolmasın). Saklanan, bu işteki en
// uzun ara metindir (state.partialToSave).
function persistPartial(force = false) {
  const p = state.partialToSave;
  if (!state.runKey || !p?.text) return;
  const now = Date.now();
  if (!force && now - state.lastPartialSave < PARTIAL_SAVE_MS) return;
  state.lastPartialSave = now;
  savePartial(state.runKey, { text: p.text, upTo: p.upTo, savedAt: now });
}

// Ekrandaki sonucu (adlarla) saklar. Saklama çalışmazsa sessizce geçer.
// Hiç konuşma bulunmadıysa (0 segment) saklamayız: "önceki sonuç bulundu"
// deyip boş bir sonuç göstermek kafa karıştırır.
function persistResult() {
  if (!state.resultKey || !state.segments?.length) return;
  saveResult(state.resultKey, {
    segments: state.segments,
    names: { ...state.names },
    wave: state.wave,
    savedAt: Date.now(),
  });
}

// İş yarıda kesildi: ara metin varsa en uzun hâlini sakla ve ekranda onu
// "yarım kalan" notuyla göster. Sadece süren bir iş için: iş bittikten sonra
// geç gelen bir hata, sonucun yerine "yarım kalan" notu getirmesin.
// (Bu yüzden finishRun'dan ÖNCE çağrılmalı.)
function keepPartialAfterFailure() {
  if (!state.running || !state.partialToSave) return;
  persistPartial(true);
  state.partial = { ...state.partialToSave, stored: true };
  renderPartial();
}

// --- Dosya seçimi -----------------------------------------------------------

// Yeni dosya seçilince: önceki sonuçları ve adları temizle, önizlemeyi göster.
function selectFile(file) {
  if (!file || state.running) return;
  clearNotice();
  hideSavedOffer();

  // Ses/video olmadığı belli olan dosyaları baştan reddet.
  // (Tür boşsa tarayıcı bilmiyordur; o zaman çözmeyi deneriz.)
  if (file.type && !/^(audio|video)\//.test(file.type)) {
    showNotice(DECODE_ERROR, true);
    return;
  }

  state.file = file;
  state.sample = false;
  state.segments = null;
  state.names = {};
  state.partial = null;
  state.resultKey = null;
  state.wave = null;
  state.progress = 0;
  renderTranscript();

  // Önceki önizleme adresini serbest bırak (bellek sızmasın).
  if (state.videoUrl) URL.revokeObjectURL(state.videoUrl);
  state.videoUrl = URL.createObjectURL(file);
  ui.video.src = state.videoUrl;

  ui.progress.hidden = true;
  ui.device.textContent = "";
  updateControls();
  checkSaved(file);
}

ui.file.addEventListener("change", () => {
  const file = ui.file.files[0];
  // Kutuyu boşalt: aynı dosya yeniden seçilince de "change" olayı gelsin.
  ui.file.value = "";
  selectFile(file);
});

// "Başka dosya" (sonuç ekranında) dosya seçiciyi açar; örnekteyken örneği kapatır.
ui.other.addEventListener("click", () => {
  if (state.sample) closeSample();
  else ui.file.click();
});

// Sürükle-bırak: dosya sayfanın neresine bırakılırsa bırakılsın alınır (sonuç
// ekranında bırakma alanı görünmez). preventDefault olmazsa tarayıcı dosyayı
// kendisi açar ve sayfadan çıkar.
window.addEventListener("dragover", (e) => {
  e.preventDefault();
  if (!state.running) ui.drop.classList.add("over");
});
window.addEventListener("dragleave", (e) => {
  // relatedTarget boşsa imleç pencereden çıkmıştır.
  if (!e.relatedTarget) ui.drop.classList.remove("over");
});
window.addEventListener("drop", (e) => {
  e.preventDefault();
  ui.drop.classList.remove("over");
  selectFile(e.dataTransfer?.files[0]);
});

// Düğmelerin açık/kapalı durumunu tek yerden ayarlar.
function updateControls() {
  ui.start.disabled = !state.file || state.running;
  ui.file.disabled = state.running; // çalışırken dosya değiştirilmesin
  ui.drop.classList.toggle("disabled", state.running);
  updateView();
}

// --- Ses çözme --------------------------------------------------------------

// Dosyayı okuyup 16 kHz mono Float32Array'e çevirir.
// AudioContext'i 16 kHz açınca tarayıcı sesi bu hıza kendisi dönüştürür.
async function decodeAudio(file) {
  const arrayBuffer = await file.arrayBuffer();
  const ctx = new AudioContext({ sampleRate: SAMPLE_RATE });
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer);
    // Stereo vb. ise kanalların ortalamasını al → tek kanal (mono).
    const mono = new Float32Array(decoded.length);
    for (let c = 0; c < decoded.numberOfChannels; c++) {
      const channel = decoded.getChannelData(c);
      for (let i = 0; i < channel.length; i++) mono[i] += channel[i];
    }
    if (decoded.numberOfChannels > 1) {
      for (let i = 0; i < mono.length; i++) mono[i] /= decoded.numberOfChannels;
    }
    return mono;
  } finally {
    // Ses donanımı kaynağını bırak. (Kapatma hata verse de önemli değil.)
    ctx.close().catch(() => {});
  }
}

// Hata bellek yetmemesinden mi kaynaklanıyor? Tarayıcılar bunu farklı
// söyler: RangeError (dizi ayrılamadı), NotReadableError (dosya okunamadı,
// çoğunlukla çok büyük olduğu için) ya da mesajda "memory"/"allocation".
function isMemoryError(err) {
  const name = err?.name ?? "";
  const message = String(err?.message ?? "");
  return (
    err instanceof RangeError ||
    name === "RangeError" ||
    name === "NotReadableError" ||
    /memory|allocation/i.test(message)
  );
}

// --- İlerleme ---------------------------------------------------------------

// Worker'ın metni yüzdeyi zaten içerebilir ("… %44"); yüzdeyi ayrı gösterdiğimiz
// için metnin sonundaki yüzdeyi atarız.
// eta: kalan süre (sn); null ise "~N dk kaldı" gizlenir.
// stage: worker'ın adımı. Model inerken ("download") çubuk görünür; sonraki
// adımlarda çubuğun işini ses dalgasının koyulaşması görür.
function showProgress(text, progress, eta = null, stage = "download") {
  ui.progress.hidden = false;
  ui.bar.hidden = stage !== "download";
  state.progress = stage === "download" ? 0 : (progress ?? 0);
  drawMainWave();
  ui.stageText.textContent = text.replace(/\s*%\d+$/, "");
  const remaining = etaText(eta);
  ui.eta.textContent = remaining;
  ui.eta.hidden = remaining === "";
  if (progress == null) {
    // Ne kadar süreceği bilinmiyor: çubuk "belirsiz" (kayan) gösterilir.
    ui.bar.removeAttribute("value");
    ui.percent.textContent = "";
  } else {
    ui.bar.value = progress;
    ui.percent.textContent = `%${Math.round(progress * 100)}`;
  }
}

// --- Worker ile konuşma -----------------------------------------------------

function getWorker() {
  if (worker) return worker;
  worker = new Worker("./worker.js", { type: "module" });
  workerStarted = false;
  worker.onmessage = (e) => {
    workerStarted = true;
    handleWorkerMessage(e.data);
  };
  // Worker'da yakalanmamış bir hata: hiç mesaj gelmeden olduysa worker dosyası
  // ya da CDN kütüphanesi yüklenememiştir; sonra olduysa iş sırasında çökmüştür.
  worker.onerror = (e) => {
    e.preventDefault();
    failWorker(workerStarted ? WORKER_CRASH_ERROR : WORKER_LOAD_ERROR);
  };
  // Worker'ın gönderdiği bir mesaj bu sayfada açılamadı: sonuç kayboldu.
  worker.onmessageerror = () => failWorker(WORKER_CRASH_ERROR);
  return worker;
}

// Worker'ı kapatır (bir sonraki denemede yeniden oluşturulur) ve hatayı gösterir.
// Süren iş yoksa (ör. sonuç geldikten sonra geç gelen bir hata) ekrana
// dokunmayız; worker yine kapatılır ki sonraki "Başlat" yenisini oluştursun.
function failWorker(message) {
  worker?.terminate();
  worker = null;
  if (!state.running) return;
  keepPartialAfterFailure();
  finishRun();
  ui.progress.hidden = true;
  showNotice(message, true);
}

function handleWorkerMessage(msg) {
  if (!msg) return;
  // Başka (eski) bir işin mesajıysa yok say. runId'siz mesajlar (önbellekteki
  // eski worker.js sürümünden gelebilir) süren işe ait sayılır.
  if (msg.runId !== undefined && msg.runId !== state.runId) return;
  if (msg.type === "status") {
    // İlerleme bilinmiyorsa (null) çubuk belirsiz (kayan) gösterilir.
    showProgress(msg.text, msg.progress ?? null, msg.eta ?? null, msg.stage);
  } else if (msg.type === "partial") {
    // Ara metin: o ana kadarki tüm metin gelir, eskisinin yerine geçer.
    state.partial = { text: msg.text, upTo: msg.upTo, stored: false };
    state.partialToSave = longerPartial(state.partialToSave, state.partial);
    renderPartial();
    persistPartial();
  } else if (msg.type === "result") {
    state.segments = msg.segments;
    state.names = {};
    state.partial = null; // asıl sonuç ara metnin yerine geçer
    state.partialToSave = null;
    state.resultKey = state.runKey;
    showProgress("Tamamlandı.", 1, null, "done");
    // İşlemcide birden çok çekirdek kullanıldıysa sayısı da yazılır.
    ui.device.textContent = deviceText(msg.device, msg.threads);
    // Klavye odağı Durdur düğmesindeyse düğme kaybolunca odak da kaybolmasın.
    const hadFocus = document.activeElement === ui.stop;
    finishRun();
    renderTranscript();
    if (hadFocus) ui.recName.focus();
    // Sonucu sakla; yarım kalan ara metne artık gerek yok.
    persistResult();
    if (state.runKey) clearPartial(state.runKey);
  } else if (msg.type === "error") {
    // İş bittikten sonra geç gelen hata: sonucu ya da ekranı bozmasın.
    if (!state.running) return;
    // "Meşgulüm" hatası da buraya gelir ve bu işi bitirmek doğrudur: mesaj bu
    // isteğin numarasını (runId) taşır, yani worker TAM BU isteği reddetti;
    // bu iş için başka mesaj gelmeyecek. Worker'ın meşgul olduğu eski işin
    // mesajları başka numara taşıdığı için zaten yok sayılır. İşi bitirmezsek
    // ekran sonsuza kadar "sürüyor" kalırdı. Kullanıcı biraz sonra yeniden Başlat'a basabilir.
    keepPartialAfterFailure();
    finishRun();
    ui.progress.hidden = true;
    showNotice(msg.message, true);
  }
}

function finishRun() {
  state.running = false;
  updateControls();
}

// "Başlat"a basılınca
async function start() {
  if (!state.file || state.running) return;
  state.running = true;
  state.segments = null;
  state.names = {};
  state.partial = null;
  state.partialToSave = null;
  state.resultKey = null;
  state.sample = false;
  state.wave = null;
  state.progress = 0;
  const runId = ++state.runId; // yeni iş: eski işlerin geç gelen mesajları yok sayılır
  state.runKey = storeKey(state.file);
  state.lastPartialSave = 0;
  hideSavedOffer();
  updateControls();
  clearNotice();
  renderTranscript();
  // Çok büyük dosyayı belleğe okumaya çalışmak sekmeyi çökertebilir: baştan dur.
  if (state.file.size > MAX_FILE_BYTES) {
    finishRun();
    ui.progress.hidden = true;
    showNotice(TOO_BIG_ERROR, true);
    return;
  }
  showProgress("Ses hazırlanıyor…", null);
  ui.stop.focus(); // Başlat düğmesi kayboldu; odak yerine gelen düğmeye geçsin

  let audio;
  try {
    audio = await decodeAudio(state.file);
  } catch (err) {
    if (runId !== state.runId) return; // bu arada Durdur'a basılmış
    finishRun();
    ui.progress.hidden = true;
    // Bellek yetmediyse dosya bozuk değildir; kullanıcıya doğru sebebi söyle.
    showNotice(isMemoryError(err) ? MEMORY_ERROR : DECODE_ERROR, true);
    return;
  }
  // Ses çözülürken Durdur'a basıldıysa (ya da başka iş başladıysa) burada bırak.
  if (runId !== state.runId) return;
  if (audio.length === 0) {
    finishRun();
    ui.progress.hidden = true;
    showNotice(DECODE_ERROR, true);
    return;
  }
  if (audio.length / SAMPLE_RATE > LONG_AUDIO_SEC) showNotice(LONG_WARNING);
  // Dalgayı ŞİMDİ hesapla: ses birazdan worker'a devredilecek ve burada kalmayacak.
  state.wave = computeWave(audio, SAMPLE_RATE);
  refreshWave();

  const numSpeakers = ui.speakers.value ? Number(ui.speakers.value) : null;
  // Son parametre "transfer listesi": ses kopyalanmadan worker'a devredilir (hızlı).
  // Worker hiç oluşturulamazsa ya da mesaj gönderilemezse hata gösteririz.
  try {
    getWorker().postMessage(
      {
        type: "run",
        runId,
        audio,
        language: ui.language.value,
        quality: ui.quality.value,
        numSpeakers,
      },
      [audio.buffer],
    );
  } catch {
    finishRun();
    ui.progress.hidden = true;
    showNotice(WORKER_LOAD_ERROR, true);
  }
}

ui.start.addEventListener("click", start);

// "Durdur": worker'ı kapatır. O ana kadarki metin (konuşmacısız) ekranda kalır
// ve saklanır. Modeller tarayıcının önbelleğindedir; sonraki Başlat'ta yeniden
// inmez, sadece yeniden belleğe yüklenir.
ui.stop.addEventListener("click", () => {
  if (!state.running) return;
  state.runId++; // yolda olan mesajlar ve süren ses çözme yok sayılsın
  worker?.terminate();
  worker = null;
  keepPartialAfterFailure();
  finishRun();
  ui.progress.hidden = true;
  showNotice(STOPPED_TEXT);
  ui.start.focus();
});

// --- Ses dalgası ------------------------------------------------------------

// style.css'teki renk değişkenini okur (canvas var(--…) yazımını anlamaz).
const cssColor = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const speakerColor = (speaker) => cssColor(`--c${speaker % SPEAKER_COLORS}`);

// Kaydın süresi (sn): dalgadan; dalga yoksa (eski saklanmış sonuç) videodan ya
// da son satırın bitişinden.
function recordDuration() {
  if (state.wave?.duration > 0) return state.wave.duration;
  const lastEnd = Math.max(0, ...(state.segments ?? []).map((s) => s.end));
  const video = ui.video.duration;
  return Number.isFinite(video) && video > lastEnd ? video : lastEnd;
}

// Dalgayı canvas'a çizer. colorAt(oran): o noktanın rengi (oran 0..1).
// wave yoksa heightAt ile düz bloklar çizilir.
function drawWave(canvas, wave, colorAt, heightAt = () => 2) {
  const ratio = window.devicePixelRatio || 1;
  const width = Math.round(canvas.clientWidth * ratio);
  const height = Math.round(canvas.clientHeight * ratio);
  if (width === 0 || height === 0) return; // gizliyken çizilecek yer yok
  canvas.width = width; // genişliği yazmak canvas'ı da temizler
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  const middle = height / 2;
  const unit = (middle * 0.94) / 100; // 100 = en yüksek ses, kenarda az pay kalsın
  const line = Math.max(1, Math.round(ratio)); // çizgi kalınlığı: 1 ekran noktası
  for (let x = 0; x < width; x += line) {
    const at = (x + line / 2) / width;
    let top = heightAt(at);
    let bottom = -top;
    if (wave) {
      // Bu noktaya denk gelen sütunların en yükseği ve en düşüğü.
      const n = wave.max.length;
      const from = Math.min(n - 1, Math.floor((x / width) * n));
      const to = Math.max(from + 1, Math.min(n, Math.ceil(((x + line) / width) * n)));
      top = -Infinity;
      bottom = Infinity;
      for (let i = from; i < to; i++) {
        top = Math.max(top, wave.max[i]);
        bottom = Math.min(bottom, wave.min[i]);
      }
    }
    const y1 = middle - top * unit;
    const y2 = middle - bottom * unit;
    ctx.fillStyle = colorAt(at);
    ctx.fillRect(x, y1, line, Math.max(line, y2 - y1));
  }
}

// Sütun → konuşan rengi. Önce bir kez hesaplanır ki çizerken satır aranmasın.
function speakerColorAt(segments, duration) {
  const columns = 2000;
  const who = columnSpeakers(segments, columns, duration);
  const quiet = cssColor("--wave-quiet");
  const colors = new Map();
  for (const s of new Set(who)) colors.set(s, s === null ? quiet : speakerColor(s));
  const at = (x) => who[Math.min(columns - 1, Math.floor(x * columns))];
  return { color: (x) => colors.get(at(x)), speaker: at };
}

function drawMainWave() {
  if (state.segments !== null) {
    const { color, speaker } = speakerColorAt(state.segments, recordDuration());
    drawWave(ui.waveCanvas, state.wave, color, (x) => (speaker(x) === null ? 1 : 45));
    return;
  }
  const idle = cssColor("--wave-idle");
  const done = cssColor("--wave-done");
  drawWave(ui.waveCanvas, state.wave, (x) => (x < state.progress ? done : idle));
}

// Dalgayı, altındaki zamanları ve oynatma çizgisini baştan kurar.
function refreshWave() {
  drawMainWave();
  const duration = recordDuration();
  const width = ui.ticks.clientWidth;
  ui.ticks.replaceChildren(
    ...tickTimes(duration, Math.floor(width / TICK_WIDTH_PX)).map((t) => {
      const span = document.createElement("span");
      span.textContent = formatClock(t);
      // Sona çok yakın yazı sağdan taşmasın: sağ kenarını hizala.
      const left = (t / duration) * 100;
      if (width * (1 - t / duration) < TICK_WIDTH_PX / 2) span.style.right = `${100 - left}%`;
      else span.style.left = `${left}%`;
      return span;
    }),
  );
  // Sonuç ekrandaysa ve oynatılacak bir şey varsa dalga bir kaydırma çubuğu gibi çalışır.
  const seekable = state.segments !== null && !state.sample && duration > 0;
  if (seekable) {
    ui.wave.tabIndex = 0;
    ui.wave.setAttribute("role", "slider");
    ui.wave.setAttribute("aria-label", "Kayıtta konum");
    ui.wave.setAttribute("aria-valuemin", "0");
    ui.wave.setAttribute("aria-valuemax", String(Math.round(duration)));
  } else {
    for (const name of ["tabindex", "role", "aria-label", "aria-valuemin", "aria-valuemax", "aria-valuenow", "aria-valuetext"]) {
      ui.wave.removeAttribute(name);
    }
  }
  ui.playhead.hidden = !seekable;
  updatePlayhead();
}

// Oynatma çizgisini ve o an söylenen satırı videonun zamanına göre ayarlar.
function updatePlayhead() {
  if (ui.playhead.hidden) return;
  const time = ui.video.currentTime || 0;
  const duration = recordDuration();
  ui.playhead.style.left = `${Math.min(100, (time / duration) * 100)}%`;
  ui.wave.setAttribute("aria-valuenow", String(Math.round(time)));
  ui.wave.setAttribute("aria-valuetext", formatClock(time));
  // Video hiç oynatılmadıysa satır işaretleme (0. saniyede kimse konuşmuyor olabilir).
  const index = segmentAt(state.segments, time);
  const old = ui.segments.querySelector(".segment.now");
  const now = index < 0 ? null : ui.segments.children[index];
  if (old === now) return;
  old?.classList.remove("now");
  now?.classList.add("now");
}

// Video oynarken çizgi akıcı kaysın: her ekran karesinde bir güncelle.
// ("timeupdate" olayı saniyede yalnızca ~4 kez gelir.)
function followVideo() {
  updatePlayhead();
  if (!ui.video.paused && !ui.video.ended) requestAnimationFrame(followVideo);
}
ui.video.addEventListener("play", followVideo);
for (const name of ["seeked", "pause", "loadedmetadata"]) ui.video.addEventListener(name, updatePlayhead);

ui.wave.addEventListener("click", (e) => {
  if (ui.playhead.hidden) return;
  const box = ui.wave.getBoundingClientRect();
  seek(((e.clientX - box.left) / box.width) * recordDuration());
});
ui.wave.addEventListener("keydown", (e) => {
  if (ui.playhead.hidden) return;
  const step = { ArrowRight: ARROW_SEEK_SEC, ArrowUp: ARROW_SEEK_SEC, ArrowLeft: -ARROW_SEEK_SEC, ArrowDown: -ARROW_SEEK_SEC }[e.key];
  if (!step) return;
  e.preventDefault(); // ok tuşu sayfayı kaydırmasın
  const time = ui.video.currentTime + step;
  ui.video.currentTime = Math.min(recordDuration(), Math.max(0, time));
});

// Pencere daralıp genişleyince dalgalar yeni genişliğe göre çizilsin.
const waveObserver = new ResizeObserver(() => {
  refreshWave();
  drawSampleWave();
});
waveObserver.observe(ui.wave);
waveObserver.observe(ui.sampleCanvas);

// --- Örnek ------------------------------------------------------------------

const SAMPLE_LINES = 4; // açılışta örneğin ilk kaç satırı görünsün

function drawSampleWave() {
  // Açılışta sadece ilk satırların geçtiği kadarını çiz ki dalga ile yazı eşleşsin.
  const until = ORNEK.segments[SAMPLE_LINES].start;
  const columns = Math.round((until / ORNEK.wave.duration) * ORNEK.wave.max.length);
  const wave = { min: ORNEK.wave.min.slice(0, columns), max: ORNEK.wave.max.slice(0, columns) };
  drawWave(ui.sampleCanvas, wave, speakerColorAt(ORNEK.segments, until).color);
}

function renderSampleLines() {
  for (const seg of ORNEK.segments.slice(0, SAMPLE_LINES)) {
    const li = document.createElement("li");
    li.className = `segment sp-${seg.speaker % SPEAKER_COLORS}`;
    for (const [cls, value] of [
      ["time", formatClock(seg.start)],
      ["name", ORNEK.names[seg.speaker] ?? `Kişi ${seg.speaker + 1}`],
      ["text", seg.text],
    ]) {
      const span = document.createElement("span");
      span.className = cls;
      span.textContent = value;
      li.append(span);
    }
    ui.sampleLines.append(li);
  }
}

// Örneği, gerçek bir sonuçmuş gibi aynı ekranda açar (model çalışmaz, saklanmaz).
ui.sampleOpen.addEventListener("click", () => {
  if (state.running || state.file) return;
  clearNotice();
  state.sample = true;
  state.segments = ORNEK.segments;
  state.names = { ...ORNEK.names };
  state.wave = ORNEK.wave;
  state.resultKey = null;
  ui.device.textContent = "";
  renderTranscript();
  window.scrollTo(0, 0);
  ui.recName.focus();
});

function closeSample() {
  state.sample = false;
  state.segments = null;
  state.names = {};
  state.wave = null;
  renderTranscript();
  ui.sampleOpen.focus();
}

// --- Transkripti çizme ------------------------------------------------------

function speakerName(speaker) {
  return state.names[speaker] || `Kişi ${speaker + 1}`;
}

// Ara metni (konuşmacısız, soluk) gösterir ya da gizler. Sadece henüz sonuç
// yokken görünür. Her yeni ara metinde tüm satırları değil sadece bunu yeniler.
function renderPartial() {
  const p = state.partial;
  const visible = state.segments === null && Boolean(p?.text);
  ui.partial.hidden = !visible;
  ui.transcriptHint.hidden = state.segments !== null || visible;
  if (!visible) return;
  ui.partialNote.textContent = p.stored ? STORED_PARTIAL_NOTE : LIVE_PARTIAL_NOTE;
  ui.partialText.textContent = p.text;
}

// Tüm satırları baştan çizer. Ad değişince de çağrılır.
function renderTranscript() {
  ui.segments.replaceChildren(); // eski satırları sil
  const segs = state.segments;
  renderPartial(); // ara metin ve ipucu satırı
  // Hiç konuşma yoksa kopyalanacak, indirilecek ya da adlandırılacak bir şey de yok.
  ui.exports.hidden = !segs || segs.length === 0;
  updateView();
  renderPeople();
  refreshWave();
  if (!segs) return;

  if (segs.length === 0) {
    const li = document.createElement("li");
    li.className = "empty";
    li.textContent = "Konuşma bulunamadı.";
    ui.segments.append(li);
    return;
  }

  segs.forEach((seg, index) => {
    const li = document.createElement("li");
    li.className = `segment sp-${seg.speaker % SPEAKER_COLORS}`;
    li.dataset.index = index;

    // Zaman bir düğme: klavyeyle de seçilebilsin. Tıklama satıra kadar
    // yükselir ve aşağıdaki satır tıklaması videoyu o ana götürür.
    const time = document.createElement("button");
    time.type = "button";
    time.className = "time";
    time.textContent = formatClock(seg.start);
    time.setAttribute("aria-label", `${formatClock(seg.start)} anına git`);

    const name = document.createElement("button");
    name.type = "button";
    name.className = "name";
    name.textContent = speakerName(seg.speaker);
    name.title = "Adı değiştirmek için tıkla";
    name.addEventListener("click", (e) => {
      e.stopPropagation(); // ada tıklamak videoyu oynatmasın
      startRename(name, seg.speaker);
    });

    const text = document.createElement("span");
    text.className = "text";
    text.textContent = seg.text;

    li.append(time, name, text);
    li.addEventListener("click", () => {
      // Kullanıcı metni seçiyorsa (kopyalamak için) videoyu oynatma.
      if (window.getSelection()?.toString()) return;
      seek(seg.start);
    });
    ui.segments.append(li);
  });
  updatePlayhead();
}

// "Konuşanlar" listesi: her kişi için renk, ad kutusu ve toplam konuşma süresi.
function renderPeople() {
  const people = speakerTotals(state.segments);
  ui.people.parentElement.hidden = people.length === 0;
  ui.people.replaceChildren(
    ...people.map(({ speaker, seconds }) => {
      const row = document.createElement("label");
      row.className = `person sp-${speaker % SPEAKER_COLORS}`;
      const color = document.createElement("i");
      const input = document.createElement("input");
      input.type = "text";
      input.dataset.speaker = speaker;
      input.value = state.names[speaker] ?? "";
      input.placeholder = `Kişi ${speaker + 1}`; // boş bırakılırsa bu ad kullanılır
      input.setAttribute("aria-label", `Kişi ${speaker + 1} için ad`);
      // Yazdıkça metindeki adlar da değişsin; kutudan çıkınca saklansın.
      input.addEventListener("input", () => {
        const value = input.value.trim();
        if (value) state.names[speaker] = value;
        else delete state.names[speaker];
        refreshNames();
      });
      input.addEventListener("change", persistResult);
      input.addEventListener("keydown", (e) => {
        if (e.key === "Enter") input.blur();
      });
      const time = document.createElement("span");
      time.textContent = durationText(seconds);
      row.append(color, input, time);
      return row;
    }),
  );
}

// 41.3 → "41 sn", 134 → "2 dk 14 sn"
function durationText(seconds) {
  const total = Math.max(1, Math.round(seconds));
  if (total < 60) return `${total} sn`;
  const rest = total % 60;
  return `${Math.floor(total / 60)} dk${rest ? ` ${rest} sn` : ""}`;
}

// Satıra tıklayınca videoyu o saniyeye götürüp oynat.
function seek(seconds) {
  if (!ui.video.src) return;
  ui.video.currentTime = seconds;
  // Tarayıcı oynatmayı reddederse (ör. izin) sessizce geç.
  ui.video.play().catch(() => {});
}

// --- Ad değiştirme ----------------------------------------------------------

// Satırları baştan çizmeden tüm ad düğmelerinin yazısını günceller.
// (Satırları silip yeniden çizmek, kullanıcının o an tıkladığı satırı ya da
// başka bir adı ortadan kaldırır ve tıklama boşa gider.)
function refreshNames() {
  for (const button of ui.segments.querySelectorAll(".segment .name")) {
    const seg = state.segments?.[button.closest(".segment").dataset.index];
    if (seg) button.textContent = speakerName(seg.speaker);
  }
  // Ad satırdan değiştirildiyse "Konuşanlar" kutusu da güncellensin
  // (kullanıcının o an yazdığı kutuya dokunma: imleç yerinden oynar).
  for (const input of ui.people.querySelectorAll("input")) {
    if (input !== document.activeElement) input.value = state.names[input.dataset.speaker] ?? "";
  }
}

// Ad kutusu bir tıklamayla kapanınca ekran güncellemesi, fare/parmak
// bırakıldıktan sonra en fazla bu kadar bekler (tıklama hiç gelmezse, ör.
// basılı tutup başka yere sürükleyince).
const RENAME_CLICK_WAIT_MS = 1000;

// fn'i, başlamış olan fare/dokunma tıklaması sayfaya ulaştıktan HEMEN sonra
// bir kez çalıştırır. Neden? Ad kutusu kapanınca satırın genişliği/yüksekliği
// değişir ve alttaki satırlar kayar. Bu, fare basılıyken olursa fare
// bırakıldığında imleç başka bir öğenin üstünde kalır ve tarayıcı tıklamayı
// hiçbir satıra vermez. "Yakalama" (capture) aşamasında çalışırız: tıklamanın
// hedefi o an zaten belirlenmiştir, ekran değişse de tıklama doğru öğeye ulaşır.
// Tıklama hiç gelmezse diye bir yedek süre (RENAME_CLICK_WAIT_MS) vardır; bu süre
// fare/parmak BIRAKILINCA başlar (pointerStillDown), böylece uzun basışta da
// tıklama kaybolmaz. Zaten bırakılmışsa (dokunmatikte odak bırakınca değişir)
// süre hemen başlar.
function afterPendingClick(fn, pointerStillDown) {
  let ran = false;
  let timer = null;
  const startTimer = () => {
    if (!ran && timer === null) timer = setTimeout(run, RENAME_CLICK_WAIT_MS);
  };
  const run = () => {
    if (ran) return;
    ran = true;
    document.removeEventListener("click", run, true);
    document.removeEventListener("pointerup", startTimer, true);
    document.removeEventListener("pointercancel", startTimer, true);
    clearTimeout(timer);
    fn();
  };
  document.addEventListener("click", run, true);
  if (pointerStillDown) {
    document.addEventListener("pointerup", startTimer, true);
    document.addEventListener("pointercancel", startTimer, true);
  } else {
    startTimer();
  }
}

// Ad düğmesini metin kutusuyla değiştirir.
// Enter ya da kutudan çıkmak → kaydet; Escape → vazgeç. Boş ad → "Kişi N".
// Kutudan başka bir ada ya da satıra tıklayarak çıkınca o tıklama ilk seferde
// çalışır: satırlar yeniden çizilmez, sadece ad yazıları güncellenir ve bu
// güncelleme tıklama bittikten sonra yapılır (bkz. afterPendingClick).
function startRename(button, speaker) {
  const input = document.createElement("input");
  input.type = "text";
  input.className = "name-input";
  input.value = speakerName(speaker);
  input.setAttribute("aria-label", `Kişi ${speaker + 1} için ad`);

  // Kutunun dışına fare/parmakla basıldı mı? Öyleyse birazdan gelecek "blur"
  // bir tıklamadan geliyordur; ekran güncellemesi tıklamadan sonraya kalır.
  // pointerDown: fare/parmak şu an basılı mı?
  let pointerOutside = false;
  let pointerDown = false;
  const onPointerDown = (e) => {
    pointerDown = true;
    if (e.target !== input) pointerOutside = true;
  };
  const onPointerUp = () => {
    pointerDown = false;
  };
  document.addEventListener("pointerdown", onPointerDown, true);
  document.addEventListener("pointerup", onPointerUp, true);
  document.addEventListener("pointercancel", onPointerUp, true);

  let done = false; // iki kez kaydetmeyi önler (Enter sonrası blur da gelebilir)
  // save: ad kaydedilsin mi; byKeyboard: Enter/Escape ile mi bitti (o zaman
  // odak ad düğmesine döner; tıklayınca odak kullanıcının tıkladığı yerde kalır).
  const finish = (save, byKeyboard) => {
    if (done) return;
    done = true;
    document.removeEventListener("pointerdown", onPointerDown, true);
    document.removeEventListener("pointerup", onPointerUp, true);
    document.removeEventListener("pointercancel", onPointerUp, true);
    if (save) {
      const value = input.value.trim();
      if (value) state.names[speaker] = value;
      else delete state.names[speaker];
      persistResult(); // yeni adlar da saklansın
    }
    const update = () => {
      input.replaceWith(button);
      refreshNames();
      if (byKeyboard) button.focus();
    };
    if (!byKeyboard && pointerOutside) afterPendingClick(update, pointerDown);
    else update();
  };

  input.addEventListener("click", (e) => e.stopPropagation());
  input.addEventListener("keydown", (e) => {
    // Kutuda bir tuşa basıldı: önceki bir dış basış (blur getirmemiş olabilir)
    // artık geçersiz. Sonraki blur klavyeden (ör. Tab) gelirse beklemeden güncelle.
    pointerOutside = false;
    if (e.key !== "Enter" && e.key !== "Escape") return;
    // preventDefault: odak ad düğmesine geçtikten sonra aynı Enter tuşu
    // o düğmeye "tıklayıp" kutuyu yeniden açmasın.
    e.preventDefault();
    finish(e.key === "Enter", true);
  });
  input.addEventListener("blur", () => finish(true, false));

  button.replaceWith(input);
  input.focus();
  input.select();
}

// --- Kopyalama ve indirme ---------------------------------------------------

ui.copy.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(toTxt(state.segments, state.names));
    ui.copy.textContent = "Kopyalandı";
    // Ekran okuyucular da duysun (aria-live="polite" durum alanı). Önce
    // boşaltıp bir sonraki karede yazarız: metin aynı kalırsa ekran okuyucu
    // ikinci kopyalamayı duyurmaz, değişiklik görmesi gerekir.
    ui.copyStatus.textContent = "";
    requestAnimationFrame(() => (ui.copyStatus.textContent = "Kopyalandı"));
    clearTimeout(copiedTimer);
    copiedTimer = setTimeout(() => {
      ui.copy.textContent = "Kopyala";
      ui.copyStatus.textContent = "";
    }, COPIED_MS);
  } catch {
    // Tarayıcı panoya yazmaya izin vermediyse (ya da pano yoksa)
    showNotice("Kopyalanamadı; metni .txt olarak indirip oradan kopyalayabilirsin.", true);
  }
});

// Metni dosya olarak indirir: geçici bir <a download> bağlantısına tıklatırız.
function download(text, extension, mimeType) {
  const blob = new Blob([text], { type: `${mimeType};charset=utf-8` });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  // "toplanti.mp4" → "toplanti-transkript.txt"
  // Örnekte dosya yoktur; onun adı "ornek" olsun.
  const base = state.file ? state.file.name.replace(/\.[^.]+$/, "") || "video" : "ornek";
  a.download = `${base}-transkript.${extension}`;
  document.body.append(a);
  a.click();
  a.remove();
  // İndirme başladıktan sonra geçici adresi serbest bırak.
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

ui.downloadTxt.addEventListener("click", () =>
  download(toTxt(state.segments, state.names), "txt", "text/plain"),
);
ui.downloadSrt.addEventListener("click", () =>
  download(toSrt(state.segments, state.names), "srt", "application/x-subrip"),
);

// --- İlk çizim --------------------------------------------------------------

renderSampleLines();
updateControls();
drawSampleWave();
