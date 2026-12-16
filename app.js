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
const LIVE_PARTIAL_NOTE = "Konuşmacılar en sonda belirlenecek.";
const STORED_PARTIAL_NOTE =
  "Yarım kalan sonuç; konuşmacılar belirlenmedi. Tam sonuç için Başlat'a bas (baştan işlenir).";
const SAVED_RESULT_TEXT = "Bu dosyanın önceki sonucu bulundu.";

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
  actions: $("actions"),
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
};

let worker = null; // ilk "Başlat"ta oluşturulur
// Worker'dan en az bir mesaj geldi mi? Gelmeden hata olursa worker dosyası ya
// da kütüphane yüklenememiştir; geldikten sonraki hata iş sırasında çökmedir.
let workerStarted = false;
let copiedTimer = null;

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
  state.segments = null;
  state.names = {};
  state.partial = null;
  state.resultKey = null;
  renderTranscript();

  // Önceki önizleme adresini serbest bırak (bellek sızmasın).
  if (state.videoUrl) URL.revokeObjectURL(state.videoUrl);
  state.videoUrl = URL.createObjectURL(file);
  ui.video.src = state.videoUrl;
  ui.videoHint.hidden = true;

  ui.fileName.textContent = file.name;
  ui.progress.hidden = true;
  ui.device.textContent = "";
  updateControls();
  checkSaved(file);
}

ui.file.addEventListener("change", () => selectFile(ui.file.files[0]));

// Sürükle-bırak: tarayıcının dosyayı kendisi açmasını engelle (preventDefault).
ui.drop.addEventListener("dragover", (e) => {
  e.preventDefault();
  if (!state.running) ui.drop.classList.add("over");
});
ui.drop.addEventListener("dragleave", () => ui.drop.classList.remove("over"));
ui.drop.addEventListener("drop", (e) => {
  e.preventDefault();
  ui.drop.classList.remove("over");
  selectFile(e.dataTransfer.files[0]);
});
// Alanın dışına bırakılan dosya sayfayı terk ettirmesin.
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());

// Düğmelerin açık/kapalı durumunu tek yerden ayarlar.
function updateControls() {
  ui.start.disabled = !state.file || state.running;
  ui.file.disabled = state.running; // çalışırken dosya değiştirilmesin
  ui.drop.classList.toggle("disabled", state.running);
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
function showProgress(text, progress, eta = null) {
  ui.progress.hidden = false;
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
    showProgress(msg.text, msg.progress ?? null, msg.eta ?? null);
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
    showProgress("Tamamlandı.", 1);
    // İşlemcide birden çok çekirdek kullanıldıysa sayısı da yazılır.
    ui.device.textContent = deviceText(msg.device, msg.threads);
    finishRun();
    renderTranscript();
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
  state.runId++; // yeni iş: eski işlerin geç gelen mesajları yok sayılır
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

  let audio;
  try {
    audio = await decodeAudio(state.file);
  } catch (err) {
    finishRun();
    ui.progress.hidden = true;
    // Bellek yetmediyse dosya bozuk değildir; kullanıcıya doğru sebebi söyle.
    showNotice(isMemoryError(err) ? MEMORY_ERROR : DECODE_ERROR, true);
    return;
  }
  if (audio.length === 0) {
    finishRun();
    ui.progress.hidden = true;
    showNotice(DECODE_ERROR, true);
    return;
  }
  if (audio.length / SAMPLE_RATE > LONG_AUDIO_SEC) showNotice(LONG_WARNING);

  const numSpeakers = ui.speakers.value ? Number(ui.speakers.value) : null;
  // Son parametre "transfer listesi": ses kopyalanmadan worker'a devredilir (hızlı).
  // Worker hiç oluşturulamazsa ya da mesaj gönderilemezse hata gösteririz.
  try {
    getWorker().postMessage(
      {
        type: "run",
        runId: state.runId,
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
  ui.actions.hidden = !segs || segs.length === 0;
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
    time.textContent = `[${formatClock(seg.start)}]`;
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
  const base = state.file.name.replace(/\.[^.]+$/, "") || "video";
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
