// Ses işleme için küçük, saf yardımcılar (model kullanmazlar).
// worker.js bunları kullanır; Node'da da test edilebilsinler diye ayrı dosyadalar.

// Sesi örtüşmesiz, eşit uzunlukta pencerelere böler.
// totalSamples: toplam örnek (sample) sayısı, sampleRate: saniyedeki örnek sayısı.
// Dönüş: [{ start, end }] — ÖRNEK cinsinden (saniye değil); end hariçtir,
// yani audio.subarray(start, end) ile doğrudan kesilebilir.
// Son pencere kalan kadar olur, bu yüzden daha kısa olabilir.
export function makeWindows(totalSamples, sampleRate, windowSec = 10) {
  const size = Math.round(windowSec * sampleRate); // bir pencerenin örnek sayısı
  const windows = [];
  for (let start = 0; start < totalSamples; start += size) {
    windows.push({ start, end: Math.min(start + size, totalSamples) });
  }
  return windows;
}

// Bir konuşma parçası maxSec'ten uzunsa sadece ORTADAKİ maxSec saniyeyi bırakır.
// (Ses izi çıkarmak için birkaç saniye yeter; kenarlarda başka biri
// konuşmaya başlamış olabileceğinden ortası daha güvenilirdir.)
// Girdi ve çıktı saniye cinsindendir.
export function cropMiddle(startSec, endSec, maxSec = 3) {
  const length = endSec - startSec;
  if (length <= maxSec) return { start: startSec, end: endSec };
  const mid = (startSec + endSec) / 2;
  return { start: mid - maxSec / 2, end: mid + maxSec / 2 };
}

// Whisper'ın kelime zaman damgalı çıktısını ({ text, timestamp:[başlangıç, bitiş] })
// align.js'in beklediği { text, start, end } biçimine çevirir.
// - Bitiş (veya başlangıç) null gelebilir: olduğu gibi bırakılır, align.js düzeltir.
// - Metni boş (veya sadece boşluk) olan parçalar atılır.
// - chunks yoksa ya da içinde bozuk öğe varsa çökmeden atlar.
export function chunksToWords(chunks) {
  if (!Array.isArray(chunks)) return [];
  const words = [];
  for (const c of chunks) {
    if (!c || typeof c.text !== "string") continue;
    const text = c.text.trim();
    if (text === "") continue;
    const ts = Array.isArray(c.timestamp) ? c.timestamp : [];
    words.push({ text, start: ts[0] ?? null, end: ts[1] ?? null });
  }
  return words;
}

// Whisper (Transformers.js 4.3.2 ASR hattı) uzun sesi kaç parçada işler?
// Hat sesi chunkSec uzunluğunda pencerelere böler; ardışık pencereler iki
// yanda strideSec kadar örtüşür, yani her pencere (chunkSec - 2*strideSec)
// ilerler. Pencerenin sonu sesin sonuna ulaşınca durur. Boş ses de 1 parçadır.
// İlerleme yüzdesi = biten parça / bu sayı.
// Örnek: 30 sn pencere, 5 sn örtüşme → 20 sn adım; 50 sn ses → 2 parça.
export function countAsrChunks(totalSamples, sampleRate, chunkSec = 30, strideSec = 5) {
  const window = sampleRate * chunkSec; // bir parçanın örnek sayısı
  const jump = window - 2 * sampleRate * strideSec; // her adımda ilerleme
  if (totalSamples <= window) return 1;
  return 1 + Math.ceil((totalSamples - window) / jump);
}

// --- Sessizliği atlama ------------------------------------------------------
// Fikir: Whisper'a sessiz kısımları hiç vermeyelim. Önce bölütleme modelinin
// bulduğu "konuşma var" parçalarından KONUŞMA BÖLGELERİ çıkarırız, sonra bu
// bölgeleri arka arkaya ekleyip daha kısa bir ses (birleştirilmiş ses) yaparız.
// Whisper bu kısa sesteki zamanları verir; bir "harita" ile bunları
// orijinal dosyadaki zamanlara geri çeviririz.

// Bir sayının kullanılabilir (null/NaN/Infinity değil) olup olmadığına bakar.
function isFiniteNumber(x) {
  return typeof x === "number" && Number.isFinite(x);
}

// Konuşma parçalarından (saniye) sıralı, birbirine değmeyen konuşma bölgeleri üretir.
// - Aralarındaki boşluk mergeGapSec'ten KISA olan (ya da örtüşen/uç uca) parçalar
//   tek bölge olur: kelimeler kısa duraklamalarda kesilmesin.
// - Her bölgenin iki yanına padSec kadar pay eklenir: kelimenin ilk/son sesi
//   bölütlemenin sınırından biraz taşabilir.
// - Pay [0, totalSec] aralığında kırpılır (totalSec verilmezse sadece 0'dan küçük olmaz).
// - Bozuk (sayı olmayan, süresi 0 ya da ters) parçalar atılır.
// Dönüş: [{ start, end }] saniye cinsinden.
export function speechRegions(parts, { mergeGapSec = 1.0, padSec = 0.3, totalSec = Infinity } = {}) {
  if (!Array.isArray(parts)) return [];
  const valid = parts
    .filter((p) => p && isFiniteNumber(p.start) && isFiniteNumber(p.end) && p.end > p.start)
    .map((p) => ({ start: p.start, end: p.end }))
    .sort((a, b) => a.start - b.start);

  // 1) Ham parçaları birleştir (kısa boşluklar dahil).
  const merged = [];
  for (const p of valid) {
    const last = merged[merged.length - 1];
    if (last && p.start - last.end < mergeGapSec) last.end = Math.max(last.end, p.end);
    else merged.push(p);
  }

  // 2) Pay ekle, sesin sınırları içinde kırp; paylar yüzünden örtüşen ya da
  //    değen bölgeleri yine birleştir. Kırpınca boş kalan bölge atılır.
  const regions = [];
  for (const r of merged) {
    const start = Math.max(0, r.start - padSec);
    const end = Math.min(totalSec, r.end + padSec);
    if (end <= start) continue;
    const last = regions[regions.length - 1];
    if (last && start <= last.end) last.end = Math.max(last.end, end);
    else regions.push({ start, end });
  }
  return regions;
}

// Konuşma bölgelerini (saniye) arka arkaya dizen birleştirilmiş sesin planı.
// Dönüş: { totalSamples, map }
//   totalSamples: birleştirilmiş sesin örnek sayısı (Float32Array boyu)
//   map: her bölge için bir kayıt —
//     srcStart, srcEnd: orijinal seste örnek aralığı (end hariç)
//     dstStart:         birleştirilmiş seste başladığı örnek
//     origStart:        orijinal seste başlangıç (saniye)
//     compStart, compEnd: birleştirilmiş seste aralık (saniye)
// Saniyeler örnek sayılarından hesaplanır; böylece kopyalanan ses ile
// zaman haritası birebir tutarlı olur.
export function buildCompacted(regions, sampleRate) {
  const map = [];
  let dst = 0;
  for (const r of regions ?? []) {
    const srcStart = Math.round(r.start * sampleRate);
    const srcEnd = Math.round(r.end * sampleRate);
    if (srcEnd <= srcStart) continue;
    const length = srcEnd - srcStart;
    map.push({
      srcStart,
      srcEnd,
      dstStart: dst,
      origStart: srcStart / sampleRate,
      compStart: dst / sampleRate,
      compEnd: (dst + length) / sampleRate,
    });
    dst += length;
  }
  return { totalSamples: dst, map };
}

// Birleştirilmiş sesteki t zamanının düştüğü bölgenin haritadaki sırası.
// Kurallar toOriginalTime ile aynıdır (ek yeri sonraki bölgeye; öncesi ilk,
// sonrası son bölge). Harita boş olmamalı, t sayı olmalı.
function regionIndex(t, map) {
  for (let i = 0; i < map.length; i++) {
    if (t < map[i].compEnd) return i;
  }
  return map.length - 1;
}

// Bir bölgenin orijinal seste bittiği zaman (saniye).
function origEnd(m) {
  return m.origStart + (m.compEnd - m.compStart);
}

// Birleştirilmiş sesteki bir zamanı (saniye) orijinal dosyadaki zamana çevirir.
// - Bir bölgenin içindeyse: o bölgenin orijinal başı + bölge içindeki uzaklık.
// - Tam ek yerindeyse (bir bölgenin sonu = sonrakinin başı) SONRAKİ bölgenin başı.
// - İlk bölgeden önceyse ilk bölgenin başı, sondan sonraysa son bölgenin sonu.
// - Zaman sayı değilse (null) ya da harita boşsa olduğu gibi döner.
export function toOriginalTime(t, map) {
  if (!isFiniteNumber(t) || !Array.isArray(map) || map.length === 0) return t;
  const m = map[regionIndex(t, map)];
  // Bölgenin dışına taşan zamanlar (ilk bölgeden önce / son bölgeden sonra)
  // bölgenin sınırına kırpılır.
  return Math.min(origEnd(m), Math.max(m.origStart, m.origStart + (t - m.compStart)));
}

// Kelime listesindeki ({ text, start, end }) zamanları orijinal zamana çevirir.
// Başlangıç ve bitiş ayrı ayrı çevrilir. Ancak bitiş, başlangıcın bölgesinden
// SONRAKİ bir bölgeye düşerse (kelime ek yerini aşıyorsa ya da tam ek yerinde
// bitiyorsa), bitiş başlangıcın bölgesinin orijinal sonuna kırpılır: aksi hâlde
// kelime atılan sessizliği (belki dakikalarca) kapsar, orta noktası sessizliğe
// düşer ve yanlış konuşmacıya verilebilir. Bitiş asla başlangıçtan önce olmaz.
// null zamanlar korunur (align.js sonra düzeltir).
export function mapWordTimes(words, map) {
  const hasMap = Array.isArray(map) && map.length > 0;
  return words.map((w) => {
    const start = toOriginalTime(w.start, map);
    let end = toOriginalTime(w.end, map);
    if (hasMap && isFiniteNumber(w.start) && isFiniteNumber(end)) {
      const limit = origEnd(map[regionIndex(w.start, map)]);
      if (end > limit) end = limit;
    }
    if (isFiniteNumber(start) && isFiniteNumber(end) && end < start) end = start;
    return { ...w, start, end };
  });
}

// Whisper'a ne verilecek? (konuşma bölgelerine göre karar)
// - 'none':    hiç bölge yok ya da toplam konuşma minSpeechSec'ten (1 sn) az.
//              Whisper hiç çalışmaz, sonuç "Konuşma bulunamadı." olur. (Whisper
//              sessiz seste var olmayan cümleler "uydurabilir"; bu onu önler.)
// - 'full':    bölgeler sesin maxRatio'su (%95) veya fazlasını kaplıyor; sessizliği
//              atmak kazanç getirmez, tüm ses olduğu gibi işlenir.
// - 'compact': sadece konuşma bölgeleri arka arkaya eklenip işlenir.
// Not: regions birleştirilmiş, örtüşmeyen bölgeler olmalı (speechRegions çıktısı);
// örtüşen bölgeler verilirse kaplanan süre fazla sayılır.
export function planAsrInput(regions, totalSec, { minSpeechSec = 1, maxRatio = 0.95 } = {}) {
  if (!Array.isArray(regions) || regions.length === 0) return "none";
  const covered = regions.reduce((sum, r) => sum + (r.end - r.start), 0);
  if (covered < minSpeechSec) return "none";
  return covered >= maxRatio * totalSec ? "full" : "compact";
}

// --- Kalan süre ve ara sonuç ------------------------------------------------

// Konuşmacı ayrımı (ses izi + kümeleme) metne dökmeden sonra gelir; süresini
// metne dökmenin toplam süresinin sabit %10'u kabul ederiz.
const DIARIZE_SHARE = 0.1;

// Kalan süre tahmini (saniye). Birim = Whisper parçası.
// doneUnits: biten parça, totalUnits: toplam parça, elapsedSec: metne dökme
// başladığından beri geçen süre.
// - Parça başına ortalama süre = elapsedSec / doneUnits.
// - Tahmin = kalan parçaların süresi + tüm metne dökmenin %10'u (konuşmacı ayrımı).
// - 2'den az parça bittiyse tahmin güvenilmez (ilk parça modeli ısıtır): null.
// - Bozuk girdide null; sonuç asla eksi olmaz.
export function etaSeconds(doneUnits, totalUnits, elapsedSec) {
  if (![doneUnits, totalUnits, elapsedSec].every(isFiniteNumber)) return null;
  if (doneUnits < 2 || totalUnits <= 0 || elapsedSec < 0) return null;
  const perUnit = elapsedSec / doneUnits;
  const remaining = Math.max(0, totalUnits - doneUnits) * perUnit;
  return remaining + DIARIZE_SHARE * perUnit * Math.max(totalUnits, doneUnits);
}

// Konuşmacı ayrımı başlarken kalan süre tahmini: metne dökmenin sürdüğü
// sürenin %10'u (etaSeconds'taki payla aynı). Bozuk girdide null.
export function diarizeStartEstimate(transcribeSec) {
  if (!isFiniteNumber(transcribeSec) || transcribeSec < 0) return null;
  return DIARIZE_SHARE * transcribeSec;
}

// Konuşmacı ayrımı (ses izi çıkarma + kümeleme) sırasında kalan süre (saniye).
// Birim = ses izi çıkarılan konuşma parçası.
// doneParts: biten parça, totalParts: toplam parça, elapsedSec: konuşmacı
// ayrımı başladığından beri geçen süre, startEstimateSec: başlarken yapılan
// tahmin (diarizeStartEstimate; yoksa null).
// - Tüm parçalar bittiyse null: sırada kümeleme var ve onun süresini
//   ölçemiyoruz (adım adım ilerleme bilgisi yok); arayüz tahmini gizler.
// - En az 2 parça bittiyse: kalan parça × parça başına ortalama süre.
// - Daha azı bittiyse ölçüm güvenilmez: başlangıç tahmininden geçen süre
//   düşülür (yoksa null).
// - Bozuk girdide null; sonuç asla eksi olmaz.
export function diarizeEtaSeconds(doneParts, totalParts, elapsedSec, startEstimateSec = null) {
  if (![doneParts, totalParts, elapsedSec].every(isFiniteNumber)) return null;
  if (totalParts <= 0 || elapsedSec < 0) return null;
  if (doneParts >= totalParts) return null;
  if (doneParts >= 2) return (totalParts - doneParts) * (elapsedSec / doneParts);
  if (!isFiniteNumber(startEstimateSec)) return null;
  return Math.max(0, startEstimateSec - elapsedSec);
}

// --- İndirme ilerlemesi ve iş parçacığı sayısı ------------------------------

// Birden çok dosyanın indirme ilerlemesini tek bir 0..1 değerde birleştiren
// bir "izleyici" fonksiyon döndürür. Kütüphane (4.3.2, utils/hub.js) her dosya
// için { status:'progress', name, file, loaded, total } olayı gönderir; izleyici
// tüm dosyaların toplam indirilen / toplam boyutunu hesaplar.
// Yeni bir dosya indirilmeye başlayınca toplam boyut büyür ve oran düşebilir;
// çubuk geri gitmesin diye bu izleyicinin şimdiye kadar verdiği en yüksek
// değeri döndürürüz. Yeni bir indirme aşaması (ör. işlemci modeli) için yeni
// bir izleyici oluşturulur; o 0'dan başlar.
// İlerleme olayı değilse (ya da boyut bilinmiyorsa) null döner.
export function makeDownloadProgress() {
  const files = new Map(); // "model/dosya" → { loaded, total }
  let shown = 0; // verilen en yüksek ilerleme
  return (info) => {
    if (info?.status !== "progress" || !info.total) return null;
    files.set(`${info.name}/${info.file}`, { loaded: info.loaded, total: info.total });
    let loaded = 0;
    let total = 0;
    for (const f of files.values()) {
      loaded += f.loaded;
      total += f.total;
    }
    shown = Math.max(shown, Math.min(1, loaded / total));
    return shown;
  };
}

// İşlemcide (wasm) kaç iş parçacığı (çekirdek) kullanılsın?
// isolated: sayfa "cross-origin isolated" mı (değilse paylaşılan bellek yok → 1),
// cores: navigator.hardwareConcurrency (bilinmiyorsa 4 varsayılır),
// mobile: telefon/tablet mi. Masaüstünde en fazla 8, telefonda en fazla 4
// (telefonda çok çekirdek ısınmaya ve belleğin dolmasına yol açar).
export function wasmThreadCount({ isolated, cores, mobile }) {
  if (!isolated) return 1;
  const available = Number.isInteger(cores) && cores > 0 ? cores : 4;
  return Math.min(available, mobile ? 4 : 8);
}

// ASR hattının index'inci parçası (0'dan) için ara metinde tutulacak alan.
// Hat (4.3.2) parçaları countAsrChunks'taki kuralla keser: parça chunkSec
// uzunluğunda, iki yanda strideSec örtüşme (ilk parçada sol, son parçada sağ
// örtüşme yok). Aynı sözü iki kez yazmamak için her parçadan sadece
// örtüşmeyen ortayı tutarız; böylece ardışık parçaların alanları bitişik olur.
// Dönüş (saniye):
//   keepFrom, keepTo: parçanın KENDİ başına göre tutulacak aralık [keepFrom, keepTo)
//                     (son parçada keepTo = Infinity: sonuna kadar)
//   upTo:             bu parçayla metnin ulaştığı yer, Whisper'a verilen sese göre
export function asrChunkSpan(index, totalSamples, sampleRate, chunkSec = 30, strideSec = 5) {
  const window = sampleRate * chunkSec;
  const stride = sampleRate * strideSec;
  const jump = window - 2 * stride;
  const offset = index * jump; // parçanın başladığı örnek
  const isFirst = index === 0;
  const isLast = offset + window >= totalSamples;
  const keepFrom = isFirst ? 0 : strideSec;
  const keepTo = isLast ? Infinity : chunkSec - strideSec;
  const totalSec = totalSamples / sampleRate;
  const upTo = isLast ? totalSec : Math.min(totalSec, (offset + window - stride) / sampleRate);
  return { keepFrom, keepTo, upTo };
}

// Bir parçanın çıktı parçacıklarından (token) ara metne girecekleri seçer.
// ids: parçacık numaraları, times: her parçacığın parça içindeki zamanı (sn),
// isText(id): parçacık gerçek metin mi (özel/zaman parçacığı değil mi).
// Zamanı [keepFrom, keepTo) içinde olan metin parçacıkları tutulur;
// zamanı olmayan parçacık atılır. Dönüş: tutulan ids (sırası korunur).
export function keepChunkTokens(ids, times, { keepFrom, keepTo, isText }) {
  if (!Array.isArray(ids) || !Array.isArray(times)) return [];
  const kept = [];
  for (let i = 0; i < ids.length; i++) {
    const t = times[i];
    if (!isFiniteNumber(t) || t < keepFrom || t >= keepTo) continue;
    if (!isText(Number(ids[i]))) continue;
    kept.push(ids[i]);
  }
  return kept;
}
