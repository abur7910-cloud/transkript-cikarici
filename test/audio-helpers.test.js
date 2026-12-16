// lib/audio-helpers.js için testler: ses pencereleri, parça kırpma ve
// Whisper çıktısını kelime listesine çevirme.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  makeWindows,
  cropMiddle,
  chunksToWords,
  countAsrChunks,
  speechRegions,
  buildCompacted,
  toOriginalTime,
  mapWordTimes,
  planAsrInput,
  etaSeconds,
  diarizeEtaSeconds,
  diarizeStartEstimate,
  makeDownloadProgress,
  wasmThreadCount,
  asrChunkSpan,
  keepChunkTokens,
} from "../lib/audio-helpers.js";

test("makeWindows: 25 sn ses -> 10+10+5 sn örtüşmesiz pencere (örnek cinsinden)", () => {
  assert.deepEqual(makeWindows(25 * 16000, 16000), [
    { start: 0, end: 160000 },
    { start: 160000, end: 320000 },
    { start: 320000, end: 400000 },
  ]);
});

test("makeWindows: tam katsa son pencere boş kalmaz", () => {
  assert.deepEqual(makeWindows(20 * 16000, 16000), [
    { start: 0, end: 160000 },
    { start: 160000, end: 320000 },
  ]);
});

test("makeWindows: pencereden kısa ses tek pencere; boş ses -> []", () => {
  assert.deepEqual(makeWindows(8000, 16000), [{ start: 0, end: 8000 }]);
  assert.deepEqual(makeWindows(0, 16000), []);
});

test("makeWindows: windowSec değiştirilebilir", () => {
  assert.deepEqual(makeWindows(5, 1, 2), [
    { start: 0, end: 2 },
    { start: 2, end: 4 },
    { start: 4, end: 5 },
  ]);
});

test("cropMiddle: 3 sn'den kısa parça olduğu gibi kalır", () => {
  assert.deepEqual(cropMiddle(1, 3), { start: 1, end: 3 });
  assert.deepEqual(cropMiddle(1, 4), { start: 1, end: 4 });
});

test("cropMiddle: uzun parçanın ortadaki 3 sn'si alınır", () => {
  assert.deepEqual(cropMiddle(10, 20), { start: 13.5, end: 16.5 });
});

test("cropMiddle: maxSec değiştirilebilir", () => {
  assert.deepEqual(cropMiddle(0, 10, 2), { start: 4, end: 6 });
});

test("chunksToWords: timestamp dizisini start/end'e çevirir", () => {
  const chunks = [
    { text: " Merhaba", timestamp: [0, 0.5] },
    { text: " dünya", timestamp: [0.5, 1.2] },
  ];
  assert.deepEqual(chunksToWords(chunks), [
    { text: "Merhaba", start: 0, end: 0.5 },
    { text: "dünya", start: 0.5, end: 1.2 },
  ]);
});

test("chunksToWords: null bitiş korunur (align.js düzeltir), boş metin atılır", () => {
  const chunks = [
    { text: " selam", timestamp: [2, null] },
    { text: "   ", timestamp: [3, 4] },
    { text: "", timestamp: [4, 5] },
  ];
  assert.deepEqual(chunksToWords(chunks), [{ text: "selam", start: 2, end: null }]);
});

test("chunksToWords: eksik/bozuk girdilerde çökmez", () => {
  assert.deepEqual(chunksToWords(undefined), []);
  assert.deepEqual(chunksToWords(null), []);
  assert.deepEqual(chunksToWords([{ text: "a" }, null, { timestamp: [0, 1] }]), [
    { text: "a", start: null, end: null },
  ]);
});

// Transformers.js 4.3.2 ASR hattının (_call_whisper) ses bölme döngüsünün
// birebir kopyası: sayımımızı buna karşı doğrularız.
function pipelineChunkCount(length, sr, chunkSec, strideSec) {
  const window = sr * chunkSec;
  const jump = window - 2 * (sr * strideSec);
  let offset = 0;
  let count = 0;
  while (true) {
    count++;
    if (offset + window >= length) break;
    offset += jump;
  }
  return count;
}

test("countAsrChunks: kısa ses ve tam 30 sn tek parça, 1 örnek fazlası iki parça", () => {
  assert.equal(countAsrChunks(0, 16000, 30, 5), 1);
  assert.equal(countAsrChunks(10 * 16000, 16000, 30, 5), 1);
  assert.equal(countAsrChunks(30 * 16000, 16000, 30, 5), 1);
  assert.equal(countAsrChunks(30 * 16000 + 1, 16000, 30, 5), 2);
});

test("countAsrChunks: 30 sn pencere 20 sn ilerler (5 sn örtüşme iki yanda)", () => {
  assert.equal(countAsrChunks(50 * 16000, 16000, 30, 5), 2);
  assert.equal(countAsrChunks(50 * 16000 + 1, 16000, 30, 5), 3);
  assert.equal(countAsrChunks(3600 * 16000, 16000, 30, 5), 180); // 60 dk
});

test("countAsrChunks: kütüphanenin döngüsüyle her uzunlukta aynı sayı", () => {
  for (let sec = 0; sec <= 400; sec += 0.37) {
    const len = Math.round(sec * 16000);
    assert.equal(countAsrChunks(len, 16000, 30, 5), pipelineChunkCount(len, 16000, 30, 5), `uzunluk ${len}`);
  }
});

// --- Sessizliği atlama: konuşma bölgeleri ve birleştirilmiş ses -------------

// Kayan nokta karşılaştırması için: iki sayı neredeyse eşit mi?
function near(actual, expected, msg) {
  assert.ok(Math.abs(actual - expected) < 1e-9, `${msg ?? ""} beklenen ${expected}, gelen ${actual}`);
}

test("speechRegions: boş girdi -> []", () => {
  assert.deepEqual(speechRegions([], { totalSec: 10 }), []);
  assert.deepEqual(speechRegions(undefined, { totalSec: 10 }), []);
});

test("speechRegions: tek parça iki yandan 0,3 sn pay alır", () => {
  const r = speechRegions([{ start: 2, end: 4 }], { totalSec: 10 });
  assert.equal(r.length, 1);
  near(r[0].start, 1.7);
  near(r[0].end, 4.3);
});

test("speechRegions: pay [0, toplam] içinde kırpılır", () => {
  assert.deepEqual(speechRegions([{ start: 0.1, end: 9.9 }], { totalSec: 10 }), [
    { start: 0, end: 10 },
  ]);
});

test("speechRegions: örtüşen ve uç uca parçalar birleşir, sırasız girdi sıralanır", () => {
  const parts = [
    { start: 5, end: 6 },
    { start: 1, end: 3 },
    { start: 2, end: 4 }, // 1–3 ile örtüşür
    { start: 6, end: 7 }, // 5–6 ile uç uca
  ];
  const r = speechRegions(parts, { totalSec: 20, padSec: 0 });
  assert.deepEqual(r, [
    { start: 1, end: 4 },
    { start: 5, end: 7 },
  ]);
});

test("speechRegions: 1 sn'den kısa boşluk birleşir, 1 sn ve üstü ayrı kalır", () => {
  const merged = speechRegions(
    [
      { start: 1, end: 2 },
      { start: 2.9, end: 4 },
    ],
    { totalSec: 20, padSec: 0 },
  );
  assert.deepEqual(merged, [{ start: 1, end: 4 }]);
  const apart = speechRegions(
    [
      { start: 1, end: 2 },
      { start: 3, end: 4 },
    ],
    { totalSec: 20, padSec: 0 },
  );
  assert.deepEqual(apart, [
    { start: 1, end: 2 },
    { start: 3, end: 4 },
  ]);
});

test("speechRegions: paylı bölgeler örtüşürse yine birleşir (küçük mergeGapSec)", () => {
  const r = speechRegions(
    [
      { start: 1, end: 2 },
      { start: 2.4, end: 3 },
    ],
    { totalSec: 20, padSec: 0.3, mergeGapSec: 0.1 },
  );
  assert.equal(r.length, 1);
  near(r[0].start, 0.7);
  near(r[0].end, 3.3);
});

test("speechRegions: bozuk/boş parçalar ve tamamen ses dışı parçalar atılır", () => {
  const r = speechRegions(
    [
      { start: 3, end: 3 },
      { start: 5, end: 4 },
      { start: null, end: 2 },
      { start: 12, end: 13 }, // ses 10 sn: tamamen dışarıda
      { start: 1, end: 2 },
    ],
    { totalSec: 10, padSec: 0 },
  );
  assert.deepEqual(r, [{ start: 1, end: 2 }]);
});

test("buildCompacted: bölgeleri arka arkaya dizer (örnek ve saniye cinsinden)", () => {
  const { totalSamples, map } = buildCompacted(
    [
      { start: 1, end: 2 },
      { start: 5, end: 7.5 },
    ],
    10,
  );
  assert.equal(totalSamples, 35);
  assert.deepEqual(map, [
    { srcStart: 10, srcEnd: 20, dstStart: 0, origStart: 1, compStart: 0, compEnd: 1 },
    { srcStart: 50, srcEnd: 75, dstStart: 10, origStart: 5, compStart: 1, compEnd: 3.5 },
  ]);
});

test("buildCompacted: boş bölge listesi -> 0 örnek", () => {
  assert.deepEqual(buildCompacted([], 16000), { totalSamples: 0, map: [] });
});

test("toOriginalTime: bölge içi, bölge sınırı ve uç değerler", () => {
  const { map } = buildCompacted(
    [
      { start: 1, end: 2 },
      { start: 5, end: 7.5 },
    ],
    16000,
  );
  near(toOriginalTime(0, map), 1);
  near(toOriginalTime(0.5, map), 1.5);
  near(toOriginalTime(1, map), 5); // ek yeri: ikinci bölgenin başı
  near(toOriginalTime(2, map), 6);
  near(toOriginalTime(3.5, map), 7.5); // son bölgenin sonu
  near(toOriginalTime(4, map), 7.5); // sesin sonunu aşan zaman kırpılır
  near(toOriginalTime(-1, map), 1); // negatif zaman ilk bölgenin başına
  assert.equal(toOriginalTime(null, map), null);
  assert.equal(toOriginalTime(2, []), 2); // harita yoksa olduğu gibi
});

test("toOriginalTime: bölge sınırlarında gidiş-dönüş (orijinal -> birleşik -> orijinal)", () => {
  const regions = [
    { start: 0.7, end: 3.3 },
    { start: 10, end: 12.25 },
    { start: 20.5, end: 30 },
  ];
  const { map } = buildCompacted(regions, 16000);
  for (const m of map) {
    const len = (m.srcEnd - m.srcStart) / 16000;
    for (const off of [0, len / 3, len - 1e-6]) {
      near(toOriginalTime(m.compStart + off, map), m.origStart + off, `bölge ${m.origStart}+${off}`);
    }
  }
});

test("mapWordTimes: ek yerini aşan kelime ilk bölgenin sonunda biter, null korunur", () => {
  const { map } = buildCompacted(
    [
      { start: 1, end: 2 },
      { start: 5, end: 7.5 },
    ],
    16000,
  );
  const words = [
    { text: "a", start: 0.2, end: 0.6 },
    { text: "b", start: 0.9, end: 1.2 }, // ek yerini aşar: bitiş 1. bölgenin sonuna (2) kırpılır
    { text: "c", start: 1.5, end: 1.4 }, // bozuk: bitiş başlangıçtan önce
    { text: "d", start: 2, end: null },
  ];
  const out = mapWordTimes(words, map);
  near(out[0].start, 1.2);
  near(out[0].end, 1.6);
  near(out[1].start, 1.9);
  near(out[1].end, 2); // atılan sessizliği (2–5 sn) kapsamaz
  assert.ok(out[2].end >= out[2].start);
  near(out[3].start, 6);
  assert.equal(out[3].end, null);
  assert.equal(out[0].text, "a");
  for (const w of out) if (w.end !== null) assert.ok(w.end >= w.start);
});

test("planAsrInput: hiç konuşma bölgesi yok -> 'none' (Whisper çalışmaz)", () => {
  assert.equal(planAsrInput([], 100), "none");
  assert.equal(planAsrInput(null, 100), "none");
});

test("planAsrInput: toplam konuşma 1 sn'den az -> 'none'", () => {
  assert.equal(planAsrInput([{ start: 1, end: 1.5 }, { start: 3, end: 3.4 }], 100), "none");
  // Tam 1 sn artık yeterli
  assert.equal(planAsrInput([{ start: 10, end: 11 }], 100), "compact");
});

test("planAsrInput: bölgeler sesin %95'i veya fazlası -> 'full' (tüm ses)", () => {
  assert.equal(planAsrInput([{ start: 0, end: 95 }], 100), "full");
  assert.equal(planAsrInput([{ start: 0, end: 100 }], 100), "full");
  assert.equal(planAsrInput([{ start: 0, end: 50 }, { start: 52, end: 97 }], 100), "full");
});

test("planAsrInput: kısmi konuşma -> 'compact' (sessizlik atılır)", () => {
  assert.equal(planAsrInput([{ start: 0, end: 94 }], 100), "compact");
  assert.equal(planAsrInput([{ start: 5, end: 20 }, { start: 40, end: 60 }], 100), "compact");
});

test("planAsrInput: kısa kayıtta %95 kuralı 1 sn kuralından sonra gelir", () => {
  // 0,8 sn'lik kaydın tamamı konuşma: yine de 1 sn'den az -> 'none'
  assert.equal(planAsrInput([{ start: 0, end: 0.8 }], 0.8), "none");
});

test("mapWordTimes: tam ek yerinde (compEnd) biten kelime kendi bölgesinin sonunda biter", () => {
  const { map } = buildCompacted(
    [
      { start: 1, end: 2 },
      { start: 100, end: 102 },
    ],
    16000,
  );
  const [w] = mapWordTimes([{ text: "son", start: 0.7, end: 1 }], map);
  near(w.start, 1.7);
  near(w.end, 2); // sonraki bölgenin başı (100) değil
  // Bir sonraki bölgede başlayan kelime etkilenmez
  const [v] = mapWordTimes([{ text: "ilk", start: 1, end: 1.5 }], map);
  near(v.start, 100);
  near(v.end, 100.5);
});

// --- Kalan süre ve ara sonuç yardımcıları -----------------------------------

test("etaSeconds: 2'den az biten parça varken tahmin yok (null)", () => {
  assert.equal(etaSeconds(0, 10, 0), null);
  assert.equal(etaSeconds(1, 10, 30), null);
});

test("etaSeconds: kalan Whisper parçaları + toplam Whisper süresinin %10'u", () => {
  // Parça başına 10 sn; kalan 8 parça = 80 sn; konuşmacı ayrımı payı 100*0.1 = 10 sn.
  assert.equal(etaSeconds(2, 10, 20), 90);
});

test("etaSeconds: tüm parçalar bitince sadece konuşmacı ayrımı payı kalır", () => {
  assert.equal(etaSeconds(10, 10, 100), 10);
});

test("etaSeconds: asla eksi değil (biten > toplam olsa bile)", () => {
  // Parça başına 10 sn; kalan parça 0 (eksi değil); pay 0.1 * 10 * 12 = 12 sn.
  assert.equal(etaSeconds(12, 10, 120), 12);
});

test("etaSeconds: tam değerler (kesirli)", () => {
  // Parça başına 15 sn; kalan 4 parça = 60 sn; pay 0.1 * 15 * 7 = 10,5 sn.
  assert.equal(etaSeconds(3, 7, 45), 70.5);
  // Hiç süre geçmemişse tahmin 0.
  assert.equal(etaSeconds(2, 5, 0), 0);
});

test("etaSeconds: bozuk girdilerde null", () => {
  assert.equal(etaSeconds(3, 0, 30), null);
  assert.equal(etaSeconds(3, 10, NaN), null);
  assert.equal(etaSeconds(3, 10, -5), null);
  assert.equal(etaSeconds(NaN, 10, 30), null);
});

test("asrChunkSpan: 50 sn ses iki parça; parçalar örtüşmesiz alanlarda bitişik", () => {
  const sr = 16000;
  const total = 50 * sr;
  assert.deepEqual(asrChunkSpan(0, total, sr, 30, 5), { keepFrom: 0, keepTo: 25, upTo: 25 });
  assert.deepEqual(asrChunkSpan(1, total, sr, 30, 5), { keepFrom: 5, keepTo: Infinity, upTo: 50 });
});

test("asrChunkSpan: üç parçalı seste ortadaki parça iki yandan 5 sn kırpılır", () => {
  const sr = 16000;
  const total = 70 * sr; // countAsrChunks = 3
  assert.equal(countAsrChunks(total, sr, 30, 5), 3);
  assert.deepEqual(asrChunkSpan(1, total, sr, 30, 5), { keepFrom: 5, keepTo: 25, upTo: 45 });
  assert.deepEqual(asrChunkSpan(2, total, sr, 30, 5), { keepFrom: 5, keepTo: Infinity, upTo: 70 });
});

test("asrChunkSpan: tek parçalık kısa ses tamamen tutulur", () => {
  assert.deepEqual(asrChunkSpan(0, 10 * 16000, 16000, 30, 5), {
    keepFrom: 0,
    keepTo: Infinity,
    upTo: 10,
  });
});

test("asrChunkSpan: sayım şaşar da sonraki parça sorulursa upTo sesin sonunu geçmez", () => {
  const span = asrChunkSpan(5, 50 * 16000, 16000, 30, 5);
  assert.equal(span.upTo, 50);
});

test("keepChunkTokens: metin olmayan ve örtüşme alanındaki parçalar atılır", () => {
  const ids = [1n, 2n, 3n, 4n, 5n, 6n];
  const times = [0, 2, 6, 20, 26, 27];
  const isText = (id) => id !== 1 && id !== 6; // 1 ve 6 özel parça olsun
  assert.deepEqual(keepChunkTokens(ids, times, { keepFrom: 5, keepTo: 25, isText }), [3n, 4n]);
});

test("keepChunkTokens: zamanı olmayan ya da boyları farklı girdide çökmez", () => {
  assert.deepEqual(keepChunkTokens([7n, 8n], [1], { keepFrom: 0, keepTo: Infinity, isText: () => true }), [7n]);
  assert.deepEqual(keepChunkTokens(null, null, { keepFrom: 0, keepTo: 1, isText: () => true }), []);
});

// ---------- Konuşmacı ayrımı sırasında kalan süre ----------

test("diarizeStartEstimate: metne dökme süresinin %10'u", () => {
  assert.equal(diarizeStartEstimate(100), 10);
  assert.equal(diarizeStartEstimate(0), 0);
  assert.equal(diarizeStartEstimate(NaN), null);
  assert.equal(diarizeStartEstimate(-1), null);
  assert.equal(diarizeStartEstimate(null), null);
});

test("diarizeEtaSeconds: 2 parça bittikten sonra parça başına ortalamadan", () => {
  // Parça başına 0,5 sn; kalan 8 parça = 4 sn.
  assert.equal(diarizeEtaSeconds(2, 10, 1, 30), 4);
  // Son parçadan bir önce: kalan 1 parça × 0,5 sn
  assert.equal(diarizeEtaSeconds(9, 10, 4.5, 30), 0.5);
});

test("diarizeEtaSeconds: tüm parçalar bitince (kümeleme sürerken) tahmin yok (null)", () => {
  assert.equal(diarizeEtaSeconds(10, 10, 5, 30), null);
  // Biten > toplam olsa da null (eksi tahmin yok)
  assert.equal(diarizeEtaSeconds(12, 10, 6, 30), null);
  assert.equal(diarizeEtaSeconds(1, 1, 0.2, 30), null);
});

test("diarizeEtaSeconds: 2'den az parça bittiyse başlangıç tahmininden geçen süre düşülür", () => {
  assert.equal(diarizeEtaSeconds(0, 10, 0, 30), 30);
  assert.equal(diarizeEtaSeconds(1, 10, 4, 30), 26);
  // Başlangıç tahmini aşıldıysa eksi değil, 0
  assert.equal(diarizeEtaSeconds(1, 10, 40, 30), 0);
  // Başlangıç tahmini yoksa null
  assert.equal(diarizeEtaSeconds(1, 10, 4, null), null);
  assert.equal(diarizeEtaSeconds(0, 10, 0), null);
});

test("diarizeEtaSeconds: bozuk girdide null", () => {
  assert.equal(diarizeEtaSeconds(NaN, 10, 1, 30), null);
  assert.equal(diarizeEtaSeconds(3, 0, 1, 30), null);
  assert.equal(diarizeEtaSeconds(3, 10, -1, 30), null);
  assert.equal(diarizeEtaSeconds(3, 10, Infinity, 30), null);
});

// ---------- İndirme ilerlemesi ----------

test("makeDownloadProgress: dosyaların toplam indirilen / toplam boyutu", () => {
  const track = makeDownloadProgress();
  assert.equal(track({ status: "progress", name: "m", file: "a", loaded: 50, total: 100 }), 0.5);
  // İkinci dosya: (50 + 100) / (100 + 300)
  assert.equal(track({ status: "progress", name: "m", file: "b", loaded: 100, total: 300 }), 0.5);
  assert.equal(track({ status: "progress", name: "m", file: "b", loaded: 300, total: 300 }), 0.875);
});

test("makeDownloadProgress: yeni dosya oranı düşürse de gösterilen değer geri gitmez", () => {
  const track = makeDownloadProgress();
  assert.equal(track({ status: "progress", name: "m", file: "a", loaded: 90, total: 100 }), 0.9);
  // (90 + 0) / (100 + 900) = 0.09 ama 0.9 gösterilmeye devam eder
  assert.equal(track({ status: "progress", name: "m", file: "b", loaded: 0, total: 900 }), 0.9);
});

test("makeDownloadProgress: ilerleme olmayan olaylarda null, değer 1'i geçmez", () => {
  const track = makeDownloadProgress();
  assert.equal(track({ status: "initiate", name: "m", file: "a" }), null);
  assert.equal(track({ status: "progress", name: "m", file: "a", loaded: 5, total: 0 }), null);
  assert.equal(track({ status: "progress", name: "m", file: "a", loaded: 150, total: 100 }), 1);
});

test("makeDownloadProgress: yeni izleyici (ör. işlemci modeline geçince) 0'dan başlar", () => {
  const first = makeDownloadProgress();
  first({ status: "progress", name: "m", file: "a", loaded: 90, total: 100 });
  const second = makeDownloadProgress();
  assert.equal(second({ status: "progress", name: "cpu", file: "a", loaded: 10, total: 100 }), 0.1);
});

// ---------- İşlemci iş parçacığı sayısı ----------

test("wasmThreadCount: yalıtım yoksa 1", () => {
  assert.equal(wasmThreadCount({ isolated: false, cores: 16, mobile: false }), 1);
});

test("wasmThreadCount: masaüstünde en fazla 8", () => {
  assert.equal(wasmThreadCount({ isolated: true, cores: 16, mobile: false }), 8);
  assert.equal(wasmThreadCount({ isolated: true, cores: 6, mobile: false }), 6);
});

test("wasmThreadCount: telefonda en fazla 4", () => {
  assert.equal(wasmThreadCount({ isolated: true, cores: 8, mobile: true }), 4);
  assert.equal(wasmThreadCount({ isolated: true, cores: 2, mobile: true }), 2);
});

test("wasmThreadCount: çekirdek sayısı bilinmiyorsa 4 varsayılır", () => {
  assert.equal(wasmThreadCount({ isolated: true, cores: undefined, mobile: false }), 4);
  assert.equal(wasmThreadCount({ isolated: true, cores: 0, mobile: true }), 4);
});
