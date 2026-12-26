// Ses dalgası: dalganın çizilmesi için gereken hesaplar.
// Bu dosya hem Node'da (testler) hem tarayıcıda çalışır; ekrana bir şey çizmez.
// Çizim app.js'te yapılır (drawWave).

// Bir dalgada en fazla kaç sütun saklanır? Ekran genişliğinden biraz fazlası
// yeter: 3 saatlik kayıt da 1 dakikalık kayıt da bu kadar sütuna iner.
export const WAVE_COLUMNS = 1600;

// Sesi `columns` sütuna böler; her sütunun en düşük ve en yüksek değerini bulur.
// Neden ortalama değil? Dalga hem yukarı hem aşağı gider, ortalaması hep 0'a
// yakın çıkar. En düşük + en yüksek, sesin o anki yüksekliğini gösterir.
// Değerler en yüksek sese göre büyütülür (kısık kayıt da görünsün) ve
// -100…100 arası tam sayı olarak saklanır (az yer kaplasın).
// Dönüş: { min: Int8Array, max: Int8Array, duration (saniye) } ya da null.
export function computeWave(audio, sampleRate, columns = WAVE_COLUMNS) {
  const total = audio?.length ?? 0;
  if (total === 0 || !(sampleRate > 0)) return null;
  const n = Math.max(1, Math.min(columns, total));
  const lows = new Float32Array(n);
  const highs = new Float32Array(n);
  let peak = 0;
  for (let c = 0; c < n; c++) {
    const from = Math.floor((c * total) / n);
    const to = Math.max(from + 1, Math.floor(((c + 1) * total) / n));
    let lo = Infinity;
    let hi = -Infinity;
    for (let i = from; i < to; i++) {
      const v = audio[i];
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    lows[c] = lo;
    highs[c] = hi;
    peak = Math.max(peak, Math.abs(lo), Math.abs(hi));
  }
  // Tamamen sessiz kayıtta 0'a bölmeyelim; dalga düz çizgi olur.
  const scale = peak > 0 ? 100 / peak : 0;
  return {
    min: Int8Array.from(lows, (v) => Math.round(v * scale)),
    max: Int8Array.from(highs, (v) => Math.round(v * scale)),
    duration: total / sampleRate,
  };
}

// Her sütunda kim konuşuyor? Dönüş: `columns` uzunluğunda dizi; konuşmacı
// numarası ya da null (kimse konuşmuyor). segments başlangıca göre sıralıdır.
export function columnSpeakers(segments, columns, duration) {
  const out = new Array(columns).fill(null);
  if (!Array.isArray(segments) || !(duration > 0)) return out;
  for (const seg of segments) {
    // Sütunun ORTASI konuşmanın içindeyse o kişinin sayılır.
    const from = Math.max(0, Math.ceil((seg.start / duration) * columns - 0.5));
    const to = Math.min(columns - 1, Math.floor((seg.end / duration) * columns - 0.5));
    for (let c = from; c <= to; c++) out[c] = seg.speaker;
  }
  return out;
}

// Kim toplam kaç saniye konuştu? Dönüş: [{ speaker, seconds }], numaraya göre sıralı.
export function speakerTotals(segments) {
  const totals = new Map();
  for (const seg of segments ?? []) {
    const length = Math.max(0, seg.end - seg.start) || 0;
    totals.set(seg.speaker, (totals.get(seg.speaker) ?? 0) + length);
  }
  return [...totals]
    .sort((a, b) => a[0] - b[0])
    .map(([speaker, seconds]) => ({ speaker, seconds }));
}

// Dalganın altındaki zaman yazıları: 0'dan başlar, göze düzgün gelen aralıklarla
// (5 sn, 10 sn, 1 dk…) gider ve en fazla `maxTicks` tane olur.
const STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200];
export function tickTimes(duration, maxTicks) {
  if (!(duration > 0) || !(maxTicks >= 1)) return [];
  const step = STEPS.find((s) => Math.floor(duration / s) + 1 <= maxTicks) ?? STEPS.at(-1);
  const out = [];
  for (let t = 0; t <= duration && out.length < maxTicks; t += step) out.push(t);
  return out;
}

// `time` anında hangi satır (segment) söyleniyor? Yoksa -1.
export function segmentAt(segments, time) {
  if (!Array.isArray(segments) || !Number.isFinite(time)) return -1;
  for (let i = segments.length - 1; i >= 0; i--) {
    if (segments[i].start <= time) return time < segments[i].end ? i : -1;
  }
  return -1;
}
