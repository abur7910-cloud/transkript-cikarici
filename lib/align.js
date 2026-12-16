// Kelime–konuşmacı eşleme: Whisper'ın kelime zaman damgalarını,
// konuşmacı ayrımından gelen turn'lerle birleştirip Segment listesi üretir.
// Bu dosya hem Node'da (testler) hem tarayıcıda çalışır.
//
// words = [{ text, start, end }]       (saniye)
// turns = [{ speaker, start, end }]    (saniye)
// Segment = { speaker, start, end, text, words }
//   (`words` iç kullanım içindir: paragraf bölmek için kelime zamanlarını taşır;
//    biçimleme ve arayüz bu alanı yok sayar)

// Aynı konuşmacı bile olsa bu kadar saniyeden uzun sessizlikte yeni segment açılır.
const MAX_GAP = 2;

// Bir sayının kullanılabilir (null/NaN/Infinity değil) olup olmadığına bakar.
function isValid(x) {
  return typeof x === "number" && Number.isFinite(x);
}

// Bozuk zaman damgalarını düzeltir:
// - start geçersizse önceki kelimenin bitişi (yoksa 0) kullanılır; bitiş bu
//   başlangıçtan önceyse başlangıca çekilir (kelime geriye gitmesin).
// - end geçersizse start kullanılır.
function cleanWords(words) {
  const out = [];
  let prevEnd = 0;
  for (const w of words) {
    let start = isValid(w.start) ? w.start : null;
    let end = isValid(w.end) ? w.end : null;
    if (start === null) {
      start = prevEnd;
      if (end !== null) end = Math.max(end, start);
    }
    if (end === null) end = start;
    out.push({ text: w.text, start, end });
    prevEnd = end;
  }
  return out;
}

// İki aralığın örtüşme süresi (örtüşme yoksa 0).
function overlap(aStart, aEnd, bStart, bEnd) {
  return Math.max(0, Math.min(aEnd, bEnd) - Math.max(aStart, bStart));
}

// Kelimeye en uygun konuşmacıyı seçer:
// 1) orta noktayı içeren turn'ler arasından kelimeyle en çok örtüşen,
// 2) hiçbiri içermiyorsa orta noktaya zamanca en yakın turn.
function pickSpeaker(word, turns) {
  const mid = (word.start + word.end) / 2;
  let best = null;
  let bestOverlap = -1;
  for (const t of turns) {
    if (t.start <= mid && mid <= t.end) {
      const ov = overlap(word.start, word.end, t.start, t.end);
      if (ov > bestOverlap) {
        best = t;
        bestOverlap = ov;
      }
    }
  }
  if (best) return best.speaker;

  let bestDist = Infinity;
  for (const t of turns) {
    const dist = mid < t.start ? t.start - mid : mid - t.end;
    if (dist < bestDist) {
      best = t;
      bestDist = dist;
    }
  }
  return best.speaker;
}

// Metni tek boşluklu ve kenarları kırpılmış hale getirir.
function tidy(text) {
  return text.replace(/\s+/g, " ").trim();
}

// Zamanları kullanılabilir turn'ler (başı ya da sonu null/NaN/Infinity olanlar
// atlanır; aksi hâlde en yakın turn aranırken hiçbiri seçilemez ve çöker).
function validTurns(turns) {
  if (!Array.isArray(turns)) return [];
  return turns.filter((t) => t && isValid(t.start) && isValid(t.end));
}

export function assignSpeakers(words, turns) {
  if (!words || words.length === 0) return [];
  const usable = validTurns(turns);

  const segments = [];
  let current = null; // üzerinde çalıştığımız segment

  const flush = () => {
    if (current) {
      current.text = tidy(current.words.map((w) => w.text).join(" "));
      segments.push(current);
    }
  };

  for (const w of cleanWords(words)) {
    // (Kullanılabilir) turn yoksa herkes konuşmacı 0
    const speaker = usable.length > 0 ? pickSpeaker(w, usable) : 0;
    const startsNew =
      !current || current.speaker !== speaker || w.start - current.end > MAX_GAP;
    if (startsNew) {
      flush();
      current = { speaker, start: w.start, end: w.end, text: "", words: [] };
    }
    current.end = w.end;
    current.words.push(w);
  }
  flush();
  return segments;
}

// Konuşmacı numaralarını metindeki ilk görünme sırasına göre yeniden verir:
// metinde ilk konuşan 0 (arayüzde "Kişi 1"), sonraki yeni kişi 1 ("Kişi 2")...
// Girdiyi değiştirmez; yeni Segment nesneleri döndürür.
export function renumberSpeakers(segments) {
  const map = new Map(); // eski numara → yeni numara
  return segments.map((s) => {
    if (!map.has(s.speaker)) map.set(s.speaker, map.size);
    return { ...s, speaker: map.get(s.speaker) };
  });
}

// --- Paragraf bölme ---------------------------------------------------------

// Cümle sonu işaretlerinden sonra gelebilen kapanış tırnak/parantezleri:
// `."`  `.)`  `!»`  `?”` gibi yazımlar da cümle sonu sayılır.
const SENTENCE_END_RE = /[.?!…]["'”’»›)\]}]*$/;

// Kelime cümle sonuyla (. ? ! …) bitiyor mu? Sondaki boşluk ve kapanışlar yok sayılır.
function endsSentence(text) {
  return SENTENCE_END_RE.test(text.trimEnd());
}

// Bir kelime grubundan segment üretir; başlangıç/bitiş/metin kendi kelimelerinden gelir.
function makeParagraph(speaker, words) {
  return {
    speaker,
    start: words[0].start,
    end: words[words.length - 1].end,
    text: tidy(words.map((w) => w.text).join(" ")),
    words,
  };
}

// Uzun segmentleri paragraflara böler (yerel aracın core.py'deki split_paragraphs'ı ile aynı kural).
// Kelimeleri sırayla gezeriz:
// - Paragraf softSec saniyeyi GEÇTİKTEN sonra, cümle sonuyla biten ilk kelimeden sonra yeni paragraf başlar.
// - Cümle sonu çıkmazsa paragraf hardSec saniyeye ulaşınca zorla bölünür.
// `words` listesi olmayan segment olduğu gibi kalır. Girdiyi değiştirmez.
export function splitParagraphs(segments, { softSec = 30, hardSec = 45 } = {}) {
  const out = [];
  for (const seg of segments) {
    if (!seg.words || seg.words.length === 0) {
      out.push({ ...seg });
      continue;
    }
    let para = [];
    for (const w of seg.words) {
      para.push(w);
      const span = w.end - para[0].start; // paragrafın şimdiki süresi
      if ((span > softSec && endsSentence(w.text)) || span >= hardSec) {
        out.push(makeParagraph(seg.speaker, para));
        para = [];
      }
    }
    if (para.length > 0) out.push(makeParagraph(seg.speaker, para)); // artakalanlar son paragraf
  }
  return out;
}
