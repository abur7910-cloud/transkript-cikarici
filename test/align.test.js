// lib/align.js için testler: Whisper kelimelerini konuşmacı turn'lerine eşler.
import { test } from "node:test";
import assert from "node:assert/strict";
import { assignSpeakers, renumberSpeakers, splitParagraphs } from "../lib/align.js";

// Karşılaştırmayı kolaylaştırmak için segmentlerden iç `words` alanını çıkarır.
const plain = (segs) => segs.map(({ words, ...rest }) => rest);

test("iki konuşmacı basit ayrım", () => {
  const words = [
    { text: " Merhaba", start: 0, end: 0.5 },
    { text: " nasılsın", start: 0.5, end: 1 },
    { text: " İyiyim", start: 1.2, end: 1.8 },
  ];
  const turns = [
    { speaker: 0, start: 0, end: 1.1 },
    { speaker: 1, start: 1.1, end: 2 },
  ];
  assert.deepEqual(plain(assignSpeakers(words, turns)), [
    { speaker: 0, start: 0, end: 1, text: "Merhaba nasılsın" },
    { speaker: 1, start: 1.2, end: 1.8, text: "İyiyim" },
  ]);
});

test("boşlukta kalan kelime en yakın turn'e gider", () => {
  const words = [{ text: "selam", start: 5, end: 5.4 }];
  const turns = [
    { speaker: 0, start: 0, end: 1 },
    { speaker: 1, start: 4, end: 4.5 },
  ];
  assert.equal(assignSpeakers(words, turns)[0].speaker, 1);
});

test("turn listesi boşsa herkes konuşmacı 0", () => {
  const words = [
    { text: "a", start: 0, end: 1 },
    { text: "b", start: 1, end: 2 },
  ];
  assert.deepEqual(plain(assignSpeakers(words, [])), [
    { speaker: 0, start: 0, end: 2, text: "a b" },
  ]);
});

test("3 sn sessizlik aynı konuşmacıyı iki segmente böler", () => {
  const words = [
    { text: "bir", start: 0, end: 1 },
    { text: "iki", start: 4, end: 5 },
  ];
  const turns = [{ speaker: 0, start: 0, end: 5 }];
  const segs = assignSpeakers(words, turns);
  assert.equal(segs.length, 2);
  assert.equal(segs[0].text, "bir");
  assert.equal(segs[1].text, "iki");
});

test("boş giriş boş liste döner", () => {
  assert.deepEqual(assignSpeakers([], [{ speaker: 0, start: 0, end: 1 }]), []);
  assert.deepEqual(assignSpeakers([], []), []);
});

test("geçersiz (null/NaN) zaman damgası çökmez", () => {
  const words = [
    { text: "bir", start: 0, end: 1 },
    { text: "iki", start: 1, end: null },
    { text: "üç", start: NaN, end: NaN },
  ];
  const segs = assignSpeakers(words, [{ speaker: 0, start: 0, end: 3 }]);
  assert.equal(segs.length, 1);
  assert.equal(segs[0].text, "bir iki üç");
  assert.ok(Number.isFinite(segs[0].start) && Number.isFinite(segs[0].end));
});

test("renumberSpeakers: ilk konuşan 0 olur, sonrakiler görünme sırasıyla", () => {
  const segs = [
    { speaker: 2, start: 0, end: 1, text: "a" },
    { speaker: 0, start: 1, end: 2, text: "b" },
    { speaker: 2, start: 2, end: 3, text: "c" },
    { speaker: 5, start: 3, end: 4, text: "d" },
  ];
  assert.deepEqual(
    renumberSpeakers(segs).map((s) => s.speaker),
    [0, 1, 0, 2],
  );
});

test("renumberSpeakers: girdiyi değiştirmez, diğer alanları korur", () => {
  const segs = [{ speaker: 1, start: 0, end: 1, text: "a" }];
  const out = renumberSpeakers(segs);
  assert.deepEqual(out, [{ speaker: 0, start: 0, end: 1, text: "a" }]);
  assert.equal(segs[0].speaker, 1);
  assert.notEqual(out[0], segs[0]);
});

test("renumberSpeakers: boş liste -> []", () => {
  assert.deepEqual(renumberSpeakers([]), []);
});

// ---------- splitParagraphs ----------
// 0'dan `total` saniyeye 1 sn'lik kelimeler üretir; bitişi `ends` içindeki kelime nokta ile biter.
function makeWords(total, ends = []) {
  const words = [];
  for (let t = 0; t < total; t++) {
    words.push({ text: `k${t}` + (ends.includes(t + 1) ? "." : ""), start: t, end: t + 1 });
  }
  return words;
}
const oneSegment = (words) => assignSpeakers(words, [{ speaker: 0, start: 0, end: 1000 }]);
const spans = (paras) => paras.map((p) => [p.start, p.end]);

test("assignSpeakers: segmentlere iç words listesi eklenir", () => {
  const segs = oneSegment(makeWords(3));
  assert.deepEqual(segs[0].words.map((w) => w.text), ["k0", "k1", "k2"]);
});

test("paragraf: cümle sonunda böler", () => {
  const segs = oneSegment(makeWords(70, [20, 35, 50, 66]));
  assert.equal(segs.length, 1);
  const paras = splitParagraphs(segs);
  assert.deepEqual(spans(paras), [[0, 35], [35, 66], [66, 70]]);
  assert.ok(paras.every((p) => p.speaker === 0));
  assert.ok(paras[0].text.startsWith("k0 k1 ") && paras[0].text.endsWith("k34."));
});

test("paragraf: tam 30 sn bölmez", () => {
  assert.equal(splitParagraphs(oneSegment(makeWords(40, [30]))).length, 1);
});

test("paragraf: cümle sonu yoksa 45'te zorla böler", () => {
  assert.deepEqual(spans(splitParagraphs(oneSegment(makeWords(70)))), [[0, 45], [45, 70]]);
});

test("paragraf: boş girdi -> []", () => {
  assert.deepEqual(splitParagraphs([]), []);
});

test("paragraf: kısa segment aynen kalır", () => {
  const segs = oneSegment(makeWords(10, [10]));
  assert.deepEqual(plain(splitParagraphs(segs)), plain(segs));
});

test("paragraf: kelime zamanlarını korur ve girdiyi değiştirmez", () => {
  const segs = oneSegment(makeWords(70, [35]));
  const before = structuredClone(segs);
  const paras = splitParagraphs(segs);
  assert.deepEqual(segs, before);
  assert.equal(paras[0].words.at(-1).end, 35);
  assert.equal(paras[1].words[0].start, 35);
  assert.equal(paras.reduce((n, p) => n + p.words.length, 0), 70);
});

test("paragraf: konuşmacı değişimi korunur", () => {
  const turns = [
    { speaker: 0, start: 0, end: 20 },
    { speaker: 1, start: 20, end: 40 },
  ];
  const paras = splitParagraphs(assignSpeakers(makeWords(40), turns));
  assert.deepEqual(paras.map((p) => p.speaker), [0, 1]);
});

test("paragraf: özel eşikler", () => {
  const paras = splitParagraphs(oneSegment(makeWords(30)), { softSec: 5, hardSec: 10 });
  assert.deepEqual(spans(paras), [[0, 10], [10, 20], [20, 30]]);
});

test("paragraf: üç nokta karakteri cümle sonudur", () => {
  const words = makeWords(40);
  words[34].text = "bitti…";
  assert.equal(splitParagraphs(oneSegment(words))[0].end, 35);
});

test("paragraf: kapanış tırnak ve parantezi cümle sonunu bozmaz", () => {
  for (const ending of ['bitti."', "bitti.)", "bitti!»", "bitti?”"]) {
    const words = makeWords(40);
    words[34].text = ending;
    assert.equal(splitParagraphs(oneSegment(words))[0].end, 35, ending);
  }
});

test("paragraf: önünde cümle sonu olmayan kapanış bölmez", () => {
  const words = makeWords(40);
  words[34].text = 'bitti")';
  assert.equal(splitParagraphs(oneSegment(words)).length, 1);
});

// ---------- v2.1: zaman damgası ve turn kenar durumları ----------

test("başlangıcı geçersiz, bitişi geçerli kelime: başlangıç = önceki kelimenin bitişi", () => {
  const words = [
    { text: "bir", start: 0, end: 1 },
    { text: "iki", start: null, end: 1.6 },
  ];
  const segs = assignSpeakers(words, [{ speaker: 0, start: 0, end: 2 }]);
  assert.deepEqual(segs[0].words[1], { text: "iki", start: 1, end: 1.6 });
});

test("başlangıcı geçersiz, bitişi önceki bitişten önce: bitiş başlangıca çekilir", () => {
  const words = [
    { text: "bir", start: 0, end: 2 },
    { text: "iki", start: NaN, end: 1.5 },
  ];
  const segs = assignSpeakers(words, [{ speaker: 0, start: 0, end: 3 }]);
  assert.deepEqual(segs[0].words[1], { text: "iki", start: 2, end: 2 });
});

test("ilk kelimenin başlangıcı geçersizse başlangıç 0", () => {
  const segs = assignSpeakers([{ text: "a", start: undefined, end: 0.5 }], []);
  assert.deepEqual(segs[0].words[0], { text: "a", start: 0, end: 0.5 });
});

test("zamanları geçersiz turn'ler atlanır; hepsi geçersizse herkes konuşmacı 0 (çökmez)", () => {
  const words = [{ text: "a", start: 0, end: 1 }];
  const bad = [
    { speaker: 3, start: NaN, end: NaN },
    { speaker: 4, start: null, end: 2 },
    { speaker: 5, start: 0, end: Infinity },
  ];
  assert.deepEqual(plain(assignSpeakers(words, bad)), [{ speaker: 0, start: 0, end: 1, text: "a" }]);
  // Geçerli bir turn varsa o kullanılır (geçersizler yok sayılır)
  assert.equal(assignSpeakers(words, [...bad, { speaker: 7, start: 5, end: 6 }])[0].speaker, 7);
});

test("orta noktayı birden çok turn içeriyorsa en çok örtüşen kazanır; eşitlikte ilk turn", () => {
  const word = { text: "a", start: 1, end: 3 }; // orta nokta 2
  // Turn 1 kelimeyle 1 sn, turn 2 kelimeyle 1,5 sn örtüşür
  const turns = [
    { speaker: 1, start: 0, end: 2 },
    { speaker: 2, start: 1.5, end: 4 },
  ];
  assert.equal(assignSpeakers([word], turns)[0].speaker, 2);
  // Eşit örtüşme (ikisi de 1 sn): ilk turn kalır
  const tie = [
    { speaker: 1, start: 0, end: 2 },
    { speaker: 2, start: 2, end: 4 },
  ];
  assert.equal(assignSpeakers([word], tie)[0].speaker, 1);
});

test("tam 2 sn sessizlik aynı segmentte kalır", () => {
  const words = [
    { text: "bir", start: 0, end: 1 },
    { text: "iki", start: 3, end: 4 },
  ];
  assert.equal(assignSpeakers(words, [{ speaker: 0, start: 0, end: 5 }]).length, 1);
});

test("metindeki iç boşluklar tek boşluğa iner", () => {
  const words = [
    { text: "  bir   iki ", start: 0, end: 1 },
    { text: "\tüç\n", start: 1, end: 2 },
  ];
  assert.equal(assignSpeakers(words, [])[0].text, "bir iki üç");
});

test("paragraf: tek başına '?' ve '!' cümle sonudur", () => {
  for (const mark of ["?", "!"]) {
    const words = makeWords(40);
    words[34].text = mark;
    assert.equal(splitParagraphs(oneSegment(words))[0].end, 35, mark);
  }
});
