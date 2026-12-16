// format.js için testler. Çalıştırmak için: npm test
import { test } from "node:test";
import assert from "node:assert/strict";
import { formatClock, formatSrtTime, toTxt, toSrt, etaText, deviceText } from "../lib/format.js";

test("formatClock: dakika:saniye", () => {
  assert.equal(formatClock(62), "01:02");
  assert.equal(formatClock(0), "00:00");
  assert.equal(formatClock(62.9), "01:02"); // kesirli kısım atılır
});

test("formatClock: saat varsa s:dd:ss", () => {
  assert.equal(formatClock(3723), "1:02:03");
});

test("formatSrtTime: SS:DD:ss,mmm", () => {
  assert.equal(formatSrtTime(62.5), "00:01:02,500");
  assert.equal(formatSrtTime(0), "00:00:00,000");
  assert.equal(formatSrtTime(3723.007), "01:02:03,007");
});

test("toTxt: varsayılan ad ve verilen ad", () => {
  const segs = [{ speaker: 0, start: 3, end: 5, text: "Merhaba" }];
  assert.equal(toTxt(segs, {}), "[00:03] Kişi 1: Merhaba");
  assert.equal(toTxt(segs, { 0: "Ahmet" }), "[00:03] Ahmet: Merhaba");
});

test("toTxt: satırlar \\n ile birleşir", () => {
  const segs = [
    { speaker: 0, start: 3, end: 5, text: "Merhaba" },
    { speaker: 1, start: 6, end: 8, text: "Selam" },
  ];
  assert.equal(toTxt(segs, {}), "[00:03] Kişi 1: Merhaba\n[00:06] Kişi 2: Selam");
});

test("toSrt: numaralı bloklar, aralarında boş satır", () => {
  const segs = [
    { speaker: 0, start: 3, end: 5, text: "Merhaba" },
    { speaker: 1, start: 6, end: 8.5, text: "Selam" },
  ];
  assert.equal(
    toSrt(segs, {}),
    "1\n00:00:03,000 --> 00:00:05,000\nKişi 1: Merhaba\n\n" +
      "2\n00:00:06,000 --> 00:00:08,500\nKişi 2: Selam\n"
  );
  assert.ok(toSrt(segs.slice(0, 1), { 0: "Ahmet" }).includes("Ahmet: Merhaba"));
});

test("boş liste boş çıktı verir", () => {
  assert.equal(toTxt([], {}), "");
  assert.equal(toSrt([], {}), "");
});

test("etaText: 60 sn altı saniye, üstü dakika; en az 1", () => {
  assert.equal(etaText(42.4), "~42 sn kaldı");
  assert.equal(etaText(0.2), "~1 sn kaldı");
  assert.equal(etaText(90), "~2 dk kaldı");
  assert.equal(etaText(60), "~1 dk kaldı");
  assert.equal(etaText(59.6), "~1 dk kaldı");
  assert.equal(etaText(3600), "~60 dk kaldı");
});

test("etaText: tahmin yoksa boş metin", () => {
  assert.equal(etaText(null), "");
  assert.equal(etaText(NaN), "");
  assert.equal(etaText(-3), "");
});

test("deviceText: ekran kartı ve tek çekirdekli işlemci eskisi gibi", () => {
  assert.equal(deviceText("webgpu", 1), "Kullanılan cihaz: GPU.");
  assert.equal(deviceText("webgpu", 8), "Kullanılan cihaz: GPU."); // GPU'da çekirdek yazılmaz
  assert.equal(deviceText("wasm", 1), "Kullanılan cihaz: İşlemci.");
  assert.equal(deviceText("wasm", undefined), "Kullanılan cihaz: İşlemci.");
  assert.equal(deviceText("wasm", null), "Kullanılan cihaz: İşlemci.");
});

test("deviceText: çok çekirdekli işlemcide çekirdek sayısı yazılır", () => {
  assert.equal(deviceText("wasm", 8), "Kullanılan cihaz: İşlemci (8 çekirdek).");
  assert.equal(deviceText("wasm", 2), "Kullanılan cihaz: İşlemci (2 çekirdek).");
});

test("deviceText: bozuk çekirdek sayısı tek çekirdek gibi gösterilir", () => {
  assert.equal(deviceText("wasm", 2.5), "Kullanılan cihaz: İşlemci.");
  assert.equal(deviceText("wasm", "8"), "Kullanılan cihaz: İşlemci.");
  assert.equal(deviceText("wasm", NaN), "Kullanılan cihaz: İşlemci.");
});
