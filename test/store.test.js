// lib/store.js için testler. Node'da IndexedDB yoktur; bu da "özel mod /
// IndexedDB kapalı" durumunu taklit eder: hiçbir çağrı hata fırlatmamalı.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  storeKey,
  keysToPrune,
  saveResult,
  loadResult,
  savePartial,
  loadPartial,
  clearPartial,
  longerPartial,
} from "../lib/store.js";

test("storeKey: dosya adı | boyut", () => {
  assert.equal(storeKey({ name: "10. Hafta Toplantı.mp4", size: 1234 }), "10. Hafta Toplantı.mp4|1234");
});

test("keysToPrune: en fazla max kayıt kalır, en eskiler silinir", () => {
  const entries = [
    { key: "a", savedAt: 5 },
    { key: "b", savedAt: 1 },
    { key: "c", savedAt: 3 },
    { key: "d", savedAt: 4 },
  ];
  assert.deepEqual(keysToPrune(entries, 2).sort(), ["b", "c"]);
  assert.deepEqual(keysToPrune(entries, 10), []);
});

test("keysToPrune: savedAt'i bozuk kayıt en eski sayılır", () => {
  const entries = [
    { key: "a", savedAt: 5 },
    { key: "x" },
    { key: "c", savedAt: 3 },
  ];
  assert.deepEqual(keysToPrune(entries, 2), ["x"]);
});

test("IndexedDB yokken: yükleme null, kaydetme false döner, hata fırlatmaz", async () => {
  assert.equal(globalThis.indexedDB, undefined);
  assert.equal(await saveResult("k", { segments: [], names: {}, savedAt: 1 }), false);
  assert.equal(await loadResult("k"), null);
  assert.equal(await savePartial("k", { text: "x", upTo: 1, savedAt: 1 }), false);
  assert.equal(await loadPartial("k"), null);
  assert.equal(await clearPartial("k"), false);
});

test("longerPartial: upTo'su büyük olan kalır (kısa olan uzunun yerine geçmez)", () => {
  const long = { text: "a b c", upTo: 90 };
  const short = { text: "a", upTo: 30 };
  assert.equal(longerPartial(long, short), long);
  assert.equal(longerPartial(short, long), long);
});

test("longerPartial: eşitlikte ya da öncesi yoksa yeni olan kullanılır", () => {
  const a = { text: "a", upTo: 30 };
  const b = { text: "a2", upTo: 30 };
  assert.equal(longerPartial(a, b), b);
  assert.equal(longerPartial(null, b), b);
});

test("longerPartial: upTo'su sayı olmayan kayıt en kısa sayılır", () => {
  const good = { text: "a", upTo: 5 };
  const bad = { text: "b", upTo: NaN };
  assert.equal(longerPartial(good, bad), good);
  assert.equal(longerPartial(bad, good), good);
});
