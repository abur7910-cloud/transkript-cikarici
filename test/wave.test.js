import test from "node:test";
import assert from "node:assert/strict";
import { computeWave, columnSpeakers, speakerTotals, tickTimes, segmentAt } from "../lib/wave.js";

test("computeWave: sütun başına en düşük ve en yüksek değeri bulur, en yükseğe göre büyütür", () => {
  const w = computeWave(Float32Array.from([0, 0.5, -0.25, 0, 0.1, -0.1, 0, 0]), 4, 2);
  assert.deepEqual([...w.max], [100, 20]);
  assert.deepEqual([...w.min], [-50, -20]);
  assert.equal(w.duration, 2);
});

test("computeWave: ses sütundan kısaysa sütun sayısı azalır; sessiz ses düz çizgidir", () => {
  const w = computeWave(new Float32Array(3), 16000, 100);
  assert.equal(w.max.length, 3);
  assert.deepEqual([...w.max], [0, 0, 0]);
  assert.deepEqual([...w.min].map(Math.abs), [0, 0, 0]);
});

test("computeWave: boş ses için null", () => {
  assert.equal(computeWave(new Float32Array(0), 16000), null);
  assert.equal(computeWave(null, 16000), null);
});

test("computeWave: hiçbir örnek atlanmaz (tek sivri uç kaybolmaz)", () => {
  for (const at of [0, 333, 998, 999]) {
    const a = new Float32Array(1000);
    a[at] = 1;
    assert.equal(Math.max(...computeWave(a, 1000, 7).max), 100);
  }
});

test("columnSpeakers: sütunları konuşana verir, sessizlik null kalır", () => {
  const segs = [
    { speaker: 0, start: 0, end: 4 },
    { speaker: 1, start: 6, end: 10 },
  ];
  assert.deepEqual(columnSpeakers(segs, 10, 10), [0, 0, 0, 0, null, null, 1, 1, 1, 1]);
});

test("columnSpeakers: kaydın dışına taşan süre taşma yapmaz; süre yoksa hep null", () => {
  assert.deepEqual(columnSpeakers([{ speaker: 2, start: -1, end: 99 }], 3, 3), [2, 2, 2]);
  assert.deepEqual(columnSpeakers([{ speaker: 2, start: 0, end: 1 }], 2, 0), [null, null]);
});

test("speakerTotals: süreleri toplar ve numaraya göre sıralar", () => {
  const segs = [
    { speaker: 1, start: 0, end: 2 },
    { speaker: 0, start: 2, end: 5 },
    { speaker: 1, start: 5, end: 6.5 },
  ];
  assert.deepEqual(speakerTotals(segs), [
    { speaker: 0, seconds: 3 },
    { speaker: 1, seconds: 3.5 },
  ]);
  assert.deepEqual(speakerTotals(null), []);
});

test("tickTimes: düzgün aralık seçer ve sınırı aşmaz", () => {
  assert.deepEqual(tickTimes(64, 7), [0, 10, 20, 30, 40, 50, 60]);
  assert.deepEqual(tickTimes(64, 4), [0, 30, 60]);
  assert.deepEqual(tickTimes(0, 5), []);
  for (const d of [3, 61, 599, 5000, 40000, 200000]) assert.ok(tickTimes(d, 6).length <= 6);
});

test("segmentAt: o an söylenen satırı bulur, aradaysa -1", () => {
  const segs = [
    { start: 1, end: 3 },
    { start: 5, end: 8 },
  ];
  assert.equal(segmentAt(segs, 0), -1);
  assert.equal(segmentAt(segs, 1), 0);
  assert.equal(segmentAt(segs, 4), -1);
  assert.equal(segmentAt(segs, 7.9), 1);
  assert.equal(segmentAt(segs, 8), -1);
  assert.equal(segmentAt(null, 1), -1);
});
