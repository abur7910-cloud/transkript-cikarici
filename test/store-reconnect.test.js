// lib/store.js: veritabanı bağlantısı kapanınca (ya da başka bir sekme sürümü
// yükseltmek isteyince) bir sonraki çağrıda yeniden açılmalı.
// Node'da IndexedDB yok; burada küçük bir sahte (fake) indexedDB kuruyoruz.
// Bu dosya ayrı bir süreçte çalışır (node --test her dosyayı ayrı çalıştırır),
// böylece store.js'teki "açık bağlantı" durumu diğer testlere karışmaz.
import { test } from "node:test";
import assert from "node:assert/strict";

// Sahte istek: onsuccess'i bir sonraki turda sonuçla çağırır.
function fakeRequest(result) {
  const request = { result };
  setTimeout(() => request.onsuccess?.(), 0);
  return request;
}

const opened = []; // açılan her sahte veritabanı
globalThis.indexedDB = {
  open() {
    const db = {
      closed: false,
      objectStoreNames: { contains: () => true },
      close() {
        this.closed = true;
      },
      transaction() {
        return { objectStore: () => ({ get: () => fakeRequest({ key: "k", segments: [1] }) }) };
      },
    };
    opened.push(db);
    return fakeRequest(db);
  },
};

const { loadResult } = await import("../lib/store.js");

test("bağlantı bir kez açılır ve tekrar kullanılır", async () => {
  assert.deepEqual(await loadResult("k"), { key: "k", segments: [1] });
  await loadResult("k");
  assert.equal(opened.length, 1);
});

test("versionchange: bağlantı kapatılır, sonraki çağrı yeniden açar", async () => {
  const db = opened.at(-1);
  db.onversionchange();
  assert.equal(db.closed, true);
  await loadResult("k");
  assert.equal(opened.length, 2);
});

test("close olayı: sonraki çağrı yeniden açar", async () => {
  opened.at(-1).onclose();
  await loadResult("k");
  assert.equal(opened.length, 3);
});

test("eski bağlantının geç gelen close olayı yeni bağlantıyı unutturmaz", async () => {
  const old = opened.at(-1);
  // Başka sekme sürümü yükseltmek istedi: eski bağlantı kapanır, yenisi açılır.
  old.onversionchange();
  await loadResult("k");
  assert.equal(opened.length, 4);
  // Eski bağlantının close olayı ancak şimdi geldi: yeni bağlantı kullanılmaya devam etmeli.
  old.onclose?.();
  await loadResult("k");
  assert.equal(opened.length, 4);
});

test("eski bağlantının geç gelen versionchange olayı da yeni bağlantıya dokunmaz", async () => {
  const old = opened.at(-1);
  old.onclose();
  await loadResult("k");
  assert.equal(opened.length, 5);
  old.onversionchange();
  await loadResult("k");
  assert.equal(opened.length, 5);
});
