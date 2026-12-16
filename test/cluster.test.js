// lib/cluster.js için testler: ses izi (gömme) vektörlerini konuşmacılara kümeler.
import { test } from "node:test";
import assert from "node:assert/strict";
import { cosineSim, clusterEmbeddings } from "../lib/cluster.js";

test("cosineSim: aynı yön 1, dik 0, zıt -1", () => {
  assert.ok(Math.abs(cosineSim([1, 2], [2, 4]) - 1) < 1e-9);
  assert.ok(Math.abs(cosineSim([1, 0], [0, 1])) < 1e-9);
  assert.ok(Math.abs(cosineSim([1, 0], [-1, 0]) + 1) < 1e-9);
});

test("cosineSim: Float32Array kabul eder, sıfır vektör NaN üretmez", () => {
  assert.ok(Math.abs(cosineSim(new Float32Array([1, 0]), new Float32Array([1, 0])) - 1) < 1e-6);
  assert.equal(cosineSim([0, 0], [1, 0]), 0);
  assert.equal(cosineSim([1, 0], [0, 0]), 0);
});

test("iki belirgin grup -> [0,0,1,1]", () => {
  const embs = [[1, 0.05], [0.95, 0], [0.02, 1], [0, 0.9]];
  assert.deepEqual(clusterEmbeddings(embs), [0, 0, 1, 1]);
});

test("hepsi benzer -> hep 0 (tek kişilik kayıt)", () => {
  const embs = [[1, 0.1], [1, 0], [0.9, 0.1], [1, 0.05]];
  assert.deepEqual(clusterEmbeddings(embs), [0, 0, 0, 0]);
});

test("numSpeakers gömme sayısından büyükse en fazla gömme sayısı kadar küme", () => {
  const labels = clusterEmbeddings([[1, 0], [0, 1], [1, 1]], { numSpeakers: 5 });
  assert.equal(new Set(labels).size, 3);
});

test("numSpeakers:2 eşiği yok sayıp zorlar", () => {
  // Hepsi çok benzer ama kullanıcı 2 kişi dedi.
  const embs = [[1, 0.1], [1, 0], [0.9, 0.1], [1, 0.05]];
  const labels = clusterEmbeddings(embs, { numSpeakers: 2 });
  assert.equal(new Set(labels).size, 2);
});

test("boş girdi -> []", () => {
  assert.deepEqual(clusterEmbeddings([]), []);
});

test("etiketler ilk görünme sırasına göre numaralanır", () => {
  assert.deepEqual(clusterEmbeddings([[0, 1], [1, 0]]), [0, 1]);
  assert.deepEqual(clusterEmbeddings([[0, 1], [1, 0], [0, 1]]), [0, 1, 0]);
});

test("varsayılan eşik 0.3: benzerliği 0.4 olan iki ses aynı kişi sayılır", () => {
  // cos([1,0],[0.4,0.9165]) ≈ 0.4 → eşik 0.5'te ayrılırdı, 0.3'te birleşir.
  assert.deepEqual(clusterEmbeddings([[1, 0], [0.4, 0.9165]]), [0, 0]);
  // Benzerlik 0.2 hâlâ ayrı kişi.
  assert.deepEqual(clusterEmbeddings([[1, 0], [0.2, 0.98]]), [0, 1]);
});

// İki belirgin konuşmacı (A, B) ve arada bir kez geçen, ikisine de pek
// benzemeyen kısa bir parça (C). C, B'ye A'dan daha yakındır (≈0.24 > 0).
const A = [1, 0, 0];
const B = [0, 1, 0];
const C = [0, 0.25, 1];
const embsABC = [A, A, C, B, B, A, B];

test("minWeight yoksa ayrık kısa parça ayrı kişi kalır", () => {
  assert.deepEqual(clusterEmbeddings(embsABC), [0, 0, 1, 2, 2, 0, 2]);
});

test("minWeight: toplam süresi kısa küme en benzer büyük kümeye katılır", () => {
  const weights = [5, 5, 1, 5, 5, 5, 5]; // saniye
  assert.deepEqual(
    clusterEmbeddings(embsABC, { weights, minWeight: 2.5 }),
    [0, 0, 1, 1, 1, 0, 1], // C, B'ye katıldı; numaralar ilk görünmeye göre
  );
});

test("minWeight: hiçbir küme yeterince büyük değilse dokunulmaz", () => {
  const weights = [1, 1, 1, 1, 1]; // A:2, C:1, B:2 sn — hepsi 2,5'in altında
  assert.deepEqual(
    clusterEmbeddings([A, A, C, B, B], { weights, minWeight: 2.5 }),
    [0, 0, 1, 2, 2],
  );
});

test("minWeight: numSpeakers verilince katlama yapılmaz", () => {
  const weights = [5, 5, 1, 5, 5, 5, 5];
  const labels = clusterEmbeddings(embsABC, { numSpeakers: 3, weights, minWeight: 2.5 });
  assert.deepEqual(labels, [0, 0, 1, 2, 2, 0, 2]);
});

// Eski (her adımda tüm ortalamaları baştan hesaplayan) sürümün birebir kopyası.
// Yeni hızlı sürüm aynı etiketleri vermeli.
function referenceCluster(embs, { numSpeakers, threshold = 0.3 } = {}) {
  const n = embs.length;
  if (n === 0) return [];
  const sim = embs.map((a) => embs.map((b) => cosineSim(a, b)));
  let clusters = embs.map((_, i) => [i]);
  const target = numSpeakers ? Math.min(numSpeakers, n) : 1;
  while (clusters.length > target) {
    let best = -Infinity;
    let bi = -1;
    let bj = -1;
    for (let i = 0; i < clusters.length; i++) {
      for (let j = i + 1; j < clusters.length; j++) {
        let total = 0;
        for (const p of clusters[i]) for (const q of clusters[j]) total += sim[p][q];
        const avg = total / (clusters[i].length * clusters[j].length);
        if (avg > best) {
          best = avg;
          bi = i;
          bj = j;
        }
      }
    }
    if (!numSpeakers && best < threshold) break;
    clusters[bi] = clusters[bi].concat(clusters[bj]);
    clusters.splice(bj, 1);
  }
  const raw = new Array(n);
  clusters.forEach((m, id) => m.forEach((x) => (raw[x] = id)));
  const remap = new Map();
  return raw.map((id) => {
    if (!remap.has(id)) remap.set(id, remap.size);
    return remap.get(id);
  });
}

test("hızlı kümeleme eski yöntemle aynı sonucu verir (rastgele veri)", () => {
  // Basit tohumlu rastgele sayı üreteci: test her seferinde aynı veriyle çalışsın.
  let seed = 12345;
  const rand = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  for (let trial = 0; trial < 40; trial++) {
    const n = 1 + Math.floor(rand() * 40);
    const centers = [0, 1, 2, 3].map(() => Array.from({ length: 8 }, () => rand() - 0.5));
    const embs = Array.from({ length: n }, () => {
      const c = centers[Math.floor(rand() * centers.length)];
      return c.map((x) => x + (rand() - 0.5) * 0.6);
    });
    for (const options of [{}, { threshold: 0.5 }, { threshold: 0.1 }, { numSpeakers: 2 }, { numSpeakers: 3 }]) {
      assert.deepEqual(clusterEmbeddings(embs, options), referenceCluster(embs, options), `deneme ${trial}`);
    }
  }
});

test("cosineSim: boyları farklı vektörlerde kısa olanın boyu kullanılır (NaN yok)", () => {
  // [1, 0] ile [1, 0] karşılaştırılır; fazladan 5 yok sayılır.
  assert.equal(cosineSim([1, 0], [1, 0, 5]), 1);
  assert.equal(cosineSim([0, 1, 7], [1, 0]), 0);
  assert.ok(!Number.isNaN(cosineSim([1], [])));
  assert.equal(cosineSim([1], []), 0);
});

test("özel eşik: 0.5'te benzerliği 0.4 olan iki ses ayrı kişi", () => {
  assert.deepEqual(clusterEmbeddings([[1, 0], [0.4, 0.9165]], { threshold: 0.5 }), [0, 1]);
  // Eşik 0.1'de benzerliği 0.2 olanlar bile aynı kişi
  assert.deepEqual(clusterEmbeddings([[1, 0], [0.2, 0.98]], { threshold: 0.1 }), [0, 0]);
});

test("numSpeakers geçerli bir tam sayı (>= 1) değilse verilmemiş sayılır", () => {
  const embs = [[1, 0.05], [0.95, 0], [0.02, 1], [0, 0.9]];
  const auto = clusterEmbeddings(embs); // [0, 0, 1, 1]
  for (const bad of [0, -2, 1.5, NaN, Infinity, "2", null]) {
    assert.deepEqual(clusterEmbeddings(embs, { numSpeakers: bad }), auto, String(bad));
  }
  // Geçerli değerler hâlâ çalışır
  assert.deepEqual(clusterEmbeddings(embs, { numSpeakers: 1 }), [0, 0, 0, 0]);
});

test("geçersiz numSpeakers ile ağırlık katlama yine yapılır (otomatik gibi)", () => {
  const weights = [5, 5, 1, 5, 5, 5, 5];
  assert.deepEqual(
    clusterEmbeddings(embsABC, { numSpeakers: 0.5, weights, minWeight: 2.5 }),
    [0, 0, 1, 1, 1, 0, 1],
  );
});
