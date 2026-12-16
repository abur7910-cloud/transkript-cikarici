// Ses izi kümeleme: her konuşma parçasının "ses izi" vektörünü (gömme) alır,
// birbirine benzeyenleri aynı kişi sayarak küme numarası (0, 1, 2...) üretir.
// Bu dosya hem Node'da (testler) hem tarayıcıda çalışır; bağımlılığı yoktur.

// İki vektörün kosinüs benzerliği: 1 = aynı yön, 0 = dik, -1 = zıt.
// Float32Array ve düz dizi (number[]) ikisi de kabul edilir.
// Vektörlerden biri sıfırsa bölme hatası (NaN) olmasın diye 0 döner.
// Boyları farklıysa (olmamalı ama) kısa olanın boyu kadar öğe karşılaştırılır;
// böylece olmayan öğe (undefined) hesaba girip NaN üretmez.
export function cosineSim(a, b) {
  const length = Math.min(a.length, b.length);
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

// Ortalama bağlantılı (average-linkage) aglomeratif kümeleme.
// Her gömme önce kendi başına bir küme olur; sonra en benzer iki küme
// sürekli birleştirilir. İki kümenin benzerliği = üyeleri arasındaki
// tüm çiftlerin kosinüs benzerliklerinin ortalaması.
//
// seçenekler:
//   numSpeakers: verilirse küme sayısı min(numSpeakers, embs.length) olana
//                kadar birleştirir (eşik yok sayılır). 1 veya daha büyük bir
//                tam sayı değilse (0, 1.5, NaN, metin…) verilmemiş sayılır.
//   threshold:   numSpeakers yoksa, en iyi benzerlik bunun altına düşünce durur.
//   weights, minWeight: (isteğe bağlı, sadece numSpeakers yokken) her gömmenin
//                ağırlığı (ör. kaç saniyelik konuşmadan geldiği). Toplam ağırlığı
//                minWeight'ten az olan küçük kümeler (ör. tek bir kısa öksürük ya da
//                gürültü) ayrı kişi sayılmaz; ağırlığı minWeight'e ulaşan kümelerden
//                kendisine en benzer olanına katılır. Öyle bir küme yoksa dokunulmaz.
//
// Dönüş: her gömme için küme numarası; numaralar ilk görünme sırasına göre 0,1,2...
export function clusterEmbeddings(
  embs,
  { numSpeakers: requested, threshold = 0.3, weights, minWeight } = {},
) {
  const n = embs.length;
  if (n === 0) return [];
  // Geçerli kişi sayısı ya da undefined (= otomatik).
  const numSpeakers = Number.isInteger(requested) && requested >= 1 ? requested : undefined;

  // Hız için her küme çifti (a, b) için "benzerlik TOPLAMI"nı tutarız:
  // sum[a][b] = a'daki her üye ile b'deki her üye arasındaki benzerliklerin toplamı.
  // Ortalama = sum[a][b] / (a'nın üye sayısı × b'nin üye sayısı).
  // İki küme birleşince yeni kümenin toplamları eski iki satırın toplamıdır;
  // böylece üyeleri tek tek gezmeden ortalamayı hemen buluruz.
  // Başta her gömme kendi kümesidir: küme i = gömme i.
  const sum = [];
  for (let i = 0; i < n; i++) sum.push(new Float64Array(n));
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      sum[i][j] = sum[j][i] = cosineSim(embs[i], embs[j]);
    }
  }
  const members = embs.map((_, i) => [i]); // kümenin üyeleri
  const alive = new Array(n).fill(true); // birleşip silinen küme false olur
  const avg = (a, b) => sum[a][b] / (members[a].length * members[b].length);

  // Her küme i için, kendisinden SONRA gelen (j > i) kümeler içinde en
  // benzerini aklımızda tutarız (rowBest). Her adımda en iyi çifti bulmak için
  // tüm çiftleri değil sadece bu n değeri gezeriz. Eşitlikte küçük j kazanır.
  const rowBest = new Array(n);
  const refreshRow = (i) => {
    let val = -Infinity;
    let j = -1;
    for (let k = i + 1; k < n; k++) {
      if (!alive[k]) continue;
      const v = avg(i, k);
      if (v > val) {
        val = v;
        j = k;
      }
    }
    rowBest[i] = { val, j };
  };
  for (let i = 0; i < n; i++) refreshRow(i);

  let count = n;
  const target = numSpeakers ? Math.min(numSpeakers, n) : 1;

  while (count > target) {
    // En benzer küme çiftini bul (eşitlikte ilk bulunan; eski sürümle aynı).
    let bi = -1;
    for (let i = 0; i < n; i++) {
      if (alive[i] && rowBest[i].j !== -1 && (bi === -1 || rowBest[i].val > rowBest[bi].val)) {
        bi = i;
      }
    }
    const best = rowBest[bi].val;
    const bj = rowBest[bi].j;
    // Kişi sayısı verilmediyse ve en iyi çift yeterince benzer değilse dur.
    if (!numSpeakers && best < threshold) break;

    // bj'yi bi'ye kat: toplamları topla, üyeleri ekle, bj'yi sil.
    for (let k = 0; k < n; k++) {
      if (!alive[k] || k === bi || k === bj) continue;
      sum[bi][k] = sum[k][bi] = sum[bi][k] + sum[bj][k];
    }
    members[bi] = members[bi].concat(members[bj]);
    alive[bj] = false;
    count--;

    // Aklımızdaki "en benzer"leri güncelle (O(n) civarı):
    // - bi'nin satırı tamamen değişti → baştan hesapla.
    // - En benzeri bi ya da bj olan satırlar → baştan hesapla.
    // - bi'den önceki diğer satırlar: bi ile benzerlikleri değişti; yeni değer
    //   daha iyiyse (eşitse ve bi daha önce geliyorsa) en benzer bi olur.
    refreshRow(bi);
    for (let i = 0; i < n; i++) {
      if (!alive[i] || i === bi) continue;
      const rb = rowBest[i];
      if (rb.j === bi || rb.j === bj) {
        refreshRow(i);
      } else if (i < bi) {
        const v = avg(i, bi);
        if (v > rb.val || (v === rb.val && bi < rb.j)) rowBest[i] = { val: v, j: bi };
      }
    }
  }

  // Küçük kümeleri katla (sadece otomatik kişi sayısında ve ağırlık verildiyse).
  const owner = new Array(n).fill(-1); // küme → katıldığı küme (yoksa kendisi)
  for (let c = 0; c < n; c++) if (alive[c]) owner[c] = c;
  if (!numSpeakers && weights && minWeight != null) {
    const weightOf = (c) => members[c].reduce((t, m) => t + (weights[m] ?? 0), 0);
    const big = [];
    const small = [];
    for (let c = 0; c < n; c++) {
      if (!alive[c]) continue;
      (weightOf(c) >= minWeight ? big : small).push(c);
    }
    if (big.length > 0) {
      for (const s of small) {
        let bestBig = big[0];
        for (const b of big) if (avg(s, b) > avg(s, bestBig)) bestBig = b;
        owner[s] = bestBig;
      }
    }
  }

  // Etiketleri ilk görünme sırasına göre yeniden numarala.
  const raw = new Array(n);
  for (let c = 0; c < n; c++) {
    if (!alive[c]) continue;
    for (const m of members[c]) raw[m] = owner[c];
  }
  const remap = new Map();
  return raw.map((id) => {
    if (!remap.has(id)) remap.set(id, remap.size);
    return remap.get(id);
  });
}
