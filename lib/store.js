// Sonuçları tarayıcıda saklama (IndexedDB). Sekme kapanınca ya da sayfa
// yenilenince aynı dosyanın sonucu kaybolmasın diye kullanılır.
//
// İki "depo" (object store) vardır, ikisinde de anahtar `${dosya adı}|${boyut}`:
//   results:  bitmiş sonuç  { key, segments, names, wave, savedAt }
//   partials: yarım kalan ara metin { key, text, upTo, savedAt }
//
// Kurallar:
// - Her çağrı try/catch içindedir. IndexedDB yoksa (Node, bazı özel/gizli
//   pencereler), kota dolmuşsa ya da başka bir hata çıkarsa hiçbir şey
//   fırlatılmaz: yükleme null, kaydetme/silme false döner. Saklama bir
//   kolaylıktır; çalışmasa da site normal çalışır.
// - Her depoda en fazla MAX_ENTRIES kayıt tutulur; fazlası en eskiden silinir.
// - Ses hiçbir zaman saklanmaz; sadece metin, adlar ve dalganın kaba çizimi
//   (wave: en fazla 1600 sütunluk yükseklik bilgisi, sese geri çevrilemez).

const DB_NAME = "transkript";
const DB_VERSION = 1;
const RESULTS = "results";
const PARTIALS = "partials";
const MAX_ENTRIES = 10;

// Dosyanın saklama anahtarı: aynı ad + aynı boyut = aynı dosya sayılır.
export function storeKey(file) {
  return `${file.name}|${file.size}`;
}

// Saf yardımcı: en fazla `max` kayıt kalsın diye silinecek anahtarlar.
// entries: [{ key, savedAt }]. En eskiler (savedAt küçük) silinir;
// savedAt'i sayı olmayan kayıt en eski sayılır.
export function keysToPrune(entries, max) {
  if (!Array.isArray(entries) || entries.length <= max) return [];
  const time = (e) => (typeof e.savedAt === "number" && Number.isFinite(e.savedAt) ? e.savedAt : -Infinity);
  return [...entries]
    .sort((a, b) => time(a) - time(b))
    .slice(0, entries.length - max)
    .map((e) => e.key);
}

// Saf yardımcı: iki ara metinden saklanmaya değer olanı seçer.
// Metne dökme yeniden başlarsa (ör. ekran kartı hata verip işlemciyle baştan
// denenince) yeni ara metin önce kısadır; daha uzun (upTo'su büyük) bir ara
// metnin yerine geçmesin. Eşitlikte ya da önceki yoksa yeni olan seçilir.
// upTo'su sayı olmayan kayıt en kısa sayılır.
export function longerPartial(previous, next) {
  const upTo = (p) => (typeof p?.upTo === "number" && Number.isFinite(p.upTo) ? p.upTo : -Infinity);
  if (!previous) return next;
  return upTo(previous) > upTo(next) ? previous : next;
}

// IndexedDB'nin olay tabanlı isteğini (request) söze (Promise) çevirir.
function done(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

// Bir işlemin (transaction) tamamen yazılmasını bekler.
function committed(tx) {
  return new Promise((resolve, reject) => {
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error);
  });
}

// Veritabanını bir kez açar; açılamazsa bir sonraki çağrıda yeniden dener.
// Bağlantı kapanınca (ya da başka sekme sürümü yükseltmek isteyince) kayıt
// unutulur ve sonraki çağrı yeniden açar. Ama ESKİ bir bağlantının geç gelen
// olayı, o arada açılmış YENİ bağlantının kaydını silmemeli; bu yüzden
// unutmadan önce kaydın hâlâ bu bağlantıya ait olduğuna bakarız (forget).
let dbPromise = null;
function openDb() {
  if (dbPromise) return dbPromise;
  const current = new Promise((resolve, reject) => {
    // IndexedDB hiç yoksa (ya da erişim yasaksa) burası hata fırlatır.
    const request = globalThis.indexedDB.open(DB_NAME, DB_VERSION);
    // İlk açılışta (ya da sürüm artınca) depoları oluştur.
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(RESULTS)) db.createObjectStore(RESULTS, { keyPath: "key" });
      if (!db.objectStoreNames.contains(PARTIALS)) db.createObjectStore(PARTIALS, { keyPath: "key" });
    };
    request.onsuccess = () => {
      const db = request.result;
      // Bağlantı beklenmedik biçimde kapanırsa (ör. tarayıcı veritabanını sildi)
      // bu bağlantıyı unut; bir sonraki çağrı yeniden açar.
      db.onclose = forget;
      // Başka bir sekme (yeni sürüm) veritabanını yükseltmek isterse bağlantımızı
      // kapatırız, yoksa o sekme "engellendi" kalır. Sonraki çağrı yeniden açar.
      db.onversionchange = () => {
        db.close();
        forget();
      };
      resolve(db);
    };
    request.onerror = () => reject(request.error);
    request.onblocked = () => reject(new Error("IndexedDB engellendi"));
  }).catch((err) => {
    forget();
    throw err;
  });
  // Kayıt hâlâ bu bağlantınınsa sil (yenisi açıldıysa ona dokunma).
  // (Olaylar ancak bu satırlardan sonra gelir; o yüzden `current` hazırdır.)
  function forget() {
    if (dbPromise === current) dbPromise = null;
  }
  dbPromise = current;
  return current;
}

// Kaydı yazar, sonra depoda MAX_ENTRIES'ten fazlası varsa en eskileri siler.
async function put(storeName, key, value) {
  try {
    const db = await openDb();
    const tx = db.transaction(storeName, "readwrite");
    const store = tx.objectStore(storeName);
    store.put({ ...value, key });
    // Aynı işlem içinde tüm kayıtları okuyup fazlasını sil.
    const all = await done(store.getAll());
    for (const old of keysToPrune(all, MAX_ENTRIES)) store.delete(old);
    await committed(tx);
    return true;
  } catch {
    return false;
  }
}

async function get(storeName, key) {
  try {
    const db = await openDb();
    const value = await done(db.transaction(storeName, "readonly").objectStore(storeName).get(key));
    return value ?? null;
  } catch {
    return null;
  }
}

async function remove(storeName, key) {
  try {
    const db = await openDb();
    const tx = db.transaction(storeName, "readwrite");
    tx.objectStore(storeName).delete(key);
    await committed(tx);
    return true;
  } catch {
    return false;
  }
}

// Bitmiş sonucu saklar: { segments, names, wave, savedAt }. Başarılıysa true.
export function saveResult(key, { segments, names, wave = null, savedAt }) {
  return put(RESULTS, key, { segments, names, wave, savedAt });
}

// Bitmiş sonucu getirir ya da null.
export function loadResult(key) {
  return get(RESULTS, key);
}

// Ara metni saklar: { text, upTo (saniye, orijinal dosyada), savedAt }.
export function savePartial(key, { text, upTo, savedAt }) {
  return put(PARTIALS, key, { text, upTo, savedAt });
}

// Ara metni getirir ya da null.
export function loadPartial(key) {
  return get(PARTIALS, key);
}

// Ara metni siler (sonuç tamamlanınca artık gerekmez).
export function clearPartial(key) {
  return remove(PARTIALS, key);
}
