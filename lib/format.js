// Biçimlendirme yardımcıları: saniyeyi okunur zamana çevirir ve
// konuşma parçalarını TXT / SRT metnine dönüştürür.
// Bu dosya hem Node'da (testler) hem tarayıcıda çalışır; Node'a özel bir şey kullanmaz.
//
// Segment = { speaker: sayı, start: saniye, end: saniye, text: metin }
// names   = { 0: "Ahmet", 1: "Ayşe" }  (boşsa "Kişi 1", "Kişi 2"... kullanılır)

// Sayıyı en az 2 haneli yazar: 5 -> "05"
function pad(n, width = 2) {
  return String(n).padStart(width, "0");
}

// Saniyeyi "dd:ss" ya da saat varsa "s:dd:ss" biçimine çevirir.
export function formatClock(sec) {
  const total = Math.floor(sec); // kesirli kısmı at
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

// Saniyeyi SRT zamanına çevirir: "SS:DD:ss,mmm".
export function formatSrtTime(sec) {
  // Önce milisaniyeye yuvarlıyoruz; böylece 59.9996 gibi değerlerde taşma olmaz.
  const totalMs = Math.round(sec * 1000);
  const h = Math.floor(totalMs / 3600000);
  const m = Math.floor((totalMs % 3600000) / 60000);
  const s = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  return `${pad(h)}:${pad(m)}:${pad(s)},${pad(ms, 3)}`;
}

// Konuşmacının adını döndürür; ad verilmemişse "Kişi N" (N = speaker + 1).
function speakerName(speaker, names) {
  return (names && names[speaker]) || `Kişi ${speaker + 1}`;
}

// Her satır: "[dd:ss] Ad: metin". Satırlar "\n" ile birleşir.
export function toTxt(segments, names) {
  return segments
    .map((seg) => `[${formatClock(seg.start)}] ${speakerName(seg.speaker, names)}: ${seg.text}`)
    .join("\n");
}

// SRT altyazı: numara, zaman aralığı, "Ad: metin". Her blok "\n" ile biter;
// bloklar "\n" ile birleştiği için aralarında bir boş satır kalır.
export function toSrt(segments, names) {
  return segments
    .map(
      (seg, i) =>
        `${i + 1}\n${formatSrtTime(seg.start)} --> ${formatSrtTime(seg.end)}\n` +
        `${speakerName(seg.speaker, names)}: ${seg.text}\n`
    )
    .join("\n");
}

// Kalan süre metni: 60 sn'nin altı "~N sn kaldı", üstü "~N dk kaldı".
// Tahmin yoksa (null, bozuk ya da eksi) boş metin döner; arayüz gizler.
export function etaText(sec) {
  if (typeof sec !== "number" || !Number.isFinite(sec) || sec < 0) return "";
  const s = Math.round(sec);
  if (s < 60) return `~${Math.max(1, s)} sn kaldı`;
  return `~${Math.round(s / 60)} dk kaldı`;
}

// Alttaki "Kullanılan cihaz" metni. device: 'webgpu' (ekran kartı) ya da
// 'wasm' (işlemci). threads: işlemcide kullanılan iş parçacığı (çekirdek)
// sayısı; 1'den büyük bir tam sayıysa parantez içinde yazılır.
// Örnek: ("wasm", 8) → "Kullanılan cihaz: İşlemci (8 çekirdek)."
export function deviceText(device, threads) {
  if (device === "webgpu") return "Kullanılan cihaz: GPU.";
  if (Number.isInteger(threads) && threads > 1) {
    return `Kullanılan cihaz: İşlemci (${threads} çekirdek).`;
  }
  return "Kullanılan cihaz: İşlemci.";
}
