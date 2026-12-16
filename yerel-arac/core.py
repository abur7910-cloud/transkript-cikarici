"""Konuşmacılı transkript aracının saf mantığı (model/GPU gerektirmez).

Bu dosya web sitesindeki lib/format.js ve lib/align.js ile AYNI sonuçları üretir;
ek olarak sadece yerel araçta olanlar:
  - uzun konuşmaları paragraflara bölen `split_paragraphs`,
  - uzun kaydı sessizliklerden parçalara (pencerelere) bölen `plan_windows`,
  - .txt/.srt dosyalarını yazan `write_outputs`.
Üçüncü parti kütüphane kullanılmaz, sadece Python'un kendi modülleri.

Veri şekilleri (hepsi sade sözlük / dict):
  Word    = {"text": str, "start": float, "end": float}        (saniye)
  Turn    = {"speaker": int | str, "start": float, "end": float}
  Segment = {"speaker": int, "start": float, "end": float, "text": str,
             "words": [Word, ...]}   <- `words` iç kullanım içindir; paragraf
                                        bölmek için kelime zamanları gerekir.
"""

import math
from pathlib import Path

# Aynı konuşmacı bile olsa bu kadar saniyeden uzun sessizlikte yeni segment açılır.
MAX_GAP = 2

# Bir cümlenin bittiğini gösteren son karakterler.
SENTENCE_ENDS = (".", "?", "!", "…")

# Cümle sonu işaretinden sonra gelebilen kapanış tırnak/parantezleri:
# `."`  `.)`  `!»`  `?”` gibi yazımlar da cümle sonu sayılır.
CLOSING_CHARS = "\"'”’»›)]}"


def _ends_sentence(text: str) -> bool:
    """Kelime cümle sonuyla bitiyor mu? Sondaki kapanış tırnak/parantezleri yok sayılır."""
    return text.rstrip().rstrip(CLOSING_CHARS).endswith(SENTENCE_ENDS)


# ---------------------------------------------------------------------------
# Biçimlendirme (lib/format.js)
# ---------------------------------------------------------------------------

def _pad(n: int, width: int = 2) -> str:
    """Sayıyı soldan sıfırla doldurur: 5 -> "05"."""
    return str(n).zfill(width)


def _gecerli_sure(sec) -> float:
    """Biçimlendirilecek süre: None / NaN / sonsuz / negatif değerler 0 sayılır
    (bozuk bir zaman damgası yüzünden çıktı yazılırken program çökmesin)."""
    return sec if _is_valid(sec) and sec > 0 else 0


def format_clock(sec: float) -> str:
    """Saniyeyi "dd:ss" ya da saat varsa "s:dd:ss" biçimine çevirir."""
    total = math.floor(_gecerli_sure(sec))  # kesirli kısmı at
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    return f"{h}:{_pad(m)}:{_pad(s)}" if h > 0 else f"{_pad(m)}:{_pad(s)}"


def format_srt_time(sec: float) -> str:
    """Saniyeyi SRT zamanına çevirir: "SS:DD:ss,mmm"."""
    # Önce milisaniyeye yuvarlıyoruz (JS'teki Math.round gibi .5 yukarı gider).
    total_ms = math.floor(_gecerli_sure(sec) * 1000 + 0.5)
    h = total_ms // 3_600_000
    m = (total_ms % 3_600_000) // 60_000
    s = (total_ms % 60_000) // 1000
    ms = total_ms % 1000
    return f"{_pad(h)}:{_pad(m)}:{_pad(s)},{_pad(ms, 3)}"


def _speaker_name(speaker: int, names: dict | None) -> str:
    """Konuşmacının adı; ad verilmemişse "Kişi N" (N = speaker + 1).
    Ad sözlüğünün anahtarı sayı (0) da olabilir metin ("0") de: JSON'dan okunan
    sözlüklerde anahtarlar hep metindir."""
    names = names or {}
    return names.get(speaker) or names.get(str(speaker)) or f"Kişi {speaker + 1}"


def to_txt(segments: list[dict], names: dict | None = None) -> str:
    """Her satır: "[dd:ss] Ad: metin". Satırlar "\\n" ile birleşir."""
    return "\n".join(
        f"[{format_clock(seg['start'])}] {_speaker_name(seg['speaker'], names)}: {seg['text']}"
        for seg in segments
    )


def to_srt(segments: list[dict], names: dict | None = None) -> str:
    """SRT altyazı: numara, zaman aralığı, "Ad: metin".
    Her blok "\\n" ile biter; bloklar "\\n" ile birleştiği için aralarında boş satır kalır."""
    return "\n".join(
        f"{i + 1}\n{format_srt_time(seg['start'])} --> {format_srt_time(seg['end'])}\n"
        f"{_speaker_name(seg['speaker'], names)}: {seg['text']}\n"
        for i, seg in enumerate(segments)
    )


# ---------------------------------------------------------------------------
# Kelime - konuşmacı eşleme (lib/align.js)
# ---------------------------------------------------------------------------

def _is_valid(x) -> bool:
    """Sayı mı ve sonlu mu (None / NaN / sonsuz değil mi)?"""
    return isinstance(x, (int, float)) and math.isfinite(x)


def _clean_words(words: list[dict]) -> list[dict]:
    """Bozuk zaman damgalarını düzeltir (web sitesindeki align.js ile aynı kural).
    - start geçersizse önceki kelimenin bitişi (yoksa 0) kullanılır; bitiş bu
      başlangıçtan önceyse başlangıca çekilir (kelime geriye gitmesin).
    - end geçersizse start kullanılır."""
    out = []
    prev_end = 0
    for w in words:
        start = w.get("start") if _is_valid(w.get("start")) else None
        end = w.get("end") if _is_valid(w.get("end")) else None
        if start is None:
            start = prev_end
            if end is not None:
                end = max(end, start)
        if end is None:
            end = start
        out.append({"text": w["text"], "start": start, "end": end})
        prev_end = end
    return out


def _overlap(a_start, a_end, b_start, b_end) -> float:
    """İki aralığın örtüşme süresi (örtüşme yoksa 0)."""
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def _pick_speaker(word: dict, turns: list[dict]):
    """Kelimeye en uygun konuşmacıyı seçer:
    1) orta noktayı içeren turn'ler arasından kelimeyle en çok örtüşen,
    2) hiçbiri içermiyorsa orta noktaya zamanca en yakın turn."""
    mid = (word["start"] + word["end"]) / 2
    best = None
    best_overlap = -1
    for t in turns:
        if t["start"] <= mid <= t["end"]:
            ov = _overlap(word["start"], word["end"], t["start"], t["end"])
            if ov > best_overlap:  # eşitlikte ilk turn kalır
                best = t
                best_overlap = ov
    if best is not None:
        return best["speaker"]

    best_dist = math.inf
    for t in turns:
        dist = t["start"] - mid if mid < t["start"] else mid - t["end"]
        if dist < best_dist:
            best = t
            best_dist = dist
    return best["speaker"]


def _tidy(text: str) -> str:
    """Metni tek boşluklu ve kenarları kırpılmış hale getirir."""
    return " ".join(text.split())


def assign_speakers(words: list[dict], turns: list[dict]) -> list[dict]:
    """Whisper kelimelerini konuşmacı turn'leriyle birleştirip Segment listesi üretir."""
    if not words:
        return []

    segments: list[dict] = []
    current: dict | None = None  # üzerinde çalıştığımız segment

    def flush():
        if current is not None:
            current["text"] = _tidy(" ".join(w["text"] for w in current["words"]))
            segments.append(current)

    for w in _clean_words(words):
        # Turn yoksa herkes konuşmacı 0
        speaker = _pick_speaker(w, turns) if turns else 0
        starts_new = (
            current is None
            or current["speaker"] != speaker
            or w["start"] - current["end"] > MAX_GAP
        )
        if starts_new:
            flush()
            current = {"speaker": speaker, "start": w["start"], "end": w["end"],
                       "text": "", "words": []}
        current["end"] = w["end"]
        current["words"].append(w)
    flush()
    return segments


def renumber_speakers(segments: list[dict]) -> list[dict]:
    """Konuşmacıları metindeki ilk görünme sırasına göre 0, 1, 2... yapar
    (pyannote'un "SPEAKER_03" gibi etiketleri de olur).
    Girdiyi değiştirmez; yeni sözlükler döndürür."""
    mapping: dict = {}  # eski etiket -> yeni numara
    out = []
    for s in segments:
        if s["speaker"] not in mapping:
            mapping[s["speaker"]] = len(mapping)
        out.append({**s, "speaker": mapping[s["speaker"]]})
    return out


# ---------------------------------------------------------------------------
# Paragraf bölme (yeni)
# ---------------------------------------------------------------------------

def _make_paragraph(seg: dict, words: list[dict]) -> dict:
    """Bir kelime grubundan segment üretir; başlangıç/bitiş/metin kendi kelimelerinden gelir.
    Kaynak segmentteki diğer alanlar (konuşmacı ve core'un bilmediği ek alanlar) aynen kalır."""
    return {
        **seg,
        "start": words[0]["start"],
        "end": words[-1]["end"],
        "text": _tidy(" ".join(w["text"] for w in words)),
        "words": words,
    }


def split_paragraphs(segments: list[dict], soft_sec: float = 30,
                     hard_sec: float = 45) -> list[dict]:
    """Uzun segmentleri paragraflara böler.

    Kelimeleri sırayla gezeriz:
    - Paragraf soft_sec saniyeyi GEÇTİKTEN sonra, cümle sonuyla (. ? ! …) biten
      ilk kelimeden sonra yeni paragraf başlar.
    - Cümle sonu çıkmazsa paragraf hard_sec saniyeye ulaşınca zorla bölünür.
    Segmentin `words` listesi yoksa segment olduğu gibi kalır.
    """
    out: list[dict] = []
    for seg in segments:
        words = seg.get("words")
        if not words:
            out.append(dict(seg))
            continue

        para: list[dict] = []
        for w in words:
            para.append(w)
            span = w["end"] - para[0]["start"]  # paragrafın şimdiki süresi
            ends_sentence = _ends_sentence(w["text"])
            if (span > soft_sec and ends_sentence) or span >= hard_sec:
                out.append(_make_paragraph(seg, para))
                para = []
        if para:  # artakalan kelimeler son paragrafı oluşturur
            out.append(_make_paragraph(seg, para))
    return out


# ---------------------------------------------------------------------------
# Uzun kaydı pencerelere bölme (yeni)
# ---------------------------------------------------------------------------
# Neden? faster-whisper sesin TAMAMININ "log-mel" özelliklerini tek seferde
# hesaplar: 30 dakika için yaklaşık 1,3 GB RAM. 3 saatlik bir kayıt 16 GB'lık
# bilgisayarı tıkayabilir. Bu yüzden kaydı ~25 dakikalık parçalara bölüp her
# parçayı ayrı ayrı metne dökeriz. Parçaları konuşmanın ortasından değil,
# sessizliklerden keseriz ki kelime ikiye bölünmesin.

# Bir pencerenin hedef uzunluğu ve kesim noktası ararken hedefin ne kadar
# öncesine/sonrasına bakılacağı (saniye). Böylece pencereler 20–30 dakika olur.
WINDOW_SEC = 25 * 60
WINDOW_SLACK_SEC = 5 * 60


def speech_gaps(speech_chunks: list[dict], sample_rate: int,
                duration: float) -> list[tuple[float, float]]:
    """VAD'ın bulduğu konuşma aralıklarından sessizlik aralıklarını çıkarır.

    speech_chunks: [{"start": örnek_no, "end": örnek_no}, ...] (faster-whisper'ın
    get_speech_timestamps çıktısı; sırasız ya da üst üste binen olabilir).
    Döndürür: saniye cinsinden [(başlangıç, bitiş), ...]; kaydın başındaki ve
    sonundaki sessizlik de dahil.
    """
    gaps = []
    prev_end = 0.0  # şimdiye kadarki konuşmaların en geç bittiği an
    # Başlangıca göre sıralarız: VAD üst üste binen dilimlerle çalıştırılınca aynı
    # konuşma iki dilimden de gelir ve liste sırasız olabilir. Sıralı listede
    # "en geç bitiş"i takip etmek, konuşmaların birleşimini (union) almak demektir.
    for chunk in sorted(speech_chunks, key=lambda c: c["start"]):
        start = chunk["start"] / sample_rate
        if start > prev_end:
            gaps.append((prev_end, start))
        prev_end = max(prev_end, chunk["end"] / sample_rate)
    if duration > prev_end:
        gaps.append((prev_end, duration))
    return gaps


def plan_windows(duration: float, silences: list[tuple[float, float]],
                 window_sec: float = WINDOW_SEC,
                 slack_sec: float = WINDOW_SLACK_SEC,
                 forced_cut=None) -> list[tuple[float, float]]:
    """Kaydı bitişik pencerelere böler: [(başlangıç, bitiş), ...] (saniye).

    - Kayıt window_sec + slack_sec'ten kısaysa tek pencere olur.
    - Değilse hedef = pencere başı + window_sec. Ortası [hedef - slack_sec,
      hedef + slack_sec] aralığında olan sessizliklerden hedefe EN YAKIN olanın
      ortasından kesilir.
    - Bu aralıkta sessizlik yoksa zorla kesilir: forced_cut verilmişse kesim
      noktası forced_cut(hedef) olur (ör. hedefin yakınındaki en sessiz an),
      verilmemişse (ya da pencerenin dışına düşerse) tam hedef.
    """
    if duration <= 0:
        return []
    windows = []
    start = 0
    while duration - start > window_sec + slack_sec:
        target = start + window_sec
        cut = target  # sessizlik bulunamazsa zorla kesim noktası
        best_dist = math.inf
        for sil_start, sil_end in silences:
            mid = (sil_start + sil_end) / 2
            dist = abs(mid - target)
            if mid > start and dist <= slack_sec and dist < best_dist:
                cut, best_dist = mid, dist
        if best_dist == math.inf and forced_cut is not None:
            secilen = forced_cut(target)
            # Kesim pencerenin başından sonra ve kaydın sonundan önce olmalı.
            if start < secilen < duration:
                cut = secilen
        windows.append((start, cut))
        start = cut
    windows.append((start, duration))
    return windows


# Pencere sınırında aynı kelime iki pencerede de çıkabilir (Whisper zamanları
# pencere kenarında biraz kayar). Yeni pencerenin kelimesi önceki son kelimenin
# bitişinden en az bu kadar (saniye) önce başlıyorsa "üst üste biniyor" sayılır.
BOUNDARY_OVERLAP_SEC = 0.05


def _normalize_word(text: str) -> str:
    """Karşılaştırma için kelime: küçük harf, harf ve rakam dışındakiler atılır
    ("Hava," ile "hava" aynı sayılır)."""
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def drop_boundary_duplicates(kept: list[dict], new_words: list[dict],
                             tolerance: float = BOUNDARY_OVERLAP_SEC) -> list[dict]:
    """Yeni pencerenin (N+1) başındaki, önceki pencerede zaten yazılmış kelimeleri atar.

    kept: şimdiye kadar tutulan kelimeler (önceki pencereler). new_words: yeni
    pencerenin kelimeleri (zamanları kaydın başına göre). Yeni kelime, tutulan son
    kelimeden (bitiş - tolerance) önce başlıyor VE metni (normalize edilince) aynıysa
    atılır. İlk tutulan kelimeden sonra kontrol biter; pencerenin içine dokunulmaz.
    Girdileri değiştirmez; yeni liste döndürür.
    """
    if not kept:
        return list(new_words)
    last = kept[-1]
    for i, word in enumerate(new_words):
        is_duplicate = (word["start"] < last["end"] - tolerance
                        and _normalize_word(word["text"]) == _normalize_word(last["text"]))
        if not is_duplicate:
            return list(new_words[i:])
    return []


# ---------------------------------------------------------------------------
# Çıktı dosyalarını yazma (yeni)
# ---------------------------------------------------------------------------

# Arayüzün (app.py) sonuçları her zaman kaydettiği sabit klasör: yerel-arac/ciktilar/.
# Komut satırı (transkript.py) da asıl klasöre yazamazsa buraya yazar.
CIKTI_KLASORU = Path(__file__).resolve().parent / "ciktilar"


def write_outputs(folder, stem: str, txt_text: str, srt_text: str,
                  unique: bool = False) -> tuple[Path, Path]:
    """`<stem>-transkript.txt` ve `.srt` dosyalarını `folder` içine yazar.

    unique=True ise aynı adlı dosya varsa üstüne yazmaz; "(2)", "(3)"… ekler
    (txt ve srt aynı numarayı alır). Klasör yoksa oluşturulur.
    Yazılamazsa (izin yok, disk dolu…) OSError fırlatır; çağıran karar verir.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    base = f"{stem}-transkript"
    name, n = base, 1
    while unique and ((folder / f"{name}.txt").exists() or (folder / f"{name}.srt").exists()):
        n += 1
        name = f"{base} ({n})"
    txt_path = folder / f"{name}.txt"
    srt_path = folder / f"{name}.srt"
    # UTF-8: Türkçe karakterler her programda doğru görünsün. newline="\n": web
    # sitesinin indirdiği dosyalarla aynı satır sonları.
    txt_path.write_text(txt_text, encoding="utf-8", newline="\n")
    srt_path.write_text(srt_text, encoding="utf-8", newline="\n")
    return txt_path, srt_path
