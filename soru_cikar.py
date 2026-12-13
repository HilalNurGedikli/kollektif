"""
ADIM 1: PDF'lerden yapılandırılmış soru kaydı çıkarma.

    python soru_cikar.py --sadece-anahtar     # API'siz: cevap anahtarlarını kontrol et
    python soru_cikar.py                      # tüm sayfalar (görsel LLM ile)
    python soru_cikar.py --dosya tyt_2024     # tek dosya (deneme için)

Neden görsel LLM?
  PDF metin katmanı kullanılabilir ama dağınık: iki sütun karışıyor, "A) B) C)"
  etiketleri seçeneklerden kopuyor, altı çizili yerler / I-II-III işaretleri
  ayrı satırlara düşüyor, şekiller hiç yok. Sayfa görüntüsünü ve metin katmanını
  birlikte veriyoruz: model düzeni görüntüden, harfleri metin katmanından alıyor
  (OCR hatası azalır).

Cevap anahtarları ise LLM'siz, regex ile okunur (deterministik, doğrulanabilir).

Çıktı: veri/sorular.jsonl  (ÖZEL: soru metni içerir, HF'ye yüklenmez)
Sayfa sonuçları veri/sayfa_onbellek/ altında saklanır; script yarıda kesilirse
kaldığı yerden devam eder.
"""

import argparse
import asyncio
import glob
import json
import os
import re
from collections import Counter

import pymupdf

from ortak import (CIKARICI_GORSEL, CIKARICI_MODEL, KLASOR_HAM, KLASOR_VERI, SIKLAR, SORULAR,
                   istemci, json_ayikla, jsonl_yaz, png_data_url, sohbet)

ONBELLEK = f"{KLASOR_VERI}/sayfa_onbellek"
TEST_YILLARI = {2025, 2026}

# ÖSYM sayfa başlığı: "2019-TYT/Türkçe" ya da "2025-TYT/TÜR"
OSYM_BOLUM = {"TÜR": "TUR", "SOS": "SOS", "TEM": "MAT", "FEN": "FEN"}
OSYM_BOLUM_DERSLER = {
    "TUR": ["turkce"],
    "SOS": ["tarih", "cografya", "felsefe", "din"],
    "MAT": ["matematik"],
    "FEN": ["fizik", "kimya", "biyoloji"],
}
OSYM_ANAHTAR_BASLIK = {
    "TÜRKÇE TESTİ": "TUR", "SOSYAL BİLİMLER TESTİ": "SOS",
    "TEMEL MATEMATİK TESTİ": "MAT", "FEN BİLİMLERİ TESTİ": "FEN",
}
CEVAP_SATIRI = re.compile(r"(\d+)\.\s+([A-E])\b")


# ---------------------------------------------------------------------------
# Cevap anahtarları
# ---------------------------------------------------------------------------
def osym_anahtar(doc):
    """{(bolum, no): harf} — anahtar sayfası 'TÜRKÇE TESTİ\\n1. X' içerir."""
    for i in range(doc.page_count - 1, -1, -1):
        t = doc[i].get_text()
        if re.search(r"TÜRKÇE TESTİ\s*\n\s*1\.\s+[A-E]", t):
            break
    else:
        raise ValueError("ÖSYM cevap anahtarı sayfası bulunamadı")
    desen = "(" + "|".join(OSYM_ANAHTAR_BASLIK) + ")"
    parcalar = re.split(desen, t)
    anahtar = {}
    for baslik, govde in zip(parcalar[1::2], parcalar[2::2]):
        for no, harf in CEVAP_SATIRI.findall(govde):
            anahtar[(OSYM_ANAHTAR_BASLIK[baslik], int(no))] = harf
    return anahtar, i


def meb_anahtar(doc):
    """{(test_no, soru_no): harf} — 'CEVAP ANAHTARI' sayfasından sona kadar."""
    bas = None
    for i in range(doc.page_count):
        t = doc[i].get_text()
        if re.search(r"CEVAP\s+ANAHTARI", t) and not re.search(r"\.{10,}", t):
            bas = i  # içindekiler sayfasındaki ".....".  satırlarını ele
    if bas is None:
        raise ValueError("MEB cevap anahtarı bulunamadı")
    metin = "\n".join(doc[i].get_text() for i in range(bas, doc.page_count))
    parcalar = re.split(r"TARAMA\s+TEST[İI]\s*[-–]\s*(\d+)", metin)
    anahtar = {}
    for test, govde in zip(parcalar[1::2], parcalar[2::2]):
        for no, harf in CEVAP_SATIRI.findall(govde):
            anahtar[(int(test), int(no))] = harf
    return anahtar, bas


# ---------------------------------------------------------------------------
# Hangi sayfalar soru içeriyor, bağlamları ne?
# ---------------------------------------------------------------------------
def kaynaklar():
    """(pdf_yolu, kaynak_bilgisi) listesi."""
    out = []
    for p in sorted(glob.glob(f"{KLASOR_HAM}/osym/tyt_*.pdf")):
        yil = int(re.search(r"(\d{4})", p).group(1))
        out.append((p, {"kaynak": "osym", "yil": yil,
                        "rol": "test" if yil in TEST_YILLARI else "egitim"}))
    for p in sorted(glob.glob(f"{KLASOR_HAM}/meb/tarama_tyt_*.pdf")):
        ders = re.search(r"tarama_tyt_(\w+)\.pdf", p).group(1)
        out.append((p, {"kaynak": "meb", "ders": ders, "rol": "egitim"}))
    return out


def soru_sayfalari(doc, bilgi, anahtar_sayfasi):
    """[(sayfa_no, baglam)] — baglam: ÖSYM için bölüm, MEB için test no."""
    sayfalar = []
    for i in range(anahtar_sayfasi):
        t = doc[i].get_text()
        if not re.search(r"\bA\)", t):   # seçenek yoksa soru sayfası değil
            continue
        if bilgi["kaynak"] == "osym":
            m = re.search(r"\d{4}-TYT/([A-Za-zÇĞİÖŞÜçğıöşü]{3})", t)
            if not m:
                continue
            sayfalar.append((i, {"bolum": OSYM_BOLUM[m.group(1).upper()]}))
        else:
            m = re.search(r"TARAMA\s+TEST[İI]\s*[-–]\s*(\d+)", t)
            if not m:
                continue
            sayfalar.append((i, {"test": int(m.group(1))}))
    return sayfalar


# ---------------------------------------------------------------------------
# Görsel LLM ile sayfa okuma
# ---------------------------------------------------------------------------
ISTEM_GORSEL = """Bu, Türkiye'deki TYT sınavına ait bir soru kitapçığı sayfasıdır.
Görüntüdeki TÜM çoktan seçmeli soruları eksiksiz ve aslına sadık biçimde çıkar.
Yardım için sayfanın PDF metin katmanı da aşağıda; harfleri/sayıları oradan doğrula,
ama düzeni (hangi metin hangi soruya, hangi seçenek hangi harfe ait) GÖRÜNTÜDEN belirle.
Şekil, grafik, harita, görsel seçenek vb. varsa ve soru onsuz çözülemiyorsa
"gorsel_gerekli": true yap ve "gorsel_aciklama" alanında şekli, çözmeye yetecek
ayrıntıda (sayılar, etiketler, konumlar) betimle.
"""

ISTEM_METIN = """Aşağıda Türkiye'deki TYT sınavına ait bir soru kitapçığı sayfasının PDF metin
katmanı var. Metin iki sütundan çıkarıldığı için dağınık olabilir: soru numaraları
("1.", "2.") ve seçenek etiketleri ("A)" ... "E)") bazen metinden ayrı, toplu halde
gelir; seçenek metinleri ise sırasıyla A, B, C, D, E'ye karşılık gelir. Altı çizili
yerleri gösteren I, II, III... işaretleri ayrı satırlara düşmüş olabilir.
Sayfadaki TÜM çoktan seçmeli soruları eksiksiz ve aslına sadık biçimde yeniden kur.
Sayfada {gorsel_sayisi} gömülü görsel var. Soru bir şekle, grafiğe, haritaya, tabloya
veya görsel seçeneklere dayanıyor ve gerekli bilgi metinde YOKSA "gorsel_gerekli": true
yap (betimleme uydurma, "gorsel_aciklama" boş kalsın). Emin değilsen true yap.
"""

ISTEM_KURALLAR = """
Kurallar:
- "X. ve Y. soruları aşağıdaki bilgilere göre cevaplayınız" gibi ortak metinleri
  her iki sorunun "soru" alanına da tam olarak yaz.
- Altı çizili ifadeleri __böyle__ işaretle. Numaralanmış yerleri (I), (II) ... olarak
  ilgili kelimenin hemen arkasına koy. Boşlukları ---- olarak koru.
- Matematiği düz metinle yaz (ör. x^2, √3, 3/4, π). Tablo varsa satır satır metne dök.
- Şekle dayanmayan sorularda "gorsel_gerekli": false ve "gorsel_aciklama": "".
- Sayfada başlayıp sonraki sayfada devam eden yarım soru varsa "eksik": true yap.
- Cevabı ÇÖZME, yalnızca çıkar.
- "ders" alanı şunlardan biri olmalı: {dersler}

Yalnızca şu JSON'u döndür:
{{"sorular": [{{"no": <int>, "ders": "<str>", "soru": "<soru kökü ve gerekli tüm metin>",
  "secenekler": {{"A": "...", "B": "...", "C": "...", "D": "...", "E": "..."}},
  "gorsel_gerekli": <bool>, "gorsel_aciklama": "<str>", "eksik": <bool>}}]}}

--- PDF METİN KATMANI ---
{metin}"""


def gecerli_sorular(liste):
    """Model çıktısını doğrular; yapısı bozuk bir öğe varsa hata fırlatır."""
    if not isinstance(liste, list):
        raise ValueError("'sorular' liste değil")
    for q in liste:
        if not (isinstance(q, dict) and isinstance(q.get("secenekler"), dict)
                and isinstance(q.get("soru"), str)):
            raise ValueError(f"bozuk öğe: {str(q)[:60]}")
        q["no"] = int(str(q["no"]).strip(". "))
    return liste


async def sayfa_oku(cli, sem, doc_yol, sayfa_no, dersler):
    ad = os.path.splitext(os.path.basename(doc_yol))[0]
    onb = f"{ONBELLEK}/{ad}_s{sayfa_no:03d}.json"
    if os.path.exists(onb):
        with open(onb, encoding="utf-8") as f:
            return json.load(f)
    async with sem:
        doc = pymupdf.open(doc_yol)
        sayfa = doc[sayfa_no]
        kurallar = ISTEM_KURALLAR.format(dersler=", ".join(dersler), metin=sayfa.get_text())
        if CIKARICI_GORSEL:
            png = sayfa.get_pixmap(dpi=150).tobytes("png")
            mesajlar = [{"role": "user", "content": [
                {"type": "text", "text": ISTEM_GORSEL + kurallar},
                {"type": "image_url", "image_url": {"url": png_data_url(png)}},
            ]}]
        else:
            bas = ISTEM_METIN.format(gorsel_sayisi=len(sayfa.get_images()))
            mesajlar = [{"role": "user", "content": bas + kurallar}]
        sonuc = None
        for deneme in range(3):  # bozuk JSON / yapı gelirse aynı sayfayı yeniden iste
            try:
                metin, _ = await sohbet(cli, CIKARICI_MODEL, mesajlar, json_modu=True)
                sonuc = gecerli_sorular(json_ayikla(metin)["sorular"])
                break
            except Exception as e:
                print(f"  X {ad} s{sayfa_no} (deneme {deneme + 1}): "
                      f"{e.__class__.__name__}: {str(e)[:120]}")
        if sonuc is None:
            return None  # önbelleğe yazma; tekrar çalıştırınca yeniden denenir
    os.makedirs(ONBELLEK, exist_ok=True)
    with open(onb, "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=1)
    print(f"  ok {ad} s{sayfa_no}: {len(sonuc)} soru")
    return sonuc


# ---------------------------------------------------------------------------
async def main(arg):
    cli = None if arg.sadece_anahtar else istemci()
    sem = asyncio.Semaphore(arg.paralel)
    tum, uyarilar = [], Counter()

    for yol, bilgi in kaynaklar():
        if arg.dosya and arg.dosya not in yol:
            continue
        doc = pymupdf.open(yol)
        if bilgi["kaynak"] == "osym":
            anahtar, anahtar_s = osym_anahtar(doc)
            dagilim = Counter(b for b, _ in anahtar)
            print(f"{yol}: anahtar s{anahtar_s} -> {dict(dagilim)}")
        else:
            anahtar, anahtar_s = meb_anahtar(doc)
            print(f"{yol}: anahtar s{anahtar_s} -> {len({t for t, _ in anahtar})} test, "
                  f"{len(anahtar)} cevap")
        if arg.sadece_anahtar:
            continue

        sayfalar = soru_sayfalari(doc, bilgi, anahtar_s)
        gorevler = []
        for s, baglam in sayfalar:
            dersler = (OSYM_BOLUM_DERSLER[baglam["bolum"]] if bilgi["kaynak"] == "osym"
                       else [bilgi["ders"]])
            gorevler.append(sayfa_oku(cli, sem, yol, s, dersler))
        sonuclar = await asyncio.gather(*gorevler)

        gorulen = set()
        for (s, baglam), sorular in zip(sayfalar, sonuclar):
            if sorular is None:
                uyarilar["okunamayan_sayfa"] += 1
                continue
            for q in sorular:
                no = int(q["no"])
                if bilgi["kaynak"] == "osym":
                    k = (baglam["bolum"], no)
                    sid = f"osym-{bilgi['yil']}-{baglam['bolum']}-{no:02d}"
                else:
                    k = (baglam["test"], no)
                    sid = f"meb-{bilgi['ders']}-t{baglam['test']:02d}-{no:02d}"
                if k in gorulen:
                    uyarilar["tekrar_eden_no"] += 1
                    continue
                gorulen.add(k)
                if k not in anahtar:
                    uyarilar["anahtarda_yok"] += 1
                    continue
                if q.get("eksik"):
                    uyarilar["yarim_soru"] += 1
                    continue
                if set(q.get("secenekler", {})) != set(SIKLAR):
                    uyarilar["secenek_eksik"] += 1
                    continue
                tum.append({
                    "id": sid, **bilgi, **baglam, "no": no,
                    "ders": q.get("ders") or bilgi.get("ders"),
                    "soru": q["soru"], "secenekler": q["secenekler"],
                    "gorsel_gerekli": bool(q.get("gorsel_gerekli")),
                    "gorsel_aciklama": q.get("gorsel_aciklama", ""),
                    "cevap": anahtar[k], "sayfa": s,
                })
        kayip = len(anahtar) - sum(1 for _ in gorulen if _ in anahtar)
        if kayip:
            print(f"  ! {yol}: anahtardaki {kayip} soru sayfalardan çıkarılamadı")

    if arg.sadece_anahtar:
        return
    jsonl_yaz(SORULAR, tum)
    print(f"\n{SORULAR}: {len(tum)} soru")
    print("rol      :", dict(Counter(q["rol"] for q in tum)))
    print("ders     :", dict(Counter(q["ders"] for q in tum)))
    print("gorselli :", sum(q["gorsel_gerekli"] for q in tum))
    print("elenen   :", dict(uyarilar))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sadece-anahtar", action="store_true")
    ap.add_argument("--dosya", help="yalnızca adında bu geçen PDF (ör. tyt_2024)")
    ap.add_argument("--paralel", type=int, default=8)
    asyncio.run(main(ap.parse_args()))
