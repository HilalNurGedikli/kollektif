"""
Her soruyu PDF'ten ayrı bir resim olarak kırpar.

    python soru_kirp.py                 # tüm sorular
    python soru_kirp.py --dosya tyt_2024

Girdi : veri/sorular.jsonl  (hangi soru hangi sayfada: id, sayfa, no)
Çıktı : veri/soru_resimleri/<id>.png   (ÖZEL: telifli, HF'ye yüklenmez)
        veri/soru_resimleri/_rapor.json (kırpılamayanlar)

Yöntem: Sayfada soru numaraları ("12.") iki sütunda sabit x konumunda durur.
Bir sorunun alanı = kendi numarasından, aynı sütundaki bir sonraki numaraya
kadar. Sütundaki ilk soru, başlığın altındaki ilk içerikten başlar (ortak
giriş metni varsa onu da içerir). "3. ve 4. soruları ... göre cevaplayınız"
gibi ortak metinler, ilgili her sorunun resminin üstüne eklenir.
"""

import argparse
import json
import os
import re
from collections import defaultdict

import pymupdf

from ortak import KLASOR_VERI, SORULAR, jsonl_oku

CIKTI = f"{KLASOR_VERI}/soru_resimleri"
DPI = 150

BASLIK = re.compile(r"TYT/|TARAMA\s+TEST|ORTAÖĞRET|Bu testte|Cevaplarınızı|"
                    r"TÜRKÇE TESTİ|SOSYAL BİLİMLER TESTİ|TEMEL MATEMATİK TESTİ|"
                    r"FEN BİLİMLERİ TESTİ", re.IGNORECASE)
ALTBILGI = re.compile(r"Diğer sayfaya|^\s*\d{1,3}\s*$|^\s*Ö\s*S\s*Y\s*M\s*$|"
                      r"telif hakları|ORTAÖĞRET", re.IGNORECASE)
ORTAK_GIRIS = re.compile(r"(\d{1,2})\s*\.?\s*(?:ve|-|–|ile)\s*(\d{1,2})\s*\.?\s*"
                         r"soruları", re.IGNORECASE)
NUMARA = re.compile(r"^(\d{1,2})\.(?:\s|$)")


def satirlar(sayfa):
    """[(metin, bbox)] satır düzeyinde."""
    out = []
    for b in sayfa.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            t = "".join(s["text"] for s in l["spans"])
            if t.strip():
                out.append((t, pymupdf.Rect(l["bbox"])))
    return out


def sayfa_duzeni(sayfa):
    """Sütun sınırları, başlık altı, alt bilgi üstü ve soru numarası konumları."""
    w, h = sayfa.rect.width, sayfa.rect.height
    orta = w / 2
    sat = satirlar(sayfa)

    ust = max([r.y1 for t, r in sat if BASLIK.search(t) and r.y1 < h * 0.25] or [40]) + 2
    alt = min([r.y0 for t, r in sat if ALTBILGI.search(t) and r.y0 > h * 0.85] or [h - 15]) - 2
    # Sayfa altındaki yatay ayırıcı çizgi (alt bilgi) içerik sayılmasın
    cizgiler = [d["rect"].y0 for d in sayfa.get_drawings()
                if d["rect"].height < 3 and d["rect"].width > w * 0.3 and d["rect"].y0 > h * 0.8]
    if cizgiler:
        alt = min(alt, min(cizgiler) - 2)

    # İçerik kutuları: metin satırları + görseller + çizimler (şekiller)
    kutular = [r for t, r in sat]
    kutular += [r for img in sayfa.get_images(full=True) for r in sayfa.get_image_rects(img[0])]
    kutular += [d["rect"] for d in sayfa.get_drawings() if d["rect"].width < w * 0.9]
    kutular = [r for r in kutular if r.y0 >= ust - 1 and r.y1 <= alt + 1 and not r.is_empty]

    numaralar = []
    for t, r in sat:
        m = NUMARA.match(t.strip())
        if m and r.y0 > ust - 1 and r.y1 < alt and not BASLIK.search(t):
            sutun = 0 if r.x0 < orta else 1
            numaralar.append({"no": int(m.group(1)), "sutun": sutun, "y": r.y0, "x": r.x0})
    # Aynı sütunda en solda duranlar soru numarasıdır (içerideki "1." gibi maddeleri ele)
    for s in (0, 1):
        xs = [n["x"] for n in numaralar if n["sutun"] == s]
        if xs:
            xmin = min(xs)
            numaralar = [n for n in numaralar if n["sutun"] != s or n["x"] < xmin + 6]
    return {"w": w, "orta": orta, "ust": ust, "alt": alt, "kutular": kutular,
            "numaralar": numaralar, "satirlar": sat}


def sutun_x(d, sutun):
    return (18, d["orta"] - 2) if sutun == 0 else (d["orta"] + 2, d["w"] - 18)


def icerik_siki(d, sutun, y0, y1):
    """[y0, y1] aralığında sütundaki içeriğin gerçek alt/üst sınırı."""
    x0, x1 = sutun_x(d, sutun)
    k = [r for r in d["kutular"] if r.x0 >= x0 - 5 and r.x1 <= x1 + 5
         and r.y0 >= y0 - 1 and r.y1 <= y1 + 1]
    if not k:
        return None
    return pymupdf.Rect(x0, min(r.y0 for r in k) - 3, x1, max(r.y1 for r in k) + 3)


def soru_alani(d, no):
    """Sorunun kırpma dikdörtgeni ve (varsa) ortak giriş metninin dikdörtgeni."""
    adaylar = [n for n in d["numaralar"] if n["no"] == no]
    if len(adaylar) != 1:
        return None, None
    n = adaylar[0]
    ayni = sorted([m for m in d["numaralar"] if m["sutun"] == n["sutun"]], key=lambda m: m["y"])
    i = ayni.index(n)
    ilk = i == 0
    bas = d["ust"] if ilk else n["y"] - 2
    son = ayni[i + 1]["y"] - 3 if i + 1 < len(ayni) else d["alt"]
    alan = icerik_siki(d, n["sutun"], bas, son)

    # Ortak giriş: bu soruyu kapsayan "a. ve b. soruları" satırı başka bir sorunun
    # alanında kalıyorsa, girişten o sütundaki ilk numaraya kadar olan kısmı ekle.
    giris = None
    for t, r in d["satirlar"]:
        m = ORTAK_GIRIS.search(t)
        if m and int(m.group(1)) <= no <= int(m.group(2)) and not (alan and alan.contains(r)):
            s = 0 if r.x0 < d["orta"] else 1
            sonraki = [m2["y"] for m2 in d["numaralar"] if m2["sutun"] == s and m2["y"] > r.y0]
            giris = icerik_siki(d, s, r.y0 - 14, (min(sonraki) - 3) if sonraki else d["alt"])
    return alan, giris


def kaydet(doc, sayfa_no, parcalar, yol):
    """Bir veya birden çok kırpmayı alt alta tek PNG yapar (vektörden, kayıpsız)."""
    gen = max(p.width for p in parcalar)
    yuk = sum(p.height for p in parcalar) + 6 * (len(parcalar) - 1)
    yeni = pymupdf.open()
    sayfa = yeni.new_page(width=gen, height=yuk)
    y = 0
    for p in parcalar:
        sayfa.show_pdf_page(pymupdf.Rect(0, y, p.width, y + p.height), doc, sayfa_no, clip=p)
        y += p.height + 6
    sayfa.get_pixmap(dpi=DPI).save(yol)


def main(arg):
    os.makedirs(CIKTI, exist_ok=True)
    sorular = jsonl_oku(SORULAR)
    gruplar = defaultdict(list)
    for q in sorular:
        pdf = (f"ham_veri/osym/tyt_{q['yil']}.pdf" if q["kaynak"] == "osym"
               else f"ham_veri/meb/tarama_tyt_{q['id'].split('-')[1]}.pdf")
        if arg.dosya and arg.dosya not in pdf:
            continue
        gruplar[(pdf, q["sayfa"])].append(q)

    basarisiz, ortakli, n = [], 0, 0
    for (pdf, s), qs in sorted(gruplar.items()):
        doc = pymupdf.open(pdf)
        d = sayfa_duzeni(doc[s])
        for q in qs:
            alan, giris = soru_alani(d, q["no"])
            if alan is None:
                basarisiz.append({"id": q["id"], "pdf": pdf, "sayfa": s})
                continue
            parcalar = [giris, alan] if giris else [alan]
            ortakli += bool(giris)
            kaydet(doc, s, parcalar, f"{CIKTI}/{q['id']}.png")
            n += 1

    with open(f"{CIKTI}/_rapor.json", "w", encoding="utf-8") as f:
        json.dump({"kirpilan": n, "ortak_metinli": ortakli, "basarisiz": basarisiz},
                  f, ensure_ascii=False, indent=1)
    print(f"kırpılan: {n} | ortak metin eklenen: {ortakli} | kırpılamayan: {len(basarisiz)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dosya")
    main(ap.parse_args())
