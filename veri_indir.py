"""
TYT Ensemble ödevi: ham PDF'leri indirme scripti (Colab'da çalıştırın)

Kullanım (Colab hücresinde):
    !python veri_indir.py

Ne yapar?
  1) ÖSYM TYT kitapçıklarını (2018-2026) indirir. Her kitapçığın sonunda cevap anahtarı vardır.
       - 2018-2024 -> EĞİTİM
       - 2025, 2026 -> TEST (eğitimde asla kullanılmaz)
  2) MEBİ TYT Tarama Testi kitaplarını (9 ders) indirmeyi dener -> EĞİTİM
  3) İnen her dosyanın gerçekten PDF olup olmadığını kontrol eder.
  4) Sonuçları 'ham_veri/manifest.json' dosyasına yazar.
     İndirilemeyen dosyaları sonda listeler; onları tarayıcıdan elle indirip
     aynı klasöre aynı isimle koyabilirsiniz.

Not: Linkleri ÖSYM/MEB sayfalarından ve arama sonuçlarından derledim.
"DOGRULANMADI" işaretli olanlar tahmindir; script çalışınca hangilerinin
gerçekten indiğini göreceksiniz.
"""

import json
import os
import time

import requests

KLASOR = "ham_veri"
HEADERS = {"User-Agent": "Mozilla/5.0 (egitim amacli veri indirme)"}

# ---------------------------------------------------------------------------
# 1) ÖSYM TYT temel soru kitapçıkları
#    rol: "egitim" veya "test"
#    yedek_url: ana link çalışmazsa denenecek alternatifler
# ---------------------------------------------------------------------------
OSYM = [
    {"yil": 2018, "rol": "egitim",
     "url": "https://dokuman.osym.gov.tr/pdfdokuman/2018/YKS/TYT_01072018.pdf"},
    {"yil": 2019, "rol": "egitim",
     "url": "https://osym.gov.tr/ykspdf/tyt_yks_2019_web.pdf",  # eski link, DOGRULANMADI
     "yedek_url": ["https://dokuman.osym.gov.tr/pdfdokuman/2019/YKS/TSK/tyt_yks_2019_web.pdf"]},
    {"yil": 2020, "rol": "egitim",
     "url": "https://dokuman.osym.gov.tr/pdfdokuman/2020/YKS/TSK/tyt_yks_2020.pdf"},
    {"yil": 2021, "rol": "egitim",
     "url": "https://dokuman.osym.gov.tr/pdfdokuman/2021/YKS/TSK/tyt_yks_2021.pdf"},
    {"yil": 2022, "rol": "egitim",
     "url": "https://dokuman.osym.gov.tr/pdfdokuman/2022/YKS/TSK/yks_2022_tyt.pdf"},
    {"yil": 2023, "rol": "egitim",
     "url": "https://dokuman.osym.gov.tr/pdfdokuman/2023/YKS/TSK/yks_tyt_2023_kitapcik_T23ky.pdf"},
    {"yil": 2024, "rol": "egitim",
     "url": "https://dokuman.osym.gov.tr/pdfdokuman/2024/YKS/TSK/yks_tyt_2024_kitapcik_T24kt.pdf"},
    {"yil": 2025, "rol": "test",
     "url": "https://dokuman.osym.gov.tr/pdfdokuman/2025/YKS/TSK/yks_tyt_2025_kitapcik_d250.pdf"},
    {"yil": 2026, "rol": "test",
     "url": "https://dokuman.osym.gov.tr/pdfdokuman/2026/YKS/TSK/yks_tyt_2026_kitapcik_d350.pdf",
     "yedek_url": ["https://cdn.osym.gov.tr/pdfdokuman/2026/YKS/TSK/yks_tyt_2026_kitapcik_d350.pdf"]},
]

# ---------------------------------------------------------------------------
# 2) MEBİ TYT Tarama Testi kitapları
#    Matematik linki doğrulandı; diğerleri aynı kalıpla TAHMİN edildi.
#    Çalışmayanları ogmmateryal.eba.gov.tr/mebi-tarama-testi-kitaplari
#    sayfasındaki "PDF Görüntüle" butonundan elle indirin.
# ---------------------------------------------------------------------------
MEB_KALIP = "https://ogm-large-cdn.eba.gov.tr/ogm-materyal/tarama/{kod}/{kod}.pdf"
MEB_DERSLER = {
    # İlk çalıştırmada çalışan kodlar başa alındı.
    "matematik": ["tyt-mat"],
    "turkce":    ["tyt-turkce"],
    "fizik":     ["tyt-fizik"],
    "kimya":     ["tyt-kimya"],
    "biyoloji":  ["tyt-bio", "tyt-biyo", "tyt-biyo-loji", "tyt-bilim", "tyt-biyoloji-1"],  # hâlâ tahmin
    "tarih":     ["tyt-tarih"],
    "cografya":  ["tyt-cog"],
    "felsefe":   ["tyt-fel"],
    "din":       ["tyt-dkab"],
}


def pdf_indir(url, hedef):
    """URL'yi indirir; gerçekten PDF ise kaydeder ve True döner."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=60)
    except requests.RequestException as e:
        return False, f"baglanti hatasi: {e.__class__.__name__}"
    if r.status_code != 200:
        return False, f"HTTP {r.status_code}"
    if not r.content.startswith(b"%PDF"):
        return False, "gelen dosya PDF degil (muhtemelen hata sayfasi)"
    with open(hedef, "wb") as f:
        f.write(r.content)
    return True, f"{len(r.content) / 1e6:.1f} MB"


def main():
    os.makedirs(f"{KLASOR}/osym", exist_ok=True)
    os.makedirs(f"{KLASOR}/meb", exist_ok=True)
    manifest, eksikler = [], []

    print("=== ÖSYM TYT kitapçıkları ===")
    for k in OSYM:
        hedef = f"{KLASOR}/osym/tyt_{k['yil']}.pdf"
        kayit = {"kaynak": "osym", "yil": k["yil"], "rol": k["rol"], "dosya": hedef}
        if os.path.exists(hedef):
            print(f"  {k['yil']}: zaten var, atlandi")
            manifest.append({**kayit, "durum": "var"})
            continue
        adaylar = ([k["url"]] if k["url"] else []) + k.get("yedek_url", [])
        basarili = False
        for url in adaylar:
            ok, mesaj = pdf_indir(url, hedef)
            print(f"  {k['yil']} ({k['rol']}): {'OK ' if ok else 'X  '} {mesaj}  <- {url}")
            if ok:
                manifest.append({**kayit, "url": url, "durum": "indi"})
                basarili = True
                break
            time.sleep(1)
        if not basarili:
            eksikler.append(f"ÖSYM {k['yil']} TYT  ->  {hedef}")
            manifest.append({**kayit, "durum": "eksik"})

    print("\n=== MEBİ TYT Tarama Testleri ===")
    for ders, kodlar in MEB_DERSLER.items():
        hedef = f"{KLASOR}/meb/tarama_tyt_{ders}.pdf"
        kayit = {"kaynak": "meb_tarama", "ders": ders, "rol": "egitim", "dosya": hedef}
        if os.path.exists(hedef):
            print(f"  {ders}: zaten var, atlandi")
            manifest.append({**kayit, "durum": "var"})
            continue
        basarili = False
        for kod in kodlar:
            url = MEB_KALIP.format(kod=kod)
            ok, mesaj = pdf_indir(url, hedef)
            print(f"  {ders}: {'OK ' if ok else 'X  '} {mesaj}  <- {url}")
            if ok:
                manifest.append({**kayit, "url": url, "durum": "indi"})
                basarili = True
                break
            time.sleep(1)
        if not basarili:
            eksikler.append(f"MEB tarama TYT {ders}  ->  {hedef}")
            manifest.append({**kayit, "durum": "eksik"})

    with open(f"{KLASOR}/manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\nManifest yazildi: {KLASOR}/manifest.json")
    if eksikler:
        print("\n>>> ELLE INDIRILMESI GEREKENLER (tarayicidan indirip bu isimle koyun):")
        for e in eksikler:
            print("   -", e)
        print("\n   ÖSYM: https://www.osym.gov.tr -> Sınavlar -> YKS -> "
              "'20XX-YKS Temel Soru Kitapçıkları ve Cevap Anahtarları' -> TYT PDF")
        print("   MEB : https://ogmmateryal.eba.gov.tr/mebi-tarama-testi-kitaplari -> 'PDF Görüntüle'")
        print("   Sonra scripti tekrar calistirin; var olan dosyalar atlanir.")
    else:
        print("\nHepsi indi.")


if __name__ == "__main__":
    main()