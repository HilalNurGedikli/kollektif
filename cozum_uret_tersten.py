"""
ADIM 2b: Aynı sorulara İKİNCİ bir çözüm, bu kez TERSTEN (sondan geriye) akıl yürütme ile.

    python cozum_uret_tersten.py --limit 5     # önce küçük deneme
    python cozum_uret_tersten.py               # tamamı

cozum_uret.py ile aynı kurulum: aynı model, aynı sorular (fotoğraf), soru başına
1 çözüm, sıcaklık 0, en fazla 12.000 token. Tek fark sistem mesajı (prompt):
model, sorunun istediği sonuçtan / seçeneklerden başlayıp verilenlere doğru
geriye akıl yürütür. Doğru cevap modele VERİLMEZ.

Girdi : veri/soru_resimleri/<id>.png
Çıktı : veri/cozumler_tersten.jsonl
Yarıda kesilirse tekrar çalıştırın: çözülmüş sorular atlanır.

TEST SORULARI (2025, 2026) BU ADIMA ASLA GİRMEZ.
"""

import argparse
import asyncio
import os
import random
import time

from ortak import (COZUCU_MODEL, KLASOR_VERI, SORULAR, cevap_ayikla, istemci,
                   jsonl_ekle, jsonl_oku, png_data_url, sohbet)

RESIMLER = f"{KLASOR_VERI}/soru_resimleri"
CIKTI = f"{KLASOR_VERI}/cozumler_tersten.jsonl"
MAX_TOKEN = 12000
SICAKLIK = 0.0

SISTEM = """Sen TYT (Temel Yeterlilik Testi) sorularını çözen deneyimli bir öğretmensin.
Bu soruyu TERSTEN DÜŞÜNEREK çöz: sorunun senden istediği sonuçtan başla ve
verilenlere doğru geriye akıl yürüt.

ZORUNLU YAPI (soru kolay olsa bile bu yapıya uy):
- "Adım 1: Hedef: ..." — sorunun tam olarak neyi istediğini yaz (aranan değer,
  ifade ya da yargı). Bu adımda hiçbir hesap ya da sonuç verme.
- Sonraki her adım "Bunun için gereken: ..." ile başlasın: bir önceki adımdaki
  hedefe ulaşmak için neyin bilinmesi/sağlanması gerektiğini söyle, sonra onu
  soruda verilen bilgilerden bul. Zincir hedeften verilenlere doğru GERİYE gitsin.
- Bilgi/yorum sorularında geriye gitmenin yolu seçeneklerdir: "Bunun için gereken:
  B doğru olsaydı soruda ... olmalıydı" diye her seçeneği sonucundan geriye sına,
  sorudaki bilgilerle çelişenleri ele.
- Cevabı tahmin edip sonra gerekçe uydurma; her adım sorudaki bilgilere dayanmalı.
- Son adımda zinciri hedefe bağla: bulunanlar Adım 1'deki hedefi nasıl karşılıyor.

Kurallar:
- Soruyu Türkçe olarak, bir öğrencinin takip edebileceği kısa ve net adımlarla çöz.
- Soru metnini ve seçenekleri AYNEN TEKRAR ETME; seçeneklere harfleriyle atıf yap
  (ör. "B seçeneğindeki ifade..."). Gerekirse yalnızca kısa alıntı yap.
- Her adım numaralı olsun: "Adım 1: ...", "Adım 2: ...".
- Son satıra yalnızca şunu yaz: Cevap: <A/B/C/D/E>"""


async def tek_cozum(cli, sem, soru):
    with open(f"{RESIMLER}/{soru['id']}.png", "rb") as f:
        resim = f.read()
    async with sem:
        t0 = time.time()
        try:
            metin, kullanim, dusunme = await sohbet(cli, COZUCU_MODEL, [
                {"role": "system", "content": SISTEM},
                {"role": "user", "content": [
                    {"type": "text", "text": "Bu TYT sorusunu tersten düşünerek çöz."},
                    {"type": "image_url", "image_url": {"url": png_data_url(resim)}},
                ]},
            ], sicaklik=SICAKLIK, dusunme_dondur=True, max_tokens=MAX_TOKEN)
        except Exception as e:
            print(f"  X {soru['id']}: {e.__class__.__name__}: {str(e)[:120]}")
            return
    tahmin = cevap_ayikla(metin)
    jsonl_ekle(CIKTI, {
        "id": soru["id"], "ders": soru["ders"], "model": COZUCU_MODEL, "yontem": "tersten",
        "cozum": metin, "dusunme": dusunme, "tahmin": tahmin, "cevap": soru["cevap"],
        "dogru_mu": tahmin == soru["cevap"],
        "kesildi": kullanim.get("completion_tokens", 0) >= MAX_TOKEN,
        "sure_sn": round(time.time() - t0, 1), "token": kullanim,
    })


async def main(arg):
    sorular = [q for q in jsonl_oku(SORULAR) if q["rol"] == "egitim"]
    resimsiz = {q["id"] for q in sorular if not os.path.exists(f"{RESIMLER}/{q['id']}.png")}
    sorular = [q for q in sorular if q["id"] not in resimsiz]
    random.Random(0).shuffle(sorular)  # cozum_uret.py ile aynı sıra
    if arg.limit:
        sorular = sorular[:arg.limit]

    bitenler = {c["id"] for c in jsonl_oku(CIKTI)}
    gorevler = [q for q in sorular if q["id"] not in bitenler]
    print(f"{len(sorular)} soru ({len(resimsiz)} resimsiz atlandı) -> {len(gorevler)} yeni istek "
          f"({len(bitenler)} zaten çözülmüş)")

    cli = istemci()
    sem = asyncio.Semaphore(arg.paralel)
    t0, biten = time.time(), 0
    for f in asyncio.as_completed([tek_cozum(cli, sem, q) for q in gorevler]):
        await f
        biten += 1
        if biten % 100 == 0 or biten == len(gorevler):
            hiz = biten / (time.time() - t0)
            kalan = (len(gorevler) - biten) / max(hiz, 1e-9) / 60
            print(f"  {biten}/{len(gorevler)}  {hiz:.2f} istek/sn  ~{kalan:.0f} dk kaldı")

    c = jsonl_oku(CIKTI)
    if c:
        print(f"\ntoplam {len(c)} çözüm | doğru {sum(x['dogru_mu'] for x in c) / len(c):.1%} | "
              f"cevapsız {sum(x['tahmin'] is None for x in c)} | kesilen {sum(x['kesildi'] for x in c)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--paralel", type=int, default=48)
    asyncio.run(main(ap.parse_args()))
