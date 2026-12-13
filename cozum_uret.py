"""
ADIM 2: Her eğitim sorusunun FOTOĞRAFINI DeepSeek'e gönderip çözüm adımlarını alma.

    python cozum_uret.py --limit 5     # önce küçük deneme
    python cozum_uret.py               # tamamı

Girdi : veri/soru_resimleri/<id>.png  (soru_kirp.py üretir)
Çıktı : veri/cozumler_resimli.jsonl   (her satır = bir sorunun tek çözümü)
Her soruya 1 çözüm, sıcaklık 0, en fazla 12.000 token (düşünme + cevap).
Yarıda kesilirse tekrar çalıştırın: çözülmüş sorular atlanır.

TEST SORULARI (2025, 2026) BU ADIMA ASLA GİRMEZ.
"""

import argparse
import asyncio
import os
import random
import time

from ortak import (COZUMLER, COZUCU_MODEL, KLASOR_VERI, SORULAR, cevap_ayikla, istemci,
                   jsonl_ekle, jsonl_oku, png_data_url, sohbet)

RESIMLER = f"{KLASOR_VERI}/soru_resimleri"
MAX_TOKEN = 12000
SICAKLIK = 0.0

SISTEM = """Sen TYT (Temel Yeterlilik Testi) sorularını çözen deneyimli bir öğretmensin.
Soruyu Türkçe olarak, bir öğrencinin takip edebileceği kısa ve net adımlarla çöz.

Kurallar:
- Soru metnini ve seçenekleri AYNEN TEKRAR ETME; seçeneklere harfleriyle atıf yap
  (ör. "B seçeneğindeki ifade..."). Gerekirse yalnızca kısa alıntı yap.
- Her adım numaralı olsun: "Adım 1: ...", "Adım 2: ...".
- Gerektiğinde yanlış seçeneklerin neden elendiğini kısaca açıkla.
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
                    {"type": "text", "text": "Bu TYT sorusunu çöz."},
                    {"type": "image_url", "image_url": {"url": png_data_url(resim)}},
                ]},
            ], sicaklik=SICAKLIK, dusunme_dondur=True, max_tokens=MAX_TOKEN)
        except Exception as e:
            print(f"  X {soru['id']}: {e.__class__.__name__}: {str(e)[:120]}")
            return
    tahmin = cevap_ayikla(metin)
    jsonl_ekle(COZUMLER, {
        "id": soru["id"], "ders": soru["ders"], "model": COZUCU_MODEL,
        "cozum": metin, "dusunme": dusunme, "tahmin": tahmin, "cevap": soru["cevap"],
        "dogru_mu": tahmin == soru["cevap"],
        "kesildi": kullanim.get("completion_tokens", 0) >= MAX_TOKEN,
        "sure_sn": round(time.time() - t0, 1), "token": kullanim,
    })


async def main(arg):
    sorular = [q for q in jsonl_oku(SORULAR) if q["rol"] == "egitim"]
    resimsiz = [q["id"] for q in sorular if not os.path.exists(f"{RESIMLER}/{q['id']}.png")]
    sorular = [q for q in sorular if q["id"] not in set(resimsiz)]
    random.Random(0).shuffle(sorular)  # --limit tüm derslerden örneklesin
    if arg.limit:
        sorular = sorular[:arg.limit]

    bitenler = {c["id"] for c in jsonl_oku(COZUMLER)}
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

    c = jsonl_oku(COZUMLER)
    if c:
        print(f"\ntoplam {len(c)} çözüm | doğru {sum(x['dogru_mu'] for x in c) / len(c):.1%} | "
              f"cevapsız {sum(x['tahmin'] is None for x in c)} | kesilen {sum(x['kesildi'] for x in c)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--paralel", type=int, default=48)
    asyncio.run(main(ap.parse_args()))
