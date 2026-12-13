"""
ADIM 3: SFT veri setlerini hazırlama (düz ve tersten AYRI veri setleri).

    python veri_seti_hazirla.py

Girdi : veri/cozumler_resimli.jsonl   (düz çözümler)
        veri/cozumler_tersten.jsonl   (tersten çözümler)
        veri/soru_resimleri/<id>.png
Çıktı : veri/sft/duz_egitim.jsonl      veri/sft/duz_dogrulama.jsonl
        veri/sft/tersten_egitim.jsonl  veri/sft/tersten_dogrulama.jsonl
        veri/sft/istatistik.json       (rapor için sayılar)
ÖZEL: Düşünme metinleri soru metnini aynen aktarıyor -> bu dosyalar HF'ye YÜKLENMEZ.

Kararlar:
- Yalnızca doğru çözümler (son şık == cevap anahtarı) ve token sınırında kesilmemiş olanlar.
- UZLAŞI FİLTRESİ (ensemble, A yöntemi): düz ve tersten çözüm, aynı öğretmenin iki farklı
  istemle çalışan iki üyesidir. Bir soru ancak İKİ ÜYE DE aynı (ve anahtarla tutan) cevabı
  verdiyse veriye girer. Sonuç: iki set AYNI soruları içerir; aralarındaki tek fark çözüm
  stilidir (adil karşılaştırma). Yalnız bir üyenin tutturduğu sorular elenir.
- Çözüm metni normallestir.py ile tek biçime getirilir (LaTeX/markdown temizliği,
  "Adım N:" başlıkları, sonda tek "Cevap: X").
- Düşünme modu AÇIK: DeepSeek'in düşünme metni asistan mesajının "reasoning_content"
  alanına konur. Qwen3.5 sohbet şablonu bunu "<think>\\n...\\n</think>\\n\\n<çözüm>" diye
  yazar. Düşünme metni normalleştirilmez (İngilizce karalama notları; LaTeX neredeyse yok).
- Sistem ve kullanıcı mesajı iki sette AYNI. Testte de (eğitilmemiş model dahil) aynı
  mesajlar kullanılır.
- Doğrulama kümesi: kimliğin md5 özetine göre ~%5 (iki sette aynı sorular).
  2025/2026 test soruları hiçbir dosyaya girmez.

Biçim (TRL görsel SFT biçimi; resim yolu proje köküne göre):
  {"id", "ders", "kaynak", "yontem", "cevap", "images": ["veri/soru_resimleri/<id>.png"],
   "messages": [system, user(resim + metin), assistant(çözüm + reasoning_content)],
   "ds_cikti_token": DeepSeek'in çıktı token sayısı (düşünme + çözüm; Qwen'de biraz farklı)}
"""

import hashlib
import json
import os
import re
from collections import Counter

from normallestir import cozum_normallestir
from ortak import COZUMLER, KLASOR_VERI, SORULAR, cevap_ayikla, jsonl_oku, jsonl_yaz

KAYNAKLAR = {"duz": COZUMLER, "tersten": f"{KLASOR_VERI}/cozumler_tersten.jsonl"}
RESIMLER = f"{KLASOR_VERI}/soru_resimleri"
CIKTI = f"{KLASOR_VERI}/sft"
DOGRULAMA_BOLEN = 20          # 1/20 = %5

SISTEM = ("Sen TYT (Temel Yeterlilik Testi) sorularını çözen deneyimli bir öğretmensin. "
          "Soruyu Türkçe olarak, numaralı adımlarla (Adım 1:, Adım 2:, ...) çöz. "
          "Son satıra yalnızca şunu yaz: Cevap: <A/B/C/D/E>")
KULLANICI = "Bu TYT sorusunu çöz."

LATEX = re.compile(r"\\[A-Za-z]+|\\[()\[\]]")
CEVAP_SATIRI = re.compile(r"(?im)^cevap:")


def dogrulama_mi(soru_id):
    return int(hashlib.md5(soru_id.encode()).hexdigest(), 16) % DOGRULAMA_BOLEN == 0


def ornek(c, soru, yontem, cozum):
    return {
        "id": c["id"], "ders": c["ders"], "kaynak": soru["kaynak"], "yontem": yontem,
        "cevap": c["cevap"],
        "images": [f"{RESIMLER}/{c['id']}.png"],
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": SISTEM}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": KULLANICI}]},
            {"role": "assistant", "content": [{"type": "text", "text": cozum}],
             "reasoning_content": c["dusunme"].strip()},
        ],
        "ds_cikti_token": c["token"].get("completion_tokens", 0),
    }


def dagilim(degerler):
    d = sorted(degerler)
    if not d:
        return {}
    return {"ort": round(sum(d) / len(d)), "medyan": d[len(d) // 2],
            "p90": d[int(len(d) * 0.9)], "p99": d[int(len(d) * 0.99)], "en_buyuk": d[-1]}


def adaylar(yontem, yol, sorular):
    """Tek üyenin geçerli örnekleri: {id: (örnek, ham_çözüm)} ve elenme sayıları."""
    gecerli, elenen = {}, Counter()
    for c in jsonl_oku(yol):
        soru = sorular.get(c["id"])
        if soru is None or soru["rol"] != "egitim":
            elenen["test_ya_da_bilinmeyen"] += 1     # olmaması gerekir
            continue
        if not c["dogru_mu"]:
            elenen["yanlis_ya_da_cevapsiz"] += 1
            continue
        if c["kesildi"]:
            elenen["token_sinirinda_kesilen"] += 1
            continue
        if not c["dusunme"].strip():
            elenen["dusunmesi_bos"] += 1
            continue
        if not os.path.exists(f"{RESIMLER}/{c['id']}.png"):
            elenen["resimsiz"] += 1
            continue
        cozum = cozum_normallestir(c["cozum"], cevap=c["cevap"])
        govde = CEVAP_SATIRI.split(cozum)[0].strip()
        if len(govde) < 20:
            elenen["normallestirme_sonrasi_bos"] += 1
            continue
        if cevap_ayikla(cozum) != c["cevap"] or len(CEVAP_SATIRI.findall(cozum)) != 1:
            elenen["normallestirme_sonrasi_cevap_bozuk"] += 1
            continue
        gecerli[c["id"]] = (ornek(c, soru, yontem, cozum), c["cozum"])
    return gecerli, elenen


def yaz_ve_say(yontem, secilen, elenen):
    egitim = [o for o, _ in secilen if not dogrulama_mi(o["id"])]
    dogrulama = [o for o, _ in secilen if dogrulama_mi(o["id"])]
    jsonl_yaz(f"{CIKTI}/{yontem}_egitim.jsonl", egitim)
    jsonl_yaz(f"{CIKTI}/{yontem}_dogrulama.jsonl", dogrulama)

    hepsi = [o for o, _ in secilen]
    hamlar = [h for _, h in secilen]
    cozumler = [o["messages"][2]["content"][0]["text"] for o in hepsi]
    dusunmeler = [o["messages"][2]["reasoning_content"] for o in hepsi]
    tokenler = [o["ds_cikti_token"] for o in hepsi]
    n = max(len(hepsi), 1)
    return {
        "egitim": len(egitim), "dogrulama": len(dogrulama), "toplam": len(hepsi),
        "elenen": dict(elenen),
        "ders": dict(Counter(o["ders"] for o in hepsi).most_common()),
        "kaynak": dict(Counter(o["kaynak"] for o in hepsi)),
        "cevap_sikki": dict(sorted(Counter(o["cevap"] for o in hepsi).items())),
        "normallestirme": {
            "latex_iceren_once": sum(bool(LATEX.search(h)) for h in hamlar),
            "latex_iceren_sonra": sum(bool(LATEX.search(c)) for c in cozumler),
            "markdown_kalin_once": sum("**" in h for h in hamlar),
            "markdown_kalin_sonra": sum("**" in c for c in cozumler),
            "adim1_olmayan": sum("Adım 1:" not in c for c in cozumler),
            "ort_karakter_once": round(sum(map(len, hamlar)) / n),
            "ort_karakter_sonra": round(sum(map(len, cozumler)) / n),
        },
        "cozum_karakter": dagilim(len(s) for s in cozumler),
        "dusunme_karakter": dagilim(len(s) for s in dusunmeler),
        "ds_cikti_token": dagilim(tokenler),
        "ds_cikti_token_4096_ustu": sum(t > 4096 for t in tokenler),
        "ds_cikti_token_8192_ustu": sum(t > 8192 for t in tokenler),
    }


def main():
    sorular = {q["id"]: q for q in jsonl_oku(SORULAR)}
    os.makedirs(CIKTI, exist_ok=True)

    uyeler = {y: adaylar(y, yol, sorular) for y, yol in KAYNAKLAR.items()}
    # Uzlaşı: iki üyenin de geçerli (doğru) örneği olan sorular
    ortak = set.intersection(*(set(g) for g, _ in uyeler.values()))

    istatistik = {"uzlasi": {
        "ortak_soru": len(ortak),
        **{f"{y}_gecerli": len(g) for y, (g, _) in uyeler.items()},
        **{f"yalniz_{y}_dogru": len(set(g) - ortak) for y, (g, _) in uyeler.items()},
    }}
    for yontem, (gecerli, elenen) in uyeler.items():
        elenen["uzlasi_yok_oteki_uye_yanlis"] = len(set(gecerli) - ortak)
        secilen = [gecerli[i] for i in sorted(ortak)]
        istatistik[yontem] = yaz_ve_say(yontem, secilen, elenen)

    with open(f"{CIKTI}/istatistik.json", "w", encoding="utf-8") as f:
        json.dump(istatistik, f, ensure_ascii=False, indent=1)

    print("uzlaşı:", istatistik["uzlasi"])
    for yontem in KAYNAKLAR:
        s = istatistik[yontem]
        print(f"\n== {yontem}: eğitim {s['egitim']} + doğrulama {s['dogrulama']} = {s['toplam']}")
        print("  elenen      :", s["elenen"])
        print("  normalleştir:", s["normallestirme"])
        print("  ders        :", s["ders"])
        print("  şık         :", s["cevap_sikki"])
        print("  düşünme kr. :", s["dusunme_karakter"])
        print("  DS token    :", s["ds_cikti_token"],
              f"| >4096: {s['ds_cikti_token_4096_ustu']} | >8192: {s['ds_cikti_token_8192_ustu']}")
    print(f"\nçıktı: {CIKTI}/  (istatistik.json dahil)")


if __name__ == "__main__":
    main()
