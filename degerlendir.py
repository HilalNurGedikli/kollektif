"""
ADIM 5: Test (2025 + 2026 TYT) değerlendirmesi ve ENSEMBLE (B: çoğunluk oyu).

    python degerlendir.py hazirla                 # (yerelde) veri/test_sorulari.jsonl
    python degerlendir.py uret --model taban      # eğitilmemiş Qwen3.5-4B
    python degerlendir.py uret --model duz        # SFT-düz      (<cikti>/lora_duz/en_iyi)
    python degerlendir.py uret --model tersten    # SFT-tersten  (<cikti>/lora_tersten/en_iyi)
    python degerlendir.py ozet                    # doğruluk tabloları + çoğunluk oyu

Test kümesi: 2025 ve 2026 TYT (250 soru). Fotoğrafı kırpılamayan 2 soru
(osym-2026-SOS-12, osym-2026-SOS-14) çıkarıldı -> 248 soru. Test soruları hiçbir
eğitim adımına girmedi.

Girdi: soru fotoğrafı + eğitimdeki AYNI sistem ve kullanıcı mesajı (eğitim dosyasından
okunur); düşünme modu açık (şablon "<think>\\n" ile başlatır).
Örnekleme: Qwen3.5 model kartının düşünme modu ayarı (sıcaklık 1.0, top_p 0.95, top_k 20),
sabit seed. Düşünme modunda sıcaklık 0 tekrar döngülerine yol açabiliyor.
Cevap: "</think>" sonrasındaki son "Cevap: X". Düşünme token sınırı içinde bitmezse cevapsız.

ENSEMBLE (B): her soruda üç modelin cevabı oylanır; en az 2 oy alan şık seçilir. Oylar
dağılırsa (üçü farklı ya da cevapsızlar yüzünden çoğunluk yok) testten ÖNCE belirlenen kural:
SFT-düz'ün cevabı, o yoksa SFT-tersten, o da yoksa taban.
(Ensemble A, eğitim verisindeki uzlaşı filtresidir: veri_seti_hazirla.py.)

Çıktı: <cikti>/test/cevaplar_<model>.jsonl, ensemble.jsonl, ozet.json, ozet.md
Yarıda kalırsa aynı komutu tekrar çalıştırın: cevaplanmış sorular atlanır.
"""

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict

TEST = "veri/test_sorulari.jsonl"
MODELLER = ("taban", "duz", "tersten")
ONCELIK = ("duz", "tersten", "taban")          # oylar dağılırsa
ADLAR = {"taban": "Qwen3.5-4B (eğitilmemiş)", "duz": "SFT-düz", "tersten": "SFT-tersten",
         "ensemble": "Ensemble (çoğunluk oyu)"}

CEVAP_RE = re.compile(r"(?i:cevap)\s*[:：]?\s*\**\s*\(?\s*([A-E])\b")
YEDEK_RE = (re.compile(r"\\boxed\{\s*([A-E])\s*\}"),
            re.compile(r"(?i:answer)\s*(?:(?i:is)\s*)?[:：]?\s*\**\s*\(?\s*([A-E])\b"))


def jsonl(yol):
    if not os.path.exists(yol):
        return []
    with open(yol, encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def cevap_bul(metin):
    """Son cevap metnindeki şık: önce 'Cevap: X', yoksa \\boxed{X} / 'answer is X'."""
    for desen in (CEVAP_RE, *YEDEK_RE):
        bulunan = desen.findall(metin or "")
        if bulunan:
            return bulunan[-1]
    return None


# ---------------------------------------------------------------------------
def hazirla(a):
    sorular = jsonl("veri/sorular.jsonl")
    test, resimsiz = [], []
    for q in sorular:
        if q["rol"] != "test":
            continue
        resim = f"veri/soru_resimleri/{q['id']}.png"
        if not os.path.exists(resim):
            resimsiz.append(q["id"])
            continue
        test.append({"id": q["id"], "yil": q["yil"], "ders": q["ders"], "bolum": q.get("bolum"),
                     "no": q["no"], "cevap": q["cevap"], "images": [resim]})
    with open(TEST, "w", encoding="utf-8") as f:
        for q in test:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    print(f"{TEST}: {len(test)} soru | çıkarılan (fotoğrafsız): {resimsiz}")
    print("yıl :", dict(sorted(Counter(q["yil"] for q in test).items())))
    print("ders:", dict(Counter(q["ders"] for q in test).most_common()))


# ---------------------------------------------------------------------------
def uret(a):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    test = jsonl(os.path.join(a.kok, TEST))
    ornek = jsonl(os.path.join(a.kok, "veri/sft/duz_dogrulama.jsonl"))[0]
    sistem, kullanici = ornek["messages"][0], ornek["messages"][1]   # eğitimle birebir aynı

    klasor = os.path.join(a.cikti, "test")
    os.makedirs(klasor, exist_ok=True)
    yol = os.path.join(klasor, f"cevaplar_{a.model}.jsonl")
    biten = {k["id"] for k in jsonl(yol)}
    kalan = [q for q in test if q["id"] not in biten]
    if a.limit:
        kalan = kalan[:a.limit]
    print(f"model={a.model} | {len(test)} test sorusu, {len(biten)} hazır, {len(kalan)} kaldı")
    if not kalan:
        return

    if a.cihaz.startswith("cuda"):
        bicim = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        print("kart:", torch.cuda.get_device_name(), "| biçim:", bicim)
    else:
        bicim = torch.float32
    islemci = AutoProcessor.from_pretrained(a.temel)
    islemci.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(a.temel, dtype=bicim).to(a.cihaz)
    if a.model != "taban":
        from peft import PeftModel
        adaptor = a.adaptor or os.path.join(a.cikti, f"lora_{a.model}", "en_iyi")
        print("adaptör:", adaptor)
        model = PeftModel.from_pretrained(model, adaptor).merge_and_unload()
    model.eval()

    tok = islemci.tokenizer
    bitis = [tok.convert_tokens_to_ids("<|im_end|>")]
    if tok.eos_token_id is not None and tok.eos_token_id not in bitis:
        bitis.append(tok.eos_token_id)
    dolgu = tok.pad_token_id if tok.pad_token_id is not None else bitis[0]
    istem = islemci.apply_chat_template([sistem, kullanici], tokenize=False,
                                        add_generation_prompt=True)
    ornekleme = (dict(do_sample=True, temperature=a.sicaklik, top_p=0.95, top_k=20)
                 if a.sicaklik > 0 else dict(do_sample=False))

    t_bas, n_token, dogru, n = time.time(), 0, 0, 0
    for b in range(0, len(kalan), a.batch):
        grup = kalan[b:b + a.batch]
        resimler = [Image.open(os.path.join(a.kok, q["images"][0])).convert("RGB") for q in grup]
        girdi = islemci(text=[istem] * len(grup), images=resimler, padding=True,
                        return_tensors="pt").to(a.cihaz)
        torch.manual_seed(a.seed + len(biten) + b)
        with torch.no_grad():
            cikti = model.generate(**girdi, max_new_tokens=a.max_yeni, eos_token_id=bitis,
                                   pad_token_id=dolgu, **ornekleme)
        yeni = cikti[:, girdi["input_ids"].shape[1]:].tolist()
        with open(yol, "a", encoding="utf-8") as f:
            for q, ids in zip(grup, yeni):
                son = next((i for i, t in enumerate(ids) if t in bitis), None)
                kesildi = son is None
                ids = ids if kesildi else ids[:son]
                metin = tok.decode(ids, skip_special_tokens=False)
                dusunme, ayirac, cevap_metni = metin.partition("</think>")
                tahmin = cevap_bul(cevap_metni) if ayirac else None
                f.write(json.dumps({
                    "id": q["id"], "yil": q["yil"], "ders": q["ders"], "cevap": q["cevap"],
                    "model": a.model, "tahmin": tahmin, "dogru": tahmin == q["cevap"],
                    "cikti_token": len(ids), "kesildi": kesildi, "dusunme_bitti": bool(ayirac),
                    "cevap_metni": cevap_metni.strip(), "dusunme": dusunme.strip(),
                }, ensure_ascii=False) + "\n")
                n_token += len(ids)
                dogru += tahmin == q["cevap"]
                n += 1
        gecen = time.time() - t_bas
        print(f"  {len(biten) + n}/{len(test)} | bu oturum doğru {dogru}/{n} | "
              f"{n_token / gecen:.0f} tok/sn | ~{(len(kalan) - n) * gecen / n / 60:.0f} dk kaldı")


# ---------------------------------------------------------------------------
def oyla(tahminler):
    """{model: şık|None} -> (seçilen şık, oylama türü)."""
    oylar = Counter(t for t in tahminler.values() if t)
    sirali = oylar.most_common()
    if sirali and sirali[0][1] >= 2 and (len(sirali) == 1 or sirali[0][1] > sirali[1][1]):
        return sirali[0][0], ("oybirliği" if sirali[0][1] == len(tahminler) else "çoğunluk")
    for m in ONCELIK:
        if tahminler.get(m):
            return tahminler[m], "dağınık->" + m
    return None, "hepsi cevapsız"


def yuzde(d, n):
    return f"{100 * d / n:.1f}" if n else "-"


def ozet(a):
    test = jsonl(os.path.join(a.kok, TEST))
    klasor = os.path.join(a.cikti, "test")
    cevaplar = {m: {k["id"]: k for k in jsonl(os.path.join(klasor, f"cevaplar_{m}.jsonl"))}
                for m in MODELLER}
    mevcut = [m for m in MODELLER if len(cevaplar[m]) == len(test)]
    eksik = {m: len(test) - len(cevaplar[m]) for m in MODELLER if m not in mevcut}
    if eksik:
        print("UYARI: cevapları eksik modeller (özete alınmadı):", eksik)
    if not mevcut:
        return

    satirlar = []
    for q in test:
        s = {"id": q["id"], "yil": q["yil"], "ders": q["ders"], "cevap": q["cevap"]}
        tahminler = {m: cevaplar[m][q["id"]]["tahmin"] for m in mevcut}
        s.update({m: tahminler[m] for m in mevcut})
        if len(mevcut) >= 2:
            s["ensemble"], s["oylama"] = oyla(tahminler)
        satirlar.append(s)
    sutunlar = mevcut + (["ensemble"] if len(mevcut) >= 2 else [])

    def dogruluk(alt):
        return {m: sum(s[m] == s["cevap"] for s in alt) for m in sutunlar}

    sonuc = {"soru": len(satirlar), "modeller": sutunlar}
    genel = dogruluk(satirlar)
    sonuc["dogru"] = genel
    sonuc["dogruluk_yuzde"] = {m: round(100 * genel[m] / len(satirlar), 2) for m in sutunlar}
    sonuc["cevapsiz"] = {m: sum(s[m] is None for s in satirlar) for m in sutunlar}
    sonuc["ort_cikti_token"] = {m: round(sum(k["cikti_token"] for k in cevaplar[m].values())
                                         / len(test)) for m in mevcut}
    sonuc["kesilen"] = {m: sum(k["kesildi"] for k in cevaplar[m].values()) for m in mevcut}
    yil = defaultdict(list)
    ders = defaultdict(list)
    for s in satirlar:
        yil[s["yil"]].append(s)
        ders[s["ders"]].append(s)
    sonuc["yil"] = {y: {"n": len(v), **dogruluk(v)} for y, v in sorted(yil.items())}
    sonuc["ders"] = {d: {"n": len(v), **dogruluk(v)}
                     for d, v in sorted(ders.items(), key=lambda x: -len(x[1]))}
    if "ensemble" in sutunlar:
        sonuc["oylama_turu"] = dict(Counter(s["oylama"] for s in satirlar))
        sonuc["oylama_turune_gore_dogru"] = {
            t: f"{sum(s['ensemble'] == s['cevap'] for s in satirlar if s['oylama'] == t)}/{c}"
            for t, c in sonuc["oylama_turu"].items()}
        sonuc["en_az_biri_dogru"] = sum(any(s[m] == s["cevap"] for m in mevcut) for s in satirlar)
    if {"duz", "tersten"} <= set(mevcut):
        ayni = [s for s in satirlar if s["duz"] and s["duz"] == s["tersten"]]
        sonuc["duz_tersten_ayni_cevap"] = {
            "soru": len(ayni), "dogru": sum(s["duz"] == s["cevap"] for s in ayni)}

    with open(os.path.join(klasor, "ensemble.jsonl"), "w", encoding="utf-8") as f:
        for s in satirlar:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(os.path.join(klasor, "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(sonuc, f, ensure_ascii=False, indent=1)

    # ---- okunur tablo ----
    bas = "| | " + " | ".join(ADLAR[m] for m in sutunlar) + " |"
    ayr = "|---|" + "---|" * len(sutunlar)
    md = [f"## Test sonuçları ({len(satirlar)} soru, doğruluk %)", "", bas, ayr,
          "| **Genel** | " + " | ".join(f"**{yuzde(genel[m], len(satirlar))}**"
                                       for m in sutunlar) + " |"]
    for y, v in sonuc["yil"].items():
        md.append(f"| {y} ({v['n']}) | " + " | ".join(yuzde(v[m], v["n"]) for m in sutunlar) + " |")
    md.append("| Cevapsız (adet) | " + " | ".join(str(sonuc["cevapsiz"][m]) for m in sutunlar) + " |")
    md += ["", "### Ders bazında (doğruluk %)", "", bas.replace("| |", "| Ders (n) |"), ayr]
    for d, v in sonuc["ders"].items():
        md.append(f"| {d} ({v['n']}) | " + " | ".join(yuzde(v[m], v["n"]) for m in sutunlar) + " |")
    if "ensemble" in sutunlar:
        md += ["", f"Oylama türü: {sonuc['oylama_turu']}",
               f"Oylama türüne göre ensemble doğru: {sonuc['oylama_turune_gore_dogru']}",
               f"En az bir modelin doğru bildiği soru (üst sınır): {sonuc['en_az_biri_dogru']}"]
    if "duz_tersten_ayni_cevap" in sonuc:
        x = sonuc["duz_tersten_ayni_cevap"]
        md.append(f"SFT-düz ile SFT-tersten aynı cevabı verdiğinde: {x['dogru']}/{x['soru']} doğru")
    md.append(f"Ortalama çıktı tokenı: {sonuc['ort_cikti_token']} | kesilen: {sonuc['kesilen']}")
    metin = "\n".join(md)
    with open(os.path.join(klasor, "ozet.md"), "w", encoding="utf-8") as f:
        f.write(metin + "\n")
    print(metin)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("adim", choices=["hazirla", "uret", "ozet"])
    ap.add_argument("--model", choices=MODELLER)
    ap.add_argument("--temel", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--adaptor", help="varsayılan: <cikti>/lora_<model>/en_iyi")
    ap.add_argument("--kok", default=".")
    ap.add_argument("--cikti", default="/content/drive/MyDrive/kollektif_ciktilar")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-yeni", type=int, default=8192, help="düşünme + cevap token sınırı")
    ap.add_argument("--sicaklik", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cihaz", default=None)
    arg = ap.parse_args()
    if arg.adim == "uret":
        if not arg.model:
            ap.error("uret için --model gerekli")
        if arg.cihaz is None:
            import torch
            arg.cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    {"hazirla": hazirla, "uret": uret, "ozet": ozet}[arg.adim](arg)
