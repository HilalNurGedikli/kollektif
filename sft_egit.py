"""
ADIM 4: Qwen3.5-4B'yi LoRA ile SFT eğitimi (düşünme modu AÇIK). Colab GPU'da çalıştırın.

Colab hücreleri (sırayla):
    from google.colab import drive; drive.mount('/content/drive')
    !pip install -q -U transformers peft flash-linear-attention
    !mkdir -p /content/kollektif && cd /content/kollektif && unzip -q -o /content/drive/MyDrive/colab_paketi.zip
    %cd /content/kollektif
    !python sft_egit.py --set duz --deneme 3      # 3 adımlık deneme: bellek + süre tahmini
    !python sft_egit.py --set duz                 # tam eğitim
    !python sft_egit.py --set duz --devam         # Colab koparsa: kaldığı yerden
    !python sft_egit.py --set tersten

Girdi : veri/sft/<set>_egitim.jsonl, veri/sft/<set>_dogrulama.jsonl, veri/soru_resimleri/*.png
Çıktı : <cikti>/lora_<set>/          (varsayılan Drive: /content/drive/MyDrive/kollektif_ciktilar)
          son/      en son adaptör + durum.pt (--devam bunu okur)
          en_iyi/   doğrulama kaybı en düşük adaptör  <- test bunu kullanır
          gunluk.jsonl  adım adım eğitim / doğrulama kaybı (rapor grafiği)

Yöntem:
- Temel model dondurulur; dil modelinin tüm doğrusal katmanlarına LoRA eklenir
  (görsel kodlayıcıya eklenmez: fotoğrafı okumayı zaten biliyor).
- Kayıp yalnızca asistan kısmında: düşünme metni + </think> + çözüm + <|im_end|>.
  Sistem/kullanıcı mesajı, resim tokenları ve "<think>\\n" başlığı maskelenir
  (testte "<think>\\n" başlığını şablon kendisi ekler, model üretmez).
- Kelime dağarcığı 248 bin, örnekler 12 bin tokena kadar uzun: bütün logitler bir kerede
  hesaplansa ~13 GB tutar. Kayıp 1024 tokenlık parçalarla, geri yayılımda yeniden
  hesaplanarak bulunur (~1 GB).
- Her örnek kendi ortalama kaybıyla eşit ağırlıkta; --biriktir örnekte bir güncelleme
  (cihaz başına 1 örnek: uzunluklar çok farklı, dolgu israfı olmasın).
"""

import argparse
import inspect
import json
import math
import os
import random
import time
from collections import Counter

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.checkpoint import checkpoint

PARCA = 1024


def argumanlar():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["duz", "tersten"])
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--kok", default=".", help="veri/ klasörünün bulunduğu yer")
    ap.add_argument("--cikti", default="/content/drive/MyDrive/kollektif_ciktilar")
    ap.add_argument("--epoch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--biriktir", type=int, default=16, help="güncelleme başına örnek")
    ap.add_argument("--isinma", type=float, default=0.03, help="ısınma adımı oranı")
    ap.add_argument("--dogrula-her", type=int, default=100, help="kaç adımda bir doğrulama")
    ap.add_argument("--kaydet-her", type=int, default=20, help="kaç adımda bir 'son/' kaydı")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--devam", action="store_true", help="son/ kaydından devam et")
    ap.add_argument("--deneme", type=int, default=0, help="yalnızca N adım (bellek/süre ölçümü)")
    ap.add_argument("--cihaz", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16"],
                    help="auto: kart bf16 destekliyorsa bf16 (A100/L4/H100), yoksa fp16 (T4)")
    ap.add_argument("--max-token", type=int, default=0,
                    help="bundan uzun örnekleri atla (0 = sınır yok); kesmez, atlar")
    return ap.parse_args()


def sayi_bicimi(a):
    """T4 gibi eski kartlarda bf16 donanım desteği yok: fp16 + kayıp ölçekleme kullanılır."""
    if a.dtype != "auto":
        return torch.bfloat16 if a.dtype == "bf16" else torch.float16
    if a.cihaz.startswith("cuda") and torch.cuda.get_device_capability()[0] < 8:
        return torch.float16
    return torch.bfloat16


def jsonl(yol):
    with open(yol, encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


class Ornekleyici:
    """Bir veri satırını modele girecek tensörlere çevirir; asistan dışını maskeler."""

    def __init__(self, islemci, kok):
        self.islemci = islemci
        self.tok = islemci.tokenizer
        self.kok = kok
        self.resim_id = self.tok.convert_tokens_to_ids("<|image_pad|>")

    def __call__(self, ornek):
        mesajlar = ornek["messages"]
        tam = self.islemci.apply_chat_template(mesajlar, tokenize=False)
        onek = self.islemci.apply_chat_template(mesajlar[:-1], tokenize=False,
                                                add_generation_prompt=True)
        if not tam.startswith(onek):
            raise ValueError(f"{ornek['id']}: şablon öneki tutmuyor")
        resim = Image.open(os.path.join(self.kok, ornek["images"][0])).convert("RGB")
        girdi = self.islemci(text=[tam], images=[resim], return_tensors="pt")
        ids = girdi["input_ids"][0]
        n_resim = int((ids == self.resim_id).sum())
        # Önekte resim tek "<|image_pad|>" tokenı; işlemci onu n_resim tokena genişletir.
        onek_uzunluk = len(self.tok(onek, add_special_tokens=False)["input_ids"]) - 1 + n_resim
        etiket = ids.clone()
        etiket[:onek_uzunluk] = -100
        girdi["labels"] = etiket[None]
        return girdi, onek_uzunluk


def kayip_hesapla(taban, girdi, egitim=True):
    """Asistan tokenları üzerinde ortalama çapraz entropi (parça parça)."""
    etiket = girdi.pop("labels")
    izinli = inspect.signature(taban.model.forward).parameters
    cikti = taban.model(**{k: v for k, v in girdi.items() if k in izinli}, use_cache=False)
    gizli = cikti.last_hidden_state[0, :-1]
    hedef = etiket[0, 1:].to(gizli.device)
    secili = hedef != -100
    gizli, hedef = gizli[secili], hedef[secili]
    lm_head = taban.lm_head

    def parca_kaybi(h, y):
        return F.cross_entropy(lm_head(h).float(), y, reduction="sum")

    toplam = 0.0
    for i in range(0, len(hedef), PARCA):
        h, y = gizli[i:i + PARCA], hedef[i:i + PARCA]
        toplam = toplam + (checkpoint(parca_kaybi, h, y, use_reentrant=False) if egitim
                           else parca_kaybi(h, y))
    return toplam / max(len(hedef), 1), len(hedef)


def cihaza(girdi, cihaz):
    return {k: (v.to(cihaz) if torch.is_tensor(v) else v) for k, v in girdi.items()}


def hizli_yol_raporu():
    for paket in ("fla", "causal_conv1d"):
        try:
            __import__(paket)
            print(f"  {paket}: var")
        except Exception:
            print(f"  {paket}: YOK -> doğrusal dikkat katmanları yavaş yoldan çalışır")


def main():
    a = argumanlar()
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file
    from transformers import (AutoModelForImageTextToText, AutoProcessor,
                              get_cosine_schedule_with_warmup)

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    cikti = os.path.join(a.cikti, f"lora_{a.set}" + ("_deneme" if a.deneme else ""))
    os.makedirs(cikti, exist_ok=True)
    bicim = sayi_bicimi(a)
    fp16 = bicim == torch.float16
    kart = torch.cuda.get_device_name() if a.cihaz.startswith("cuda") else "-"
    print(f"set={a.set} model={a.model} cihaz={a.cihaz} ({kart}) biçim={bicim} çıktı={cikti}")
    hizli_yol_raporu()

    # ---- model + LoRA ----------------------------------------------------
    islemci = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=bicim)
    model.to(a.cihaz)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    hedefler = sorted(ad for ad, m in model.named_modules()
                      if isinstance(m, torch.nn.Linear) and ".language_model." in f".{ad}."
                      and "lm_head" not in ad)
    if not hedefler:
        raise SystemExit("Dil modelinde doğrusal katman bulunamadı: modül adlarını kontrol edin.")
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout,
                                             target_modules=hedefler, bias="none"))
    model.print_trainable_parameters()
    taban = model.get_base_model()
    egitilen = [p for p in model.parameters() if p.requires_grad]

    # ---- veri --------------------------------------------------------------
    egitim = jsonl(os.path.join(a.kok, f"veri/sft/{a.set}_egitim.jsonl"))
    dogrulama = jsonl(os.path.join(a.kok, f"veri/sft/{a.set}_dogrulama.jsonl"))
    if a.deneme:
        dogrulama = dogrulama[:5]
    ornekle = Ornekleyici(islemci, a.kok)
    adim_epoch = len(egitim) // a.biriktir
    toplam_adim = a.deneme or adim_epoch * a.epoch
    print(f"eğitim {len(egitim)} örnek, doğrulama {len(dogrulama)} | {a.biriktir} örnek/adım, "
          f"{adim_epoch} adım/epoch, toplam {toplam_adim} adım")

    opt = torch.optim.AdamW(egitilen, lr=a.lr, weight_decay=0.0,
                            fused=a.cihaz.startswith("cuda"))
    plan = get_cosine_schedule_with_warmup(opt, max(1, int(a.isinma * toplam_adim)), toplam_adim)
    # fp16'da küçük gradyanlar sıfıra yuvarlanmasın diye kayıp ölçeklenir (bf16'da kapalı)
    olcek = torch.amp.GradScaler(a.cihaz.split(":")[0], enabled=fp16)

    adim, en_iyi = 0, math.inf
    son_dizin, en_iyi_dizin = os.path.join(cikti, "son"), os.path.join(cikti, "en_iyi")
    if a.devam:
        durum = torch.load(os.path.join(son_dizin, "durum.pt"), map_location="cpu",
                           weights_only=False)
        set_peft_model_state_dict(model, load_file(os.path.join(son_dizin,
                                                                "adapter_model.safetensors")))
        opt.load_state_dict(durum["opt"])
        plan.load_state_dict(durum["plan"])
        if fp16 and durum.get("olcek"):
            olcek.load_state_dict(durum["olcek"])
        # Öğrenme oranını kayıttan değil, plandan yeniden hesapla (adım sayısı değiştiyse de doğru olsun)
        for g, f, temel in zip(opt.param_groups, plan.lr_lambdas, plan.base_lrs):
            g["lr"] = temel * f(plan.last_epoch)
        adim, en_iyi = durum["adim"], durum["en_iyi"]
        print(f"devam: {adim}. adımdan (en iyi doğrulama {en_iyi:.4f})")

    gunluk = open(os.path.join(cikti, "gunluk.jsonl"), "a", encoding="utf-8")

    def yaz(kayit):
        gunluk.write(json.dumps(kayit, ensure_ascii=False) + "\n")
        gunluk.flush()

    def kaydet(dizin):
        model.save_pretrained(dizin)
        torch.save({"opt": opt.state_dict(), "plan": plan.state_dict(), "adim": adim,
                    "en_iyi": en_iyi, "olcek": olcek.state_dict(), "arg": vars(a)},
                   os.path.join(dizin, "durum.pt"))

    @torch.no_grad()
    def dogrula():
        model.eval()
        kayiplar = []
        for o in dogrulama:
            girdi, _ = ornekle(o)
            kayip, _ = kayip_hesapla(taban, cihaza(girdi, a.cihaz), egitim=False)
            kayiplar.append(kayip.item())
        model.train()
        return sum(kayiplar) / len(kayiplar)

    if adim == 0:
        t = time.time()
        k = dogrula()
        print(f"eğitim öncesi doğrulama kaybı: {k:.4f} ({time.time() - t:.0f} sn)")
        yaz({"adim": 0, "dogrulama_kaybi": k})

    # ---- eğitim döngüsü ---------------------------------------------------
    model.train()
    t_bas, token_say, ornek_say, bas_adim = time.time(), 0, 0, adim
    while adim < toplam_adim:
        ep = adim // adim_epoch
        sira = list(range(len(egitim)))
        random.Random(a.seed + ep).shuffle(sira)
        j = (adim % adim_epoch) * a.biriktir
        grup = sira[j:j + a.biriktir]

        t0, kayiplar, atlanan, tok = time.time(), [], Counter(), 0
        for k in grup:
            try:
                girdi, _ = ornekle(egitim[k])
                n_tok = girdi["input_ids"].shape[1]
                if a.max_token and n_tok > a.max_token:
                    atlanan["uzun"] += 1
                    continue
                tok += n_tok
                kayip, _ = kayip_hesapla(taban, cihaza(girdi, a.cihaz))
                if not torch.isfinite(kayip):        # fp16 taşması: bu örneği öğrenme
                    atlanan["nan"] += 1
                    print(f"  ! kayıp sonsuz/NaN, atlandı: {egitim[k]['id']}")
                    continue
                olcek.scale(kayip / len(grup)).backward()
                kayiplar.append(kayip.item())
            except torch.cuda.OutOfMemoryError:
                atlanan["bellek"] += 1
                print(f"  ! bellek yetmedi, atlandı: {egitim[k]['id']}")
                girdi = kayip = None
                torch.cuda.empty_cache()
        olcek.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(egitilen, 1.0).item()
        olcek_once = olcek.get_scale()
        olcek.step(opt)                                # gradyan inf ise adım atlanır
        olcek.update()
        if fp16 and olcek.get_scale() < olcek_once:
            atlanan["adim_taşma"] += 1
        plan.step()
        opt.zero_grad(set_to_none=True)
        adim += 1
        token_say += tok
        ornek_say += len(grup)

        sure = time.time() - t0
        gecen = time.time() - t_bas
        kalan = (toplam_adim - adim) * gecen / max(adim - bas_adim, 1) / 3600
        ort = sum(kayiplar) / max(len(kayiplar), 1)
        print(f"adım {adim}/{toplam_adim} ep {ep + 1} | kayıp {ort:.4f} | norm {norm:.2f} | "
              f"lr {plan.get_last_lr()[0]:.2e} | {tok / sure:.0f} tok/sn | {sure:.0f} sn | "
              f"~{kalan:.1f} sa kaldı" + (f" | atlanan {dict(atlanan)}" if atlanan else ""))
        yaz({"adim": adim, "epoch": ep + 1, "kayip": ort, "norm": norm,
             "lr": plan.get_last_lr()[0], "token": tok, "sure_sn": round(sure, 1),
             "atlanan": dict(atlanan)})

        epoch_sonu = adim % adim_epoch == 0
        if adim % a.dogrula_her == 0 or epoch_sonu or adim == toplam_adim:
            k = dogrula()
            print(f"  doğrulama kaybı: {k:.4f} (en iyi {min(en_iyi, k):.4f})")
            yaz({"adim": adim, "dogrulama_kaybi": k})
            if k < en_iyi:
                en_iyi = k
                kaydet(en_iyi_dizin)
        if adim % a.kaydet_her == 0 or epoch_sonu or adim == toplam_adim:
            kaydet(son_dizin)

    gunluk.close()
    print(f"\nbitti: {adim} adım, en iyi doğrulama kaybı {en_iyi:.4f} -> {en_iyi_dizin}")
    if a.cihaz.startswith("cuda"):
        print(f"en yüksek GPU belleği: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    if a.deneme and ornek_say:
        sn_ornek = (time.time() - t_bas) / ornek_say
        print(f"örnek başına {sn_ornek:.1f} sn, {token_say / (time.time() - t_bas):.0f} tok/sn -> "
              f"tam eğitim tahmini ({len(egitim)} örnek x {a.epoch} epoch): "
              f"~{sn_ornek * len(egitim) * a.epoch / 3600:.1f} saat (+ doğrulamalar)")


if __name__ == "__main__":
    main()
