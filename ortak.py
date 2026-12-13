"""Tüm adımların paylaştığı ayarlar ve yardımcılar."""

import asyncio
import base64
import json
import os
import re

# Anahtarları proje klasöründeki .env dosyasından oku (git'e girmez).
#   OPENROUTER_API_KEY=sk-or-...
if os.path.exists(".env"):
    with open(".env", encoding="utf-8") as _f:
        for _satir in _f:
            if "=" in _satir and not _satir.lstrip().startswith("#"):
                _k, _v = _satir.strip().split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip().strip('"').strip("'"))

KLASOR_HAM = "ham_veri"
KLASOR_VERI = "veri"          # özel: soru metinleri burada, HF'ye YÜKLENMEZ
KLASOR_HF = "hf_veri"         # paylaşılabilir: sadece çözümler + kimlikler

SORULAR = f"{KLASOR_VERI}/sorular.jsonl"

# ---------------------------------------------------------------------------
# LLM erişimi: Deploy (docs.deploy.com), OpenAI uyumlu.
#   .env  ->  DEEP_SEEK_API_KEY=<portal.deploy.com > Service API Keys>
# ---------------------------------------------------------------------------
API_URL = os.environ.get("LLM_BASE_URL", "https://api.deploy.com/api/v1")
API_KEY_ENV = "DEEP_SEEK_API_KEY"

# Soru çıkarma: DeepSeek V4.1 Flash görsel girdi kabul ediyor -> sayfa görüntüsü + metin.
CIKARICI_MODEL = "deepseek-ai/deepseek-v4.1-flash-1017"
CIKARICI_GORSEL = True

# Çözüm üretici (kullanıcı kararı): yalnızca DeepSeek, soru fotoğrafından
# soru başına 1 çözüm. Çıktı: COZUMLER.
COZUCU_MODEL = "deepseek-ai/deepseek-v4.1-flash-1017"
COZUMLER = f"{KLASOR_VERI}/cozumler_resimli.jsonl"


SIKLAR = "ABCDE"


def istemci():
    from openai import AsyncOpenAI
    anahtar = os.environ.get(API_KEY_ENV)
    if not anahtar:
        raise SystemExit(f"{API_KEY_ENV} ortam değişkeni tanımlı değil.")
    return AsyncOpenAI(base_url=API_URL, api_key=anahtar, timeout=150, max_retries=0)


# Deploy hız sınırı: 5 istek/sn. Güvenli tarafta kalmak için en fazla ~4/sn başlat.
ISTEK_ARALIGI = 0.25
_son_istek = [0.0]
_kilit = None


async def _hiz_siniri():
    global _kilit
    _kilit = _kilit or asyncio.Lock()
    async with _kilit:
        dongu = asyncio.get_running_loop()
        bekle = _son_istek[0] + ISTEK_ARALIGI - dongu.time()
        if bekle > 0:
            await asyncio.sleep(bekle)
        _son_istek[0] = dongu.time()


async def sohbet(cli, model, mesajlar, sicaklik=0.0, json_modu=False, deneme=6,
                 dusunme_dondur=False, max_tokens=None):
    """Geçici hatalarda üstel bekleme ile tekrar dener.
    (metin, kullanim) ya da dusunme_dondur=True ise (metin, kullanim, dusunme) döndürür."""
    ek = {"response_format": {"type": "json_object"}} if json_modu else {}
    if max_tokens:
        ek["max_tokens"] = max_tokens
    for i in range(deneme):
        try:
            await _hiz_siniri()
            r = await cli.chat.completions.create(
                model=model, messages=mesajlar, temperature=sicaklik, **ek)
            mesaj = r.choices[0].message
            metin = mesaj.content or ""
            kullanim = r.usage.model_dump() if r.usage else {}
            if dusunme_dondur:
                dusunme = (mesaj.model_extra or {}).get("reasoning_content") or ""
                return metin, kullanim, dusunme
            return metin, kullanim
        except Exception as e:  # ağ, 429, 5xx...
            if i == deneme - 1:
                raise
            bekle = 2 ** i * 3
            print(f"    ! {model}: {e.__class__.__name__}, {bekle}s sonra tekrar")
            await asyncio.sleep(bekle)


def png_data_url(png_bytes):
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode()


def jsonl_oku(yol):
    if not os.path.exists(yol):
        return []
    kayitlar = []
    with open(yol, encoding="utf-8") as f:
        for s in f:
            if not s.strip():
                continue
            try:
                kayitlar.append(json.loads(s))
            except json.JSONDecodeError:
                # Süreç yazarken kesildiyse son satır yarım kalabilir: atla
                # (o aday bir sonraki çalıştırmada yeniden üretilir).
                print(f"  ! {yol}: yarım satır atlandı")
    return kayitlar


def jsonl_ekle(yol, kayit):
    os.makedirs(os.path.dirname(yol) or ".", exist_ok=True)
    with open(yol, "a", encoding="utf-8") as f:
        f.write(json.dumps(kayit, ensure_ascii=False) + "\n")


def jsonl_yaz(yol, kayitlar):
    os.makedirs(os.path.dirname(yol) or ".", exist_ok=True)
    with open(yol, "w", encoding="utf-8") as f:
        for k in kayitlar:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")


_CEVAP_RE = re.compile(r"Cevap\s*[:：]?\s*\**\s*\(?\s*([A-E])\b", re.IGNORECASE)


def cevap_ayikla(metin):
    """Çözüm metninin SON 'Cevap: X' satırındaki şıkkı döndürür (yoksa None)."""
    bulunan = _CEVAP_RE.findall(metin or "")
    return bulunan[-1].upper() if bulunan else None


def json_ayikla(metin):
    """Model çıktısındaki ```json ... ``` çitlerini temizleyip JSON çözer."""
    metin = metin.strip()
    metin = re.sub(r"^```(?:json)?\s*|\s*```$", "", metin)
    return json.loads(metin)


def soru_metni(soru):
    """Soru kaydını modele gidecek düz metne çevirir."""
    secenekler = "\n".join(f"{h}) {soru['secenekler'].get(h, '')}" for h in SIKLAR)
    return f"{soru['soru']}\n\n{secenekler}"


def kullanici_mesaji(soru):
    metin = soru_metni(soru)
    if soru.get("gorsel_gerekli") and soru.get("gorsel_aciklama"):
        metin = f"[Şekil açıklaması: {soru['gorsel_aciklama']}]\n\n{metin}"
    return f"Ders: {soru['ders']}\n\n{metin}"
