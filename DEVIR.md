# Proje devri: TYT Ensembles (Ödev 3)

**Teslim:** 15 Aralık 2026, 08:59 (aynı gün sunum).
**Hedef:** Qwen/Qwen3.5-4B'yi 2025–2026 TYT sorularında daha başarılı hale getirmek. Bir aşamada ensemble kullanmak zorunlu. Eğitim kümeleri HF'de paylaşılacak.

---

## 1. Şu ana kadar yapılanlar

| Adım | Dosya | Sonuç |
|---|---|---|
| Soruları çıkarma ve kırpma | `soru_cikar.py`, `soru_kirp.py` | 4011 soru (eğitim 3761, test 250), her biri için kırpılmış fotoğraf |
| Öğretmen çözümleri (düz) | `cozum_uret.py` | DeepSeek V4.1 Flash, fotoğraftan çözüm üretti; 3759 çözümün 3385'i doğru (%90,1) |
| Öğretmen çözümleri (tersten) | `cozum_uret_tersten.py` | Aynı model, geriye doğru akıl yürütme istemiyle; 3341 doğru (%88,9) |
| SFT veri seti | `veri_seti_hazirla.py` | `veri/sft/` klasöründe; istatistikler `veri/sft/istatistik.json` içinde |
| Eğitim (LoRA) | `sft_egit.py` | Colab'da çalışıyor; aşağıya bakın |
| Test ve ensemble | `degerlendir.py`, `veri/test_sorulari.jsonl` | Hazır, henüz çalıştırılmadı |

### Yöntem özeti
- **Öğretmen–öğrenci damıtma:** DeepSeek'in yalnızca doğru cevaba ulaşan çözümleri tutuldu (rejection sampling). Düşünme modu açık: DeepSeek'in düşünme metni `<think>` kısmına, çözüm de cevap kısmına konuyor. Çözümlerdeki LaTeX düz metne çevrildi; her çözüm "Adım N:" adımlarıyla ilerleyip "Cevap: X" ile bitiyor.
- **Ensemble A (veride, uzlaşı filtresi):** Yalnızca düz ve tersten çözümün **ikisinin de** doğru olduğu 3250 soru kullanıldı. İki set aynı sorulardan oluşuyor: her birinde 3085 eğitim + 165 doğrulama örneği var.
- **Ensemble B (testte, çoğunluk oyu):** Üç model oy veriyor: eğitilmemiş Qwen (taban), SFT-düz ve SFT-tersten. En az 2 oy alan şık seçiliyor. Oylar dağılırsa öncelik sırası düz > tersten > taban.
- **LoRA ayarları:** r=16, α=32. Dil modelindeki tüm doğrusal katmanlar eğitiliyor, görsel kodlayıcı donduruldu. Kayıp yalnızca asistan kısmında hesaplanıyor. lr 2e-4, cosine plan, 16 örnekte bir güncelleme (epoch başına 192 adım), **1 epoch**.

---

## 2. Eğitim nerede kaldı

Eğitim Colab'da (L4 GPU) şu komutla çalışıyordu:
```
!python sft_egit.py --set duz --epoch 1 --cikti /content/drive/MyDrive/kollektif_ciktilar_l4 && python sft_egit.py --set tersten --epoch 1 --cikti /content/drive/MyDrive/kollektif_ciktilar_l4
```
Bağlantı **151/192. adımda** koptu. Betik her 20 adımda bir Drive'a kayıt alıyor, son kayıt **140. adımda**.

**Önce hangi setin koptuğunu bulun:** Drive'da `MyDrive/kollektif_ciktilar_l4/` klasörünü açın.
- Yalnızca `lora_duz` varsa kopan **düz**dür.
- `lora_tersten` de varsa düz bitmiş, kopan **tersten**dir.

Kaydı doğrulamak için Drive'ı bağladıktan sonra şunu çalıştırın (`lora_duz` yerine kopan seti yazın):
```
!python -c "import torch; d=torch.load('/content/drive/MyDrive/kollektif_ciktilar_l4/lora_duz/son/durum.pt', weights_only=False, map_location='cpu'); print('adim', d['adim'], 'en iyi', d['en_iyi'])"
```

### GPU
- **L4 ya da A100 kullanın.** Drive'daki zip'in içindeki `sft_egit.py` bf16 kullanıyor, T4 bf16'yı desteklemiyor.
- Şu an Colab T4 veriyor. Çalışma zamanı türünü değiştir menüsünden L4/A100 denemeye devam edin.
- **T4 dışında hiçbir şey gelmezse** `sft_egit.py`'nin güncel sürümünü kullanın (repoda ve Drive'da `Colab Notebooks/sft_egit.py`). Bu sürüm T4'te otomatik olarak fp16'ya geçer ve bf16 kayıttan devam edebilir. Ancak yavaştır ve bellek sınırdadır; uzun örneklerde bellek taşarsa `--max-token 6000` ekleyin.

### Kurulum hücresi (her yeni oturumda)
```python
from google.colab import drive
drive.mount('/content/drive', force_remount=True)
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q -U transformers peft flash-linear-attention
!mkdir -p /content/kollektif && cd /content/kollektif && unzip -q -o "/content/drive/MyDrive/Colab Notebooks/colab_paketi.zip"
!cp "/content/drive/MyDrive/Colab Notebooks/sft_egit.py" /content/kollektif/sft_egit.py
%cd /content/kollektif
```
`cp` satırı güncel betiği kopyalar; dosya Drive'da yoksa bu satırı atlayın.

### Kaldığı yerden devam
**Düz koptuysa** (düzü tamamlar, ardından tersteni baştan eğitir):
```
!python sft_egit.py --set duz --epoch 1 --cikti /content/drive/MyDrive/kollektif_ciktilar_l4 --devam && python sft_egit.py --set tersten --epoch 1 --cikti /content/drive/MyDrive/kollektif_ciktilar_l4
```
**Tersten koptuysa:**
```
!python sft_egit.py --set tersten --epoch 1 --cikti /content/drive/MyDrive/kollektif_ciktilar_l4 --devam
```
- Doğru başladıysa çıktının başında `devam: 140. adımdan ...` satırı görünür.
- `--epoch 1` ve `--cikti` değerleri **aynı kalmalı**, çünkü öğrenme oranı planı toplam adım sayısına göre hesaplanıyor.
- Bir setin `son/` klasörü hiç yoksa (20. adımdan önce koptuysa) `--devam` yazmayın, set baştan başlar.
- L4'te süreler: düz ~2,2 saat, tersten ~3 saat. Her model bitince `bitti: 192 adım, en iyi doğrulama kaybı ...` satırını yazar.
- **Bilgisayar uyumamalı, Colab sekmesi açık kalmalı.**

Çıktı klasörü:
```
kollektif_ciktilar_l4/lora_<set>/en_iyi/   ← teste giren adaptör
kollektif_ciktilar_l4/lora_<set>/son/      ← devam kaydı
kollektif_ciktilar_l4/lora_<set>/gunluk.jsonl  ← kayıp eğrisi (rapor grafiği)
```

---

## 3. Test (eğitim bitince)

1. Repodaki `degerlendir.py` ve `veri/test_sorulari.jsonl` dosyalarını Drive'da `Colab Notebooks/` klasörüne yükleyin. Test kümesi 248 soru: 2025'ten 125, 2026'dan 123. Fotoğrafı kırpılamayan iki soru çıkarıldı.
2. Kurulum hücresinden sonra:
   ```
   !cp "/content/drive/MyDrive/Colab Notebooks/degerlendir.py" /content/kollektif/
   !cp "/content/drive/MyDrive/Colab Notebooks/test_sorulari.jsonl" /content/kollektif/veri/
   ```
3. **`degerlendir.py` henüz GPU'da çalıştırılmadı.** Önce küçük bir denemeyle başlayın:
   ```
   !python degerlendir.py uret --model duz --limit 4 --cikti /content/drive/MyDrive/kollektif_ciktilar_l4
   ```
   Cevaplar mantıklı görünüyorsa tam çalıştırmaya geçin. Bu dosya `test/cevaplar_duz.jsonl`'a yazdığı için o 4 soru tam çalıştırmada tekrar sorulmaz.
4. Üç model için tam çalıştırma:
   ```
   !python degerlendir.py uret --model taban   --cikti /content/drive/MyDrive/kollektif_ciktilar_l4
   !python degerlendir.py uret --model duz     --cikti /content/drive/MyDrive/kollektif_ciktilar_l4
   !python degerlendir.py uret --model tersten --cikti /content/drive/MyDrive/kollektif_ciktilar_l4
   !python degerlendir.py ozet --cikti /content/drive/MyDrive/kollektif_ciktilar_l4
   ```
   - `taban` adaptör gerektirmez. Zaman kazanmak için eğitim sürerken ayrı bir Colab not defterinde çalıştırılabilir.
   - Yarıda kalırsa aynı komutu tekrar çalıştırın; cevaplanmış sorular atlanır.
   - Bellek taşarsa `--batch 4` ile çalıştırın.
5. `ozet` adımı `test/ozet.md` ve `test/ozet.json` dosyalarını üretir. İçerik: genel, yıl ve ders bazında doğruluk; ensemble; oylama türleri (oybirliği, çoğunluk, dağınık); cevapsız ve kesilen sayıları.

---

## 4. Kalan işler

- [ ] Eğitimi tamamla: düz + tersten (yukarıda).
- [ ] Test: taban, düz, tersten + `ozet`.
- [ ] **HF'ye veri seti yükleme.**
  - `hf_yukle.py` **güncel değil** (eski dosya adlarını bekliyor); olduğu gibi kullanmayın.
  - Kurallar:
    - Soru metni ve fotoğrafı **paylaşılmaz** (telif); yalnızca soru id'si, ders, cevap ve normalleştirilmiş çözüm paylaşılır.
    - Düşünme metinleri (`reasoning_content`) soruyu aynen aktardığı için **yüklenmez**.
    - `.env` içindeki API anahtarı hiçbir yere girmez.
- [ ] **Rapor:** HF adresi, veri seti istatistikleri, tablolar, grafikler, yorumlar.
- [ ] Sunum (15 Aralık).
- [ ] YZ diyaloğunun zaman damgalı PDF'i ve YZ kullanım analizi. **Bunları proje sahibi hazırlayacak.**

### Rapor için hazır sayılar
**Veri seti** (`veri/sft/istatistik.json`):
- Uzlaşı filtresinden geçen: 3250 soru. Düz tek başına 3385 geçerli, tersten 3341 geçerli. Yalnızca düzün doğru olduğu 135, yalnızca terstenin doğru olduğu 91 soru var.
- Ders dağılımı: matematik 739, türkçe 463, kimya 377, felsefe 347, coğrafya 314, din 301, biyoloji 252, tarih 230, fizik 227.
- Şık dağılımı: A 539, B 640, C 699, D 691, E 681.
- Ortalama düşünme uzunluğu: düz 3081, tersten 4861 karakter.

**Öğretmenin (DeepSeek) düz–tersten uyumu:**
- İkisi de doğru 3250, yalnız düz 135, yalnız tersten 91, ikisi de yanlış 283.
- İki yöntem aynı cevabı verdiğinde %96,2 doğru (3377 soru). En az biri doğru: %92,5.
- Bu sonuç, uzlaşı filtresinin (Ensemble A) gerekçesidir.

**DeepSeek ders bazında doğruluk** (düz / tersten, %):

| Ders | Düz | Tersten |
|---|---|---|
| Biyoloji | 97,0 | 95,1 |
| Felsefe | 97,0 | 95,9 |
| Coğrafya | 93,9 | 94,2 |
| Tarih | 90,6 | 89,5 |
| Matematik | 90,2 | 90,0 |
| Din | 88,8 | 87,3 |
| Kimya | 88,1 | 86,1 |
| Türkçe | 86,0 | 83,6 |
| Fizik | 82,0 | 81,0 |

**Eğitim (L4):**
- Eğitim öncesi doğrulama kaybı 1,0688.
- Eğitim kaybı ilk adımlarda 1,0–1,1 idi, kopan sette 151. adımda ~0,49'a inmişti.
- Kayıp eğrisi grafiği için `gunluk.jsonl` kullanılacak.
