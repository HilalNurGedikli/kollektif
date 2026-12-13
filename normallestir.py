"""
Çözüm metinlerini tek, düz metin biçimine getirir (MBR ve SFT öncesi).

Neden? DeepSeek LaTeX (\\[ \\frac{..}{..} \\]), GLM markdown (**Adım 1:**, # Çözüm)
kullanıyor. Biçim farkı (1) embedding benzerliğini, dolayısıyla MBR seçimini bir
modelin üslubuna kaydırır, (2) öğrenci modele tutarsız bir çıktı biçimi öğretir.

Hedef biçim:
    Adım 1: ...
    Adım 2: ...
    Cevap: X
Matematik düz metin + Unicode: 3/4, x^2, √3, C(6,2), ≤, ·, π
"""

import re

# Argümansız LaTeX komutları -> Unicode
SEMBOLLER = {
    r"\cdot": "·", r"\times": "×", r"\div": "÷", r"\pm": "±", r"\mp": "∓",
    r"\leq": "≤", r"\le": "≤", r"\geq": "≥", r"\ge": "≥", r"\neq": "≠", r"\ne": "≠",
    r"\approx": "≈", r"\equiv": "≡", r"\infty": "∞", r"\pi": "π", r"\circ": "°",
    r"\degree": "°", r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\theta": "θ",
    r"\lambda": "λ", r"\mu": "μ", r"\Delta": "Δ", r"\sigma": "σ", r"\omega": "ω",
    r"\Rightarrow": "⇒", r"\implies": "⇒", r"\rightarrow": "→", r"\to": "→",
    r"\Leftrightarrow": "⇔", r"\iff": "⇔", r"\leftarrow": "←", r"\in": "∈",
    r"\notin": "∉", r"\subset": "⊂", r"\cup": "∪", r"\cap": "∩", r"\emptyset": "∅",
    r"\varnothing": "∅", r"\angle": "∠", r"\triangle": "△", r"\perp": "⊥",
    r"\parallel": "∥", r"\%": "%", r"\ldots": "...", r"\dots": "...", r"\cdots": "...",
    r"\therefore": "∴", r"\checkmark": "✓", r"\quad": " ", r"\qquad": " ",
    r"\,": " ", r"\;": " ", r"\:": " ", r"\!": "", r"\ ": " ", r"\{": "{", r"\}": "}",
}
# Argümanı olduğu gibi bırakılan sarmalayıcılar
SARMALAYICI = ("text", "textbf", "textit", "mathrm", "mathbf", "operatorname",
               "boxed", "mathit", "underline", "overline", "overrightarrow", "vec", "hat",
               "bar", "widehat", "mbox")


def _arguman(s, i):
    """s[i] '{' ise eşleşen '}' bulunur: (içerik, sonraki_indeks)."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i >= len(s) or s[i] != "{":
        # Parantezsiz tek karakter argüman: \frac12
        return (s[i], i + 1) if i < len(s) else ("", i)
    derinlik, j = 0, i
    while j < len(s):
        if s[j] == "{":
            derinlik += 1
        elif s[j] == "}":
            derinlik -= 1
            if derinlik == 0:
                return s[i + 1:j], j + 1
        j += 1
    return s[i + 1:], len(s)


def _parantezle(x):
    """Tek parça değilse paranteze al: 2x+1 -> (2x+1), 12 -> 12."""
    x = x.strip()
    return x if re.fullmatch(r"[\w.,!√π°α-ω]+", x) else f"({x})"


def latex_duz(s, kirp=True):
    """Bir LaTeX matematik ifadesini düz metne çevirir (iç içe yapılar dahil)."""
    s = re.sub(r"\^\s*(\{\s*\\circ\s*\}|\\circ)", "°", s)   # 30^\circ, 30^{\circ} -> 30°
    out, i = [], 0
    while i < len(s):
        if s[i] != "\\":
            out.append(s[i])
            i += 1
            continue
        m = re.match(r"\\([A-Za-z]+|.)", s[i:])
        ad, i = m.group(1), i + len(m.group(0))
        if ad in ("frac", "dfrac", "tfrac"):
            pay, i = _arguman(s, i)
            payda, i = _arguman(s, i)
            out.append(f"{_parantezle(latex_duz(pay))}/{_parantezle(latex_duz(payda))}")
        elif ad in ("binom", "dbinom", "tbinom"):
            n, i = _arguman(s, i)
            k, i = _arguman(s, i)
            out.append(f"C({latex_duz(n)},{latex_duz(k)})")
        elif ad == "sqrt":
            derece = ""
            if i < len(s) and s[i] == "[":
                j = s.index("]", i)
                derece, i = s[i + 1:j], j + 1
            ic, i = _arguman(s, i)
            kok = {"3": "∛", "4": "∜"}.get(derece.strip(), "√")
            out.append(kok + _parantezle(latex_duz(ic)))
        elif ad in SARMALAYICI:
            ic, i = _arguman(s, i)
            out.append(latex_duz(ic, kirp=False))   # \text{ saat } boşlukları korunsun
        elif ad in ("left", "right", "big", "Big", "bigg", "Bigg", "displaystyle", "limits"):
            continue
        elif ("\\" + ad) in SEMBOLLER:
            out.append(SEMBOLLER["\\" + ad])
        elif ad == "\\":            # satır sonu
            out.append("\n")
        else:                        # bilinmeyen komut: adını yaz
            out.append(ad)
    t = "".join(out)
    t = re.sub(r"\^\{([^{}]*)\}", lambda m: "^" + _parantezle(m.group(1)), t)
    t = re.sub(r"_\{([^{}]*)\}", lambda m: "_" + _parantezle(m.group(1)), t)
    t = t.replace("{", "").replace("}", "")
    t = t.replace("^°", "°")
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip() if kirp else t


_MATEMATIK = re.compile(
    r"\\\[(.+?)\\\]|\\\((.+?)\\\)|\$\$(.+?)\$\$|(?<![\w$])\$(?!\s)([^$\n]+?)(?<!\s)\$(?!\w)",
    re.DOTALL)


def cozum_normallestir(metin, cevap=None):
    t = metin.replace("\r\n", "\n")

    # 1) LaTeX matematik blokları -> düz metin
    t = _MATEMATIK.sub(lambda m: latex_duz(next(g for g in m.groups() if g is not None)), t)
    # Blok dışında kalan tekil komutlar (ör. "\cdot" düz metin içinde)
    t = re.sub(r"\\[A-Za-z]+(\{[^{}]*\})*", lambda m: latex_duz(m.group(0)), t)

    # 2) Markdown  (satır başı desenlerinde [ \t]* kullanılır: \s* boş satırları yutardı)
    t = re.sub(r"(?m)^[ \t]*#{1,6}[ \t]*", "", t)                   # başlık işaretleri
    t = re.sub(r"(?im)^[ \t]*(çözüm|cozum|solution)[ \t]*:?[ \t]*$\n?", "", t)  # salt "Çözüm"
    t = re.sub(r"(?m)^[ \t]*(-{3,}|\*{3,}|_{3,})[ \t]*$", "", t)    # yatay çizgi
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t, flags=re.DOTALL)        # **kalın**
    t = re.sub(r"__(.+?)__", r"\1", t)                              # __kalın__
    t = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])", r"\1", t)  # *italik*
    t = re.sub(r"`([^`]+)`", r"\1", t)                              # `kod`
    t = re.sub(r"(?m)^([ \t]*)[*•][ \t]+", r"\1- ", t)              # madde işaretleri -> "- "
    t = re.sub(r"(?m)^[ \t]*>[ \t]?", "", t)                        # alıntı bloğu

    # 3) Adım satırları: "1. Adım:", "Adım 1.", "Adım 1 -" -> "Adım 1:"
    t = re.sub(r"(?m)^[ \t]*(\d+)\.[ \t]*Adım[ \t]*[:.\-–]?[ \t]*", r"Adım \1: ", t)
    t = re.sub(r"(?m)^[ \t]*Adım[ \t]*(\d+)[ \t]*[:.\-–)][ \t]*", r"Adım \1: ", t)

    # 4) Cevap satırı: son "Cevap: X" tek ve standart olsun
    t = re.sub(r"(?im)^[ \t]*\**[ \t]*(son[ \t]+)?cevap[ \t]*[:：].*$", "", t)
    if cevap is None:
        from ortak import cevap_ayikla
        cevap = cevap_ayikla(metin)

    # 5) Boşluklar
    t = "\n".join(s.rstrip() for s in t.split("\n"))
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    return f"{t}\n\nCevap: {cevap}" if cevap else t


if __name__ == "__main__":
    ornek = r"""# Çözüm

**Adım 1:** Olasılık:
\[
\binom{6}{1}\binom{5}{2}\cdot 1=\frac{6!}{1!\,2!\,3!}=60, \quad x^{2}\le \sqrt{3}
\]
1. Adım: $\frac{1}{60}$ bulunur.

---
**Cevap: B**"""
    print(cozum_normallestir(ornek))
