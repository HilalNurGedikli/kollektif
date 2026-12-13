#!/bin/sh
# Boru hattı: soru listesi -> soru fotoğrafları -> fotoğraftan çözüm. Günlük: veri/calisma.log
# Her adım kaldığı yerden devam eder (önbellek / biten sorular atlanır).
set -e
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
PY=.venv/Scripts/python
echo "== $(date) ADIM 1 soru_cikar (soru listesi + cevap anahtarı)"; $PY -W ignore soru_cikar.py --paralel 12
echo "== $(date) ADIM 2 soru_kirp (her soru ayrı fotoğraf)";        $PY -W ignore soru_kirp.py
echo "== $(date) ADIM 3 cozum_uret (fotoğraf -> DeepSeek -> çözüm)"; $PY -W ignore cozum_uret.py
echo "== $(date) BITTI"
