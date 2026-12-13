"""
ADIM 4: Paylaşılabilir veri kümesini Hugging Face'e yükleme.

    huggingface-cli login
    python hf_yukle.py --repo kullanici_adi/tyt-cozum-adimlari

Yalnızca hf_veri/ yüklenir: soru kimliği, doğru şık, seçilen çözüm, model bilgisi.
Soru metni (ÖSYM/MEB telifli) YÜKLENMEZ; kimlikler (ör. osym-2021-MAT-12,
meb-matematik-t05-03) kaynak PDF'teki soruyu bulmaya yeter.
"""

import argparse

from datasets import load_dataset

from ortak import KLASOR_HF

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--gizli", action="store_true")
arg = ap.parse_args()

for ad in ("sft", "tum_adaylar"):
    ds = load_dataset("json", data_files=f"{KLASOR_HF}/{ad}.jsonl", split="train")
    sutun = ds.column_names
    assert not {"soru", "secenekler", "_soru"} & set(sutun), f"{ad}: soru metni sızıyor!"
    print(ad, ds)
    ds.push_to_hub(arg.repo, config_name=ad, private=arg.gizli)
print(f"https://huggingface.co/datasets/{arg.repo}")
