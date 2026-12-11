#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""paket_hazirla_k5.py — K5 OOD (Colab L4) paketi: WS/colab/k5-paket.zip (AYRI AD; k3/k4b/k4c paketleri ve Drive'daki açık
PAKET.json'a DOKUNMAZ — Drive'a yalnız k5-paket.zip ve k5_ood.ipynb kopyalanır; açma işini defter yapar, koşan kuyruk varsa açmaz).

İçerik = k4c-paket.zip (colab/ ve PAKET.json hariç) + K5 ÜSTÜNE YAZIMLARI:
  scripts/rakip_degerlendir.py   ← scripts/k5/_ready/rakip_degerlendir.py (K5 OOD FPPI kuralı; M3FD'de bayt-aynı, test_fppi_ood GEÇTİ)
  scripts/bozulma.py, DEGRADATION.md ← yerel güncel (bozulma-v1 + ek-dolgu-v2; 9 ana senaryo k4b ile aynı)
  scripts/k5/                    k5_degerlendir.py, k5_modeller.py, k5_kilit.py, ood_ac.py
  results/k5-finalistler.{md,json}  (kilit belirteci bunların sha256'sını taşır)
  queues/k5-ood.{jsonl,beklenti.json}
  data/splits/                   yerel güncel (segment-ayrık + test komşu listeleri dahil)
  data/m3fd_duman/val/           32 kare (aşama-1 dumanı; 56 MB) — test verisi DEĞİL
  orkestra/                      SK güncel kopyası
'kapsar' BOŞ: rakip_degerlendir baytları k4c'den farklı (k4 defterleri bu paketi kabul etmez → k4 kuyrukları bu paketle koşmaz).
Kullanım: PYTHONIOENCODING=utf-8 env/.venv/Scripts/python.exe colab/paket_hazirla_k5.py [--drive-yok]
"""
import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
SK = WS / "tools"
TABAN = WS / "colab" / "k4c-paket.zip"
TABAN_SURUM = "72931433f4c9"
CIKTI = WS / "colab" / "k5-paket.zip"
DEFTER = WS / "colab" / "k5_l4.ipynb"
DRIVE = Path("<DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon")
ORKESTRA = ["kosum.py", "kuyruk.py", "beklenti_kontrol.py", "leaderboard.py", "replikasyon_kapisi.py"]
HARIC_PARCA = {"__pycache__", ".git", ".venv"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def icerik():
    """{zip adı: bayt} — k4c tabanı + K5 üstüne yazımları."""
    D = {}
    with zipfile.ZipFile(TABAN) as z:
        m = json.loads(z.read("PAKET.json"))
        assert m["surum"] == TABAN_SURUM, f"k4c sürümü {m['surum']} ≠ {TABAN_SURUM}"
        for ad in z.namelist():
            if ad != "PAKET.json" and not ad.startswith("colab/"):
                D[ad] = z.read(ad)
    ust = {"scripts/rakip_degerlendir.py": WS / "scripts" / "k5" / "_ready" / "rakip_degerlendir.py",
           "scripts/bozulma.py": WS / "scripts" / "bozulma.py", "scripts/DEGRADATION.md": WS / "scripts" / "DEGRADATION.md",
           "results/k5-finalistler.md": WS / "results" / "k5-finalistler.md",
           "results/k5-finalistler.json": WS / "results" / "k5-finalistler.json",
           "queues/k5-l4.jsonl": WS / "queues" / "k5-l4.jsonl", "queues/k5-l4.beklenti.json": WS / "queues" / "k5-l4.beklenti.json"}
    for ad in ("h09_gate_intervention.py", "h09b_decomposition.py", "h11_padding.py", "h13_kahin_dolgu.py", "hata_kirilim.py"):   # H13 kâhin (L4)
        ust[f"scripts/analysis/{ad}"] = WS / "scripts" / "analysis" / ad
    for p in sorted((WS / "variants" / "h11_padding").glob("*")):
        if p.is_file() and p.suffix in (".py", ".json", ".md"):
            ust[f"variants/h11_padding/{p.name}"] = p
    for ad in ("k5_degerlendir.py", "k5_modeller.py", "k5_kilit.py", "ood_ac.py"):
        ust[f"scripts/k5/{ad}"] = WS / "scripts" / "k5" / ad
    for ad in ORKESTRA:
        ust[f"orkestra/{ad}"] = SK / ad
    for kok, onek in ((WS / "data" / "splits", "data/splits"), (WS / "data" / "m3fd_duman" / "val", "data/m3fd_duman/val")):
        for p in sorted(kok.rglob("*")):
            if p.is_file() and not (HARIC_PARCA & set(p.relative_to(kok).parts)):
                ust[f"{onek}/{p.relative_to(kok).as_posix()}"] = p
    eksik = [str(p) for p in ust.values() if not p.exists()]
    assert not eksik, f"eksik: {eksik}"
    degisen = sorted(ad for ad, p in ust.items() if ad in D and D[ad] != p.read_bytes())
    eklenen = sorted(ad for ad in ust if ad not in D)
    for ad, p in ust.items():
        D[ad] = p.read_bytes()
    return D, degisen, eklenen


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-yok", action="store_true")
    ap.add_argument("--surum-yaz", action="store_true", help="yalnız sürümü bas (defter üretimi için)")
    a = ap.parse_args()
    D, degisen, eklenen = icerik()
    dosyalar = {ad: sha(b) for ad, b in D.items()}
    surum = hashlib.sha256(json.dumps(dosyalar, sort_keys=True).encode()).hexdigest()[:12]
    if a.surum_yaz:
        print(surum)
        return 0
    import re
    kod = "".join("".join(c["source"]) for c in json.loads(DEFTER.read_text(encoding="utf-8"))["cells"])
    gom = re.search(r"BEKLENEN_PAKET = '([0-9a-f]+)'", kod).group(1)
    assert gom == surum, f"k5_l4.ipynb gömülü sürüm {gom} ≠ paket {surum} → önce colab/defter_uret_k5.py"
    meta = {"surum": surum, "surum_kapsami": "colab/ hariç içerik özeti", "kapsar": [], "taban": f"k4c-paket.zip {TABAN_SURUM}",
            "olusturma": datetime.now().isoformat(timespec="seconds"), "konu": "DDIL EO/IR güvenilirlik füzyonu — K5 OOD",
            "kuyruklar": ["k5-l4"], "k4c_ustune_yazilan": degisen, "k4c_ustune_eklenen_sayi": len(eklenen),
            "defter": {"k5_l4.ipynb": sha(DEFTER.read_bytes())}, "dosyalar": dosyalar}
    with zipfile.ZipFile(CIKTI, "w", zipfile.ZIP_DEFLATED) as z:
        for ad in sorted(D):
            z.writestr(ad, D[ad])
        z.write(DEFTER, "colab/k5_l4.ipynb")
        z.writestr("PAKET.json", json.dumps(meta, ensure_ascii=False, indent=1))
    with zipfile.ZipFile(CIKTI) as z:
        bozuk = [ad for ad, h in dosyalar.items() if sha(z.read(ad)) != h]
        assert not bozuk, bozuk
        adlar = z.namelist()
    assert not any(x.startswith("data/") and not x.startswith(("data/splits/", "data/m3fd_duman/val/", "data/data_manifest"))
                   for x in adlar), "test/OOD görüntüsü pakete girmemeli"
    print(f"yazıldı: {CIKTI} · sürüm {surum} · {len(adlar)} dosya · {CIKTI.stat().st_size / 1e6:.1f} MB")
    print("k4c üstüne yazılan:", degisen)
    print("eklenen:", len(eklenen), "dosya (", ", ".join(sorted({'/'.join(x.split('/')[:2]) for x in eklenen})), ")")
    if not a.drive_yok:
        assert DRIVE.exists(), f"Drive yok: {DRIVE}"
        for kaynak in (CIKTI, DEFTER):
            hedef = DRIVE / kaynak.name
            if kaynak == DEFTER and hedef.exists() and hedef.read_bytes() != kaynak.read_bytes():
                print(f"UYARI: Drive'da farklı {hedef.name} var (Colab kaydı olabilir) → üzerine yazılıyor (K5 ilk kopya)")
            shutil.copy2(kaynak, hedef)
            h1, h2 = sha(kaynak.read_bytes()), sha(hedef.read_bytes())
            assert h1 == h2, f"Drive sha256 farklı: {hedef}"
            print(f"Drive ← {kaynak.name} · sha256 {h1} (eşleşti)")
        acik = json.loads((DRIVE / "PAKET.json").read_text(encoding="utf-8")).get("surum")
        print("Drive'daki açık PAKET.json sürümü (DOKUNULMADI):", acik)
    return 0


if __name__ == "__main__":
    sys.exit(main())
