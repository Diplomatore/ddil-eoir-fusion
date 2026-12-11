# -*- coding: utf-8 -*-
"""K5 değerlendirici kurulumu — ŞEF çalıştırır, k4-h15-v2 KUYRUK.done yazıldıktan SONRA (H15 rakip_degerlendir sha'sını kaydeder;
koşum sürerken dosya değişmez). Adımlar:
  1. runs/kuyruklar/k4-h15-v2.KUYRUK.done var mı (yoksa DUR; --zorla ile atlanmaz)
  2. scripts/rakip_degerlendir.py sha256 = ESKI_SHA mı (beklenmeyen değişiklik → DUR)
  3. yedek scripts/rakip_degerlendir.ONCEKI-2026-12-09-k5.py, hazırlık sürümü (scripts/k5/_ready/rakip_degerlendir.py) yerine
  4. scripts/k5/test_fppi_ood.py --uctan (eski = yedek, yeni = kurulan): birim + M3FD val bayt-eşitliği + uçtan uca; GEÇMEZSE geri al
Kullanım: env/.venv/Scripts/python.exe scripts/k5/uygula.py
"""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
RD = WS / "scripts" / "rakip_degerlendir.py"
HAZIR = WS / "scripts" / "k5" / "_ready" / "rakip_degerlendir.py"
YEDEK = WS / "scripts" / "rakip_degerlendir.ONCEKI-2026-12-09-k5.py"
ESKI_SHA = "43ef2153"   # önek (tam değer: results/analysis/k5_fppi_test.json 'eski_sha256')
DONE = WS / "runs" / "kuyruklar" / "k4-h15-v2.KUYRUK.done"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if not DONE.exists():
        raise SystemExit(f"DUR: {DONE.name} yok — k4-h15-v2 bitmeden değerlendirici değiştirilmez")
    s = sha(RD)
    if s == sha(HAZIR):
        print("zaten kurulu:", s)
        return
    if not s.startswith(ESKI_SHA):
        raise SystemExit(f"DUR: scripts/rakip_degerlendir.py beklenmeyen sha {s}")
    shutil.copy2(RD, YEDEK)
    shutil.copy2(HAZIR, RD)
    print("kuruldu:", sha(RD), "· yedek:", YEDEK.name)
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "CUDA_VISIBLE_DEVICES": ""}
    rc = subprocess.call([sys.executable, str(WS / "scripts" / "k5" / "test_fppi_ood.py"), "--eski", str(YEDEK), "--yeni", str(RD),
                          "--uctan", "--cikti", str(WS / "results" / "analysis" / "k5_fppi_test_kurulum.json")], cwd=str(WS), env=env)
    if rc != 0:
        shutil.copy2(YEDEK, RD)
        raise SystemExit(f"TEST GEÇMEDİ (rc={rc}) — eski değerlendirici GERİ KONDU")
    print("TAMAM: K5 değerlendirici kurulu; test GEÇTİ")


if __name__ == "__main__":
    main()
