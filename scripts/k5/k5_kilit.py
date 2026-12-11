# -*- coding: utf-8 -*-
"""K5 test kilidi belirteci — YALNIZ ŞEF çalıştırır (deney-yürütücü çalıştırmaz).

  durum   belirteç var mı, finalist dosyaları değişmiş mi
  ac      kuyruk/K5_TEST_KILIDI.json yazar: finalist dosyalarının (sonuclar/k5-finalistler.md, scripts/k5/k5_modeller.py) sha256'sı,
          açan, zaman. Köprü (k5_degerlendir.py, damsdet_kos.py) test/OOD bölümünü ancak DDIL_TEST_KILIDI=ACIK ortamı + bu belirteç +
          sha eşleşmesiyle açar. Colab için aynı dosya Drive'daki k5 köküne kopyalanır (defter hücre 1 denetler).
Kullanım: env/.venv/Scripts/python.exe scripts/k5/k5_kilit.py durum | ac --acan sef
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k5_degerlendir as K  # noqa: E402


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("komut", choices=("durum", "ac"))
    ap.add_argument("--acan", default=None)
    a = ap.parse_args()
    simdiki = K.finalist_sha()
    if a.komut == "durum":
        if not K.BELIRTEC.exists():
            print("KİLİT KAPALI (belirteç yok) · finalist sha:", simdiki)
            return
        B = json.loads(K.BELIRTEC.read_text(encoding="utf-8"))
        print("belirteç:", json.dumps(B, ensure_ascii=False), "· finalist dosyaları", "AYNI" if B.get("finalist_sha256") == simdiki else "DEĞİŞMİŞ")
        return
    if not a.acan:
        raise SystemExit("--acan zorunlu (kayıt)")
    if K.BELIRTEC.exists():
        raise SystemExit(f"belirteç zaten var: {K.BELIRTEC} (test bir kez; yeniden açma yok)")
    K.atomik_json(K.BELIRTEC, {"acan": a.acan, "zaman": time.strftime("%Y-%m-%dT%H:%M:%S"), "finalist_sha256": simdiki,
                               "not": "K5 test kilidi açıldı; finalist listesi bu sha ile donduruldu (deney-sozlesmesi D1)"})
    print("yazıldı:", K.BELIRTEC)


if __name__ == "__main__":
    main()
