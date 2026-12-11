# -*- coding: utf-8 -*-
"""OOD test paketini (data/ood_paket/ood_<veri>_test.zip, veri-hazırlayıcı 2026-12-08) sha256 doğrulayıp <veri_kok>/ood/<veri>/ altına
açar. Görüntülere BAKMAZ, metrik üretmez (yalnız dosya sayımı). Zaten açık ve .tamam + görüntü sayısı tutuyorsa dokunmaz.
Kullanım: python scripts/k5/ood_ac.py --veri llvip [--zip-dir data/ood_paket] [--veri-kok data] [--run-dir {RUN_DIR}]
"""
import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
N = {"llvip": 3463, "flir": 1013}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True, choices=sorted(N))
    ap.add_argument("--zip-dir", default=str(WS / "data" / "ood_paket"))
    ap.add_argument("--veri-kok", default=os.environ.get("DDIL_VERI_KOK", str(WS / "data")))
    ap.add_argument("--run-dir", default=None)
    a = ap.parse_args()
    t0 = time.time()
    z = Path(a.zip_dir) / f"ood_{a.veri}_test.zip"
    bek = (Path(a.zip_dir) / f"ood_{a.veri}_test.sha256").read_text().split()[0]
    hedef = Path(a.veri_kok) / "ood" / a.veri / "test"

    def sayim():
        return {m: len(list((hedef / f"images_{m}").glob("*"))) if (hedef / f"images_{m}").exists() else 0 for m in ("rgb", "ir")}
    s = sayim()
    acildi = 0
    if not ((hedef / ".tamam").exists() and s["rgb"] == s["ir"] == N[a.veri] and (hedef / "coco.json").exists()):
        h = hashlib.sha256()
        with open(z, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        if h.hexdigest() != bek:
            raise SystemExit(f"SHA256 UYUŞMUYOR: {z.name} {h.hexdigest()} ≠ {bek}")
        with zipfile.ZipFile(z) as zz:
            for ad in zz.namelist():
                if not (Path(a.veri_kok) / ad).exists():
                    zz.extract(ad, a.veri_kok)
                    acildi += 1
        s = sayim()
    assert s["rgb"] == s["ir"] == N[a.veri], f"görüntü sayısı {s} ≠ {N[a.veri]}"
    print(f"[ood_ac] {a.veri}: {s} · açılan dosya {acildi} · {time.time() - t0:.0f}s", flush=True)
    if a.run_dir:
        m = {"k5_map50": float(s["rgb"]), "k5_ood_n_kare": s["rgb"], "k5_ood_acilan": acildi, "egitim_sure_sn": 0.0,
             "param_sayisi": 0, "cihaz": "cpu", "alt_grup": {}}
        (Path(a.run_dir) / "metrics.json").write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
