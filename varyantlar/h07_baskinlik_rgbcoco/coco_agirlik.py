# -*- coding: utf-8 -*-
"""H07 — COCO ön-eğitimli Ultralytics `yolov8n.pt` (AGPL-3.0, çatalla aynı lisans) programatik getirici; yalnız stdlib.

Pin: sha256 `f59b3d83…` (2026-12-08: github.com/ultralytics/assets releases v8.3.0 ve v8.2.0'daki yolov8n.pt bayt-aynı).
Yerel dosya (varyantlar/h07_baskinlik_rgbcoco/agirlik/yolov8n.pt; pakete girer) varsa ve sha tutuyorsa o kullanılır;
yoksa sırayla URL'lerden indirilir, sha doğrulanmadan yerine konmaz. sha tutmazsa DURUR (sessiz başka ağırlık yok).
Kullanım: python coco_agirlik.py  → yol + sha yazar
"""
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

BURADA = Path(__file__).resolve().parent
YOL = BURADA / "agirlik" / "yolov8n.pt"
SHA256 = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
BAYT = 6549796
URLLER = ("https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
          "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for parca in iter(lambda: f.read(1 << 20), b""):
            h.update(parca)
    return h.hexdigest()


def getir(yol=YOL):
    yol = Path(yol)
    if yol.exists():
        s = sha(yol)
        if s != SHA256:
            raise SystemExit(f"H07 DUR: {yol} sha256 {s} ≠ pin {SHA256}")
        return yol
    yol.parent.mkdir(parents=True, exist_ok=True)
    hatalar = []
    for url in URLLER:
        tmp = yol.with_suffix(".indiriliyor")
        try:
            urllib.request.urlretrieve(url, tmp)
            s = sha(tmp)
            if s != SHA256:
                hatalar.append(f"{url}: sha {s}")
                tmp.unlink(missing_ok=True)
                continue
            os.replace(tmp, yol)
            print(f"[H07] yolov8n.pt indirildi: {url} → {yol} (sha256 {SHA256[:12]}… doğrulandı)", flush=True)
            return yol
        except Exception as e:  # ağ hatası → sıradaki URL
            hatalar.append(f"{url}: {e!r}")
            tmp.unlink(missing_ok=True)
    raise SystemExit("H07 DUR: yolov8n.pt indirilemedi / sha tutmadı:\n  " + "\n  ".join(hatalar))


if __name__ == "__main__":
    p = getir()
    print(p, sha(p))
    sys.exit(0)
