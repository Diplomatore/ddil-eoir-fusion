# -*- coding: utf-8 -*-
"""K3.5 ezber denetimi için sahne/TRAIN alt kümesi kurar (test kümesine DOKUNMAZ).

Ön-kayıtlı seçim (koşumdan önce yazıldı, 2026-12-06 tahlilci): sahne/train'den random.Random(0).sample ile 420 kare
(val ile aynı büyüklük). Görüntüler hardlink (kopya yok), coco.json alt kümesi yazılır. Çıktı rakip_degerlendir.py
--bolum-dir ile doğrudan kullanılır.

Kullanım: python scripts/analysis/alt_kume_kur.py --ws . --n 420 --seed 0 --cikti cache/analysis/train420
"""
import argparse
import json
import os
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=".")
    ap.add_argument("--n", type=int, default=420)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()
    ws = Path(a.ws)
    kaynak = ws / "data/m3fd/sahne/train"
    coco = json.loads((kaynak / "coco.json").read_text(encoding="utf-8"))
    ids = sorted(g["id"] for g in coco["images"])
    sec = set(random.Random(a.seed).sample(ids, a.n))
    cik = Path(a.cikti)
    for alt in ("images_rgb", "images_ir"):
        (cik / alt).mkdir(parents=True, exist_ok=True)
    yeni = {k: v for k, v in coco.items() if k not in ("images", "annotations")}
    yeni["images"] = [g for g in coco["images"] if g["id"] in sec]
    yeni["annotations"] = [x for x in coco["annotations"] if x["image_id"] in sec]
    for g in yeni["images"]:
        for alt in ("images_rgb", "images_ir"):
            hedef = cik / alt / g["file_name"]
            if not hedef.exists():
                try:
                    os.link(kaynak / alt / g["file_name"], hedef)
                except OSError:
                    hedef.write_bytes((kaynak / alt / g["file_name"]).read_bytes())
    (cik / "coco.json").write_text(json.dumps(yeni), encoding="utf-8")
    (cik / "secim.json").write_text(json.dumps({"kaynak": "sahne/train", "n": a.n, "seed": a.seed,
                                                "yontem": "random.Random(seed).sample(sorted(ids), n)",
                                                "ids": sorted(sec)}), encoding="utf-8")
    print(f"yazıldı: {cik} — {len(yeni['images'])} görüntü, {len(yeni['annotations'])} nesne")


if __name__ == "__main__":
    main()
