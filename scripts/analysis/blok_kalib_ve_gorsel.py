# -*- coding: utf-8 -*-
"""K3.5 ek: (1) kalibrasyon v2 modelinin (rastgele 8:2 eğitimli) sahne/val bloklarındaki AP50'si — val etiket/görüntü
sağlamlık denetimi; (2) seçilen val karelerinde GT + dual s0 tahminlerini (güven≥0.25) çizen görseller.
Kullanım: python -I scripts/analysis/blok_kalib_ve_gorsel.py --ws . --kareler 3730,3000,2720 --cikti cache/analysis/gorsel"""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hata_kirilim import Eslesme, coco_yukle, preds_oku  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--ws", default="."); ap.add_argument("--kareler", default="")
ap.add_argument("--cikti", default="cache/analysis/gorsel"); a = ap.parse_args()
ws = Path(a.ws); val = ws / "data/m3fd/sahne/val"
gt = coco_yukle(val / "coco.json"); ids = sorted(gt.getImgIds())
bm = json.loads((ws / "data/splits/m3fd_bolme_meta.json").read_text(encoding="utf-8"))["sahne"]["val_bloklari_ilk_son_n"]
kp = ws / "cache/analysis/eval/sahneval_kalib_v2/preds_temiz.json.gz"
dp = sorted(ws.glob("runs/*_yolov8_dual_s0/degerlendirme/preds_temiz.json.gz"))[-1]
Ek, Ed = Eslesme(gt, preds_oku(kp)), Eslesme(gt, preds_oku(dp))
sonuc = {}
for k, (ilk, son, n) in enumerate(bm):
    alt = [i for i in ids if int(ilk) <= i <= int(son)]
    sonuc[f"B{k+1:02d}:{ilk}-{son}"] = {"kalib_v2": round(Ek.ap(alt)[0], 1), "dual_s0_sahne": round(Ed.ap(alt)[0], 1), "n": len(alt)}
print(json.dumps(sonuc, ensure_ascii=False, indent=0))
(ws / "results/analiz").mkdir(parents=True, exist_ok=True)
(ws / "results/analysis/blok_kalib_v2.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
out = Path(a.cikti); out.mkdir(parents=True, exist_ok=True)
dets = preds_oku(dp)
renk = [(0, 255, 0), (255, 0, 0), (0, 165, 255), (255, 0, 255), (0, 255, 255), (128, 0, 128)]
for s in [int(x) for x in a.kareler.split(",") if x]:
    g = next(x for x in gt.dataset["images"] if x["id"] == s)
    rgb = cv2.imread(str(val / "images_rgb" / g["file_name"])); ir = cv2.imread(str(val / "images_ir" / g["file_name"]))
    for im in (rgb, ir):
        for an in gt.loadAnns(gt.getAnnIds(imgIds=[s])):
            x, y, w, h = map(int, an["bbox"]); cv2.rectangle(im, (x, y), (x + w, y + h), (255, 255, 255), 2)
        for d in dets:
            if d["image_id"] == s and d["score"] >= 0.25:
                x, y, w, h = map(int, d["bbox"]); cv2.rectangle(im, (x, y), (x + w, y + h), renk[d["category_id"]], 1)
    cv2.imwrite(str(out / f"{s:05d}_rgb_ir.jpg"), np.concatenate([rgb, ir], 1))
print("görseller:", out)
