# OOD COCO json'larının değerlendiricinin coco_degerlendir'i ile biçim uyumu — MODEL YOK, GT'den sentetik tahmin.
import contextlib, io, json, sys
from pathlib import Path
WS = Path(sys.argv[1])
sys.path.insert(0, str(WS / "scripts"))
from rakip_degerlendir import coco_degerlendir
from pycocotools.coco import COCO
sys.stdout.reconfigure(encoding="utf-8")
out = {"aciklama": "Sentetik tahmin (model yok): A = tüm iscrowd=0 GT kutuları skor 0.5 + her görüntüye 1 sahte Lamp(4) kutusu; "
                   "B = A + her iscrowd=1 (bicycle/dog) bölgesine skor 0.95 (TP lerden yüksek) People(0) tahmini. Beklenen: A→100; B→coco.json 100 "
                   "(yok-sayma çalışıyor), coco_cikar.json <100.",
       "komut": "env/.venv/Scripts/python.exe -I scripts/diagnosis/ood_bicim_denetimi.py ."}
for ad in ("llvip", "flir"):
    ana = json.loads((WS / f"data/ood/{ad}/test/coco.json").read_text(encoding="utf-8"))
    A = [{"image_id": x["image_id"], "category_id": x["category_id"], "bbox": x["bbox"], "score": 0.5}
         for x in ana["annotations"] if not x["iscrowd"]]
    A += [{"image_id": im["id"], "category_id": 4, "bbox": [0, 0, 20, 20], "score": 0.99} for im in ana["images"]]
    seen = set()
    B = list(A)
    for x in ana["annotations"]:
        if x["iscrowd"] and (x["image_id"], tuple(x["bbox"])) not in seen:
            seen.add((x["image_id"], tuple(x["bbox"])))
            B.append({"image_id": x["image_id"], "category_id": 0, "bbox": x["bbox"], "score": 0.95})
    r = {}
    for js in ("coco.json", "coco_cikar.json"):
        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO(str(WS / f"data/ood/{ad}/test/{js}"))
        for ad_t, T in (("A", A), ("B", B)):
            m50, m5095, sinif = coco_degerlendir(gt, [dict(t) for t in T])
            r[f"{js}|{ad_t}"] = {"map50": round(m50, 3), "map5095": round(m5095, 3), "sinif": {k: round(v, 3) for k, v in sinif.items()}}
    out[ad] = r
    print(ad, json.dumps(r, ensure_ascii=False))
(WS / "data/meta/ood_bicim_denetimi.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
