# -*- coding: utf-8 -*-
"""K4 tur 1 (H01) temiz-fark mekanizması: sınıf katkı ayrışımı (6 sınıf mAP'e katkı = ΔAP/6), Truck karışıklığı
(TIDE-benzeri, güven ≥ 0.25), blok bazında temiz Δ. Girdi: preds_temiz.json.gz (sahne/val). TEST'e DOKUNMAZ.
Kullanım: env/.venv/Scripts/python.exe -I -X utf8 scripts/analysis/h01_temiz_mekanizma.py --ws ."""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hata_kirilim as hk  # noqa: E402

H = ["20261207-044840_yolov8_dual_md_s0", "20261207-054530_yolov8_dual_md_s1", "20261207-064208_yolov8_dual_md_s2"]
T = ["20261206-145017_yolov8_dual_s0", "20261206-170559_yolov8_dual_s1", "20261206-192142_yolov8_dual_s2"]
ap = argparse.ArgumentParser(); ap.add_argument("--ws", default="."); ap.add_argument("--cikti", default="results/analysis/h01_temiz_mekanizma.json")
a = ap.parse_args(); ws = Path(a.ws).resolve()
gt = hk.coco_yukle(ws / "data/m3fd/sahne/val/coco.json"); ids = sorted(gt.getImgIds()); G = hk.gt_dizi(gt)
O = {"kosum": {}}
for kol, L in (("h01", H), ("taban", T)):
    for sd, r in enumerate(L):
        d = hk.preds_oku(ws / "runs" / r / "degerlendirme/preds_temiz.json.gz")
        m, sin = hk.Eslesme(gt, d).ap()
        gs, fs, km = hk.tide_lite(G, d, ids)
        tr = 5  # Truck
        O["kosum"][r] = {"kol": kol, "seed": sd, "map50": m, "ap50_sinif": sin,
                         "truck_gt": {k: int(v) for k, v in gs[tr].items()},
                         "truck_gt_car_karisik": int(km[tr, 1]), "truck_gt_toplam": int(km[tr].sum()),
                         "car_gt_truck_karisik": int(km[1, tr]),
                         "people_gt": {k: int(v) for k, v in gs[0].items()}, "car_gt": {k: int(v) for k, v in gs[1].items()}}
        print(kol, sd, round(m, 2), {k: round(v, 1) for k, v in sin.items()}, "Truck→Car", int(km[tr, 1]), "/", int(km[tr].sum()), "Truck TP", gs[tr].get("tp", 0))
S = hk.SINIFLAR
kat = {c: [(O["kosum"][H[s]]["ap50_sinif"][c] - O["kosum"][T[s]]["ap50_sinif"][c]) / 6 for s in range(3)] for c in S}
O["sinif_katki_mAP"] = {c: {"seed": v, "ort": float(np.mean(v))} for c, v in kat.items()}
O["toplam_delta"] = [O["kosum"][H[s]]["map50"] - O["kosum"][T[s]]["map50"] for s in range(3)]
O["truck_disi_5sinif_katki"] = [sum(kat[c][s] for c in S if c != "Truck") for s in range(3)]
print("sınıf katkısı (mAP puanı):", {c: [round(x, 2) for x in v] for c, v in kat.items()})
print("toplam Δ (preds):", [round(x, 2) for x in O["toplam_delta"]], "Truck dışı katkı:", [round(x, 2) for x in O["truck_disi_5sinif_katki"]])
(ws / a.cikti).write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")

# D-ECE (temiz, IoU≥0.5; hata_kirilim.d_ece) — kartın 'Yan etkiler' satırı (taban 0.062; > 0.10 raporlanır)
O["d_ece"] = {}
for r in H + T:
    d = hk.preds_oku(ws / "runs" / r / "degerlendirme/preds_temiz.json.gz")
    O["d_ece"][r] = hk.d_ece(G, d, ids)[0]
print("D-ECE:", {r[-20:]: round(v, 4) for r, v in O["d_ece"].items()})
print("D-ECE ort H01", round(float(np.mean([O["d_ece"][r] for r in H])), 4), "taban", round(float(np.mean([O["d_ece"][r] for r in T])), 4))
(ws / a.cikti).write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")
