# -*- coding: utf-8 -*-
"""K3.5 ek: IoU eşiği duyarlılığı (AP@0.3 / 0.5 / 0.7) — konum/etiket-kuralı payını ölçer. Sahne/val, temiz.
Kullanım: python -I scripts/analysis/iou_duyarlilik.py --ws ."""
import argparse, contextlib, io, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hata_kirilim import coco_yukle, preds_oku, SINIFLAR  # noqa: E402
from pycocotools.cocoeval import COCOeval

ap = argparse.ArgumentParser(); ap.add_argument("--ws", default="."); a = ap.parse_args()
ws = Path(a.ws); gt = coco_yukle(ws / "data/m3fd/sahne/val/coco.json")
out = {}
import re
for p in sorted(q for q in ws.glob("runs/*/degerlendirme/preds_temiz.json.gz") if re.match(r"^20261206-\d{6}_yolov8_(rgb|ir|dual)_s\d$", q.parent.parent.name)):
    ad = p.parent.parent.name
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(gt, gt.loadRes(preds_oku(p)), "bbox"); e.params.iouThrs = np.array([0.3, 0.5, 0.7])
        e.evaluate(); e.accumulate()
    pr = e.eval["precision"]  # T,R,K,A,M
    r = {}
    for ti, t in enumerate([0.3, 0.5, 0.7]):
        s = {SINIFLAR[k]: float(np.mean(pr[ti, :, k, 0, 2][pr[ti, :, k, 0, 2] > -1]) * 100) for k in range(6)}
        r[f"iou{t}"] = {"map": float(np.mean(list(s.values()))), **s}
    out[ad] = r
    print(ad[-14:], {k: round(v["map"], 1) for k, v in r.items()}, "People", [round(r[k]["People"], 1) for k in r])
(ws / "results/analysis/iou_duyarlilik.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
