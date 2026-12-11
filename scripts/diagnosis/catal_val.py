# Çatalın kendi doğrulayıcısıyla (Wan'ın raporladığı metrik) ağırlık × görünüm değerlendirmesi. Rakip koduna dokunmaz.
import sys, os, json, warnings
warnings.filterwarnings("ignore")
repo = sys.argv[1]; sys.path.insert(0, repo)
import numpy as np
if not hasattr(np, "trapz"): np.trapz = np.trapezoid  # Y6
from ultralytics import YOLO
import ultralytics
assert os.path.abspath(ultralytics.__file__).lower().startswith(os.path.abspath(repo).lower()), ultralytics.__file__
sonuc = {}
for is_ in sys.argv[3:]:
    ad, agirlik, yaml_, simotm, ch = is_.split("|")
    m = YOLO(agirlik)
    r = m.val(data=yaml_, imgsz=640, batch=8, device=0, use_simotm=simotm, channels=int(ch), pairs_rgb_ir=["visible", "infrared"],
              plots=False, half=False, verbose=False, project=sys.argv[2], name=ad, exist_ok=True, workers=0)
    sonuc[ad] = {"map50": round(r.box.map50 * 100, 2), "map5095": round(r.box.map * 100, 2), "P": round(float(r.box.mp), 4), "R": round(float(r.box.mr), 4),
                 "ap50_sinif": {m.names[int(c)]: round(float(a) * 100, 2) for c, a in zip(r.box.ap_class_index, r.box.ap50)}}
    print("SONUC", ad, json.dumps(sonuc[ad], ensure_ascii=False), flush=True)
json.dump(sonuc, open(os.path.join(sys.argv[2], "sonuc.json"), "w"), ensure_ascii=False, indent=1)
