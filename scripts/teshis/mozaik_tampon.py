# Mozaik eş-seçim tamponu: cache='ram' ile cache=False karşılaştırması (çatal kodu, değiştirilmeden; yalnız gözlem sarmalı).
import sys, os, random, collections, warnings
warnings.filterwarnings("ignore")
repo, yaml_, frac, n_ornek = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, repo)
import numpy as np
if not hasattr(np, "trapz"): np.trapz = np.trapezoid
from ultralytics.cfg import get_cfg
from ultralytics.data.utils import check_det_dataset
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data import augment as A
for cache in ("ram", False):
    random.seed(0); np.random.seed(0)
    cfg = get_cfg(overrides=dict(data=yaml_, imgsz=640, batch=16, cache=cache, fraction=frac, use_simotm="RGBT", channels=4,
                                 pairs_rgb_ir=["visible", "infrared"], close_mosaic=10, mode="train", task="detect"))
    data = check_det_dataset(yaml_)
    ds = build_yolo_dataset(cfg, data["train"], 16, data, mode="train", rect=False, stride=32, use_simotm="RGBT", pairs_rgb_ir=["visible", "infrared"])
    secilen = collections.Counter()
    orj = A.Mosaic.get_indexes
    def izle(self, buffer=True):
        r = orj(self, buffer); secilen.update(r); return r
    A.Mosaic.get_indexes = izle
    ana = collections.Counter()
    for _ in range(n_ornek):
        i = random.randrange(len(ds)); ana[i] += 1; ds[i]
    A.Mosaic.get_indexes = orj
    print(f"cache={cache!r}: veri={len(ds)} görüntü, max_buffer_length={ds.max_buffer_length}, tampon boyu={len(ds.buffer)}, "
          f"{n_ornek} örnekte mozaik eşi olarak seçilen FARKLI görüntü={len(secilen)}, "
          f"en sık eşin payı={max(secilen.values())/sum(secilen.values()):.4f}, eş seçimlerinin tampon-içi oranı="
          f"{sum(v for k,v in secilen.items() if k in set(ds.buffer))/sum(secilen.values()):.3f}", flush=True)
    del ds
