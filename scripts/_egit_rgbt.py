# -*- coding: utf-8 -*-
"""YOLOv11-RGBT (wandahangFY @ 9cc2e208) eğitim SARMALAYICISI — baselines/yolov11rgbt/ içindeki hiçbir dosya değişmez.

Repo kendi Ultralytics çatalını (8.3.75, RGBT değişiklikli) içerir. Ortamdaki pip `ultralytics` (8.3.40) ile ÇAKIŞMASIN
diye çatal `sys.path[0]`'a konur ve içe aktarılan modülün yolu DOĞRULANIR (pip sürümü gelirse koşum durur).
Ayarlar repo'nun `train_RGBT.py` örneğiyle ve YOLOv11-RGBT makalesinin (Wan vd. 2025) protokolüyle aynıdır:
SGD, imgsz 640, batch 16, 300 epoch, close_mosaic 10 (örnek betik; --close-mosaic ile değişir — Wan'ın yayımlanan M3FD
checkpoint'lerinde 0), ön-eğitimsiz (yaml'dan sıfırdan), diğer hiperparametreler varsayılan.
DİKKAT (baselines/DIAGNOSIS-calib-2026-12-06.md): cache='ram' bu çatalda mozaik eş tamponunu dondurur; varsayılan cache=False.

Kollar:
  dual : yolov8n-RGBT-midfusion.yaml, use_simotm=RGBT, channels=4 (RGB 3 + IR 1), visible/ → infrared/ eşleme
  rgb  : yolov8n.yaml, use_simotm=RGB, channels=3, visible/
  ir   : yolov8n.yaml, use_simotm=RGB, channels=3, infrared/ (gri IR PNG 3 kanal olarak okunur; çatalın
         *-inf.yaml tanımlarıyla aynı yol)
"""
import argparse
import os
import sys
import time

import numpy as np

# Y6 (baselines/PATCHES.md): numpy ≥2.4'te `np.trapz` kaldırıldı (2.0'dan beri `np.trapezoid` takma adıydı); çatalın
# utils/metrics.py compute_ap'i onu çağırır → aynı fonksiyona takma ad (sayısal sonuç birebir aynı).
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--kol", choices=["dual", "rgb", "ir"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", choices=["acik", "kapali"], default="acik")
    ap.add_argument("--cache", default="False")
    ap.add_argument("--close-mosaic", type=int, default=10,
                    help="vars. 10 (train_RGBT.py örneği). Wan vd. 2025'in yayımlanan M3FD checkpoint'lerinde train_args "
                         "close_mosaic=0 (baselines/DIAGNOSIS-calib-2026-12-06.md H-a)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--project", required=True)
    ap.add_argument("--name", default="egitim")
    a = ap.parse_args()

    repo = os.path.abspath(a.repo)
    sys.path.insert(0, repo)
    import ultralytics
    from ultralytics import YOLO
    if not os.path.abspath(ultralytics.__file__).startswith(repo):
        raise SystemExit(f"HATA: ultralytics çataldan değil: {ultralytics.__file__} (beklenen {repo})")
    import torch

    modeller = {
        "dual": ("ultralytics/cfg/models/v8-RGBT/yolov8n-RGBT-midfusion.yaml", "RGBT", 4),
        "rgb": ("ultralytics/cfg/models/v8/yolov8n.yaml", "RGB", 3),
        "ir": ("ultralytics/cfg/models/v8/yolov8n.yaml", "RGB", 3),
    }
    yaml_rel, simotm, kanal = modeller[a.kol]
    yaml_yol = os.path.join(repo, *yaml_rel.split("/"))  # 'n' ölçeği dosya adından (yaml_model_load birleşik ad)
    cache = {"false": False, "true": True, "ram": "ram", "disk": "disk"}[a.cache.lower()]
    if cache in ("ram", True):
        # TESHIS-kalib-2026-12-06: çatal (8.3.75 tabanı) upstream 8.3.129 düzeltmesini (PR #20474) içermiyor →
        # cache='ram' ile Mosaic eşleri eğitim boyunca SABİT ~128 görüntülük tampondan seçilir (kalibrasyon −7 mAP50).
        print("[_egit_rgbt] UYARI: cache=ram çatalda mozaik tamponunu dondurur (baselines/DIAGNOSIS-calib-2026-12-06.md); "
              "yalnız teşhis A/B kolunda bilerek kullanılmalı", flush=True)
    print(f"[_egit_rgbt] ultralytics={ultralytics.__version__} ({ultralytics.__file__}) torch={torch.__version__} "
          f"kol={a.kol} model={yaml_rel} use_simotm={simotm} channels={kanal} amp={a.amp} cache={cache} "
          f"close_mosaic={a.close_mosaic}", flush=True)
    model = YOLO(yaml_yol)
    print(f"[_egit_rgbt] parametre={sum(p.numel() for p in model.model.parameters())} "
          f"olcek={model.model.yaml.get('scale')}", flush=True)
    t0 = time.time()
    model.train(
        data=a.data,
        cache=cache,
        imgsz=a.imgsz,
        epochs=a.epochs,
        batch=a.batch,
        close_mosaic=a.close_mosaic,
        workers=a.workers,
        device=a.device,
        optimizer="SGD",
        pretrained=False,
        seed=a.seed,
        deterministic=True,
        amp=(a.amp == "acik"),
        use_simotm=simotm,
        channels=kanal,
        pairs_rgb_ir=["visible", "infrared"],
        project=a.project,
        name=a.name,
        exist_ok=True,
        verbose=True,
    )
    if torch.cuda.is_available():
        print(f"[_egit_rgbt] max_bellek_gb={torch.cuda.max_memory_reserved() / 1e9:.2f} sure_sn={time.time() - t0:.1f}",
              flush=True)


if __name__ == "__main__":
    main()
