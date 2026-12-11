# -*- coding: utf-8 -*-
"""GEÇ-FÜZYON (GF) TABAN SATIRI — hipotezler/ONCELIK.md §2 tanımı AYNEN (val'de ayar YOK).

Birincil GF = ∪+NMS: her seed s ∈ {0,1,2} ve 9 senaryo için yolov8_rgb_s ∪ yolov8_ir_s tahminleri (preds_<senaryo>.json.gz,
güven ≥ 0.01 kesimli) görüntü başına birleştirilir → sınıf başına açgözlü NMS (IoU 0.7) → görüntü başına en çok 300 tespit.
İkincil GF = WBF (eşit ağırlık, iou_thr 0.55, skip 0.0, conf_type 'avg'): ensemble_boxes paketi env'de YOK → algoritma
ensemble_boxes 1.0.9 `weighted_boxes_fusion` ile aynı mantıkla burada yeniden yazıldı (kendi uygulaması; beyan edilir).
mAP50: hata_kirilim.Eslesme (pycocotools COCOeval eşleştirmesi, 101 nokta). Özetler bozulma.ozet_metrikleri mantığıyla.
Aynı boru hattından (preds düzeyi) taban dual, RGB-only ve IR-only satırları da yazılır.

Çıktı: sonuclar/gec_fuzyon_tabani.json (dondurulmuş). TEST KÜMESİNE DOKUNMAZ.
Kullanım: env/.venv/Scripts/python.exe -I -X utf8 scripts/analiz/gec_fuzyon.py --ws .
"""
import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BURADA = Path(__file__).resolve().parent
sys.path.insert(0, str(BURADA))
import hata_kirilim as hk  # noqa: E402

SENARYOLAR = hk.SENARYOLAR
BOZULMALAR = SENARYOLAR[1:]
DDIL_ALT = ["rgb_karartma", "ir_karartma", "paket_kaybi_p30", "paket_kaybi_p50"]
FOTO_ALT = ["gurultu", "bulaniklik", "sis", "ir_kontrast_kaybi"]
KARARTMA = ["rgb_karartma", "ir_karartma"]
PAKET = ["paket_kaybi_p30", "paket_kaybi_p50"]
GORULMEMIS = ["paket_kaybi_p30", "paket_kaybi_p50", "gurultu", "bulaniklik", "sis", "ir_kontrast_kaybi"]

KOSUMLAR = {
    "rgb": {0: "20261206-133058_yolov8_rgb_s0", 1: "20261206-154644_yolov8_rgb_s1", 2: "20261206-180202_yolov8_rgb_s2"},
    "ir": {0: "20261206-141059_yolov8_ir_s0", 1: "20261206-162645_yolov8_ir_s1", 2: "20261206-184217_yolov8_ir_s2"},
    "dual": {0: "20261206-145017_yolov8_dual_s0", 1: "20261206-170559_yolov8_dual_s1", 2: "20261206-192142_yolov8_dual_s2"},
}
NMS_IOU = 0.7
MAKS_TESPIT = 300
WBF_IOU = 0.55


def ozet(m):
    """m: senaryo → mAP50. bozulma.ozet_metrikleri + karartma/paket/görülmemiş alt ortalamaları."""
    o = {"temiz": m["temiz"],
         "mpc": float(np.mean([m[s] for s in BOZULMALAR])),
         "ddil": float(np.mean([m[s] for s in DDIL_ALT])),
         "foto": float(np.mean([m[s] for s in FOTO_ALT])),
         "karartma": float(np.mean([m[s] for s in KARARTMA])),
         "paket": float(np.mean([m[s] for s in PAKET])),
         "gorulmemis": float(np.mean([m[s] for s in GORULMEMIS]))}
    return o


def ust_n(dets, n=MAKS_TESPIT):
    by = defaultdict(list)
    for d in dets:
        by[d["image_id"]].append(d)
    out = []
    for L in by.values():
        L.sort(key=lambda x: -x["score"])
        out.extend(L[:n])
    return out


def gf_nms(d_rgb, d_ir):
    return ust_n(hk.nms_birlesim(d_rgb, d_ir, iou_esik=NMS_IOU))


def gf_wbf(d_rgb, d_ir, iou_thr=WBF_IOU, n_model=2):
    """ensemble_boxes 1.0.9 weighted_boxes_fusion (weights=[1,1], conf_type='avg', skip_box_thr=0) mantığı.
    Görüntü ve sınıf başına: kutular skor sırasıyla gezilir; aynı sınıftaki kümelenmiş kutulardan IoU'su en yüksek olan
    > iou_thr ise kümeye eklenir, küme kutusu skor-ağırlıklı ortalama, küme skoru = ort(skor); sonda
    skor × min(n_model, |küme|) / n_model."""
    by = defaultdict(list)
    for d in d_rgb + d_ir:
        by[(d["image_id"], d["category_id"])].append(d)
    out = []
    for (i, c), L in by.items():
        L = sorted(L, key=lambda x: -x["score"])
        kutu = np.zeros((len(L), 4)); skor_top = np.zeros(len(L)); koord_top = np.zeros((len(L), 4)); say = np.zeros(len(L), int)
        n = 0
        for d in L:
            b = np.array(hk.xyxy(d["bbox"])); s = d["score"]
            j = -1
            if n:
                iou = hk.iou_mat(b[None], kutu[:n])[0]
                k = int(iou.argmax())
                if iou[k] > iou_thr:
                    j = k
            if j < 0:
                j = n; n += 1
            koord_top[j] += s * b; skor_top[j] += s; say[j] += 1
            kutu[j] = koord_top[j] / skor_top[j]
        for j in range(n):
            sc = skor_top[j] / say[j] * min(n_model, say[j]) / n_model
            x1, y1, x2, y2 = kutu[j]
            out.append({"image_id": i, "category_id": c, "score": float(sc), "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]})
    return ust_n(out)


def preds_yol(ws, ad, s):
    return Path(ws) / "runs" / ad / "degerlendirme" / f"preds_{s}.json.gz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=".")
    ap.add_argument("--cikti", default="sonuclar/gec_fuzyon_tabani.json")
    ap.add_argument("--wbf", type=int, default=1)
    a = ap.parse_args()
    ws = Path(a.ws).resolve()
    coco_gt = hk.coco_yukle(ws / "data/m3fd/sahne/val/coco.json")
    O = {"_aciklama": __doc__.strip().splitlines()[0] + " — ONCELIK.md §2 tanımı; val'de ayar yapılmadı. "
         "Hesap anı: K4 tur 1 tahlili (2026-12-07). ONCELIK §2 bu dosyanın ilk K4 koşumundan ÖNCE dondurulmasını istiyordu; "
         "geç hesaplandı (girdiler yalnız K3 tek-modalite preds'leri, tanım önceden yazılı, serbest parametre yok → sonuca göre seçim imkânı yok).",
         "tanim": {"birincil": f"union+NMS sinif basina IoU {NMS_IOU}, <= {MAKS_TESPIT}/goruntu, preds guven >= 0.01",
                   "ikincil": f"WBF esit agirlik iou_thr {WBF_IOU} skip 0 conf_type avg (kendi uygulamasi, ensemble_boxes 1.0.9 mantigi)",
                   "metrik": "mAP50 (COCO eslestirme, 101 nokta, 6 sinif; hata_kirilim.Eslesme)", "split": "sahne/val (420)"},
         "kosumlar": KOSUMLAR, "girdi_sha256": {}, "satirlar": {}}
    kollar = ["rgb", "ir", "dual", "gf_nms"] + (["gf_wbf"] if a.wbf else [])
    for kol in kollar:
        O["satirlar"][kol] = {}
    for sd in (0, 1, 2):
        m = {k: {} for k in kollar}
        sinif = {k: {} for k in kollar}
        for s in SENARYOLAR:
            p = {k: hk.preds_oku(preds_yol(ws, KOSUMLAR[k][sd], s)) for k in ("rgb", "ir", "dual")}
            for k in ("rgb", "ir", "dual"):
                O["girdi_sha256"][f"{KOSUMLAR[k][sd]}/{s}"] = hashlib.sha256(preds_yol(ws, KOSUMLAR[k][sd], s).read_bytes()).hexdigest()[:16]
            dets = dict(p)
            dets["gf_nms"] = gf_nms(p["rgb"], p["ir"])
            if a.wbf:
                dets["gf_wbf"] = gf_wbf(p["rgb"], p["ir"])
            for k in kollar:
                v, sn = hk.Eslesme(coco_gt, dets[k]).ap()
                m[k][s] = v; sinif[k][s] = sn
            print(f"[gf] s{sd} {s:18s} " + " ".join(f"{k}={m[k][s]:.2f}" for k in kollar), flush=True)
        for k in kollar:
            O["satirlar"][k][f"s{sd}"] = {"map50": m[k], "ozet": ozet(m[k]), "ap50_sinif_temiz": sinif[k]["temiz"]}
    O["seed_ort"] = {}
    for k in kollar:
        O["seed_ort"][k] = {}
        for an in ("temiz", "mpc", "ddil", "foto", "karartma", "paket", "gorulmemis"):
            v = [O["satirlar"][k][f"s{sd}"]["ozet"][an] for sd in (0, 1, 2)]
            O["seed_ort"][k][an] = [float(np.mean(v)), float(np.std(v, ddof=1))]
        for s in SENARYOLAR:
            v = [O["satirlar"][k][f"s{sd}"]["map50"][s] for sd in (0, 1, 2)]
            O["seed_ort"][k][s] = [float(np.mean(v)), float(np.std(v, ddof=1))]
    out = ws / a.cikti
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[gf] yazıldı: {out}")
    for k in kollar:
        print(k, {an: round(v[0], 2) for an, v in O["seed_ort"][k].items()})


if __name__ == "__main__":
    main()
