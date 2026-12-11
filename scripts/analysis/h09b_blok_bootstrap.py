# -*- coding: utf-8 -*-
"""H09b tahlili — KARAR DIŞI örneklem belirsizliği (deney-tahlilci, 2026-12-08).

Kart etiketleri `h09b_decomposition.py ozet` ile verilir; bu betik onları DEĞİŞTİRMEZ. Yalnız aynı ağırlığın
deterministik çıkarım varyantları arasındaki farkların 420 val karesinin hangi bloklarından geldiğini sorar
(10 sahne bloğu, `tur_tahlil.py` ile aynı blok tanımı ve BlokAP). Seed gürültüsünü ÖLÇMEZ (n = 1).

Ölçüler (preds düzeyi mAP50, sahne/val):
  soru (i)  IR karartma: d_olu = C5 − C0, d_ayakta = C6 − C0, d_C1 = H09 C1 − H09 C0; P'ler oran; d_ayakta − d_olu
  soru (ii) p50: O_H01 = K0 − noop, O_H02 = H09 C4 − H09 C0, S = O_H02 − O_H01
Kullanım: env/.venv/Scripts/python.exe -I -X utf8 scripts/analysis/h09b_blok_bootstrap.py --ws . --cikti results/analysis/h09b_blok_bootstrap.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

BURADA = Path(__file__).resolve().parent
sys.path.insert(0, str(BURADA))
import hata_kirilim as hk  # noqa: E402
import gec_fuzyon as gf  # noqa: E402
from tur_tahlil import BlokAP  # noqa: E402

KOS = {
    "C0": "20261208-131227_h09_kapi_C0_s0",      # H09 C0 (h09b C0 kontrolüyle bit-eşit)
    "C1": "20261208-131946_h09_kapi_C1_s0",
    "C4": "20261208-132853_h09_kapi_C4_s0",
    "C5": "20261208-135754_h09b_C5_s0",
    "C6": "20261208-135902_h09b_C6_s0",
    "noop": "20261208-135648_h09b_h01_noop_s0",
    "K0": "20261208-140003_h09b_h01_K0_s0",
}
IHT = {"ir_karartma": ("C0", "C1", "C5", "C6"), "rgb_karartma": ("C0", "C1", "C5", "C6"),
       "paket_kaybi_p50": ("C0", "C4", "noop", "K0"), "paket_kaybi_p30": ("C0", "C4", "noop", "K0")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=".")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()
    ws = Path(a.ws).resolve()
    coco_gt = hk.coco_yukle(ws / "data/m3fd/sahne/val/coco.json")
    img_ids = sorted(coco_gt.getImgIds())
    bm = json.loads((ws / "data/splits/m3fd_bolme_meta.json").read_text(encoding="utf-8"))["sahne"]["val_bloklari_ilk_son_n"]
    bloklar = [[i for i in img_ids if int(ilk) <= i <= int(son)] for (ilk, son, n) in bm]
    assert sum(len(b) for b in bloklar) == len(img_ids) == 420

    BA, tam = {}, {}
    for s, kk in IHT.items():
        for k in kk:
            E = hk.Eslesme(coco_gt, hk.preds_oku(gf.preds_yol(ws, KOS[k], s)))
            tam[(k, s)] = E.ap()[0]
            BA[(k, s)] = BlokAP(E, bloklar)
            assert abs(BA[(k, s)].ap(list(range(10))) - tam[(k, s)]) < 1e-6

    def olc(bl):
        g = lambda k, s: BA[(k, s)].ap(bl)  # noqa: E731
        r = {}
        for s, et in (("ir_karartma", "IR"), ("rgb_karartma", "RGB")):
            c0 = g("C0", s)
            r[f"d_olu_{et}"] = g("C5", s) - c0
            r[f"d_ayakta_{et}"] = g("C6", s) - c0
            r[f"d_C1_{et}"] = g("C1", s) - c0
            r[f"ayakta_eksi_olu_{et}"] = r[f"d_ayakta_{et}"] - r[f"d_olu_{et}"]
        dc = r["d_C1_IR"] if abs(r["d_C1_IR"]) > 1e-12 else np.nan
        r["P_olu"] = r["d_olu_IR"] / dc
        r["P_ayakta"] = r["d_ayakta_IR"] / dc
        for s, et in (("paket_kaybi_p50", "p50"), ("paket_kaybi_p30", "p30")):
            r[f"O_H01_{et}"] = g("K0", s) - g("noop", s)
            r[f"O_H02_{et}"] = g("C4", s) - g("C0", s)
            r[f"S_{et}"] = r[f"O_H02_{et}"] - r[f"O_H01_{et}"]
            r[f"K0_eksi_C4_{et}"] = g("K0", s) - g("C4", s)
        return r

    nokta = olc(list(range(10)))
    blok = [olc([b]) for b in range(10)]
    rng = np.random.default_rng(a.rng)
    orn = [olc(list(rng.choice(10, size=10, replace=True))) for _ in range(a.bootstrap)]
    O = {"_aciklama": __doc__.split("\n")[0] + " — karar dışı; seed gürültüsü değil, kare/blok örneklemi",
         "kosumlar": KOS, "preds_map50": {f"{k}|{s}": v for (k, s), v in tam.items()}, "nokta": nokta,
         "blok_isaret": {}, "bootstrap": {}}
    for m in nokta:
        v = np.array([b[m] for b in blok], float)
        O["blok_isaret"][m] = {"pozitif": int((v > 1e-9).sum()), "negatif": int((v < -1e-9).sum())}
        D = np.array([o[m] for o in orn], float)
        D = D[np.isfinite(D)]
        O["bootstrap"][m] = {"n": int(D.size), "GA95": [float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))],
                             "P_buyuk_0": float((D > 0).mean())}
    for esik_ad, m, esik in (("P_ayakta>=0.6", "P_ayakta", 0.6), ("P_olu<0.4", "P_olu", 0.4),
                             ("O_H01_p50>=5.0", "O_H01_p50", 5.0), ("O_H01_p50<=2.0", "O_H01_p50", 2.0)):
        D = np.array([o[m] for o in orn], float)
        O["bootstrap"][esik_ad] = float((D >= esik).mean()) if ">=" in esik_ad else float((D <= esik).mean() if "<=" in esik_ad else (D < esik).mean())
    D = np.array([(o["P_ayakta"] >= 0.6) and (o["P_olu"] < 0.4) for o in orn])
    O["bootstrap"]["AY_kosulu_orani"] = float(D.mean())
    Path(a.cikti).write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in nokta:
        b = O["bootstrap"][m]
        print(f"{m:22s} nokta {nokta[m]:+8.3f}  GA95 [{b['GA95'][0]:+.2f}, {b['GA95'][1]:+.2f}]  blok +{O['blok_isaret'][m]['pozitif']}/-{O['blok_isaret'][m]['negatif']}")
    for k in ("P_ayakta>=0.6", "P_olu<0.4", "AY_kosulu_orani", "O_H01_p50>=5.0", "O_H01_p50<=2.0"):
        print(k, O["bootstrap"][k])
    print("yazıldı:", a.cikti)


if __name__ == "__main__":
    main()
