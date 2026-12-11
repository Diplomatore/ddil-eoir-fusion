# -*- coding: utf-8 -*-
"""K4 TUR TAHLİLİ — preds düzeyinde varyant ↔ ebeveyn ↔ GF karşılaştırması (ONCELIK.md §2 ve §7 kuralları).

Hesaplar (sahne/val, 420 kare, 10 blok; TEST'e DOKUNMAZ):
  * her koşum × 9 senaryo için preds düzeyi mAP50 (hata_kirilim.Eslesme) ve özetler (temiz/mPC/DDIL/foto/karartma/paket)
  * GF (∪+NMS, gec_fuzyon.gf_nms; seed-eşli RGB s ∪ IR s)
  * BLOK TUTARLILIĞI: blok b için DDIL_b = ort_{4 DDIL senaryosu}(blok mAP50); seed-ortalamalı Δ_b > 0 olan blok sayısı
    (eşitlik pozitif sayılmaz). varyant−ebeveyn ve varyant−GF için.
  * BLOK-BOOTSTRAP: 10 blok iadeli N kez; her örnekte iki kolun mAP'i örneklenen blokların görüntüleri üzerinden yeniden
    hesaplanır (aynı blok örneği tüm seed ve senaryolarda), Δ seed'ler üzerinden ortalanır → %95 yüzdelik GA.
  * GF etiketi (δ = varyant − GF, DDIL, MDE 1.3) ve açık kapatma oranı ρ = (varyant − ebeveyn)/(GF − ebeveyn).
Çıktı: --cikti JSON. Kullanım:
  env/.venv/Scripts/python.exe -I -X utf8 scripts/analysis/tur_tahlil.py --ws . --varyant <s0,s1,s2 run id> --ebeveyn <...> --cikti results/analysis/tahlil_h01.json
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BURADA = Path(__file__).resolve().parent
sys.path.insert(0, str(BURADA))
import hata_kirilim as hk  # noqa: E402
import gec_fuzyon as gf  # noqa: E402

SEN = hk.SENARYOLAR
R101 = hk.R101


class BlokAP:
    """Eslesme'den blok × sınıf birleştirilmiş (skor, tp, yoksay, npos) dizileri → blok listesi üzerinden hızlı AP."""

    def __init__(self, E, bloklar):
        self.cats = E.cat_ids
        self.d = {}
        for bi, imgs in enumerate(bloklar):
            for c in self.cats:
                S, T, I, N = [], [], [], 0
                for i in imgs:
                    v = E.veri.get((i, c))
                    if v is None:
                        continue
                    S.append(v[0]); T.append(v[1]); I.append(v[2]); N += v[3]
                self.d[(bi, c)] = (np.concatenate(S) if S else np.zeros(0), np.concatenate(T) if T else np.zeros(0, bool),
                                   np.concatenate(I) if I else np.zeros(0, bool), N)

    def ap(self, bl):
        aplar = []
        for c in self.cats:
            parca = [self.d[(b, c)] for b in bl]
            N = sum(p[3] for p in parca)
            if N == 0:
                continue
            s = np.concatenate([p[0] for p in parca]); t = np.concatenate([p[1] for p in parca]); ig = np.concatenate([p[2] for p in parca])
            o = np.argsort(-s, kind="mergesort"); t, ig = t[o], ig[o]
            tps = np.cumsum(t & ~ig); fps = np.cumsum(~t & ~ig)
            rc = tps / N
            pr = tps / np.maximum(tps + fps, np.spacing(1))
            pr = np.maximum.accumulate(pr[::-1])[::-1] if len(pr) else pr
            inds = np.searchsorted(rc, R101, side="left")
            q = np.where(inds < len(pr), pr[np.minimum(inds, max(len(pr) - 1, 0))] if len(pr) else 0.0, 0.0)
            aplar.append(float(np.mean(q) * 100))
        return float(np.mean(aplar)) if aplar else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=".")
    ap.add_argument("--varyant", required=True, help="virgüllü run id (seed 0,1,2 sırası)")
    ap.add_argument("--ebeveyn", required=True, help="virgüllü run id (seed 0,1,2 sırası)")
    ap.add_argument("--etiket", default="varyant")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--bootstrap-analizler", default="ddil,karartma,temiz",
                    help="virgüllü; varsayılan eski davranış (2026-12-09 H05b tahlili için eklendi: paket)")
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()
    ws = Path(a.ws).resolve()
    V = a.varyant.split(","); P = a.ebeveyn.split(",")
    assert len(V) == len(P) == 3
    coco_gt = hk.coco_yukle(ws / "data/m3fd/sahne/val/coco.json")
    img_ids = sorted(coco_gt.getImgIds())
    bm = json.loads((ws / "data/splits/m3fd_bolme_meta.json").read_text(encoding="utf-8"))["sahne"]["val_bloklari_ilk_son_n"]
    blok_ad = [f"B{k + 1:02d}:{ilk}-{son}" for k, (ilk, son, n) in enumerate(bm)]
    bloklar = [[i for i in img_ids if int(ilk) <= i <= int(son)] for (ilk, son, n) in bm]
    assert [len(b) for b in bloklar] == [int(n) for (_, _, n) in bm], "blok kare sayıları bölme meta ile uyuşmuyor"
    assert sum(len(b) for b in bloklar) == len(img_ids)

    kollar = {"var": V, "ebe": P, "gf": [None] * 3}
    tam = {k: defaultdict(dict) for k in kollar}      # tam[kol][seed][senaryo] = mAP
    BA = {k: defaultdict(dict) for k in kollar}       # BA[kol][seed][senaryo] = BlokAP
    for sd in range(3):
        for s in SEN:
            for k in ("var", "ebe"):
                d = hk.preds_oku(gf.preds_yol(ws, kollar[k][sd], s))
                E = hk.Eslesme(coco_gt, d)
                tam[k][sd][s] = E.ap()[0]; BA[k][sd][s] = BlokAP(E, bloklar)
            d = gf.gf_nms(hk.preds_oku(gf.preds_yol(ws, gf.KOSUMLAR["rgb"][sd], s)), hk.preds_oku(gf.preds_yol(ws, gf.KOSUMLAR["ir"][sd], s)))
            E = hk.Eslesme(coco_gt, d)
            tam["gf"][sd][s] = E.ap()[0]; BA["gf"][sd][s] = BlokAP(E, bloklar)
            print(f"[tahlil] s{sd} {s:18s} var={tam['var'][sd][s]:.2f} ebe={tam['ebe'][sd][s]:.2f} gf={tam['gf'][sd][s]:.2f}", flush=True)
    # tam-küme BlokAP tutarlılık denetimi (BlokAP(tüm bloklar) == Eslesme.ap)
    kontrol = abs(BA["var"][0]["temiz"].ap(list(range(10))) - tam["var"][0]["temiz"])
    assert kontrol < 1e-6, f"BlokAP tutarsız: {kontrol}"

    O = {"varyant": V, "ebeveyn": P, "gf_tanim": "ONCELIK §2 union+NMS IoU 0.7 (gec_fuzyon.gf_nms)", "bloklar": blok_ad,
         "preds_duzeyi": {}, "blok": {}, "bootstrap": {}, "gf_etiketi": {}, "rho": {}}
    for k in kollar:
        O["preds_duzeyi"][k] = {f"s{sd}": {"map50": tam[k][sd], "ozet": gf.ozet(tam[k][sd])} for sd in range(3)}
    alt = {"ddil": gf.DDIL_ALT, "karartma": gf.KARARTMA, "paket": gf.PAKET, "foto": gf.FOTO_ALT, "mpc": gf.BOZULMALAR, "temiz": ["temiz"]}

    def ozet_v(k, sd, an):
        return float(np.mean([tam[k][sd][s] for s in alt[an]]))

    # seed-eşli farklar (preds düzeyi)
    O["fark_preds"] = {}
    for (x, y) in (("var", "ebe"), ("var", "gf"), ("gf", "ebe")):
        O["fark_preds"][f"{x}-{y}"] = {}
        for an in alt:
            d = [ozet_v(x, sd, an) - ozet_v(y, sd, an) for sd in range(3)]
            O["fark_preds"][f"{x}-{y}"][an] = {"seed": d, "ort": float(np.mean(d))}
        for s in SEN:
            d = [tam[x][sd][s] - tam[y][sd][s] for sd in range(3)]
            O["fark_preds"][f"{x}-{y}"][s] = {"seed": d, "ort": float(np.mean(d))}
    # blok tutarlılığı
    for (x, y) in (("var", "ebe"), ("var", "gf"), ("gf", "ebe")):
        for an in ("ddil", "karartma", "paket", "temiz", "mpc"):
            per = []
            for b in range(10):
                dx = np.mean([np.mean([BA[x][sd][s].ap([b]) for s in alt[an]]) for sd in range(3)])
                dy = np.mean([np.mean([BA[y][sd][s].ap([b]) for s in alt[an]]) for sd in range(3)])
                per.append({"blok": blok_ad[b], x: float(dx), y: float(dy), "delta": float(dx - dy)})
            O["blok"][f"{x}-{y}|{an}"] = {"bloklar": per, "pozitif": int(sum(p["delta"] > 1e-9 for p in per)),
                                         "negatif": int(sum(p["delta"] < -1e-9 for p in per))}
    # blok-bootstrap
    rng = np.random.default_rng(a.rng)
    orn = [rng.choice(10, size=10, replace=True) for _ in range(a.bootstrap)]
    for (x, y) in (("var", "ebe"), ("var", "gf"), ("gf", "ebe")):
        for an in a.bootstrap_analizler.split(","):
            D = []
            for bs in orn:
                bl = list(bs)
                d = np.mean([np.mean([BA[x][sd][s].ap(bl) for s in alt[an]]) - np.mean([BA[y][sd][s].ap(bl) for s in alt[an]])
                             for sd in range(3)])
                D.append(d)
            D = np.array(D)
            O["bootstrap"][f"{x}-{y}|{an}"] = {"n": a.bootstrap, "ort": float(np.nanmean(D)), "sd": float(np.nanstd(D)),
                                              "ga95": [float(np.nanpercentile(D, 2.5)), float(np.nanpercentile(D, 97.5))],
                                              "p_alt_le0": float(np.mean(D <= 0))}
            print(f"[tahlil] bootstrap {x}-{y} {an}: ort {np.nanmean(D):+.2f} GA95 {np.nanpercentile(D, 2.5):+.2f}…{np.nanpercentile(D, 97.5):+.2f}", flush=True)
    # GF etiketi + rho
    dlt = O["fark_preds"]["var-gf"]["ddil"]["ort"]; bpos = O["blok"]["var-gf|ddil"]["pozitif"]
    etiket = "GF-ÜSTÜ" if (dlt >= 1.3 and bpos >= 7) else ("GF-ALTI" if dlt <= -1.3 else ("GF-EŞİT" if abs(dlt) < 1.3 else "GF-ÜSTÜ değil (δ≥1.3 ama blok<7)"))
    O["gf_etiketi"] = {"delta_ddil": dlt, "blok_pozitif": bpos, "etiket": etiket, "mde": 1.3}
    for an in ("ddil", "karartma", "paket", "foto", "mpc", "temiz", "rgb_karartma", "ir_karartma"):
        src = O["fark_preds"]
        num = src["var-ebe"][an]["ort"]; den = src["gf-ebe"][an]["ort"]
        O["rho"][an] = {"varyant-ebeveyn": num, "gf-ebeveyn": den, "rho": (num / den) if abs(den) > 1e-9 else None}
    out = ws / a.cikti
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[tahlil] yazıldı: {out}")
    print("GF etiketi:", O["gf_etiketi"]); print("rho:", {k: (round(v["rho"], 3) if v["rho"] is not None else None) for k, v in O["rho"].items()})
    for key in ("var-ebe|ddil", "var-gf|ddil", "var-ebe|temiz", "var-ebe|karartma"):
        print(key, "pozitif blok", O["blok"][key]["pozitif"], [round(p["delta"], 2) for p in O["blok"][key]["bloklar"]])


if __name__ == "__main__":
    main()
