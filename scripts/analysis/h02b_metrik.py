# -*- coding: utf-8 -*-
"""K4 H02b tahlili (H02 n = 3 tamamlama) — metrics.json düzeyi, seed-eşli H02 − H01 ve H02 − taban dual.
Hesaplar: ort±std, Δ̄ ve seed farkları + eşli t (scipy ttest_rel, df 2), 3/3 pozitif sayısı, kapı mekanizma oranı
(kapi_ozet.json, seed başına), md_sayim.json bayt eşitliği (H02_s ↔ H01_s), kart kuralları (H02.md 'Öldürme kuralı').
TEST'e DOKUNMAZ. Kullanım: env/.venv/Scripts/python.exe -I -X utf8 scripts/analysis/h02b_metrik.py --ws .
"""
import argparse
import hashlib
import json
import statistics as st
from pathlib import Path

import numpy as np
from scipy import stats

V = ["20261208-051836_yolov8_dual_kapi_s0", "20261208-121144_yolov8_dual_kapi_s1", "20261208-131106_yolov8_dual_kapi_s2"]
H01 = ["20261207-044840_yolov8_dual_md_s0", "20261207-054530_yolov8_dual_md_s1", "20261207-064208_yolov8_dual_md_s2"]
Y8 = ["20261206-145017_yolov8_dual_s0", "20261206-170559_yolov8_dual_s1", "20261206-192142_yolov8_dual_s2"]
MDE_DDIL = 1.3  # queues/k4-h02.beklenti.json 'MDE_DDIL' (H02 koşumundan önce hesaplandı)
GORULMEMIS = ["paket_kaybi_p30", "paket_kaybi_p50", "gurultu", "bulaniklik", "sis", "ir_kontrast_kaybi"]
METRIKLER = [
    "val_map50_ddil_ort", "val_map50_paket_ort", "val_map50__paket_kaybi_p30", "val_map50__paket_kaybi_p50",
    "val_map50_karartma_ort", "val_map50__rgb_karartma", "val_map50__ir_karartma",
    "val_map50_foto_ort", "val_map50__gurultu", "val_map50__bulaniklik", "val_map50__sis", "val_map50__ir_kontrast_kaybi",
    "val_map50_bozulma_ort", "gorulmemis_ort", "val_map50", "val_map5095",
    "val_ap50_people", "val_ap50_car", "val_ap50_bus", "val_ap50_motorcycle", "val_ap50_lamp", "val_ap50_truck",
    "val_fppi", "val_fppi__paket_kaybi_p50", "val_tutma__paket_kaybi_p30", "val_tutma__paket_kaybi_p50",
    "val_tutma__rgb_karartma", "val_tutma__ir_karartma", "epoch_sure_sn", "gecikme_ms", "param_sayisi",
]


def oku(ws, r):
    m = json.loads((ws / "runs" / r / "metrics.json").read_text(encoding="utf-8"))
    m["gorulmemis_ort"] = float(np.mean([m[f"val_map50__{s}"] for s in GORULMEMIS]))
    if "val_map50_paket_ort" not in m:
        m["val_map50_paket_ort"] = (m["val_map50__paket_kaybi_p30"] + m["val_map50__paket_kaybi_p50"]) / 2
    if "val_map50_karartma_ort" not in m:
        m["val_map50_karartma_ort"] = (m["val_map50__rgb_karartma"] + m["val_map50__ir_karartma"]) / 2
    return m


def esli(x, y):
    d = [a - b for a, b in zip(x, y)]
    p = None if np.allclose(d, d[0]) else float(stats.ttest_rel(x, y).pvalue)
    return {"seed": d, "ort": float(np.mean(d)), "p": p, "pozitif": int(sum(v > 0 for v in d))}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=".")
    ap.add_argument("--cikti", default="results/analysis/tahlil_h02b_metrik.json")
    a = ap.parse_args()
    ws = Path(a.ws).resolve()
    M = {k: [oku(ws, r) for r in L] for k, L in (("V", V), ("H01", H01), ("Y8", Y8))}
    O = {"kosumlar": {"H02": V, "H01": H01, "yolov8_dual": Y8}, "MDE_DDIL": MDE_DDIL, "metrik": {}}
    for k in METRIKLER:
        v = {g: [m.get(k) for m in M[g]] for g in M}
        if any(x is None for g in v for x in v[g]):
            continue
        O["metrik"][k] = {g: {"seed": v[g], "ort": st.mean(v[g]), "std": st.stdev(v[g])} for g in v}
        O["metrik"][k]["H02-H01"] = esli(v["V"], v["H01"])
        O["metrik"][k]["H02-dual"] = esli(v["V"], v["Y8"])
        O["metrik"][k]["H01-dual"] = esli(v["H01"], v["Y8"])
    # kapı mekanizma oranı (kapi_ozet.json) ve metrics alanı
    O["mekanizma"] = []
    for r in V:
        ko = json.loads((ws / "runs" / r / "degerlendirme/kapi_ozet.json").read_text(encoding="utf-8"))
        mm = json.loads((ws / "runs" / r / "metrics.json").read_text(encoding="utf-8"))
        O["mekanizma"].append({"kosum": r, "metrics_p3_p50": mm.get("val_kapi_orani_p3__paket_kaybi_p50"),
                               "kapi_ozet_mekanizma": ko.get("mekanizma_p3_p50")})
    # md_sayim bayt eşitliği (tek-değişken denetimi)
    O["md_sayim_sha"] = [{"H02": sha(ws / "runs" / v / "egitim/md_sayim.json"), "H01": sha(ws / "runs" / h / "egitim/md_sayim.json")}
                         for v, h in zip(V, H01)]
    for x in O["md_sayim_sha"]:
        x["esit"] = x["H02"] is not None and x["H02"] == x["H01"]
    # kart kuralları (H02.md 'Öldürme kuralı', birebir)
    d = lambda k: O["metrik"][k]["H02-H01"]
    oldur = {
        "i_ddil_lt_MDE": d("val_map50_ddil_ort")["ort"] < MDE_DDIL,
        "ii_paket_le_0": d("val_map50_paket_ort")["ort"] <= 0,
        "iii_temiz_lt_-1": d("val_map50")["ort"] < -1.0,
        "iv_sure_gt_1.5x": (O["metrik"]["epoch_sure_sn"]["V"]["ort"] > 1.5 * O["metrik"]["epoch_sure_sn"]["H01"]["ort"])
                           or (O["metrik"]["gecikme_ms"]["V"]["ort"] > 1.5 * O["metrik"]["gecikme_ms"]["H01"]["ort"]),
        "v_s0_kapisi": True,  # tahlil-H02.md §3: Δ_s0 DDIL −2.12 < +0.5 ve Δ_s0 paket −4.11 ≤ 0
    }
    O["kart_kurallari"] = {"oldur": oldur, "tut_ddil_ge_MDE": d("val_map50_ddil_ort")["ort"] >= MDE_DDIL,
                           "tut_p_or_3of3": (d("val_map50_ddil_ort")["p"] is not None and d("val_map50_ddil_ort")["p"] < 0.05)
                           or d("val_map50_ddil_ort")["pozitif"] == 3,
                           "tut_mpc_ge_0": d("val_map50_bozulma_ort")["ort"] >= 0, "tut_temiz": d("val_map50")["ort"] >= -1.0}
    (ws / a.cikti).write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")
    pf = lambda p: "—" if p is None else f"{p:.3f}"
    for k, v in O["metrik"].items():
        e, t = v["H02-H01"], v["H02-dual"]
        print(f"{k:28s} H02 {v['V']['ort']:8.3f}±{v['V']['std']:.3f} H01 {v['H01']['ort']:8.3f}±{v['H01']['std']:.3f} dual {v['Y8']['ort']:8.3f}"
              f" | Δ̄ {e['ort']:+7.3f} [{', '.join(f'{x:+.2f}' for x in e['seed'])}] p {pf(e['p'])} pos {e['pozitif']}"
              f" | H02-dual {t['ort']:+.2f} H01-dual {v['H01-dual']['ort']:+.2f}")
    print("mekanizma", O["mekanizma"])
    print("md_sayim", [x["esit"] for x in O["md_sayim_sha"]])
    print("kart", json.dumps(O["kart_kurallari"], ensure_ascii=False))


if __name__ == "__main__":
    main()
