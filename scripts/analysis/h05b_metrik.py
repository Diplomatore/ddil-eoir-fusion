# -*- coding: utf-8 -*-
"""K4 H05b tahlili (H05 n = 3 tamamlama; BUDAMA §2 geri dönüş) — metrics.json düzeyi, seed-eşli H05 − H01 ve H05 − taban dual.
h02b_metrik.py'den türetildi (aynı esli/oku). Ek: md_sayim oranları, kart kuralları H05.md 'Öldürme kuralı' (MDE_paket 2.15), tavan (a)–(f).
TEST'e DOKUNMAZ. Kullanım: env/.venv/Scripts/python.exe -I -X utf8 scripts/analysis/h05b_metrik.py --ws .
"""
import argparse
import hashlib
import json
import statistics as st
from pathlib import Path

import numpy as np
from scipy import stats

V = ["20261208-100019_yolov8_dual_md_dilim_s0", "20261209-071317_yolov8_dual_md_dilim_s1", "20261209-081111_yolov8_dual_md_dilim_s2"]
H01 = ["20261207-044840_yolov8_dual_md_s0", "20261207-054530_yolov8_dual_md_s1", "20261207-064208_yolov8_dual_md_s2"]
Y8 = ["20261206-145017_yolov8_dual_s0", "20261206-170559_yolov8_dual_s1", "20261206-192142_yolov8_dual_s2"]
MDE_PAKET = 2.15  # H05.md Öldürme kuralı: max(1.3, 3.04·σ_paket(H01))
GORULMEMIS = ["paket_kaybi_p30", "paket_kaybi_p50", "gurultu", "bulaniklik", "sis", "ir_kontrast_kaybi"]
METRIKLER = [
    "val_map50_ddil_ort", "val_map50_paket_ort", "val_map50__paket_kaybi_p30", "val_map50__paket_kaybi_p50",
    "val_map50_karartma_ort", "val_map50__rgb_karartma", "val_map50__ir_karartma",
    "val_map50_foto_ort", "val_map50__gurultu", "val_map50__bulaniklik", "val_map50__sis", "val_map50__ir_kontrast_kaybi",
    "val_map50_bozulma_ort", "gorulmemis_ort", "val_dece", "val_dece__paket_kaybi_p50", "val_map50", "val_map5095",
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
    ap.add_argument("--cikti", default="results/analysis/tahlil_h05b_metrik.json")
    a = ap.parse_args()
    ws = Path(a.ws).resolve()
    M = {k: [oku(ws, r) for r in L] for k, L in (("V", V), ("H01", H01), ("Y8", Y8))}
    O = {"kosumlar": {"H05": V, "H01": H01, "yolov8_dual": Y8}, "MDE_PAKET": MDE_PAKET, "metrik": {}}
    for k in METRIKLER:
        v = {g: [m.get(k) for m in M[g]] for g in M}
        if any(x is None for g in v for x in v[g]):
            continue
        O["metrik"][k] = {g: {"seed": v[g], "ort": st.mean(v[g]), "std": st.stdev(v[g])} for g in v}
        O["metrik"][k]["H05-H01"] = esli(v["V"], v["H01"])
        O["metrik"][k]["H05-dual"] = esli(v["V"], v["Y8"])
        O["metrik"][k]["H01-dual"] = esli(v["H01"], v["Y8"])
    O["md_sayim"] = []
    for r in V:
        f = ws / "runs" / r / "egitim/md_sayim.json"
        mm = json.loads((ws / "runs" / r / "metrics.json").read_text(encoding="utf-8"))
        O["md_sayim"].append({"kosum": r, **{k2: v2 for k2, v2 in mm.items() if k2.startswith("md_")}})
    d = lambda k: O["metrik"][k]["H05-H01"]
    tv = lambda k: O["metrik"][k]["V"]["seed"]
    O["tavan"] = {
        "a_tutma_gt_0.95": any(x > 0.95 for x in tv("val_tutma__paket_kaybi_p30") + tv("val_tutma__paket_kaybi_p50")),
        "b_paket_gt_8": d("val_map50_paket_ort")["ort"] > 8.0,
        "c_ir_kar_gt_27.88": O["metrik"]["val_map50__ir_karartma"]["V"]["ort"] > 27.88,
        "c_rgb_kar_gt_33.83": O["metrik"]["val_map50__rgb_karartma"]["V"]["ort"] > 33.83,
        "d_temiz_gt_3": d("val_map50")["ort"] > 3.0,
        "e_ddil_gt_5": d("val_map50_ddil_ort")["ort"] > 5.0,
        "f_p30_eksi_p50_gt_3": d("val_map50__paket_kaybi_p30")["ort"] - d("val_map50__paket_kaybi_p50")["ort"] > 3.0,
    }
    oldur = {
        "i_paket_lt_MDE": d("val_map50_paket_ort")["ort"] < MDE_PAKET,
        "ii_ddil_lt_0": d("val_map50_ddil_ort")["ort"] < 0,
        "iii_karartma_lt_-2": d("val_map50_karartma_ort")["ort"] < -2.0,
        "iv_temiz_lt_-1": d("val_map50")["ort"] < -1.0,
        "v_sure": (O["metrik"]["epoch_sure_sn"]["V"]["ort"] > 1.25 * O["metrik"]["epoch_sure_sn"]["H01"]["ort"])
                  or (O["metrik"]["gecikme_ms"]["V"]["ort"] > 1.5 * O["metrik"]["gecikme_ms"]["H01"]["ort"]),
        "vi_s0_kapisi_gecilemedi": True,  # k4-h05 aşama 2 tavan (b) İHLAL (Δ_s0 paket +8.15) — H05.md Sonuç
    }
    O["kart_kurallari"] = {"oldur": oldur, "tut_paket_ge_MDE": d("val_map50_paket_ort")["ort"] >= MDE_PAKET,
                           "tut_p_or_3of3": (d("val_map50_paket_ort")["p"] is not None and d("val_map50_paket_ort")["p"] < 0.05)
                           or d("val_map50_paket_ort")["pozitif"] == 3,
                           "tut_ddil_ge_0": d("val_map50_ddil_ort")["ort"] >= 0, "tut_mpc_ge_0": d("val_map50_bozulma_ort")["ort"] >= 0,
                           "tut_temiz": d("val_map50")["ort"] >= -1.0, "tavan_yok": not any(O["tavan"].values())}
    (ws / a.cikti).write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")
    pf = lambda p: "—" if p is None else f"{p:.3f}"
    for k, v in O["metrik"].items():
        e, t = v["H05-H01"], v["H05-dual"]
        print(f"{k:28s} H05 {v['V']['ort']:8.3f}±{v['V']['std']:.3f} H01 {v['H01']['ort']:8.3f}±{v['H01']['std']:.3f} dual {v['Y8']['ort']:8.3f}"
              f" | Δ̄ {e['ort']:+7.3f} [{', '.join(f'{x:+.2f}' for x in e['seed'])}] p {pf(e['p'])} pos {e['pozitif']}"
              f" | H05-dual {t['ort']:+.2f} H01-dual {v['H01-dual']['ort']:+.2f}")
    print("md_sayim", O["md_sayim"])
    print("tavan", O["tavan"])
    print("kart", json.dumps(O["kart_kurallari"], ensure_ascii=False))


if __name__ == "__main__":
    main()
