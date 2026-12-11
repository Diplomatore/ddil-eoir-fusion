# -*- coding: utf-8 -*-
"""K4 H04 tahlili — metrics.json düzeyi: Kol A (cft_ft20_md) / Kol B (cft_ft20) / CFT taban (k3-cft-v2), seed-eşli.
Hesaplar: ort±std, Δ̄(A−B) ve Δ̄(B−taban) seed farkları + eşli t (scipy ttest_rel, df 2), c_kar (kart tanımı), H01 ile
göreli etki tablosu, tutma oranları (tavan a/b/c), en iyi epoch (repo fitness, 0-tabanlı), D-ECE (temiz preds).
TEST'e DOKUNMAZ. Kullanım: env/.venv/Scripts/python.exe -I -X utf8 scripts/analysis/h04_metrik.py --ws .
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hata_kirilim as hk  # noqa: E402

A = ["20261207-220321_cft_ft20_md_s0", "20261208-000219_cft_ft20_md_s1", "20261208-020110_cft_ft20_md_s2"]
B = ["20261207-230312_cft_ft20_s0", "20261208-010208_cft_ft20_s1", "20261208-030047_cft_ft20_s2"]
T = ["20261207-081613_cft_s0", "20261207-124014_cft_s1", "20261207-170535_cft_s2"]
H01 = ["20261207-044840_yolov8_dual_md_s0", "20261207-054530_yolov8_dual_md_s1", "20261207-064208_yolov8_dual_md_s2"]
Y8 = ["20261206-145017_yolov8_dual_s0", "20261206-170559_yolov8_dual_s1", "20261206-192142_yolov8_dual_s2"]

GORULMEMIS = ["paket_kaybi_p30", "paket_kaybi_p50", "gurultu", "bulaniklik", "sis", "ir_kontrast_kaybi"]
METRIKLER = [
    "val_map50_ddil_ort", "val_map50_karartma_ort", "val_map50__rgb_karartma", "val_map50__ir_karartma",
    "val_map50_paket_ort", "val_map50__paket_kaybi_p30", "val_map50__paket_kaybi_p50",
    "val_map50_foto_ort", "val_map50__gurultu", "val_map50__bulaniklik", "val_map50__sis", "val_map50__ir_kontrast_kaybi",
    "val_map50_bozulma_ort", "gorulmemis_ort", "val_map50", "val_map5095", "yaygin_ap50",
    "val_ap50_people", "val_ap50_car", "val_ap50_bus", "val_ap50_motorcycle", "val_ap50_lamp", "val_ap50_truck",
    "val_fppi", "epoch_sure_sn", "gecikme_ms", "param_sayisi",
    "tutma_karartma_ort", "val_tutma__rgb_karartma", "val_tutma__ir_karartma",
    "val_tutma__paket_kaybi_p30", "val_tutma__paket_kaybi_p50",
]


def oku(ws, r):
    m = json.loads((ws / "runs" / r / "metrics.json").read_text(encoding="utf-8"))
    m["gorulmemis_ort"] = float(np.mean([m[f"val_map50__{s}"] for s in GORULMEMIS]))
    m["yaygin_ap50"] = (m["val_ap50_people"] + m["val_ap50_car"]) / 2
    if "val_map50_paket_ort" not in m:
        m["val_map50_paket_ort"] = (m["val_map50__paket_kaybi_p30"] + m["val_map50__paket_kaybi_p50"]) / 2
    if "val_map50_karartma_ort" not in m:
        m["val_map50_karartma_ort"] = (m["val_map50__rgb_karartma"] + m["val_map50__ir_karartma"]) / 2
    m["tutma_karartma_ort"] = m["val_map50_karartma_ort"] / m["val_map50"]
    return m


def esli(x, y):
    d = [a - b for a, b in zip(x, y)]
    if np.allclose(d, d[0]):
        p = None
    else:
        p = float(stats.ttest_rel(x, y).pvalue)
    return {"seed": d, "ort": float(np.mean(d)), "p": p, "pozitif": int(sum(v > 0 for v in d))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=".")
    ap.add_argument("--cikti", default="results/analysis/tahlil_h04_metrik.json")
    ap.add_argument("--dece", type=int, default=1)
    a = ap.parse_args()
    ws = Path(a.ws).resolve()
    M = {k: [oku(ws, r) for r in L] for k, L in (("A", A), ("B", B), ("T", T), ("H01", H01), ("Y8", Y8))}
    O = {"kosumlar": {"A": A, "B": B, "taban": T, "H01": H01, "yolov8_dual": Y8}, "metrik": {}}
    for k in METRIKLER:
        v = {g: [m.get(k) for m in M[g]] for g in ("A", "B", "T")}
        if any(x is None for g in v for x in v[g]):
            continue
        O["metrik"][k] = {
            "A": {"seed": v["A"], "ort": st.mean(v["A"]), "std": st.stdev(v["A"])},
            "B": {"seed": v["B"], "ort": st.mean(v["B"]), "std": st.stdev(v["B"])},
            "taban": {"seed": v["T"], "ort": st.mean(v["T"]), "std": st.stdev(v["T"])},
            "A-B": esli(v["A"], v["B"]), "B-taban": esli(v["B"], v["T"]), "A-taban": esli(v["A"], v["T"]),
        }
    # c_kar (kart): Δ̄(karartma ort.) / ort_s[temiz(B_s) − karartma ort.(B_s)]
    acik = [M["B"][s]["val_map50"] - M["B"][s]["val_map50_karartma_ort"] for s in range(3)]
    d_kar = O["metrik"]["val_map50_karartma_ort"]["A-B"]["ort"]
    acik_h = [M["Y8"][s]["val_map50"] - M["Y8"][s]["val_map50_karartma_ort"] for s in range(3)]
    d_kar_h = float(np.mean([M["H01"][s]["val_map50_karartma_ort"] - M["Y8"][s]["val_map50_karartma_ort"] for s in range(3)]))
    O["c_kar"] = {"H04": {"delta_karartma": d_kar, "acik_B": acik, "acik_ort": float(np.mean(acik)), "c_kar": d_kar / float(np.mean(acik)),
                          "seed": [(M["A"][s]["val_map50_karartma_ort"] - M["B"][s]["val_map50_karartma_ort"]) / acik[s] for s in range(3)]},
                  "H01": {"delta_karartma": d_kar_h, "acik_ort": float(np.mean(acik_h)), "c_kar": d_kar_h / float(np.mean(acik_h))}}
    # H01 göreli etki tablosu
    gor = {}
    for k in ("val_map50_ddil_ort", "val_map50_karartma_ort", "val_map50__rgb_karartma", "val_map50__ir_karartma", "val_map50_paket_ort",
              "val_map50_foto_ort", "val_map50_bozulma_ort", "gorulmemis_ort", "val_map50"):
        dh = esli([m[k] for m in M["H01"]], [m[k] for m in M["Y8"]])
        gor[k] = {"H04_A-B": O["metrik"][k]["A-B"]["ort"], "H01": dh["ort"], "oran": O["metrik"][k]["A-B"]["ort"] / dh["ort"] if dh["ort"] else None}
    O["h01_goreli"] = gor
    # en iyi epoch (metrics 'en_iyi_epoch' 1-tabanlı; results.txt satır indeksi = en_iyi_epoch − 1)
    O["en_iyi_epoch_0tabanli"] = {"A": [m["en_iyi_epoch"] - 1 for m in M["A"]], "B": [m["en_iyi_epoch"] - 1 for m in M["B"]]}
    O["ic_val"] = {g: {"en_iyi": [m["val_map50_ic"] for m in M[g]], "son": [m["val_map50_ic_son"] for m in M[g]]} for g in ("A", "B")}
    O["md_oran"] = {g: {k: [m.get(k) for m in M[g]] for k in ("md_oran_rgb", "md_oran_ir", "md_oran_ikisi")} for g in ("A", "B")}
    O["baslangic"] = {g: [(m.get("baslangic_run_id"), m.get("baslangic_agirlik_sha256")) for m in M[g]] for g in ("A", "B")}
    if a.dece:
        gt = hk.coco_yukle(ws / "data/m3fd/sahne/val/coco.json"); ids = sorted(gt.getImgIds()); G = hk.gt_dizi(gt)
        O["d_ece"] = {}
        for g, L in (("A", A), ("B", B), ("taban", T)):
            O["d_ece"][g] = [float(hk.d_ece(G, hk.preds_oku(ws / "runs" / r / "degerlendirme/preds_temiz.json.gz"), ids)[0]) for r in L]
    out = ws / a.cikti
    out.write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in O["metrik"].items():
        ab, bt = v["A-B"], v["B-taban"]
        pf = lambda p: "—" if p is None else f"{p:.4f}"
        print(f"{k:30s} A {v['A']['ort']:8.3f}±{v['A']['std']:.3f}  B {v['B']['ort']:8.3f}±{v['B']['std']:.3f}  T {v['taban']['ort']:8.3f}±{v['taban']['std']:.3f}"
              f" | A-B {ab['ort']:+7.3f} [{', '.join(f'{x:+.2f}' for x in ab['seed'])}] p {pf(ab['p'])}"
              f" | B-T {bt['ort']:+7.3f} [{', '.join(f'{x:+.2f}' for x in bt['seed'])}] p {pf(bt['p'])}")
    print("c_kar", json.dumps(O["c_kar"], ensure_ascii=False))
    print("H01 göreli", json.dumps({k: {kk: (round(vv, 3) if vv is not None else None) for kk, vv in v.items()} for k, v in gor.items()}, ensure_ascii=False))
    print("en iyi epoch (0-tabanlı)", O["en_iyi_epoch_0tabanli"], "iç val", O["ic_val"])
    print("başlangıç", O["baslangic"])
    if a.dece:
        print("D-ECE", O["d_ece"])


if __name__ == "__main__":
    main()
