# -*- coding: utf-8 -*-
"""H14 aşama 0 — GF (∪+NMS birincil, WBF ikincil) zamansal-kopya (T) satırı + dolgu tablosu (BETİMLEYİCİ, karar dışı).

Girdi: k4-h14-a0 kuyruğunun tek-modalite T koşumları (`runs/*_h14a0_gf_{rgb,ir}_s{0,1,2}/degerlendirme/preds_*_zaman.json.gz`),
gec_fuzyon.py parametreleri DEĞİŞMEDEN (NMS IoU 0.7, ≤300/görüntü; WBF 0.55). Sıfır/gri/satır GF ve model satırları
results/analysis/h11_padding.json'dan, H01+K0 sıfır/gri/satır results/analysis/h13_kahin_dolgu.json'dan, T satırları
results/analysis/h14_asama0.json'dan okunur (yeniden hesap yok).
Çıktı: results/analysis/h14_gf_T.json. TEST KÜMESİNE DOKUNMAZ. Deney-tahlilci, 2026-12-09.
Kullanım: env/.venv/Scripts/python.exe -I -X utf8 scripts/analysis/h14_gf_T.py
"""
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts" / "analysis"))
import gec_fuzyon as GF  # noqa: E402
import hata_kirilim as hk  # noqa: E402

T_SEN = ("paket_kaybi_p30_zaman", "paket_kaybi_p50_zaman")
GF_RUN = {("rgb", 0): "20261209-091553_h14a0_gf_rgb_s0", ("ir", 0): "20261209-091800_h14a0_gf_ir_s0",
          ("rgb", 1): "20261209-092005_h14a0_gf_rgb_s1", ("ir", 1): "20261209-092246_h14a0_gf_ir_s1",
          ("rgb", 2): "20261209-092705_h14a0_gf_rgb_s2", ("ir", 2): "20261209-092914_h14a0_gf_ir_s2"}


def ms(v):
    return [st.mean(v), st.stdev(v)]


def main():
    coco_gt = hk.coco_yukle(WS / "data/m3fd/sahne/val/coco.json")
    O = {"kart": "hypotheses/H14.md", "not": __doc__.strip().splitlines()[0], "kosumlar": {f"{k}_s{s}": v for (k, s), v in GF_RUN.items()},
         "girdi_sha256": {}, "seed": {}}
    for sd in (0, 1, 2):
        g = {"nms": {}, "wbf": {}, "rgb": {}, "ir": {}}
        for s in T_SEN:
            yr = WS / "runs" / GF_RUN[("rgb", sd)] / "degerlendirme" / f"preds_{s}.json.gz"
            yi = WS / "runs" / GF_RUN[("ir", sd)] / "degerlendirme" / f"preds_{s}.json.gz"
            for y in (yr, yi):
                O["girdi_sha256"][f"{y.parent.parent.name}/{s}"] = hashlib.sha256(y.read_bytes()).hexdigest()[:16]
            dr, di = hk.preds_oku(yr), hk.preds_oku(yi)
            g["nms"][s] = hk.Eslesme(coco_gt, GF.gf_nms(dr, di)).ap()[0]
            g["wbf"][s] = hk.Eslesme(coco_gt, GF.gf_wbf(dr, di)).ap()[0]
            g["rgb"][s] = hk.Eslesme(coco_gt, dr).ap()[0]
            g["ir"][s] = hk.Eslesme(coco_gt, di).ap()[0]
        for k in ("nms", "wbf", "rgb", "ir"):
            g[f"{k}_paket_zaman"] = (g[k][T_SEN[0]] + g[k][T_SEN[1]]) / 2
        O["seed"][sd] = g
        print(f"[gf_T] s{sd} nms={g['nms_paket_zaman']:.2f} wbf={g['wbf_paket_zaman']:.2f} rgb={g['rgb_paket_zaman']:.2f} ir={g['ir_paket_zaman']:.2f}")

    # dolgu tablosu
    h11 = json.loads((WS / "results/analysis/h11_padding.json").read_text(encoding="utf-8"))
    h13 = json.loads((WS / "results/analysis/h13_kahin_dolgu.json").read_text(encoding="utf-8"))
    a0 = json.loads((WS / "results/analysis/h14_asama0.json").read_text(encoding="utf-8"))
    tab = {}
    for f in ("sifir", "gri", "satir"):
        row = {}
        for m in ("h01", "dual", "rgb", "ir"):
            row[m] = [h11["modeller"][f"{m}_s{sd}"][f"paket_{f}"] for sd in (0, 1, 2)]
        row["gf_nms"] = [h11["gf"][str(sd)][f"nms_paket_{f}"] for sd in (0, 1, 2)]
        row["gf_wbf"] = [h11["gf"][str(sd)][f"wbf_paket_{f}"] for sd in (0, 1, 2)]
        row["h01_K0"] = [h13["seed_basi"][f"h01_s{sd}"]["paket"]["K0"][f] if isinstance(h13["seed_basi"][f"h01_s{sd}"]["paket"].get("K0"), dict)
                         else None for sd in (0, 1, 2)]
        tab[f] = row
    rowT = {"h01": [a0["seed"][str(sd)]["noop"]["paket_T"] for sd in (0, 1, 2)],
            "h01_K0": [a0["seed"][str(sd)]["K0"]["paket_T"] for sd in (0, 1, 2)],
            "gf_nms": [O["seed"][sd]["nms_paket_zaman"] for sd in (0, 1, 2)],
            "gf_wbf": [O["seed"][sd]["wbf_paket_zaman"] for sd in (0, 1, 2)],
            "rgb": [O["seed"][sd]["rgb_paket_zaman"] for sd in (0, 1, 2)],
            "ir": [O["seed"][sd]["ir_paket_zaman"] for sd in (0, 1, 2)],
            "dual": None}
    tab["zaman"] = rowT
    O["tablo_seed"] = tab
    O["tablo_ort_sd"] = {f: {m: (ms(v) if v and None not in v else None) for m, v in r.items()} for f, r in tab.items()}
    O["h01_eksi_gf_nms"] = {f: {"seed": [a - b for a, b in zip(r["h01"], r["gf_nms"])]} for f, r in tab.items()}
    for f in O["h01_eksi_gf_nms"]:
        v = O["h01_eksi_gf_nms"][f]["seed"]
        O["h01_eksi_gf_nms"][f]["ort_sd"] = ms(v)
    # homojen boru hattı: H01 (noop) de preds.json.gz'den (güven ≥ 0.01) aynı Eslesme ile → H01 − GF farkı boru hattı ofsetinden arınır
    DS = {"sifir": ("paket_kaybi_p30", "paket_kaybi_p50"), "gri": ("paket_kaybi_p30_gri", "paket_kaybi_p50_gri"),
          "satir": ("paket_kaybi_p30_satir", "paket_kaybi_p50_satir"), "zaman": T_SEN}
    hom = {}
    for f, sp in DS.items():
        v = []
        for sd in (0, 1, 2):
            if f == "zaman":
                run = a0["seed"][str(sd)]["noop"]["run"]
            else:
                r = h11["modeller"][f"h01_s{sd}"]
                run = r["run_sifir" if f == "sifir" else "run_ek"]
            pk = sum(hk.Eslesme(coco_gt, hk.preds_oku(WS / "runs" / run / "degerlendirme" / f"preds_{s}.json.gz")).ap()[0] for s in sp) / 2
            gfv = O["seed"][sd]["nms_paket_zaman"] if f == "zaman" else h11["gf"][str(sd)][f"nms_paket_{f}"]
            v.append({"h01_preds": pk, "gf_nms": gfv, "fark": pk - gfv})
        hom[f] = {"seed": v, "fark_ort_sd": ms([x["fark"] for x in v])}
        print("HOMOJEN H01-GF", f, [round(x["fark"], 2) for x in v], round(hom[f]["fark_ort_sd"][0], 2))
    O["h01_eksi_gf_nms_homojen"] = hom
    (WS / "results/analysis/h14_gf_T.json").write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")
    for f, r in O["tablo_ort_sd"].items():
        print(f, {m: (round(v[0], 2), round(v[1], 2)) if v else None for m, v in r.items()})
    for f, r in O["h01_eksi_gf_nms"].items():
        print("H01-GF", f, [round(x, 2) for x in r["seed"]], round(r["ort_sd"][0], 2))


if __name__ == "__main__":
    main()
