# -*- coding: utf-8 -*-
"""H14 aşama 0 — GF (∪+NMS birincil, WBF ikincil) zamansal-kopya (T) satırı + dolgu tablosu (BETİMLEYİCİ, karar dışı).

Girdi: k4-h14-a0 kuyruğunun tek-modalite T koşumları (`runs/*_h14a0_gf_{rgb,ir}_s{0,1,2}/degerlendirme/preds_*_zaman.json.gz`),
gec_fuzyon.py parametreleri DEĞİŞMEDEN (NMS IoU 0.7, ≤300/görüntü; WBF 0.55). Sıfır/gri/satır GF ve model satırları
results/analysis/h11_padding.json'dan, H01+K0 sıfır/gri/satır results/analysis/h13_kahin_dolgu.json'dan, T satırları
results/analysis/h14_asama0.json'dan okunur (yeniden hesap yok).
Çıktı: results/analysis/h14_gf_T.json. TEST KÜMESİNE DOKUNMAZ. Deney-tahlilci, 2026-12-09.
EK (k4-ek-son, deney-yürütücü 2026-12-09; kullanıcı onayı, tahlil-H14-a0.md §7): taban dual × T hücresi `runs/*_h14a0_dual_noop_s{0,1,2}`
(H13 makinesi noop, H01 T satırıyla aynı boru) varsa doldurulur ve `dual_T_betimleyici` bloğu yazılır: Δ_T(H01|dual) seed-eşli,
R_T = Δ̄_T / Δ̄_0 (Δ̄_0 ve R_G/R_S h11_padding.json'un YEREL GTX sıfır/gri/satır koşumlarından; L4 değeri kullanılmaz — tahlil-H11-d2
emsali). BETİMLEYİCİ, ÖN-KAYITSIZ, etiket yok. Koşum yoksa dual = None (önceki çıktı bayt-anlamında aynı anahtarlar + boş blok).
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


def kosum_bul(kok, varyant, seed):
    """rc 0 + metrics.json olan EN SON koşum (h14_asama0.kosum_bul ile aynı kural)."""
    son = None
    for d in sorted((Path(kok) / "runs").glob(f"*_{varyant}_s{seed}")):
        if (d / ".done").exists() and json.loads((d / ".done").read_text(encoding="utf-8")).get("rc") == 0 \
                and (d / "metrics.json").exists():
            son = d
    return son


DUAL_T_VARYANT = "h14a0_dual_noop"


def dual_T_satiri(kok, h11, a0, seedler=(0, 1, 2)):
    """k4-ek-son: taban dual × T (betimleyici, ön-kayıtsız). Dönüş (dual paket_T listesi | None, blok)."""
    run, pT = {}, {}
    for sd in seedler:
        d = kosum_bul(kok, DUAL_T_VARYANT, sd)
        if d is None:
            continue
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        run[sd], pT[sd] = d.name, m["h14_paket__zaman"]
    blok = {"durum": "betimleyici, ön-kayıtsız (tahlil-H14-a0.md §7); etiket yok", "varyant": DUAL_T_VARYANT, "kosumlar": run,
            "eksik": [f"s{sd}" for sd in seedler if sd not in pT]}
    if len(pT) != len(seedler):
        return None, blok
    dual = [pT[sd] for sd in seedler]
    h01T = [a0["seed"][str(sd)]["noop"]["paket_T"] for sd in seedler]
    dT = [a - b for a, b in zip(h01T, dual)]
    D = {}
    for f in ("sifir", "gri", "satir"):
        D[f] = [h11["modeller"][f"h01_s{sd}"][f"paket_{f}"] - h11["modeller"][f"dual_s{sd}"][f"paket_{f}"] for sd in seedler]
    d0 = st.mean(D["sifir"])
    R = {f: (st.mean(D[f]) / d0 if d0 > 1.0 else None) for f in ("gri", "satir")}
    R["zaman"] = st.mean(dT) / d0 if d0 > 1.0 else None
    blok.update({"dual_paket_T": dual, "h01_paket_T": h01T, "delta_T_seed": dT, "delta_T_ort_sd": ms(dT),
                 "delta_T_pozitif": sum(1 for x in dT if x > 0),
                 "delta_0_seed": D["sifir"], "delta_0_ort": d0, "delta_G_ort": st.mean(D["gri"]), "delta_S_ort": st.mean(D["satir"]),
                 "R": R, "R_payda_korumasi": "Δ̄_0 > 1.0 (H11/H15 kuralı)",
                 "D_T_dual_seed": [t - h11["modeller"][f"dual_s{sd}"]["paket_sifir"] for t, sd in zip(dual, seedler)],
                 "ref_kaynak": "results/analysis/h11_padding.json (yerel GTX 1650 sıfır/gri/satır; L4 değil)",
                 "tavan_bilgi": {"R_T_gt_1_3": bool(R["zaman"] is not None and R["zaman"] > 1.3),
                                 "delta_T_gt_delta_0_arti_2": bool(st.mean(dT) > d0 + 2.0),
                                 "kaynak": "H15 tavan (g) biçimi (R > 1.3 ya da Δ̄ > Δ̄_0 + 2.0 → eşleme hatası şüphesi); bilgi, karar dışı"}})
    return dual, blok


def main(cikti=None, kok_dual=None):
    """cikti/kok_dual yalnız kuru test içindir (varsayılan: gerçek çıktı yolu ve WS)."""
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
    rowT["dual"], O["dual_T_betimleyici"] = dual_T_satiri(kok_dual or WS, h11, a0)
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
    Path(cikti or (WS / "results/analysis/h14_gf_T.json")).write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")
    for f, r in O["tablo_ort_sd"].items():
        print(f, {m: (round(v[0], 2), round(v[1], 2)) if v else None for m, v in r.items()})
    for f, r in O["h01_eksi_gf_nms"].items():
        print("H01-GF", f, [round(x, 2) for x in r["seed"]], round(r["ort_sd"][0], 2))


if __name__ == "__main__":
    main()
