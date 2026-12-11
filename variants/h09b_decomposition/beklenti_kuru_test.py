# -*- coding: utf-8 -*-
"""k4-h09b beklenti dosyasının ve `h09b_decomposition.py ozet`'in KURU doğrulaması — sahte koşumlarla, geçici bir kökte
(gerçek runs/ ve results/ hiç yazılmaz). Gerçek betikler koşar: SK/beklenti_kontrol.py (aşama 2 kapısı, aşama 3 bilgi) ve
scripts/analysis/h09b_decomposition.py ozet (--kok geçici kök, --cikti geçici dosya).

Geçici kökte H09 s0 koşumları (C0, C1, C4, H01 ref) GERÇEK metrics.json'larıyla kopyalanır. H09b koşumları bu değerlerden
türetilir: kontroller referansla aynı (+ küçük fark), C5/C6/K0 senaryoya göre ayarlı. Uygulanan-w günlüğü gerçek
m3fd_duman C5 koşumunun h09b_ayar.json'undan. Her senaryo için beklenen çıkış kodu ve etiket önceden yazılıdır.

Kullanım: <venv-python> variants/h09b_decomposition/beklenti_kuru_test.py   (çıkış 0 = bütün senaryolar beklendiği gibi)
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
SK = WS / "tools"
BEKLENTI = WS / "queues" / "k4-h09b.beklenti.json"
BETIK = WS / "scripts" / "analysis" / "h09b_decomposition.py"
H09 = {"C0": "20261208-131227_h09_kapi_C0_s0", "C1": "20261208-131946_h09_kapi_C1_s0",
       "C4": "20261208-132853_h09_kapi_C4_s0", "H01_ref": "20261208-133011_h09_h01_ref_s0"}
DUMAN_C5 = "20261208-135142_h09b_duman_yerel_C5_s0"
IRK, RGBK, P30, P50 = "val_map50__ir_karartma", "val_map50__rgb_karartma", "val_map50__paket_kaybi_p30", "val_map50__paket_kaybi_p50"


def oku(run, ad="metrics.json"):
    return json.loads((WS / "runs" / run / ad).read_text(encoding="utf-8"))


def kosum_yaz(kok, run_id, varyant, asama, m, ayar=None, kuyruk="k4-h09b"):
    d = kok / "runs" / run_id
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps({"run_id": run_id, "varyant": varyant, "seed": "0", "kuyruk": kuyruk,
                                               "asama": asama}), encoding="utf-8")
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    (d / ".done").write_text(json.dumps({"rc": 0, "sure_sn": 100.0, "metrics_var": True, "metrics": m}), encoding="utf-8")
    if ayar is not None:
        (d / "h09b_ayar.json").write_text(json.dumps(ayar), encoding="utf-8")


def kur(kok, sen):
    """sen: senaryo sözlüğü (değer ayarları)."""
    for k, run in H09.items():
        d = kok / "runs" / run
        d.mkdir(parents=True, exist_ok=True)
        for ad in ("metrics.json", ".done", "config.json"):
            shutil.copy(WS / "runs" / run / ad, d / ad)
    R = {k: oku(v) for k, v in H09.items()}
    ayar5 = oku(DUMAN_C5, "h09b_ayar.json")
    c4 = R["C4"]
    # aşama 2: kontroller
    c0 = {kk: R["C0"][kk] + sen.get("c0_kayma", 0.0) for kk in (RGBK, IRK, P50)}
    c0.update({f"h09b_ref_fark__{kk}": c0[kk] - R["C0"][kk] for kk in (RGBK, IRK, P50)})
    c0.update({"h09b_ana": c0[IRK], "h09b_kanca_katman_sayisi": 3, "param_sayisi": 4491608, "egitim_sure_sn": 0.0,
               "cihaz": "kuru", "alt_grup": {}})
    ayar0 = dict(ayar5, kosul="C0", tavan_e_denetim={})
    kosum_yaz(kok, "20990101-000001_h09b_C0_s0", "h09b_C0", 2, c0, ayar0)
    no = {kk: R["H01_ref"][kk] + sen.get("noop_kayma", 0.0) for kk in (P30, P50)}
    no.update({f"h09b_ref_fark__{kk}": no[kk] - R["H01_ref"][kk] for kk in (P30, P50)})
    no.update({f"{P50}__{d}_dustu": R["H01_ref"][f"{P50}__{d}_dustu"] for d in ("rgb", "ir")})
    no.update({f"h09b_degisen_hucre_orani__{sc}__k{i}": 0.0 for sc in ("paket_kaybi_p30", "paket_kaybi_p50") for i in (21, 22, 23)})
    no.update({"h09b_degisen_hucre_toplam": 0, "h09b_tutma_p50_ref_temiz": no[P50] / R["H01_ref"]["val_map50"],
               "h09b_ana": no[P50], "h09b_kanca_katman_sayisi": 3, "param_sayisi": 4362434, "egitim_sure_sn": 0.0,
               "cihaz": "kuru", "alt_grup": {}})
    kosum_yaz(kok, "20990101-000002_h09b_h01_noop_s0", "h09b_h01_noop", 2, no)
    # aşama 3
    for v, ir_, rgb_ in (("C5", sen["ir5"], sen["rgb5"]), ("C6", sen["ir6"], sen["rgb6"])):
        m = {IRK: ir_, RGBK: rgb_, f"h09b_ref_fark__{IRK}": ir_ - R["C0"][IRK], f"h09b_ref_fark__{RGBK}": rgb_ - R["C0"][RGBK],
             "h09b_sabit_sapma_maks": sen.get("sapma", 2.3e-8), "h09b_sabitlenmeyen_bit_esit": 1,
             "h09b_sabitlenen_degisen_orani_min": 1.0, "h09b_ana": ir_, "h09b_kanca_katman_sayisi": 3,
             "param_sayisi": 4491608, "egitim_sure_sn": 0.0, "cihaz": "kuru", "alt_grup": {}}
        A = json.loads(json.dumps(ayar5))
        for sc in A["tavan_e_denetim"].values():
            for x in sc.values():
                x["sapma_maks"] = sen.get("sapma", 2.3e-8)
        kosum_yaz(kok, f"20990101-00000{3 if v == 'C5' else 4}_h09b_{v}_s0", f"h09b_{v}", 3, m, A)
    k0 = {P50: sen["p50_k0"], P30: R["H01_ref"][P30] + 1.0}
    k0.update({f"{P50}__{d}_dustu": R["H01_ref"][f"{P50}__{d}_dustu"] + 1.0 for d in ("rgb", "ir")})
    k0.update({f"h09b_degisen_hucre_orani__{sc}__k{i}": c4[f"h09_degisen_hucre_orani__{sc}__k{i}"] + sen.get("f_kayma", 0.0)
               for sc in ("paket_kaybi_p30", "paket_kaybi_p50") for i in (21, 22, 23)})
    k0.update({"h09b_degisen_hucre_toplam": 123456, "h09b_tutma_p50_ref_temiz": k0[P50] / R["H01_ref"]["val_map50"],
               f"h09b_ref_fark__{P50}": k0[P50] - R["H01_ref"][P50], "h09b_ana": k0[P50], "h09b_kanca_katman_sayisi": 3,
               "param_sayisi": 4362434, "egitim_sure_sn": 0.0, "cihaz": "kuru", "alt_grup": {}})
    kosum_yaz(kok, "20990101-000005_h09b_h01_K0_s0", "h09b_h01_K0", 3, k0)
    (kok / "queues").mkdir(exist_ok=True)
    shutil.copy(BEKLENTI, kok / "queues" / BEKLENTI.name)


def kapi(kok, asama):
    r = subprocess.run([sys.executable, str(SK / "beklenti_kontrol.py"), "--kok", str(kok), "--kuyruk", "k4-h09b",
                        "--asama", str(asama)], capture_output=True, text=True, encoding="utf-8")
    return r.returncode, r.stdout


def ozet(kok):
    out = kok / "ozet.json"
    r = subprocess.run([sys.executable, str(BETIK), "ozet", "--kok", str(kok), "--seedler", "0", "--cikti", str(out)],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(out.read_text(encoding="utf-8"))


C0IR = 21.007125514091353
SENARYOLAR = [
    # ad, ayarlar, beklenen (rc aşama 2, rc aşama 3, etiket i öneki, etiket ii öneki)
    ("AY + ÖZGÜ (kartın merkezi)", {"ir5": C0IR - 0.6, "rgb5": 31.8, "ir6": C0IR - 3.8, "rgb6": 31.0, "p50_k0": 21.32 + 1.0},
     (0, 0, "AY", "ÖZGÜ")),
    ("ÖB + GENEL", {"ir5": C0IR - 3.5, "rgb5": 31.0, "ir6": C0IR - 0.5, "rgb6": 31.8, "p50_k0": 21.32 + 6.0},
     (0, 2, "ÖB", "GENEL")),     # aşama 3: yon_vs (C6 < C5 beklenir) tutmaz → bilgi amaçlı İHLAL
    ("ETKİLEŞİM + KISMİ", {"ir5": C0IR - 0.5, "rgb5": 31.8, "ir6": C0IR - 1.0, "rgb6": 31.6, "p50_k0": 21.32 + 3.0},
     (0, 0, "ETKİLEŞİM", "KISMİ")),
    ("tavan (a): C0 kontrolü 0.02 kaymış", {"c0_kayma": 0.02, "ir5": C0IR - 0.6, "rgb5": 31.8, "ir6": C0IR - 3.8, "rgb6": 31.0,
                                           "p50_k0": 22.3}, (2, 0, "KIRMIZI", "KIRMIZI")),
    ("tavan (b): noop 0.02 kaymış", {"noop_kayma": -0.02, "ir5": C0IR - 0.6, "rgb5": 31.8, "ir6": C0IR - 3.8, "rgb6": 31.0,
                                     "p50_k0": 22.3}, (2, 0, "KIRMIZI", "KIRMIZI")),
    ("tavan (c): K0 p50 31.5", {"ir5": C0IR - 0.6, "rgb5": 31.8, "ir6": C0IR - 3.8, "rgb6": 31.0, "p50_k0": 31.5},
     (0, 2, "KIRMIZI", "KIRMIZI")),
    ("tavan (d): C5 IR +3.5", {"ir5": C0IR + 3.5, "rgb5": 31.8, "ir6": C0IR - 3.8, "rgb6": 31.0, "p50_k0": 22.3},
     (0, 2, "KIRMIZI", "KIRMIZI")),
    ("tavan (e): sapma 1e-5", {"sapma": 1e-5, "ir5": C0IR - 0.6, "rgb5": 31.8, "ir6": C0IR - 3.8, "rgb6": 31.0, "p50_k0": 22.3},
     (0, 2, "KIRMIZI", "KIRMIZI")),
    ("tavan (f): maske oranı +0.002", {"f_kayma": 0.002, "ir5": C0IR - 0.6, "rgb5": 31.8, "ir6": C0IR - 3.8, "rgb6": 31.0,
                                       "p50_k0": 22.3}, (0, 2, "KIRMIZI", "KIRMIZI")),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    hata = 0
    for ad, sen, (b2, b3, ei, eii) in SENARYOLAR:
        with tempfile.TemporaryDirectory(prefix="h09b_kuru_") as t:
            kok = Path(t)
            kur(kok, sen)
            r2, _ = kapi(kok, 2)
            r3, o3 = kapi(kok, 3)
            O = ozet(kok)
            e = O["etiket"]
            ok = (r2 == b2 and r3 == b3 and str(e["i"]).startswith(ei) and str(e["ii"]).startswith(eii))
            hata += not ok
            print(f"{'OK ' if ok else 'HATA'} {ad}: a2 rc={r2} (b {b2}) · a3 rc={r3} (b {b3}) · etiket i={e['i']} · ii={e['ii']}"
                  f" · P_ölü={O['ozet'].get('P_olu', float('nan')):.3f} P_ayakta={O['ozet'].get('P_ayakta', float('nan')):.3f}"
                  f" O_H01={O['ozet'].get('O_H01', float('nan')):.2f} · bayrak={[k for k, v in O['tavan_bayraklari'].items() if v]}")
            if not ok:
                print(o3)
    print("SONUÇ:", "BÜTÜN SENARYOLAR BEKLENDİĞİ GİBİ" if hata == 0 else f"{hata} senaryo beklenmedik")
    return 1 if hata else 0


if __name__ == "__main__":
    sys.exit(main())
