# -*- coding: utf-8 -*-
"""H07 — baskınlığın nedensel testi: D, A, c, K, c_tavan, Welch t, blok-bootstrap (preds düzeyi), baskınlık tablosu.

Kart: hypotheses/H07.md (ön-kayıtlı tanımlar ve etiket kuralı). Split: sahne/val (420 kare, 10 blok). TEST'E DOKUNMAZ.

Tanımlar (seed başına):
  tutma(s) = mAP50(s) / mAP50(temiz)           D = tutma(RGB kar) − tutma(IR kar)   [dropout'suz kolda]
  Δ_drop(s) = dropout'lu_s − dropout'suz_s      A = Δ_drop(IR kar) − Δ_drop(RGB kar)
  c(s) = Δ_drop(s) / [temiz − s]_dropout'suz    K = c(RGB kar) − c(IR kar)
  c_tavan(s) = Δ_drop(s) / [tavan − s_dropout'suz]; tavan: RGB kar → IR-only temiz; IR kar → RGB-only temiz
               (sıfırdan hücre yolov8_rgb, RGB-COCO hücresi yolov8_rgb_coco)
  ΔD = D̄(Kol N) − D̄(taban); ΔK = K̄(RGB-COCO) − K̄(sıfırdan); ΔA = Ā(RGB-COCO) − Ā(sıfırdan)
Etiket: kart 'Karar kuralı' satırı birebir (ΔK ≤ −0.10 VE (Welch p<0.05 YA DA max K_coco < min K_sıfırdan) VE GA üst < 0 ...).
Bootstrap: 10 val bloğu iadeli, 1000 tekrar, rng 0; aynı blok örneği 4 hücrenin bütün seed ve senaryolarına; D, A, K
yeniden hesaplanır (tur_tahlil.BlokAP deseni).
Kullanım: env/.venv/Scripts/python.exe -I -X utf8 scripts/analysis/h07_baskinlik.py --ws . --cikti results/analysis/h07_baskinlik.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

BURADA = Path(__file__).resolve().parent
sys.path.insert(0, str(BURADA))
sys.path.insert(0, str(BURADA.parent))
import hata_kirilim as hk  # noqa: E402
from tur_tahlil import BlokAP  # noqa: E402

HUCRE = {
    "taban": ["20261206-145017_yolov8_dual_s0", "20261206-170559_yolov8_dual_s1", "20261206-192142_yolov8_dual_s2"],
    "H01": ["20261207-044840_yolov8_dual_md_s0", "20261207-054530_yolov8_dual_md_s1", "20261207-064208_yolov8_dual_md_s2"],
    "KolN": ["20261208-210145_yolov8_dual_rgbcoco_s0", "20261208-215730_yolov8_dual_rgbcoco_s1", "20261208-225228_yolov8_dual_rgbcoco_s2"],
    "KolD": ["20261209-014541_yolov8_dual_rgbcoco_md_s0", "20261209-043907_yolov8_dual_rgbcoco_md_s1", "20261209-053808_yolov8_dual_rgbcoco_md_s2"],
}
TEK = {
    "rgb": ["20261206-133058_yolov8_rgb_s0", "20261206-154644_yolov8_rgb_s1", "20261206-180202_yolov8_rgb_s2"],
    "ir": ["20261206-141059_yolov8_ir_s0", "20261206-162645_yolov8_ir_s1", "20261206-184217_yolov8_ir_s2"],
    "rgb_coco": ["20261208-234737_yolov8_rgb_coco_s0", "20261209-002655_yolov8_rgb_coco_s1", "20261209-010612_yolov8_rgb_coco_s2"],
}
CFT = {
    "cft_taban": ["20261207-081613_cft_s0", "20261207-124014_cft_s1", "20261207-170535_cft_s2"],
    "cft_KolB": ["20261207-230312_cft_ft20_s0", "20261208-010208_cft_ft20_s1", "20261208-030047_cft_ft20_s2"],
    "cft_KolA": ["20261207-220321_cft_ft20_md_s0", "20261208-000219_cft_ft20_md_s1", "20261208-020110_cft_ft20_md_s2"],
}
YETIM = "20261209-024238_yolov8_dual_rgbcoco_md_s1"
SEN3 = ["temiz", "rgb_karartma", "ir_karartma"]
PAKET = ["paket_kaybi_p30", "paket_kaybi_p50"]
M_ANAHTAR = ["val_map50", "val_map50__rgb_karartma", "val_map50__ir_karartma", "val_tutma__rgb_karartma", "val_tutma__ir_karartma",
             "val_map50__paket_kaybi_p30", "val_map50__paket_kaybi_p50", "val_tutma__paket_kaybi_p30", "val_tutma__paket_kaybi_p50",
             "val_map50_ddil_ort", "val_map50_bozulma_ort", "val_map50_foto_ort", "val_fppi", "val_rpc", "en_iyi_epoch",
             "epoch_sure_sn", "gecikme_ms", "param_sayisi", "h07_yuklenen_tensor", "h07_agirlik_pin_ok"]


def met(ws, rid):
    return json.loads((ws / "runs" / rid / "metrics.json").read_text(encoding="utf-8"))


def _b(a, b):
    return a / b if abs(b) > 1e-9 else float("nan")


def hucre_olc(tm, tk, dm, dk_):
    """tm: dropout'suz {temiz, rgb_karartma, ir_karartma}, dm: dropout'lu; tavan: {'rgb_kar': IR-only temiz, 'ir_kar': RGB-only temiz}."""
    D = _b(tm["rgb_karartma"] - tm["ir_karartma"], tm["temiz"])
    d_r = dm["rgb_karartma"] - tm["rgb_karartma"]; d_i = dm["ir_karartma"] - tm["ir_karartma"]
    c_r = _b(d_r, tm["temiz"] - tm["rgb_karartma"]); c_i = _b(d_i, tm["temiz"] - tm["ir_karartma"])
    o = {"D": D, "D_dropoutlu": _b(dm["rgb_karartma"] - dm["ir_karartma"], dm["temiz"]),
         "drop_rgbkar": d_r, "drop_irkar": d_i, "drop_temiz": dm["temiz"] - tm["temiz"],
         "A": d_i - d_r, "c_rgbkar": c_r, "c_irkar": c_i, "K": c_r - c_i}
    if tk is not None:
        o["ct_rgbkar"] = d_r / (tk["rgb_kar"] - tm["rgb_karartma"])
        o["ct_irkar"] = d_i / (tk["ir_kar"] - tm["ir_karartma"])
        o["Kt"] = o["ct_rgbkar"] - o["ct_irkar"]
    return o


def welch(x, y):
    r = stats.ttest_ind(x, y, equal_var=False)
    return float(r.pvalue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ws", default=".")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--cikti", required=True)
    a = ap.parse_args()
    ws = Path(a.ws).resolve()
    for L in list(HUCRE.values()) + list(TEK.values()):
        assert YETIM not in L
        for r in L:
            assert (ws / "runs" / r / "metrics.json").exists(), r
    O = {"kosumlar": {**HUCRE, **TEK, **CFT}, "yetim_dislandi": YETIM, "metrics": {}, "seed": {}, "ozet": {}}

    # ---------------- metrics.json düzeyi
    M = {k: [met(ws, r) for r in L] for k, L in {**HUCRE, **TEK, **CFT}.items() if (ws / "runs" / L[0] / "metrics.json").exists()}
    for k, L in M.items():
        O["metrics"][k] = {an: [m.get(an) for m in L] for an in M_ANAHTAR}

    def sc(m):
        return {"temiz": m["val_map50"], "rgb_karartma": m["val_map50__rgb_karartma"], "ir_karartma": m["val_map50__ir_karartma"]}

    def tavan(hucre, s):
        rgbkey = "rgb" if hucre == "sifirdan" else "rgb_coco"
        return {"rgb_kar": M["ir"][s]["val_map50"], "ir_kar": M[rgbkey][s]["val_map50"]}

    for hucre, (n, d) in {"sifirdan": ("taban", "H01"), "rgbcoco": ("KolN", "KolD")}.items():
        O["seed"][hucre] = [hucre_olc(sc(M[n][s]), tavan(hucre, s), sc(M[d][s]), None) for s in range(3)]
    if "cft_KolB" in M and "cft_KolA" in M:
        O["seed"]["cft"] = [hucre_olc(sc(M["cft_KolB"][s]), None, sc(M["cft_KolA"][s]), None) for s in range(3)]
        O["seed"]["cft_taban_D"] = [sc(M["cft_taban"][s])["rgb_karartma"] / sc(M["cft_taban"][s])["temiz"]
                                    - sc(M["cft_taban"][s])["ir_karartma"] / sc(M["cft_taban"][s])["temiz"] for s in range(3)]

    def dizi(h, k):
        return np.array([o[k] for o in O["seed"][h]])

    for k in ("D", "D_dropoutlu", "A", "c_rgbkar", "c_irkar", "K", "ct_rgbkar", "ct_irkar", "Kt", "drop_rgbkar", "drop_irkar", "drop_temiz"):
        x, y = dizi("rgbcoco", k), dizi("sifirdan", k)
        O["ozet"][k] = {"rgbcoco": {"seed": x.tolist(), "ort": float(x.mean()), "std": float(x.std(ddof=1))},
                        "sifirdan": {"seed": y.tolist(), "ort": float(y.mean()), "std": float(y.std(ddof=1))},
                        "delta": float(x.mean() - y.mean()), "welch_p": welch(x, y),
                        "esli_seed_delta": (x - y).tolist(), "esli_p": float(stats.ttest_rel(x, y).pvalue)}
    # seed-eşli Δ'lar (metrics): Kol N − taban, Kol D − H01, Kol D − Kol N, H01 − taban, tanı − rgb
    O["esli"] = {}
    for ad, (x, y) in {"KolN-taban": ("KolN", "taban"), "KolD-H01": ("KolD", "H01"), "KolD-KolN": ("KolD", "KolN"),
                       "H01-taban": ("H01", "taban"), "rgb_coco-rgb": ("rgb_coco", "rgb")}.items():
        O["esli"][ad] = {}
        for an in ("val_map50", "val_map50__rgb_karartma", "val_map50__ir_karartma", "val_map50__paket_kaybi_p30",
                   "val_map50__paket_kaybi_p50", "val_map50_ddil_ort", "val_map50_bozulma_ort", "val_fppi", "en_iyi_epoch", "epoch_sure_sn"):
            xs = np.array([m[an] for m in M[x]], float); ys = np.array([m[an] for m in M[y]], float)
            d = xs - ys
            O["esli"][ad][an] = {"seed": d.tolist(), "ort": float(d.mean()), "std": float(d.std(ddof=1)),
                                 "esli_p": float(stats.ttest_rel(xs, ys).pvalue) if np.std(d) > 0 else None,
                                 "x_ort": float(xs.mean()), "y_ort": float(ys.mean())}

    # ---------------- preds düzeyi + blok-bootstrap
    coco_gt = hk.coco_yukle(ws / "data/m3fd/sahne/val/coco.json")
    img_ids = sorted(coco_gt.getImgIds())
    bm = json.loads((ws / "data/splits/m3fd_bolme_meta.json").read_text(encoding="utf-8"))["sahne"]["val_bloklari_ilk_son_n"]
    bloklar = [[i for i in img_ids if int(ilk) <= i <= int(son)] for (ilk, son, n) in bm]
    assert sum(len(b) for b in bloklar) == len(img_ids) == 420
    import bozulma as BZ  # scripts/ altında
    dusen = {s: {i: ("rgb" if BZ._rng(0, s, i).integers(0, 2) == 0 else "ir") for i in img_ids} for s in PAKET}
    gruplar = {s: [[i for i in img_ids if dusen[s][i] == "rgb"], [i for i in img_ids if dusen[s][i] == "ir"]] for s in PAKET}
    BA = {}; tam = {}; pk = {}
    for h, L in {**HUCRE, "rgb": TEK["rgb"], "ir": TEK["ir"], "rgb_coco": TEK["rgb_coco"]}.items():
        for sd in range(3):
            senler = SEN3 + PAKET if h in HUCRE else SEN3 + PAKET
            for s in senler:
                E = hk.Eslesme(coco_gt, hk.preds_oku(ws / "runs" / L[sd] / "degerlendirme" / f"preds_{s}.json.gz"))
                tam[(h, sd, s)] = E.ap()[0]
                if s in SEN3 and h in HUCRE:
                    BA[(h, sd, s)] = BlokAP(E, bloklar)
                if s in PAKET:
                    G = BlokAP(E, gruplar[s])
                    pk[(h, sd, s)] = {"rgb_dustu": G.ap([0]), "ir_dustu": G.ap([1])}
            print(f"[h07] {h} s{sd} temiz {tam[(h, sd, 'temiz')]:.2f} rgbk {tam[(h, sd, 'rgb_karartma')]:.2f} irk {tam[(h, sd, 'ir_karartma')]:.2f}", flush=True)
    # preds ↔ metrics.json tutarlılığı
    fark = max(abs(tam[(h, sd, s)] - M[h][sd][k]) for h in list(HUCRE) + ["rgb", "ir", "rgb_coco"] for sd in range(3)
               for s, k in (("temiz", "val_map50"), ("rgb_karartma", "val_map50__rgb_karartma"), ("ir_karartma", "val_map50__ir_karartma")))
    O["preds_metrics_max_fark"] = float(fark)
    kontrol = abs(BA[("KolN", 0, "temiz")].ap(list(range(10))) - tam[("KolN", 0, "temiz")])
    assert kontrol < 1e-6, kontrol
    O["paket_dusen"] = {"n": {s: [len(g) for g in gruplar[s]] for s in PAKET}, "deger": {}}
    for h in list(HUCRE) + ["rgb", "ir", "rgb_coco"]:
        O["paket_dusen"]["deger"][h] = {s: {d: [pk[(h, sd, s)][d] for sd in range(3)] for d in ("rgb_dustu", "ir_dustu")} for s in PAKET}

    def hucre_bl(bl):
        r = {}
        for hucre, (n, d) in {"sifirdan": ("taban", "H01"), "rgbcoco": ("KolN", "KolD")}.items():
            K = []; D = []; A = []
            for sd in range(3):
                tm = {s: BA[(n, sd, s)].ap(bl) for s in SEN3}; dm = {s: BA[(d, sd, s)].ap(bl) for s in SEN3}
                o = hucre_olc(tm, None, dm, None)
                K.append(o["K"]); D.append(o["D"]); A.append(o["A"])
            r[hucre] = {"K": float(np.nanmean(K)), "D": float(np.nanmean(D)), "A": float(np.nanmean(A)), "K_seed": K, "D_seed": D}
        return r

    rng = np.random.default_rng(a.rng)
    orn = [rng.choice(10, size=10, replace=True) for _ in range(a.bootstrap)]
    BS = {"dD": [], "dK": [], "dA": [], "K_coco": [], "D_N": []}
    for bs in orn:
        r = hucre_bl(list(bs))
        BS["dD"].append(r["rgbcoco"]["D"] - r["sifirdan"]["D"]); BS["dK"].append(r["rgbcoco"]["K"] - r["sifirdan"]["K"])
        BS["dA"].append(r["rgbcoco"]["A"] - r["sifirdan"]["A"]); BS["K_coco"].append(r["rgbcoco"]["K"]); BS["D_N"].append(r["rgbcoco"]["D"])
    O["bootstrap"] = {}
    for k, v in BS.items():
        v = np.array(v, float)
        O["bootstrap"][k] = {"n": a.bootstrap, "ort": float(np.nanmean(v)), "sd": float(np.nanstd(v)),
                             "ga95": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))],
                             "p_ge0": float(np.mean(v >= 0)), "p_le0": float(np.mean(v <= 0)), "nan": int(np.isnan(v).sum())}
    # preds düzeyi tam veri (güven ≥ 0.01 kesimli preds; metrics.json'dan 0.4–0.6 düşük)
    _t = hucre_bl(list(range(10)))
    O["preds_tam"] = {h: {k: (np.asarray(v).tolist() if isinstance(v, list) else v) for k, v in d.items()} for h, d in _t.items()}
    O["preds_tam"]["dK"] = _t["rgbcoco"]["K"] - _t["sifirdan"]["K"]; O["preds_tam"]["dD"] = _t["rgbcoco"]["D"] - _t["sifirdan"]["D"]
    # blok başına (tam veri, seed-ort) ΔK, ΔD
    O["blok"] = []
    for b in range(10):
        r = hucre_bl([b])
        O["blok"].append({"blok": b + 1, "dD": float(r["rgbcoco"]["D"] - r["sifirdan"]["D"]), "dK": float(r["rgbcoco"]["K"] - r["sifirdan"]["K"]),
                          "D_N": float(r["rgbcoco"]["D"]), "D_taban": float(r["sifirdan"]["D"])})

    # ---------------- KARAR DIŞI ek: ön-eğitimi eşlenmiş GF kontrolü (dış eleştiri "COCO kontrol kolu"; 0 L4, eğitimsiz)
    # GF_coco = rgb_coco_s ∪ ir_s (∪+NMS IoU 0.7, gec_fuzyon.gf_nms). Kol D'nin RGB dalıyla aynı başlatma; IR iki tarafta da sıfırdan.
    import gec_fuzyon as gf
    DDIL = gf.DDIL_ALT
    gfm = {"gf_coco": {}, "gf_sifir": {}}; BAg = {}
    for sd in range(3):
        for s in ["temiz"] + DDIL:
            for ad, rk in (("gf_coco", "rgb_coco"), ("gf_sifir", "rgb")):
                d = gf.gf_nms(hk.preds_oku(ws / "runs" / TEK[rk][sd] / "degerlendirme" / f"preds_{s}.json.gz"),
                              hk.preds_oku(ws / "runs" / TEK["ir"][sd] / "degerlendirme" / f"preds_{s}.json.gz"))
                E = hk.Eslesme(coco_gt, d); gfm[ad][(sd, s)] = E.ap()[0]; BAg[(ad, sd, s)] = BlokAP(E, bloklar)
            for h in ("KolD", "H01", "KolN", "taban"):
                if (h, sd, s) not in BA:
                    BA[(h, sd, s)] = BlokAP(hk.Eslesme(coco_gt, hk.preds_oku(ws / "runs" / HUCRE[h][sd] / "degerlendirme" / f"preds_{s}.json.gz")), bloklar)

    def ddil_v(h, sd, bl=None):
        bl = list(range(10)) if bl is None else bl
        if h.startswith("gf_"):
            return float(np.mean([BAg[(h, sd, s)].ap(bl) for s in DDIL]))
        return float(np.mean([BA[(h, sd, s)].ap(bl) for s in DDIL]))
    O["gf_kontrol"] = {"tanim": "GF = tek-modalite RGB_s ∪ IR_s, NMS 0.7; gf_coco RGB'si yolov8_rgb_coco", "ddil": {}, "temiz": {}, "fark": {}}
    for h in ("KolD", "H01", "KolN", "taban", "gf_coco", "gf_sifir"):
        O["gf_kontrol"]["ddil"][h] = [ddil_v(h, sd) for sd in range(3)]
    O["gf_kontrol"]["temiz"] = {k: [gfm[k][(sd, "temiz")] for sd in range(3)] for k in gfm}
    for (x, y) in (("KolD", "gf_coco"), ("H01", "gf_sifir"), ("gf_coco", "gf_sifir"), ("KolD", "H01")):
        dd = np.array(O["gf_kontrol"]["ddil"][x]) - np.array(O["gf_kontrol"]["ddil"][y])
        blk = [float(np.mean([ddil_v(x, sd, [b]) - ddil_v(y, sd, [b]) for sd in range(3)])) for b in range(10)]
        bsv = np.array([np.mean([ddil_v(x, sd, list(bs)) - ddil_v(y, sd, list(bs)) for sd in range(3)]) for bs in orn])
        O["gf_kontrol"]["fark"][f"{x}-{y}"] = {"seed": dd.tolist(), "ort": float(dd.mean()),
                                               "esli_p": float(stats.ttest_rel(O["gf_kontrol"]["ddil"][x], O["gf_kontrol"]["ddil"][y]).pvalue),
                                               "blok_pozitif": int(sum(v > 1e-9 for v in blk)), "blok": blk,
                                               "ga95": [float(np.nanpercentile(bsv, 2.5)), float(np.nanpercentile(bsv, 97.5))]}
        print(f"[h07] GF kontrol {x}-{y}: {dd.mean():+.2f} {np.round(dd, 2)} blok+ {O['gf_kontrol']['fark'][f'{x}-{y}']['blok_pozitif']}/10 "
              f"GA {O['gf_kontrol']['fark'][f'{x}-{y}']['ga95']}", flush=True)

    # ---------------- etiket (kart kuralı)
    dD = O["ozet"]["D"]["delta"]; dK = O["ozet"]["K"]["delta"]; pK = O["ozet"]["K"]["welch_p"]
    Kc = dizi("rgbcoco", "K"); Ks = dizi("sifirdan", "K"); ga = O["bootstrap"]["dK"]["ga95"]
    anl_neg = dK <= -0.10 and (pK < 0.05 or Kc.max() < Ks.min()) and ga[1] < 0
    anl_poz = dK >= 0.10 and (pK < 0.05 or Kc.min() > Ks.max()) and ga[0] > 0
    if dD > -0.10:
        et = "MANİPÜLASYON BAŞARISIZ"
    elif anl_poz:
        et = "TERS"
    elif anl_neg:
        DN = dizi("rgbcoco", "D")
        et = "DESTEKLENDİ (tam tersine dönme)" if (DN.mean() < 0 and (DN < 0).all()) else "DESTEKLENDİ (kayma)"
    elif abs(dK) < 0.10 and ga[0] >= -0.15 and ga[1] <= 0.15:
        et = "ÇÜRÜTÜLDÜ (H_M)"
    else:
        et = "BELİRSİZ"
    O["etiket"] = {"etiket": et, "dD": dD, "dK": dK, "welch_p_K": pK, "maxK_coco": float(Kc.max()), "minK_sifirdan": float(Ks.min()),
                   "ga_dK": ga, "anlamli_negatif": bool(anl_neg), "anlamli_pozitif": bool(anl_poz)}
    # tavan bayrakları (a)–(e)
    bay = []
    for h in ("KolN", "KolD", "rgb_coco"):
        for sd in range(3):
            if M[h][sd]["val_map50"] > 43.7:
                bay.append(f"(a) {h} s{sd} temiz {M[h][sd]['val_map50']:.2f} > 43.7")
    for sd in range(3):
        m = M["KolD"][sd]
        kt = (m["val_tutma__rgb_karartma"] + m["val_tutma__ir_karartma"]) / 2
        if kt > 0.92: bay.append(f"(b) KolD s{sd} karartma ort tutma {kt:.3f} > 0.92")
        for k in ("val_tutma__rgb_karartma", "val_tutma__ir_karartma"):
            if m[k] > 1.0: bay.append(f"(b) KolD s{sd} {k} {m[k]:.3f} > 1")
        for h in ("KolN", "KolD"):
            for k in ("val_tutma__paket_kaybi_p30", "val_tutma__paket_kaybi_p50"):
                if M[h][sd][k] > 0.95: bay.append(f"(c) {h} s{sd} {k} > 0.95")
        if m["val_map50__rgb_karartma"] > 33.83: bay.append(f"(d) KolD s{sd} RGB kar {m['val_map50__rgb_karartma']:.2f} > 33.83")
    tani_ort = float(np.mean([M["rgb_coco"][s]["val_map50"] for s in range(3)]))
    for sd in range(3):
        if M["KolD"][sd]["val_map50__ir_karartma"] > tani_ort + 2: bay.append(f"(d) KolD s{sd} IR kar > tanı ort + 2")
    for h in ("sifirdan", "rgbcoco"):
        for o in O["seed"][h]:
            for k in ("c_rgbkar", "c_irkar"):
                if not (-0.20 <= o[k] <= 1.20): bay.append(f"(e) {h} {k} {o[k]:.3f} ∉ [−0.2, 1.2]")
    if abs(dK) > 1.0: bay.append(f"(e) |ΔK| {dK:.3f} > 1")
    O["tavan_bayrak"] = bay
    O["tani_ort_temiz"] = tani_ort
    out = ws / a.cikti
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[h07] yazıldı", out)
    print("[h07] etiket", O["etiket"]); print("[h07] bayrak", bay)
    for k in ("D", "K", "A", "c_rgbkar", "c_irkar", "Kt"):
        z = O["ozet"][k]
        print(f"  {k}: coco {z['rgbcoco']['ort']:+.3f}±{z['rgbcoco']['std']:.3f} {np.round(z['rgbcoco']['seed'], 3)} | sıfırdan "
              f"{z['sifirdan']['ort']:+.3f} {np.round(z['sifirdan']['seed'], 3)} | Δ {z['delta']:+.3f} Welch p {z['welch_p']:.4f}")
    print("  bootstrap", {k: (round(v["ort"], 3), [round(x, 3) for x in v["ga95"]]) for k, v in O["bootstrap"].items()})


if __name__ == "__main__":
    main()
