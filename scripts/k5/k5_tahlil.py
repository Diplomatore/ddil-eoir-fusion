# -*- coding: utf-8 -*-
"""K5 TEST TAHLİLİ — test koşumları BİTTİKTEN sonra yalnız mevcut çıktılar (metrics.json + preds) okunur; MODEL ÇIKARIMI YOK.

Kaynak plan: sonuclar/k5-finalistler.md §3–§5 (ön-kayıtlı). Bu betik testi yeniden koşmaz; yalnız toplar ve istatistik üretir.
  * Nokta tahminleri: her koşumun metrics.json'u (COCO yolu, değerlendiricinin kendi sonucu).
  * Seed-eşli fark: Δ̄ ± sd, eşleştirilmiş t (df=2, scipy), işaret k/3. H07 ΔD: kart tanımı (Welch, Kol N vs taban).
  * Blok-bootstrap %95 GA (yüzdelik, 2000, rng 0): M3FD test blok = EME video segmenti (24); LLVIP = ardışık kimlik koşusu,
    >50 kare 50'lik parçalara (75 blok); FLIR = aynı kural L=25 (121 blok). Aynı blok örneği bütün model, seed ve senaryolara.
    Bootstrap preds düzeyinde (AgirlikliBlokAP = tur_tahlil.BlokAP eşdeğeri, blok çokluk ağırlıklı; güven kesimi yüzünden metrics.json'dan birkaç puan sapabilir → ikisi de raporlanır).
  * Holm: T1 (m=4) ve T2 (m=4) aileleri; "testte doğrulandı" = Holm p<0.05 VE GA 0'ı dışlar.
  * GF (∪+NMS, gec_fuzyon.gf_nms) test preds'inden, seed-eşli (RGB s ∪ IR s); betimleyici.
Kullanım: env/.venv/Scripts/python.exe -X utf8 scripts/k5/k5_tahlil.py --cikti sonuclar/analiz/k5_tahlil.json [--bootstrap 2000]
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts" / "analiz"))
import hata_kirilim as hk  # noqa: E402
import gec_fuzyon as gf  # noqa: E402
# (BlokAP yerine ağırlıklı eşdeğeri aşağıda: AgirlikliBlokAP)

L4 = WS / "sonuclar" / "_gelen" / "k5-l4" / "runs"
LOC = WS / "runs"
DDIL = gf.DDIL_ALT
BOZ = gf.BOZULMALAR
FOTO = gf.FOTO_ALT
KAR = gf.KARARTMA
PAK = gf.PAKET
PG = ["paket_kaybi_p30_gri", "paket_kaybi_p50_gri"]
PS = ["paket_kaybi_p30_satir", "paket_kaybi_p50_satir"]
PZ = ["paket_kaybi_p30_zaman", "paket_kaybi_p50_zaman"]
SEED = (0, 1, 2)
M3 = ["dual", "rgb", "ir", "h01", "h02", "h05", "h07N", "h07D", "h07tani", "cft", "kolA", "kolB"]
OODM = ["dual", "rgb", "ir", "h01", "cft", "kolA", "kolB"]
KODEK_S = ["kodek_temiz", "kodek_p30_U", "kodek_p50_U", "kodek_p30_Z", "kodek_p50_Z", "kodek_p30_sifir", "kodek_p50_sifir"]


def done_rc(d):
    f = d / ".done"
    if not f.exists():
        return None
    m = re.search(r'"rc":\s*(-?\d+)', f.read_text(encoding="utf-8", errors="replace"))
    return int(m.group(1)) if m else None


def bul(kok, ad, s):
    rx = re.compile(rf"^\d{{8}}-\d{{6}}_{re.escape(ad)}_s{s}$")
    c = sorted(d for d in kok.iterdir() if d.is_dir() and rx.match(d.name) and done_rc(d) == 0)
    assert len(c) == 1, (ad, s, [x.name for x in c])
    return c[0]


def met(d):
    return json.loads((d / "metrics.json").read_text(encoding="utf-8"))


def preds_yol(d, s):
    for alt in ("degerlendirme", "ic/degerlendirme"):
        p = d / alt / f"preds_{s}.json.gz"
        if p.exists():
            return p
    raise FileNotFoundError(f"{d.name} preds_{s}")


def ort(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else None


def ozet(m, alt="", on="test"):
    def g(s):
        k = f"{on}_map50{alt}" if s == "temiz" else f"{on}_map50__{s}{alt}"
        return m.get(k)
    o = {"temiz": g("temiz"), "mpc": ort([g(s) for s in BOZ]), "ddil": ort([g(s) for s in DDIL]), "foto": ort([g(s) for s in FOTO]),
         "karartma": ort([g(s) for s in KAR]), "paket": ort([g(s) for s in PAK]), "rgbk": g("rgb_karartma"), "irk": g("ir_karartma"),
         "p30": g("paket_kaybi_p30"), "p50": g("paket_kaybi_p50")}
    if all(g(s) is not None for s in PG):
        o["paket_gri"] = ort([g(s) for s in PG]); o["paket_satir"] = ort([g(s) for s in PS])
    if all(g(s) is not None for s in PZ):
        o["paket_zaman"] = ort([g(s) for s in PZ])
    if o["temiz"] and o["rgbk"] is not None and o["irk"] is not None:
        o["D"] = o["rgbk"] / o["temiz"] - o["irk"] / o["temiz"]
    if alt == "" and on == "test":
        o["map5095"] = m.get("test_map5095"); o["fppi"] = m.get("test_fppi")
        for k in ("test_map50_bozulma_ort", "test_map50_ddil_ort"):
            if k in m:
                kk = "mpc" if "bozulma" in k else "ddil"
                assert abs(m[k] - o[kk]) < 1e-6, (k, m[k], o[kk])
    return o


def eslik(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    p = float(stats.ttest_rel(x, y).pvalue) if np.std(d) > 0 else float("nan")
    return {"seed": [float(v) for v in d], "ort": float(d.mean()), "sd": float(d.std(ddof=1)), "p": p, "pozitif": int((d > 0).sum())}


def tek_orn(d):
    d = np.asarray(d, float)
    return {"seed": [float(v) for v in d], "ort": float(d.mean()), "sd": float(d.std(ddof=1)),
            "p": float(stats.ttest_1samp(d, 0).pvalue), "pozitif": int((d > 0).sum())}


def ms(v):
    v = np.asarray([x for x in v if x is not None], float)
    return {"ort": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "seed": [float(x) for x in v]}


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); adj = np.empty(m); mx = 0.0
    for r, i in enumerate(o):
        mx = max(mx, min(1.0, (m - r) * p[i])); adj[i] = mx
    return adj.tolist()


def ood_bloklar(coco_gt, L):
    imgs = sorted(coco_gt.dataset["images"], key=lambda g: int(re.sub(r"\D", "", Path(g["file_name"]).stem)))
    kos, cur, prev = [], [], None
    for g in imgs:
        n = int(re.sub(r"\D", "", Path(g["file_name"]).stem))
        if prev is not None and n - prev > 1:
            kos.append(cur); cur = []
        cur.append(g["id"]); prev = n
    kos.append(cur)
    bl = []
    for k in kos:
        for i in range(0, len(k), L):
            bl.append(k[i:i + L])
    return len(kos), bl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default=str(WS / "sonuclar" / "analiz" / "k5_tahlil.json"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--atla-preds", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    O = {"_aciklama": __doc__.strip().splitlines()[0], "kosumlar": {}, "test": {}, "val": {}, "fark": {}, "ood": {}, "kahin": {},
         "kodek": {}, "damsdet": {}, "bootstrap": {}, "holm": {}}
    # ------------------------------------------------------------------ koşum envanteri
    R = {}
    for mo in M3:
        R[("m3", mo)] = [bul(L4, f"k5_{mo}-test", s) for s in SEED]
    for dv in ("flir", "llvip"):
        for mo in OODM:
            R[(dv, mo)] = [bul(L4, f"k5_ood_{dv}_{mo}-test", s) for s in SEED]
    for mo in ("h01", "dual"):
        for k in ("noop", "K0"):
            R[("kahin", f"{mo}_{k}")] = [bul(L4, f"k5_kahin_{mo}_{k}-test", s) for s in SEED]
    for mo in ("dual", "h01", "rgb", "ir"):
        R[("kodek", mo)] = [bul(LOC, f"k5_kodek_{mo}-test", s) for s in SEED]
    R[("kodek", "h05")] = [bul(LOC, "k5_kodek_h05-test", 0)]
    R[("kodek", "h01K0")] = [bul(LOC, "k5_kodek_kahin_K0-test", s) for s in SEED]
    for k in ("ortak", "resmi", "kodek", "flir", "llvip"):
        d = sorted(x for x in LOC.iterdir() if re.match(rf"^\d{{8}}-\d{{6}}_damsdet_{k}-test_s0$", x.name)
                   and (x / "metrics.json").exists() and done_rc(x) in (0, 1))
        d = [x for x in d if done_rc(x) == 0] or d   # kodek-test rc=1 (betik sonu print KeyError; metrics/test_kilitli tam)
        assert len(d) == 1, (k, d)
        R[("damsdet", k)] = d
    O["kosumlar"] = {f"{a_}|{b_}": [x.name for x in v] for (a_, b_), v in R.items()}
    M = {k: [met(d) for d in v] for k, v in R.items()}
    # cihaz denetimi
    O["cihaz"] = {f"{a_}|{b_}": sorted({str(m.get("cihaz", "?"))[:40] for m in v}) for (a_, b_), v in M.items()}

    # ------------------------------------------------------------------ val (metrics.json, aynı koşum kimlikleri)
    F = json.loads((WS / "sonuclar" / "k5-finalistler.json").read_text(encoding="utf-8"))["modeller"]
    for mo in M3:
        vs = [ozet(met(LOC / F[f"{mo}_s{s}"]["run"]), on="val") for s in SEED]
        O["val"][mo] = {k: ms([v[k] for v in vs]) for k in vs[0] if vs[0][k] is not None}
    # ------------------------------------------------------------------ test model tabloları
    for mo in M3:
        T = [ozet(m) for m in M[("m3", mo)]]
        S1 = [ozet(m, "__segayrik_train") for m in M[("m3", mo)]]
        S2 = [ozet(m, "__segayrik_trainval") for m in M[("m3", mo)]]
        O["test"][mo] = {"tam": {k: ms([v[k] for v in T]) for k in T[0] if T[0][k] is not None},
                         "seg456": {k: ms([v[k] for v in S1]) for k in S1[0] if S1[0][k] is not None},
                         "seg340": {k: ms([v[k] for v in S2]) for k in S2[0] if S2[0][k] is not None}}
    for dv in ("flir", "llvip"):
        O["ood"][dv] = {}
        for mo in OODM:
            T = [ozet(m) for m in M[(dv, mo)]]
            C = [ozet(m, "__cikar") for m in M[(dv, mo)]]
            O["ood"][dv][mo] = {"tam": {k: ms([v[k] for v in T]) for k in T[0] if T[0][k] is not None},
                                "cikar": {k: ms([v[k] for v in C]) for k in C[0] if C[0][k] is not None}}
            if dv == "flir":
                B = [ozet(m, "__bustruck_car") for m in M[(dv, mo)]]
                O["ood"][dv][mo]["bustruck_car"] = {k: ms([v[k] for v in B]) for k in B[0] if B[0][k] is not None}
    # DAMSDet (n=1)
    for k in ("ortak", "resmi", "flir", "llvip"):
        O["damsdet"][k] = ozet(M[("damsdet", k)][0])
    md = M[("damsdet", "kodek")][0]
    O["damsdet"]["kodek"] = {s: md.get(f"test_map50__{s}") for s in KODEK_S}
    O["damsdet"]["ortak_segayrik"] = {"seg456": ozet(M[("damsdet", "ortak")][0], "__segayrik_train"),
                                      "seg340": ozet(M[("damsdet", "ortak")][0], "__segayrik_trainval")}

    # ------------------------------------------------------------------ seed-eşli farklar (metrics.json)
    def seedvec(blok, mo, an, alt="tam"):
        return O[blok][mo][alt][an]["seed"] if blok == "test" else None

    def fark(x, y, an, alt="tam"):
        return eslik(O["test"][x][alt][an]["seed"], O["test"][y][alt][an]["seed"])

    ciftler = [("h01", "dual"), ("kolA", "kolB"), ("h02", "h01"), ("h05", "h01"), ("h07D", "h07N"), ("h07N", "dual"), ("h07D", "h01"),
               ("kolB", "cft"), ("kolA", "cft"), ("dual", "ir"), ("dual", "rgb"), ("cft", "dual")]
    for (x, y) in ciftler:
        for alt in ("tam", "seg456", "seg340"):
            for an in ("temiz", "mpc", "ddil", "karartma", "paket", "foto", "rgbk", "irk", "paket_gri", "paket_satir", "paket_zaman"):
                if an in O["test"][x][alt] and an in O["test"][y][alt]:
                    O["fark"].setdefault(f"{x}-{y}", {}).setdefault(alt, {})[an] = fark(x, y, an, alt)
            # val eşi
        for an in ("temiz", "mpc", "ddil", "karartma", "paket"):
            if an in O["val"][x] and an in O["val"][y]:
                O["fark"][f"{x}-{y}"].setdefault("val", {})[an] = eslik(O["val"][x][an]["seed"], O["val"][y][an]["seed"])
    # H11: D_G = Δ_0 − Δ_G (Δ = H01 − dual paket), D_S, D_T
    d0 = np.array(O["fark"]["h01-dual"]["tam"]["paket"]["seed"])
    for f_, an in (("G", "paket_gri"), ("S", "paket_satir"), ("T", "paket_zaman")):
        df = np.array(O["fark"]["h01-dual"]["tam"][an]["seed"])
        O["fark"].setdefault("H11", {})[f"D_{f_}"] = tek_orn(d0 - df)
        O["fark"]["H11"][f"R_{f_}"] = float(df.mean() / d0.mean())
    dA = np.array(O["fark"]["kolA-kolB"]["tam"]["paket"]["seed"])
    for f_, an in (("G", "paket_gri"), ("S", "paket_satir")):
        df = np.array(O["fark"]["kolA-kolB"]["tam"][an]["seed"])
        O["fark"].setdefault("H11_cft", {})[f"D_{f_}"] = tek_orn(dA - df)
        O["fark"]["H11_cft"][f"R_{f_}"] = float(df.mean() / dA.mean())
    # H07 ΔD (kart: Welch, Kol N vs taban) + sıralama
    Dn = np.array(O["test"]["h07N"]["tam"]["D"]["seed"]); Dt = np.array(O["test"]["dual"]["tam"]["D"]["seed"])
    Dd = np.array(O["test"]["h07D"]["tam"]["D"]["seed"]); Dh = np.array(O["test"]["h01"]["tam"]["D"]["seed"])
    O["fark"]["H07"] = {"D_taban": Dt.tolist(), "D_KolN": Dn.tolist(), "D_KolD": Dd.tolist(), "D_H01": Dh.tolist(),
                        "dD_kart(KolN-taban)": {"ort": float(Dn.mean() - Dt.mean()), "p_welch": float(stats.ttest_ind(Dn, Dt, equal_var=False).pvalue),
                                                "p_eslik": float(stats.ttest_rel(Dn, Dt).pvalue), "KolN_D<0": int((Dn < 0).sum())},
                        "dD_finalist_metni(KolD-KolN)": {"ort": float(Dd.mean() - Dn.mean()), "p_welch": float(stats.ttest_ind(Dd, Dn, equal_var=False).pvalue)}}
    # K (c farkı) — kart birincil, betimleyici
    def cK(dr, nd):
        T = {m: O["test"][m]["tam"] for m in (dr, nd)}
        c_r = (np.array(T[dr]["rgbk"]["seed"]) - np.array(T[nd]["rgbk"]["seed"])) / (np.array(T[nd]["temiz"]["seed"]) - np.array(T[nd]["rgbk"]["seed"]))
        c_i = (np.array(T[dr]["irk"]["seed"]) - np.array(T[nd]["irk"]["seed"])) / (np.array(T[nd]["temiz"]["seed"]) - np.array(T[nd]["irk"]["seed"]))
        return c_r - c_i
    Ks, Kc = cK("h01", "dual"), cK("h07D", "h07N")
    O["fark"]["H07"]["K_sifirdan"] = Ks.tolist(); O["fark"]["H07"]["K_coco"] = Kc.tolist()
    O["fark"]["H07"]["dK"] = {"ort": float(Kc.mean() - Ks.mean()), "p_welch": float(stats.ttest_ind(Kc, Ks, equal_var=False).pvalue)}

    # kâhin (H13 test karşılığı)
    for mo in ("h01", "dual"):
        for dol, (a1, a2) in (("sifir", ("paket_kaybi_p30", "paket_kaybi_p50")), ("gri", PG), ("satir", PS)):
            K0 = [np.mean([m[f"test_map50__{a1}"], m[f"test_map50__{a2}"]]) for m in M[("kahin", f"{mo}_K0")]]
            N0 = [np.mean([m[f"test_map50__{a1}"], m[f"test_map50__{a2}"]]) for m in M[("kahin", f"{mo}_noop")]]
            O["kahin"].setdefault(mo, {})[dol] = {"K0": ms(K0), "noop": ms(N0), "fark": eslik(K0, N0)}
    # noop ↔ model koşumu tutarlılığı (aynı ağırlık, aynı senaryo)
    O["kahin"]["noop_tutarlilik"] = {mo: [float(np.mean([mk[f"test_map50__{s}"] for s in PAK]) - np.mean([mm[f"test_map50__{s}"] for s in PAK]))
                                          for mk, mm in zip(M[("kahin", f"{mo}_noop")], M[("m3", mo)])] for mo in ("h01", "dual")}
    # kodek (H15 test)
    def kpak(m, f_):
        return float(np.mean([m[f"test_map50__kodek_p30_{f_}"], m[f"test_map50__kodek_p50_{f_}"]]))
    for mo in ("dual", "h01", "rgb", "ir", "h05", "h01K0"):
        mm = M[("kodek", mo)]
        O["kodek"][mo] = {"temiz": ms([m["test_map50__kodek_temiz"] for m in mm]) if "test_map50__kodek_temiz" in mm[0] else None,
                          **{f"paket_{f_}": ms([kpak(m, f_) for m in mm]) for f_ in ("U", "Z", "sifir")}}
    for f_ in ("U", "Z", "sifir"):
        O["kodek"].setdefault("h01-dual", {})[f_] = eslik([kpak(m, f_) for m in M[("kodek", "h01")]], [kpak(m, f_) for m in M[("kodek", "dual")]])
        O["kodek"].setdefault("K0-noop(h01)", {})[f_] = eslik([kpak(m, f_) for m in M[("kodek", "h01K0")]], [kpak(m, f_) for m in M[("kodek", "h01")]])
    dU = np.array(O["kodek"]["h01-dual"]["U"]["seed"])
    O["kodek"]["R_U_sifir_bozulma"] = float(dU.mean() / d0.mean())
    O["kodek"]["R_U_kS"] = float(dU.mean() / np.mean(O["kodek"]["h01-dual"]["sifir"]["seed"]))
    O["kodek"]["D_U(model)"] = {mo: ms([kpak(mk, "U") - np.mean([mm[f"test_map50__{s}"] for s in PAK]) for mk, mm in zip(M[("kodek", mo)], M[("m3", mo)])])
                                for mo in ("dual", "h01", "rgb", "ir")}
    O["kodek"]["kS_eksi_sifir(model)"] = {mo: ms([kpak(mk, "sifir") - np.mean([mm[f"test_map50__{s}"] for s in PAK]) for mk, mm in zip(M[("kodek", mo)], M[("m3", mo)])])
                                          for mo in ("dual", "h01", "rgb", "ir")}
    O["kodek"]["temiz_eksi_L4temiz(model)"] = {mo: ms([mk["test_map50__kodek_temiz"] - mm["test_map50"] for mk, mm in zip(M[("kodek", mo)], M[("m3", mo)])])
                                               for mo in ("dual", "h01", "rgb", "ir")}
    # OOD seed-eşli farklar
    for dv in ("flir", "llvip"):
        for (x, y) in (("h01", "dual"), ("kolA", "kolB"), ("dual", "ir"), ("dual", "rgb"), ("kolB", "cft")):
            for an in ("temiz", "mpc", "ddil", "karartma", "paket"):
                O["fark"].setdefault(f"{dv}:{x}-{y}", {})[an] = eslik(O["ood"][dv][x]["tam"][an]["seed"], O["ood"][dv][y]["tam"][an]["seed"])
                O["fark"][f"{dv}:{x}-{y}"][an + "|cikar"] = eslik(O["ood"][dv][x]["cikar"][an]["seed"], O["ood"][dv][y]["cikar"][an]["seed"])
    print(f"[k5] metrics tabloları tamam {time.time() - t0:.0f}s", flush=True)

    if not a.atla_preds:
        boot(O, R, a.bootstrap, t0)
    Path(a.cikti).write_text(json.dumps(O, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"[k5] yazıldı {a.cikti} ({time.time() - t0:.0f}s)")


# ====================================================================== preds düzeyi: GF + blok-bootstrap
# ====================================================================== preds düzeyi: GF + blok-bootstrap
class AgirlikliBlokAP:
    """tur_tahlil.BlokAP'nin ağırlıklı (vektörleştirilmiş) eşdeğeri. Bir bootstrap örneği = blok çokluk vektörü w
    (iadeli örneklemede blok b'nin kaç kez seçildiği). AP formülü aynı (101 nokta, zarf; pycocotools accumulate).
    Yoksayılan tespitler tp/fp'ye girmediği için atılır (q değişmez). Eşit skorlarda sıra blok sırasıdır (BlokAP ile aynı)."""

    def __init__(self, E, bloklar):
        self.nb = len(bloklar)
        self.k = {}
        for c in E.cat_ids:
            S, T, I, B = [], [], [], []
            npos = np.zeros(self.nb)
            for b, bl in enumerate(bloklar):
                for i in bl:
                    v = E.veri.get((i, c))
                    if v is None:
                        continue
                    S.append(v[0]); T.append(v[1]); I.append(v[2]); B.append(np.full(len(v[0]), b, dtype=np.int32)); npos[b] += v[3]
            if npos.sum() == 0:
                continue
            s = np.concatenate(S) if S else np.zeros(0)
            t = np.concatenate(T) if T else np.zeros(0, bool)
            ig = np.concatenate(I) if I else np.zeros(0, bool)
            bk = np.concatenate(B) if B else np.zeros(0, np.int32)
            o = np.argsort(-s, kind="mergesort")
            t, ig, bk = t[o], ig[o], bk[o]
            keep = ~ig
            self.k[c] = (bk[keep], t[keep].astype(np.float64), npos)

    def ap(self, W):
        """W: (m, nb) blok ağırlıkları → (m,) mAP50 (sınıf ortalaması, N=0 sınıflar dışarıda)."""
        W = np.atleast_2d(np.asarray(W, float))
        m = W.shape[0]
        aps = np.full((len(self.k), m), np.nan)
        for ci, (bk, t, npos) in enumerate(self.k.values()):
            N = W @ npos
            if len(bk) == 0:
                aps[ci] = np.where(N > 0, 0.0, np.nan)
                continue
            for a0 in range(0, m, 200):
                w = W[a0:a0 + 200][:, bk]
                tps = np.cumsum(w * t, axis=1); fps = np.cumsum(w * (1.0 - t), axis=1)
                Nn = N[a0:a0 + 200]
                with np.errstate(invalid="ignore", divide="ignore"):
                    rc = tps / Nn[:, None]
                pr = tps / np.maximum(tps + fps, np.spacing(1))
                pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
                n = pr.shape[1]
                for r in range(w.shape[0]):
                    if Nn[r] <= 0:
                        continue
                    idx = np.searchsorted(rc[r], R101, side="left")
                    q = np.where(idx < n, pr[r, np.minimum(idx, n - 1)], 0.0)
                    aps[ci, a0 + r] = q.mean() * 100
        return np.nanmean(aps, axis=0)


R101 = hk.R101


def _ga(X):
    return [float(np.nanpercentile(X, 2.5)), float(np.nanpercentile(X, 97.5))]


def boot(O, R, NB, t0):
    rng = np.random.default_rng(0)
    # ---------------- M3FD test
    cg = hk.coco_yukle(WS / "data" / "m3fd" / "sahne" / "test" / "coco.json")
    seg = json.loads((WS / "data" / "splits" / "m3fd_sahne_test_komsu.json").read_text(encoding="utf-8"))["segment"]
    ids = sorted(cg.getImgIds())
    segs = sorted({seg[str(i)] for i in ids})
    bloklar = [[i for i in ids if seg[str(i)] == s] for s in segs]
    assert len(bloklar) == 24 and sum(map(len, bloklar)) == 831
    ad2id = {Path(g["file_name"]).stem: g["id"] for g in cg.dataset["images"]}
    alt456 = {ad2id[x] for x in (WS / "data/splits/m3fd_sahne_test_segayrik_train.txt").read_text(encoding="utf-8").split()}
    alt340 = {ad2id[x] for x in (WS / "data/splits/m3fd_sahne_test_segayrik_trainval.txt").read_text(encoding="utf-8").split()}
    b456 = [b for b, bl in enumerate(bloklar) if set(bl) <= alt456]
    b340 = [b for b, bl in enumerate(bloklar) if set(bl) <= alt340]
    assert sum(len(bloklar[b]) for b in b456) == 456 and sum(len(bloklar[b]) for b in b340) == 340
    O["bootstrap"]["m3fd_blok"] = {"n_blok": 24, "boyut": [len(b) for b in bloklar], "seg456_blok": len(b456), "seg340_blok": len(b340),
                                   "yontem": "blok çokluk ağırlıklı AP (BlokAP eşdeğeri), 24 EME segmenti, yüzdelik GA, rng 0"}
    gerek = {"dual": ["temiz"] + DDIL + PG + PS + PZ, "h01": ["temiz"] + DDIL + PG + PS + PZ, "kolA": ["temiz"] + DDIL,
             "kolB": ["temiz"] + DDIL, "h07N": ["temiz"] + KAR, "h05": PAK + PG + PS,
             "rgb": ["temiz"] + DDIL + PG + PS + PZ, "ir": ["temiz"] + DDIL + PG + PS + PZ}
    BA, tam = {}, {}
    for mo, sc in gerek.items():
        for s in SEED:
            for c in sc:
                E = hk.Eslesme(cg, hk.preds_oku(preds_yol(R[("m3", mo)][s], c)))
                tam[(mo, s, c)] = E.ap()[0]; BA[(mo, s, c)] = AgirlikliBlokAP(E, bloklar)
    for s in SEED:
        for c in gerek["rgb"]:
            d = gf.gf_nms(hk.preds_oku(preds_yol(R[("m3", "rgb")][s], c)), hk.preds_oku(preds_yol(R[("m3", "ir")][s], c)))
            E = hk.Eslesme(cg, d); tam[("gf", s, c)] = E.ap()[0]; BA[("gf", s, c)] = AgirlikliBlokAP(E, bloklar)
    for key in (("dual", 0, "temiz"), ("h01", 2, "paket_kaybi_p50"), ("gf", 1, "rgb_karartma")):
        fark_ = abs(float(BA[key].ap(np.ones((1, 24)))[0]) - tam[key])
        assert fark_ < 1e-6, (key, fark_)
    print(f"[k5] M3FD ağırlıklı BlokAP hazır ({len(BA)}); tam-küme eşdeğerlik ✓ {time.time() - t0:.0f}s", flush=True)

    def av(mo, s, sc, W):
        return np.mean([BA[(mo, s, c)].ap(W) for c in sc], axis=0)

    def D(mo, s, W):
        t = BA[(mo, s, "temiz")].ap(W)
        return (BA[(mo, s, "rgb_karartma")].ap(W) - BA[(mo, s, "ir_karartma")].ap(W)) / t

    def fd(x, y, sc):
        return lambda W: np.mean([av(x, s, sc, W) - av(y, s, sc, W) for s in SEED], axis=0)

    def dolgu_fark(sc0, sc1):
        return lambda W: np.mean([(av("h01", s, sc0, W) - av("dual", s, sc0, W)) - (av("h01", s, sc1, W) - av("dual", s, sc1, W)) for s in SEED], axis=0)

    ist = {
        "T1.1 H01-dual DDIL": fd("h01", "dual", DDIL),
        "T1.2 KolA-KolB DDIL": fd("kolA", "kolB", DDIL),
        "T1.3 H07 dD (KolN-taban)": lambda W: np.mean([D("h07N", s, W) for s in SEED], axis=0) - np.mean([D("dual", s, W) for s in SEED], axis=0),
        "T1.4 H11 D_G": dolgu_fark(PAK, PG),
        "H11 D_S": dolgu_fark(PAK, PS),
        "H11 D_T": dolgu_fark(PAK, PZ),
        "H01-dual paket sifir": fd("h01", "dual", PAK),
        "H01-dual paket gri": fd("h01", "dual", PG),
        "H01-dual paket satir": fd("h01", "dual", PS),
        "H01-dual paket zaman": fd("h01", "dual", PZ),
        "H01-dual temiz": fd("h01", "dual", ["temiz"]),
        "KolA-KolB temiz": fd("kolA", "kolB", ["temiz"]),
        "H05-H01 paket sifir": fd("h05", "h01", PAK),
        "H05-H01 paket gri": fd("h05", "h01", PG),
        "H05-H01 paket satir": fd("h05", "h01", PS),
        "H05-GF paket sifir": fd("h05", "gf", PAK),
        "H05-GF paket gri": fd("h05", "gf", PG),
        "H05-GF paket satir": fd("h05", "gf", PS),
        "H01-GF DDIL": fd("h01", "gf", DDIL),
        "H01-GF karartma": fd("h01", "gf", KAR),
        "H01-GF paket sifir": fd("h01", "gf", PAK),
        "H01-GF paket gri": fd("h01", "gf", PG),
        "H01-GF paket satir": fd("h01", "gf", PS),
        "H01-GF paket zaman": fd("h01", "gf", PZ),
        "H01-GF temiz": fd("h01", "gf", ["temiz"]),
        "KolA-GF DDIL": fd("kolA", "gf", DDIL),
        "KolA-GF karartma": fd("kolA", "gf", KAR),
        "KolA-GF paket sifir": fd("kolA", "gf", PAK),
    }
    alt_ist = {"T1.1 H01-dual DDIL", "T1.2 KolA-KolB DDIL", "T1.3 H07 dD (KolN-taban)", "T1.4 H11 D_G"}

    def W_orn(bloklar_idx, nb):
        Wm = np.zeros((NB, nb))
        for r in range(NB):
            sec = rng.choice(bloklar_idx, size=len(bloklar_idx), replace=True)
            np.add.at(Wm[r], sec, 1.0)
        return Wm
    W_tum = W_orn(list(range(24)), 24)
    W456 = W_orn(b456, 24)
    W340 = W_orn(b340, 24)
    bir = np.ones((1, 24))
    tek = np.eye(24)
    m456 = np.zeros((1, 24)); m456[0, b456] = 1
    m340 = np.zeros((1, 24)); m340[0, b340] = 1
    for ad, f in ist.items():
        nokta = float(f(bir)[0])
        X = f(W_tum)
        per = f(tek)
        O["bootstrap"][ad] = {"preds_nokta": nokta, "ga": _ga(X), "boot_ort": float(np.nanmean(X)),
                              "segment_pozitif": int(np.sum(per[~np.isnan(per)] > 1e-9)), "segment_n": int(np.sum(~np.isnan(per))),
                              "segment_delta": [float(v) for v in per]}
        if ad in alt_ist:
            O["bootstrap"][ad]["seg456"] = {"preds_nokta": float(f(m456)[0]), "ga": _ga(f(W456))}
            O["bootstrap"][ad]["seg340"] = {"preds_nokta": float(f(m340)[0]), "ga": _ga(f(W340))}
        b = O["bootstrap"][ad]
        print(f"[k5] {ad}: nokta {nokta:+.3f} GA [{b['ga'][0]:+.3f}, {b['ga'][1]:+.3f}] seg+ {b['segment_pozitif']}/{b['segment_n']}"
              + (f" | 456 {b['seg456']['preds_nokta']:+.2f} [{b['seg456']['ga'][0]:+.2f}, {b['seg456']['ga'][1]:+.2f}]" if "seg456" in b else "")
              + f" {time.time() - t0:.0f}s", flush=True)
    # GF model tablosu (preds) ve preds-özetleri
    O["gf_test"] = {}
    for mo in ("gf", "dual", "h01", "rgb", "ir"):
        o = {}
        for an, sc in (("temiz", ["temiz"]), ("ddil", DDIL), ("karartma", KAR), ("paket", PAK), ("paket_gri", PG), ("paket_satir", PS), ("paket_zaman", PZ)):
            o[an] = ms([np.mean([tam[(mo, s, c)] for c in sc]) for s in SEED])
        O["gf_test"][mo] = o
    for mo in ("kolA", "kolB"):
        O["gf_test"][mo] = {"ddil": ms([np.mean([tam[(mo, s, c)] for c in DDIL]) for s in SEED]), "temiz": ms([tam[(mo, s, "temiz")] for s in SEED])}
    O["gf_test"]["h05"] = {an: ms([np.mean([tam[("h05", s, c)] for c in sc]) for s in SEED]) for an, sc in (("paket", PAK), ("paket_gri", PG), ("paket_satir", PS))}
    del BA, tam

    # ---------------- OOD (T2)
    for dv, L in (("llvip", 50), ("flir", 25)):
        cgo = hk.coco_yukle(WS / "data" / "ood" / dv / "test" / "coco.json")
        nkos, bl = ood_bloklar(cgo, L)
        _, blk = ood_bloklar(cgo, 10 ** 9)
        O["bootstrap"][f"{dv}_blok"] = {"kosu": nkos, "n_blok": len(bl)}
        print(f"[k5] {dv}: {nkos} koşu → {len(bl)} blok", flush=True)
        BA, BK, tam = {}, {}, {}
        for mo in ("dual", "h01", "kolA", "kolB", "rgb", "ir"):
            for s in SEED:
                for c in DDIL + ["temiz"]:
                    E = hk.Eslesme(cgo, hk.preds_oku(preds_yol(R[(dv, mo)][s], c)))
                    tam[(mo, s, c)] = E.ap()[0]; BA[(mo, s, c)] = AgirlikliBlokAP(E, bl)
                    if mo in ("dual", "h01", "kolA", "kolB") and c != "temiz":
                        BK[(mo, s, c)] = AgirlikliBlokAP(E, blk)
        for s in SEED:
            for c in DDIL + ["temiz"]:
                d = gf.gf_nms(hk.preds_oku(preds_yol(R[(dv, "rgb")][s], c)), hk.preds_oku(preds_yol(R[(dv, "ir")][s], c)))
                E = hk.Eslesme(cgo, d); tam[("gf", s, c)] = E.ap()[0]; BA[("gf", s, c)] = AgirlikliBlokAP(E, bl)
        nb = len(bl)
        Wo = np.zeros((NB, nb))
        for r in range(NB):
            np.add.at(Wo[r], rng.choice(nb, size=nb, replace=True), 1.0)
        nk = len(blk)
        Wk = np.zeros((NB, nk))
        for r in range(NB):
            np.add.at(Wk[r], rng.choice(nk, size=nk, replace=True), 1.0)

        def f2(x, y, A, W):
            return np.mean([np.mean([A[(x, s, c)].ap(W) for c in DDIL], axis=0) - np.mean([A[(y, s, c)].ap(W) for c in DDIL], axis=0) for s in SEED], axis=0)
        for ad, (x, y) in ((f"T2 {dv} H01-dual DDIL", ("h01", "dual")), (f"T2 {dv} KolA-KolB DDIL", ("kolA", "kolB")),
                           (f"{dv} H01-GF DDIL", ("h01", "gf")), (f"{dv} KolA-GF DDIL", ("kolA", "gf"))):
            O["bootstrap"][ad] = {"preds_nokta": float(f2(x, y, BA, np.ones((1, nb)))[0]), "ga": _ga(f2(x, y, BA, Wo))}
            if ad.startswith("T2"):
                O["bootstrap"][ad]["ga_kosu"] = _ga(f2(x, y, BK, Wk))
            b = O["bootstrap"][ad]
            print(f"[k5] {ad}: nokta {b['preds_nokta']:+.3f} GA [{b['ga'][0]:+.3f}, {b['ga'][1]:+.3f}]"
                  + (f" koşu-GA [{b['ga_kosu'][0]:+.2f}, {b['ga_kosu'][1]:+.2f}]" if "ga_kosu" in b else "") + f" {time.time() - t0:.0f}s", flush=True)
        O["gf_test"][dv] = {mo: {"ddil": ms([np.mean([tam[(mo, s, c)] for c in DDIL]) for s in SEED]), "temiz": ms([tam[(mo, s, "temiz")] for s in SEED])}
                            for mo in ("gf", "dual", "h01", "kolA", "kolB", "rgb", "ir")}
        del BA, BK, tam

    # ---------------- Holm
    def tablo(ad_list, p_list):
        adj = holm(p_list)
        return [{"hipotez": a_, "p": p_, "p_holm": q_} for a_, p_, q_ in zip(ad_list, p_list, adj)]
    F = O["fark"]
    t1 = ["T1.1 H01-dual DDIL", "T1.2 KolA-KolB DDIL", "T1.3 H07 dD (KolN-taban)", "T1.4 H11 D_G"]
    p1 = [F["h01-dual"]["tam"]["ddil"]["p"], F["kolA-kolB"]["tam"]["ddil"]["p"], F["H07"]["dD_kart(KolN-taban)"]["p_welch"], F["H11"]["D_G"]["p"]]
    O["holm"]["T1"] = tablo(t1, p1)
    t2 = ["T2 llvip H01-dual DDIL", "T2 flir H01-dual DDIL", "T2 llvip KolA-KolB DDIL", "T2 flir KolA-KolB DDIL"]
    p2 = [F["llvip:h01-dual"]["ddil"]["p"], F["flir:h01-dual"]["ddil"]["p"], F["llvip:kolA-kolB"]["ddil"]["p"], F["flir:kolA-kolB"]["ddil"]["p"]]
    O["holm"]["T2"] = tablo(t2, p2)
    for fam in ("T1", "T2"):
        for r in O["holm"][fam]:
            b = O["bootstrap"].get(r["hipotez"])
            r["ga"] = b["ga"] if b else None
            if b and "ga_kosu" in b:   # önceden yazılı: iki GA çelişirse geniş olan
                r["ga_genis"] = [min(b["ga"][0], b["ga_kosu"][0]), max(b["ga"][1], b["ga_kosu"][1])]
            g = r.get("ga_genis", r["ga"])
            r["dogrulandi"] = bool(r["p_holm"] < 0.05 and g and (g[0] > 0 or g[1] < 0))
        print(f"[k5] Holm {fam}:", [(r['hipotez'], round(r['p_holm'], 4), r['dogrulandi']) for r in O['holm'][fam]], flush=True)


if __name__ == "__main__":
    main()
