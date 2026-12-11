# -*- coding: utf-8 -*-
"""Teşhis ("hero") figürü — paket kaybında dolgunun model içinde nereye taşındığı (BETİMLEYİCİ; karar/etiket yok; TEST'e dokunmaz).

Aynı val karesinde, aynı kayıp şerit kümesiyle (bozulma.py RNG'si, paket_kaybi_p50, bozulma_seed 0):
  (a) girdiler: sıfır (ana protokol) / gri 128 / önceki-satır (H11) / H.264 kodek Kol U (H15 önbelleği, FFmpeg gizlemesi)
  (b) taban dual s0 ve H01 s0 için aktivasyon fark haritası |A_f − A_ref| (kanal ortalaması, ref'in ortalama |A|'sına bölünmüş):
      ilk evrişim = düşen modalitenin dalındaki ilk Conv (RGB: model.model[2], IR: model.model[12]; adım 2),
      orta katman = boyun P3 C2f (model.model[30]; adım 8; füzyon sonrası, tespit başı girdisi). npz'de ek: dal P3 (6 / 16).
      ref: 0/G/S için temiz girdi; U için kodek-temiz (aynı akışın kayıpsız çözümü → yalnız kaybın etkisi, sıkıştırma ayrışır)
  (c) sağlam şeritlerdeki GT nesneler: güven ≥ 0.25, IoU ≥ 0.5, sınıf-duyarlı açgözlü eşleme (rakip_degerlendir.fp_say ile aynı,
      h11_padding.eslesme_bayrak) → bulundu / kaçırıldı; şerit ataması H11 §4a: kutu merkezi (model ölçeği) // 16 ∈ kayıp küme.

KARE SEÇİM KURALI (kodda sabit; model çıktısı KULLANILMAZ → kirazcılık yok):
  val 420, kimlik artan sırada; paket_kaybi_p50 (bozulma_seed 0) kayıp kümesi ve düşen modalite RNG'den. Uygun kare :=
  sağlam şeritte (merkez satırı kayıp şeritte olmayan) ve model ölçeğinde yüksekliği ≥ 16 piksel (bir şerit) olan ≥ 3 GT nesne.
  Hero kareleri = düşen modalitesi RGB olan İLK uygun kare + düşen modalitesi IR olan İLK uygun kare.
  Toplu (profil/duyarlılık) kümesi = her düşen modalite için ilk 20 uygun kare (40 kare; hero kareleri dahil).
Kural yalnız GT kutuları, görüntü boyutu ve bozulma RNG'sinden okunur; seçimden sonra hiçbir eşik değiştirilmez.

Alt komutlar:
  sec    → results/figures/hero/kare_secimi.json
  cikar  [--cihaz cpu] → results/figures/hero/hero_kare_<id>.npz (hero verisi) + hero_toplu.json (profil + sağlam-şerit duyarlılığı)
  ciz    → results/figures/hero/panel/*.png (yalnız raster alt görüntüler: girdi + ısı haritası), hero_<id>.tex (TikZ yerleşim; kutular,
           şerit işaretleri, etiketler VEKTÖR), hero_profil.tex + hero_profil.dat (pgfplots), hero_ana.tex (standalone sarmalayıcı,
           Overleaf derleme denetimi), hero_onizleme_<id>.png (matplotlib önizleme — yalnız göz kontrolü, makaleye girmez)
Kullanım: PYTHONUTF8=1 env/.venv/Scripts/python.exe scripts/analysis/hero_figur.py {sec|cikar|ciz|hepsi} [--cihaz cpu]
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(WS / "variants" / "h11_padding")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

VAL_DIR = WS / "data" / "m3fd" / "sahne" / "val"
CIKTI = WS / "results" / "figures" / "hero"
REPO = WS / "baselines" / "yolov11rgbt"
IMGSZ, SERIT, H_MIN, N_SAGLAM_MIN, N_TOPLU = 640, 16, 16, 3, 20
ANA = "paket_kaybi_p50"
DOLGULAR = (("sifir", "paket_kaybi_p50", "sıfır"), ("gri", "paket_kaybi_p50_gri", "gri 128"),
            ("satir", "paket_kaybi_p50_satir", "önceki satır"), ("U", "kodek_p50_U", "H.264 (Kol U)"))
MODELLER = (("dual", "dual_s0", "taban dual"), ("h01", "h01_s0", "H01 (dropout)"))
KATMAN = {"conv": {"rgb": 2, "ir": 12, "adim": 2, "ad": "ilk evrişim (düşen dal)"},
          "dalP3": {"rgb": 6, "ir": 16, "adim": 8, "ad": "dal P3 (füzyon öncesi)"},
          "P3": {"rgb": 30, "ir": 30, "adim": 8, "ad": "boyun P3 (füzyon sonrası)"}}
CIZ_KATMAN = ("conv", "P3")
MESAFE_KUTU = [(-1, 0, "kayıp şerit içi"), (1, 8, "1–8"), (9, 16, "9–16"), (17, 32, "17–32"), (33, 64, "33–64"), (65, 128, "65–128"),
               (129, 10_000, ">128")]
FP_GUVEN = 0.25


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def simdi():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def coco_yukle():
    c = json.loads((VAL_DIR / "coco.json").read_text(encoding="utf-8"))
    ann = {}
    for a in c["annotations"]:
        if not a.get("iscrowd", 0):
            ann.setdefault(a["image_id"], []).append(a)
    return sorted(c["images"], key=lambda g: g["id"]), ann


def model_olcek(h0, w0):
    r = IMGSZ / max(h0, w0)
    return (min(int(math.ceil(h0 * r)), IMGSZ), min(int(math.ceil(w0 * r)), IMGSZ)) if r != 1 else (h0, w0)


def gt_dizi(anns):
    return np.array([[a["category_id"], a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                     for a in anns], dtype=np.float64).reshape(-1, 5)


def kare_bilgi(g, anns):
    import h11_padding as H11
    h0, w0 = g["height"], g["width"]
    h1, w1 = model_olcek(h0, w0)
    _, d, kayip = H11.kayip_seritleri(h1, ANA, g["id"], 0)
    gt = gt_dizi(anns)
    olcek = h1 / h0
    serit = [int((b[2] + b[4]) / 2 * olcek // SERIT) for b in gt]
    saglam = np.array([s not in set(kayip) for s in serit], bool)
    okunur = (gt[:, 4] - gt[:, 2]) * olcek >= H_MIN if len(gt) else np.zeros(0, bool)
    return {"id": int(g["id"]), "dosya": g["file_name"], "h0": h0, "w0": w0, "h1": h1, "w1": w1, "dusen": d, "kayip": kayip,
            "n_gt": int(len(gt)), "n_saglam": int(saglam.sum()), "n_saglam_okunur": int((saglam & okunur).sum())}


# ------------------------------------------------------------------ sec
def cmd_sec(a):
    G, ann = coco_yukle()
    K = [kare_bilgi(g, ann.get(g["id"], [])) for g in G]
    uygun = [k for k in K if k["n_saglam_okunur"] >= N_SAGLAM_MIN and k["kayip"]]
    hero = {d: next(k["id"] for k in uygun if k["dusen"] == d) for d in ("rgb", "ir")}
    toplu = [k["id"] for d in ("rgb", "ir") for k in [x for x in uygun if x["dusen"] == d][:N_TOPLU]]
    O = {"olusturma": simdi(), "kural": __doc__.split("KARE SEÇİM KURALI")[1].split("Alt komutlar")[0].strip(),
         "parametre": {"senaryo": ANA, "bozulma_seed": 0, "serit": SERIT, "h_min_px": H_MIN, "n_saglam_min": N_SAGLAM_MIN,
                       "n_toplu_modalite_basi": N_TOPLU, "imgsz": IMGSZ},
         "val_n": len(K), "uygun_n": len(uygun), "uygun_dusen": {d: sum(1 for k in uygun if k["dusen"] == d) for d in ("rgb", "ir")},
         "hero": hero, "toplu": toplu, "kareler": {str(k["id"]): k for k in K if k["id"] in set(toplu)},
         "coco_sha256": sha256(VAL_DIR / "coco.json"), "bozulma_sha256": sha256(WS / "scripts" / "bozulma.py")}
    CIKTI.mkdir(parents=True, exist_ok=True)
    (CIKTI / "kare_secimi.json").write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[hero] uygun {len(uygun)}/{len(K)} kare (rgb {O['uygun_dusen']['rgb']}, ir {O['uygun_dusen']['ir']}); hero {hero}; toplu {len(toplu)}")
    return O


# ------------------------------------------------------------------ cikar
class Kanca:
    def __init__(self, model, idx):
        self.cikti, self.h = {}, []
        for i in sorted(set(idx)):
            self.h.append(model.model[i].register_forward_hook(self._f(i)))

    def _f(self, i):
        def f(_m, _x, y):
            self.cikti[i] = (y[0] if isinstance(y, (list, tuple)) else y).detach().float().cpu().numpy()[0]
        return f

    def kaldir(self):
        for h in self.h:
            h.remove()


def fark_haritasi(A, R, ust, sol, h1, w1, adim):
    """mean_c |A − R| / mean |R| (kare içi; letterbox dolgusu kırpılır) → (h1/adim, w1/adim)."""
    r0, c0 = int(round(ust / adim)), int(round(sol / adim))
    r1, c1 = r0 + int(math.ceil(h1 / adim)), c0 + int(math.ceil(w1 / adim))
    A, R = A[:, r0:r1, c0:c1], R[:, r0:r1, c0:c1]
    return (np.abs(A - R).mean(0) / (np.abs(R).mean() + 1e-12)).astype(np.float32)


def satir_mesafe(h1, kayip):
    """model ölçeğindeki her satır için en yakın kayıp satıra mesafe (px); kayıp satırda −1."""
    m = np.zeros(h1, bool)
    for s in kayip:
        m[s * SERIT:min(h1, (s + 1) * SERIT)] = True
    idx = np.where(m)[0]
    y = np.arange(h1)
    d = np.min(np.abs(y[:, None] - idx[None, :]), axis=1) if len(idx) else np.full(h1, 10_000)
    d[m] = -1
    return d


def profil(harita, adim, mesafe):
    """harita satırlarını (satır merkezi y = (i + 0.5)·adim) mesafe kutularına toplar → {kutu: ort}."""
    ys = np.clip(((np.arange(harita.shape[0]) + 0.5) * adim).astype(int), 0, len(mesafe) - 1)
    dm = mesafe[ys]
    satir = harita.mean(1)
    o = {}
    for lo, hi, ad in MESAFE_KUTU:
        sec = (dm == -1) if lo == -1 else ((dm >= lo) & (dm <= hi))
        o[ad] = float(satir[sec].mean()) if sec.any() else None
    o["_saglam_pay"] = float(satir[dm >= 0].sum() / max(satir.sum(), 1e-12))
    return o


def cmd_cikar(a):
    import torch
    import bozulma as BZ
    import h11_padding as H11
    import h15_codec as K15
    import rakip_degerlendir as RD
    from modeller import MODELLER as MK
    torch.set_num_threads(a.thread)
    S = json.loads((CIKTI / "kare_secimi.json").read_text(encoding="utf-8"))
    G, ann = coco_yukle()
    gmap = {g["id"]: g for g in G}
    kayit = json.loads(H11.AGIRLIK_KAYIT.read_text(encoding="utf-8"))
    KQ = K15.KodekKaynak("yolo")
    t0 = time.time()
    U, ag = {}, {}
    for mk, anahtar, _ in MODELLER:
        run = MK[anahtar]["run"]
        yol, _ = H11.agirlik_bul(run)
        s = sha256(yol)
        assert kayit[run]["sha256"] == s, f"{anahtar}: sha256 kayıtla uyuşmuyor — DUR"
        ag[mk] = {"run": run, "agirlik": str(yol.relative_to(WS)).replace("\\", "/"), "sha256": s}
        U[mk] = RD.uyarlayici_kur("yolov8_dual", str(REPO), str(yol), a.cihaz)
    hero_ids = set(S["hero"].values())
    toplu = {mk: {L: {f: [] for f, _, _ in DOLGULAR} for L in KATMAN} for mk, _, _ in MODELLER}
    duy = {mk: {f: {"gt_saglam": 0, "bulundu": 0, "temizde_bulundu": 0, "temizde_bulunup_kaybedilen": 0} for f in ("temiz", "kT") + tuple(x[0] for x in DOLGULAR)}
           for mk, _, _ in MODELLER}
    kare_ozet = {}
    for n_, gid in enumerate(S["toplu"]):
        g = gmap[gid]
        kb = S["kareler"][str(gid)]
        d, kayip, h1, w1 = kb["dusen"], kb["kayip"], kb["h1"], kb["w1"]
        import cv2
        rgb0 = cv2.imread(str(VAL_DIR / "images_rgb" / g["file_name"]), cv2.IMREAD_COLOR)
        ir0 = cv2.imread(str(VAL_DIR / "images_ir" / g["file_name"]), cv2.IMREAD_GRAYSCALE)
        rgb1, ir1 = RgbtBoyut(rgb0, ir0)
        assert rgb1.shape[:2] == (h1, w1)
        girdi = {"temiz": (rgb1, ir1)}
        girdi["kT"] = KQ.goruntu(rgb1, ir1, "kodek_temiz", gid)[:2]
        for f, sen, _ in DOLGULAR:
            r2, i2, b = (KQ.goruntu(rgb1, ir1, sen, gid) if sen.startswith("kodek") else BZ.boz(rgb1, ir1, sen, gid, 0))
            assert b["dusen_modalite"] == d, (gid, sen, b)
            girdi[f] = (r2, i2)
        h0, w0 = g["height"], g["width"]
        sekil = RD.val_sekli(h0, w0, IMGSZ, 32)
        ust, sol = int(round((sekil[0] - h1) / 2 - 0.1)), int(round((sekil[1] - w1) / 2 - 0.1))
        dh, dw = (sekil[0] - h1) / 2, (sekil[1] - w1) / 2
        gt = gt_dizi(ann.get(gid, []))
        olcek = h1 / h0
        saglam = np.array([int((b[2] + b[4]) / 2 * olcek // SERIT) not in set(kayip) for b in gt], bool)
        mesafe = satir_mesafe(h1, kayip)
        kare = {"id": gid, "dusen": d, "kayip": kayip, "h1": h1, "w1": w1, "gt_model": (gt[:, 1:] * olcek).tolist(),
                "gt_sinif": gt[:, 0].astype(int).tolist(), "gt_saglam": saglam.tolist(), "model": {}}
        for mk, _, _ in MODELLER:
            idx = [KATMAN[L][d] for L in KATMAN]
            kc = Kanca(U[mk].model, idx)
            akt, det = {}, {}
            for f, (r2, i2) in girdi.items():
                x, _ = U[mk].girdi(r2, i2, sekil)
                dd = U[mk].ileri(x)
                akt[f] = {L: kc.cikti[KATMAN[L][d]].copy() for L in KATMAN}
                dd = dd.detach().cpu().numpy().astype(np.float64) if len(dd) else np.zeros((0, 6))
                dm = dd.copy()
                if len(dm):
                    dm[:, [0, 2]] -= dw
                    dm[:, [1, 3]] -= dh
                do = dm.copy()
                if len(do):
                    do[:, [0, 2]] = (do[:, [0, 2]] * (w0 / w1)).clip(0, w0)
                    do[:, [1, 3]] = (do[:, [1, 3]] * (h0 / h1)).clip(0, h0)
                gt_ok, d_sec, d_tp = H11.eslesme_bayrak(do, gt)
                det[f] = {"gt_ok": gt_ok, "kutu_model": dm[dm[:, 4] >= FP_GUVEN] if len(dm) else np.zeros((0, 6)),
                          "tp": d_tp}
            kc.kaldir()
            km = {"det": {}, "harita": {}, "profil": {}}
            for f in ("temiz", "kT") + tuple(x[0] for x in DOLGULAR):
                ok = det[f]["gt_ok"]
                ref_ok = det["kT" if f == "U" else "temiz"]["gt_ok"]
                D = duy[mk][f]
                D["gt_saglam"] += int(saglam.sum())
                D["bulundu"] += int((ok & saglam).sum())
                D["temizde_bulundu"] += int((ref_ok & saglam).sum())
                D["temizde_bulunup_kaybedilen"] += int((ref_ok & ~ok & saglam).sum())
                km["det"][f] = {"gt_ok": ok.tolist(), "kutu": det[f]["kutu_model"].round(2).tolist()}
            for f, _, _ in DOLGULAR:
                ref = "kT" if f == "U" else "temiz"
                for L in KATMAN:
                    hm = fark_haritasi(akt[f][L], akt[ref][L], ust, sol, h1, w1, KATMAN[L]["adim"])
                    p = profil(hm, KATMAN[L]["adim"], mesafe)
                    toplu[mk][L][f].append(p)
                    km["profil"][f"{L}/{f}"] = p
                    if gid in hero_ids:
                        km["harita"][f"{L}/{f}"] = hm
            kare["model"][mk] = km
        if gid in hero_ids:
            npz = {"girdi_" + f: (v[0] if d == "rgb" else v[1]) for f, v in girdi.items()}
            npz["oteki_temiz"] = ir1 if d == "rgb" else rgb1
            npz["rgb_temiz"] = rgb1
            for mk in kare["model"]:
                for k, v in kare["model"][mk]["harita"].items():
                    npz[f"harita__{mk}__{k.replace('/', '__')}"] = v.astype(np.float16)
            np.savez_compressed(CIKTI / f"hero_kare_{gid}.npz", **npz)
            meta = {k: v for k, v in kare.items() if k != "model"}
            meta["model"] = {mk: {"det": v["det"], "profil": v["profil"]} for mk, v in kare["model"].items()}
            (CIKTI / f"hero_kare_{gid}.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        kare_ozet[gid] = {mk: {f: int((np.array(kare["model"][mk]["det"][f]["gt_ok"]) & saglam).sum()) for f in kare["model"][mk]["det"]}
                          for mk in kare["model"]}
        print(f"[hero] {n_ + 1}/{len(S['toplu'])} kare {gid} ({d}) · {time.time() - t0:.0f}s", flush=True)

    def ozetle(L):
        o = {}
        for mk in toplu:
            o[mk] = {}
            for f in toplu[mk][L]:
                P = toplu[mk][L][f]
                o[mk][f] = {ad: (float(np.mean([p[ad] for p in P if p[ad] is not None])) if any(p[ad] is not None for p in P) else None)
                            for _, _, ad in MESAFE_KUTU}
                o[mk][f]["_saglam_pay"] = float(np.mean([p["_saglam_pay"] for p in P]))
                o[mk][f]["_n_kare"] = len(P)
        return o
    O = {"olusturma": simdi(), "betimleyici": "karar/etiket yok; ön-kayıtsız teşhis figürü", "cihaz": a.cihaz,
         "torch_thread": a.thread, "sure_sn": round(time.time() - t0, 1), "agirlik": ag, "kare_secimi_sha256": sha256(CIKTI / "kare_secimi.json"),
         "kodek_onbellek_manifest_sha256": sha256(WS / "data" / "kodek_onbellek" / "yolo" / "manifest.json"),
         "katman": KATMAN, "mesafe_kutulari_px": [x[2] for x in MESAFE_KUTU],
         "olcu": "mean_c |A_f − A_ref| / mean |A_ref| (kare içi, letterbox kırpılmış); ref: temiz (0/G/S), kodek-temiz (U); profil: satır "
                 "ortalaması, satır merkezinin en yakın kayıp satıra mesafesine (model ölçeği, px) göre kutulanır; kare başına kutu ortalaması, "
                 "sonra kareler üzerinden ortalama",
         "profil": {L: ozetle(L) for L in KATMAN},
         "saglam_serit_duyarlilik": {mk: {f: {**v, "duyarlilik": v["bulundu"] / max(v["gt_saglam"], 1),
                                              "kayip_orani": v["temizde_bulunup_kaybedilen"] / max(v["temizde_bulundu"], 1)}
                                          for f, v in duy[mk].items()} for mk in duy},
         "duyarlilik_tanim": "sağlam şerit GT (merkez satırı kayıp şeritte değil), güven ≥ 0.25, IoU ≥ 0.5; kayıp_orani = ref'te (temiz; U için "
                             "kodek-temiz) bulunup dolgulu girdide kaçırılan / ref'te bulunan",
         "kare_basi_saglam_bulunan": {str(k): v for k, v in kare_ozet.items()}, "n_kare": len(S["toplu"]), "hero": S["hero"]}
    (CIKTI / "hero_toplu.json").write_text(json.dumps(O, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[hero] yazıldı hero_toplu.json · {O['sure_sn']} s")


def RgbtBoyut(rgb, ir):
    import rakip_degerlendir as RD
    return RD.RgbtUyarlayici.boyutla(None, rgb, ir, IMGSZ)


# ------------------------------------------------------------------ ciz
RENK = {"bulundu": "0.0,0.447,0.698", "kacti": "0.835,0.369,0.0", "kayip_gt": "0.6,0.6,0.6"}   # Okabe–Ito mavi / turuncu, gri


def _png(yol, x):
    import cv2
    yol.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(yol), x), yol


def isi_png(hm, vmax, h1, w1):
    import cv2
    from matplotlib import colormaps
    z = np.clip(hm.astype(np.float32) / vmax, 0, 1)
    rgb = (colormaps["viridis"](z)[..., :3] * 255).astype(np.uint8)
    rgb = cv2.resize(rgb, (w1, h1), interpolation=cv2.INTER_NEAREST)
    return rgb[..., ::-1]


def cmd_ciz(a):
    S = json.loads((CIKTI / "kare_secimi.json").read_text(encoding="utf-8"))
    T = json.loads((CIKTI / "hero_toplu.json").read_text(encoding="utf-8"))
    pd = CIKTI / "panel"
    W = a.panel_cm
    texler = []
    for d, gid in S["hero"].items():
        Z = np.load(CIKTI / f"hero_kare_{gid}.npz")
        M = json.loads((CIKTI / f"hero_kare_{gid}.json").read_text(encoding="utf-8"))
        h1, w1 = M["h1"], M["w1"]
        H = W * h1 / w1
        vmax = {}
        for L in CIZ_KATMAN:     # aynı katmanda bütün dolgu × model haritaları için ORTAK ölçek (99. yüzdelik)
            v = np.concatenate([Z[f"harita__{mk}__{L}__{f}"].astype(np.float32).ravel() for mk, _, _ in MODELLER for f, _, _ in DOLGULAR])
            vmax[L] = float(np.percentile(v, 99))
        for f, _, _ in DOLGULAR:
            x = Z[f"girdi_{f}"]
            _png(pd / f"k{gid}_girdi_{f}.png", x)
            for mk, _, _ in MODELLER:
                for L in CIZ_KATMAN:
                    _png(pd / f"k{gid}_isi_{mk}_{L}_{f}.png", isi_png(Z[f"harita__{mk}__{L}__{f}"], vmax[L], h1, w1))
        _png(pd / f"k{gid}_girdi_temiz.png", Z["girdi_temiz"])
        _png(pd / f"k{gid}_rgb_temiz.png", Z["rgb_temiz"])
        sut = [("girdi", None, None, f"girdi ({'RGB' if d == 'rgb' else 'IR'})")] + \
              [("isi", mk, L, f"{mad}\\\\{('ilk evrişim' if L == 'conv' else 'boyun P3')}") for L in CIZ_KATMAN for mk, _, mad in MODELLER] + \
              [("det", mk, None, f"{mad}\\\\sağlam şerit tespiti") for mk, _, mad in MODELLER]
        gx, gy = 0.08, 0.10
        L_ = ["%% Otomatik üretildi: scripts/analysis/hero_figur.py ciz — ELLE DÜZENLEMEYİN (veri: hero_kare_%d.json/.npz)" % gid,
              "% Gerekli: \\usepackage{tikz,graphicx} ; panel yolu \\heropanel{} makrosuyla (vars. panel/)",
              "\\providecommand{\\heropanel}{panel/}",
              "\\begin{tikzpicture}[x=1cm,y=1cm]"]
        for j, (tur, mk, L, bas) in enumerate(sut):
            L_.append(f"\\node[align=center,font=\\scriptsize,anchor=south] at ({j * (W + gx) + W / 2:.3f},{0.05:.3f}) {{{bas}}};")
        for i, (f, _, fad) in enumerate(DOLGULAR):
            y0 = -(i + 1) * (H + gy)
            L_.append(f"\\node[rotate=90,font=\\scriptsize,anchor=south] at ({-0.05:.3f},{y0 + H / 2:.3f}) {{{fad}}};")
            for j, (tur, mk, L, _) in enumerate(sut):
                x0 = j * (W + gx)
                ad = {"girdi": f"k{gid}_girdi_{f}", "isi": f"k{gid}_isi_{mk}_{L}_{f}", "det": f"k{gid}_girdi_{f}"}[tur]
                op = ",opacity=0.55" if tur == "det" else ""
                L_.append(f"\\node[anchor=south west,inner sep=0{op}] at ({x0:.3f},{y0:.3f}) "
                          f"{{\\includegraphics[width={W:.3f}cm,height={H:.3f}cm]{{\\heropanel {ad}.png}}}};")
                if tur in ("girdi", "isi"):     # kayıp şerit işaretleri (sol kenar dışında ince çubuk; vektör)
                    for s in M["kayip"]:
                        ya = y0 + H * (1 - min(h1, (s + 1) * SERIT) / h1)
                        yb = y0 + H * (1 - s * SERIT / h1)
                        L_.append(f"\\fill[black] ({x0 - 0.045:.3f},{ya:.4f}) rectangle ({x0 - 0.01:.3f},{yb:.4f});")
                if tur == "det":
                    ok = M["model"][mk]["det"][f]["gt_ok"]
                    for k, (b, sg) in enumerate(zip(M["gt_model"], M["gt_saglam"])):
                        renk = RENK["kayip_gt"] if not sg else (RENK["bulundu"] if ok[k] else RENK["kacti"])
                        stil = "densely dotted,line width=0.25pt" if not sg else ("line width=0.5pt" if ok[k] else "line width=0.7pt,dashed")
                        xa, xb = x0 + W * b[0] / w1, x0 + W * b[2] / w1
                        ya, yb = y0 + H * (1 - b[3] / h1), y0 + H * (1 - b[1] / h1)
                        L_.append(f"\\draw[{stil},color={{rgb,1:red,{renk.split(',')[0]};green,{renk.split(',')[1]};blue,{renk.split(',')[2]}}}] "
                                  f"({xa:.3f},{ya:.3f}) rectangle ({xb:.3f},{yb:.3f});")
                    n_s = sum(M["gt_saglam"])
                    n_b = sum(1 for k, sg in enumerate(M["gt_saglam"]) if sg and ok[k])
                    L_.append(f"\\node[anchor=south east,font=\\tiny,fill=white,fill opacity=0.8,text opacity=1,inner sep=1pt] "
                              f"at ({x0 + W:.3f},{y0:.3f}) {{{n_b}/{n_s}}};")
        L_.append(f"% ısı ölçeği: viridis, 0 → vmax; vmax ilk evrişim {vmax['conv']:.4f}, boyun P3 {vmax['P3']:.4f} (bu karedeki 16 haritanın 99. yüzdeliği)")
        L_.append("\\end{tikzpicture}")
        (CIKTI / f"hero_{gid}.tex").write_text("\n".join(L_) + "\n", encoding="utf-8")
        texler.append((d, gid, vmax))
        onizleme(gid, M, Z, vmax, sut, CIKTI / f"hero_onizleme_{gid}.png")
    # ---- profil (pgfplots; toplu küme)
    P = T["profil"]
    kut = [x[2] for x in MESAFE_KUTU]
    satirlar = ["kutu_no kutu " + " ".join(f"{mk}_{L}_{f}" for L in ("conv", "P3") for mk, _, _ in MODELLER for f, _, _ in DOLGULAR)]
    for i, k in enumerate(kut):
        v = [P[L][mk][f][k] for L in ("conv", "P3") for mk, _, _ in MODELLER for f, _, _ in DOLGULAR]
        satirlar.append(f"{i} {{{k}}} " + " ".join("nan" if x is None else f"{x:.6g}" for x in v))
    (CIKTI / "hero_profil.dat").write_text("\n".join(satirlar) + "\n", encoding="utf-8")
    renk = {"sifir": "black", "gri": "gray", "satir": "orange!80!black", "U": "blue!70!black"}
    G_ = ["%% Otomatik üretildi: hero_figur.py ciz — veri hero_profil.dat (hero_toplu.json, n = %d kare)" % T["n_kare"],
          "% Gerekli: \\usepackage{pgfplots} \\usepgfplotslibrary{groupplots} \\pgfplotsset{compat=1.17}",
          "\\providecommand{\\herodat}{hero_profil.dat}",
          "\\begin{tikzpicture}",
          "\\begin{groupplot}[group style={group size=2 by 1,horizontal sep=1.6cm},width=6.2cm,height=4.4cm,ymode=log,",
          " xtick={0,...,%d},xticklabels={%s},xticklabel style={font=\\tiny,rotate=35,anchor=east}," % (len(kut) - 1, ",".join("{" + k + "}" for k in kut)),
          " xlabel={en yakın kayıp satıra uzaklık (px)},ylabel={göreli $|\\Delta A|$},label style={font=\\scriptsize},tick label style={font=\\tiny},",
          " legend style={font=\\tiny,cells={anchor=west}},legend columns=2]"]
    for L, bas in (("conv", "ilk evrişim (düşen dal)"), ("P3", "boyun P3 (füzyon sonrası)")):
        G_.append(f"\\nextgroupplot[title={{{bas}}},title style={{font=\\scriptsize}}" + (",legend to name=heroleg" if L == "conv" else "") + "]")
        for mk, _, mad in MODELLER:
            for f, _, fad in DOLGULAR:
                st_ = "solid" if mk == "dual" else "dashed"
                G_.append(f"\\addplot[{renk[f]},{st_},mark=*,mark size=0.8pt,unbounded coords=jump] table[x=kutu_no,y={mk}_{L}_{f}] {{\\herodat}};")
                if L == "conv":
                    G_.append(f"\\addlegendentry{{{mad}, {fad}}}")
    G_ += ["\\end{groupplot}", "\\end{tikzpicture}", "% gösterge: \\ref{heroleg}"]
    (CIKTI / "hero_profil.tex").write_text("\n".join(G_) + "\n", encoding="utf-8")
    ana = ["\\documentclass[border=4pt]{standalone}", "\\usepackage[utf8]{inputenc}", "\\usepackage[T1]{fontenc}",
           "\\usepackage{tikz,graphicx,pgfplots}", "\\usepgfplotslibrary{groupplots}", "\\pgfplotsset{compat=1.17}",
           "\\begin{document}", "\\begin{tabular}{c}"]
    for d, gid, _ in texler:
        ana.append(f"\\input{{hero_{gid}.tex}}\\\\[4pt]")
    ana += ["\\input{hero_profil.tex}\\\\", "\\ref{heroleg}", "\\end{tabular}", "\\end{document}"]
    (CIKTI / "hero_ana.tex").write_text("\n".join(ana) + "\n", encoding="utf-8")
    print(f"[hero] çizildi: {', '.join(f'hero_{g}.tex' for _, g, _ in texler)}, hero_profil.tex/.dat, hero_ana.tex, panel/ ({len(list(pd.glob('*.png')))} PNG)")


def onizleme(gid, M, Z, vmax, sut, yol):
    """Yalnız göz kontrolü (LaTeX'siz): TikZ yerleşimin matplotlib eşleniği."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    h1, w1 = M["h1"], M["w1"]
    fig, ax = plt.subplots(len(DOLGULAR), len(sut), figsize=(2.0 * len(sut), 1.6 * len(DOLGULAR)))
    for i, (f, _, fad) in enumerate(DOLGULAR):
        for j, (tur, mk, L, bas) in enumerate(sut):
            A = ax[i, j]
            A.set_xticks([]); A.set_yticks([])
            if i == 0:
                A.set_title(bas.replace("\\\\", "\n"), fontsize=6)
            if j == 0:
                A.set_ylabel(fad, fontsize=7)
            g = Z[f"girdi_{f}"]
            if tur == "isi":
                A.imshow(Z[f"harita__{mk}__{L}__{f}"].astype(np.float32), cmap="viridis", vmin=0, vmax=vmax[L],
                         extent=(0, w1, h1, 0), interpolation="nearest")
            else:
                A.imshow(g[..., ::-1] if g.ndim == 3 else g, cmap=None if g.ndim == 3 else "gray", alpha=0.55 if tur == "det" else 1)
            if tur == "det":
                ok = M["model"][mk]["det"][f]["gt_ok"]
                for k, (b, sg) in enumerate(zip(M["gt_model"], M["gt_saglam"])):
                    c = "0.6" if not sg else ("#0072B2" if ok[k] else "#D55E00")
                    A.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=c, lw=0.6 if sg else 0.3,
                                          ls="-" if (not sg or ok[k]) else "--"))
            else:
                for s in M["kayip"]:
                    A.add_patch(Rectangle((-8, s * SERIT), 6, SERIT, color="k", clip_on=False))
            A.set_xlim(-10, w1); A.set_ylim(h1, 0)
    fig.tight_layout(pad=0.2)
    fig.savefig(yol, dpi=110)
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("komut", choices=("sec", "cikar", "ciz", "hepsi"))
    ap.add_argument("--cihaz", default="cpu")
    ap.add_argument("--thread", type=int, default=4)
    ap.add_argument("--panel-cm", type=float, default=2.35)
    a = ap.parse_args()
    if a.komut in ("sec", "hepsi"):
        cmd_sec(a)
    if a.komut in ("cikar", "hepsi"):
        cmd_cikar(a)
    if a.komut in ("ciz", "hepsi"):
        cmd_ciz(a)


if __name__ == "__main__":
    main()
