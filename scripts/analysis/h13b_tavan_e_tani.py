# -*- coding: utf-8 -*-
"""H13b tavan (e) bağımsız teşhisi (tahlilci; karar dışı). h13b_kp_control.py / h13_kahin_dolgu.py KULLANILMAZ
(yalnız veri/bozulma/uyarlayıcı yolu: rakip_degerlendir + bozulma). Kanca: torch forward_pre_hook (kendi uygulamamız).

  A  metrics.json tablosu: kol × senaryo × seed → n_tespit oranı (noop'a göre), mAP50, rgb/ir_düştü mAP50, duy_saglam
  B  preds: noop'un ≥0.25 güvenli tespitlerinden kaçı kolda aynı sınıf IoU≥0.5 eşiyle (≥0.01) duruyor; eşlerin güven oranı
  C1 yeniden üretim: val'den 10 kare, p50 (sıfır, gri), bağımsız kanca → Kpikisi/Kpters s0 preds ile karşılaştırma (CPU↔GPU)
  C2 doz-yanıt: train'den 30 kare (val/test kesişimi yok), temiz + p50; hedef ∈ {ikisi, rgb, ir, düşen, kalan},
     c ∈ {1, .85, .7, .5}; ölçü: NMS sonrası tespit (conf≥0.001), ≥0.25 sayısı, kare başı maks güven; Concat girdi normu oranı
Çıktı: results/analysis/h13b_tavan_e_tani.json. Kullanım: python scripts/analysis/h13b_tavan_e_tani.py [--atla-c]
"""
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

R = {"noop": {0: "20261209-004950_h13_h01_noop_s0", 1: "20261209-012315_h13_h01_noop_s1", 2: "20261209-012731_h13_h01_noop_s2"},
     "Kp": {0: "20261209-010425_h13_h01_Kp_s0", 1: "20261209-014228_h13_h01_Kp_s1", 2: "20261209-014639_h13_h01_Kp_s2"},
     "Kpters": {0: "20261209-035431_h13b_h01_Kpters_s0", 1: "20261209-040122_h13b_h01_Kpters_s1", 2: "20261209-040751_h13b_h01_Kpters_s2"},
     "Kpikisi": {0: "20261209-035745_h13b_h01_Kpikisi_s0", 1: "20261209-040443_h13b_h01_Kpikisi_s1", 2: "20261209-041108_h13b_h01_Kpikisi_s2"}}
AGIRLIK = {0: "20261207-044840_yolov8_dual_md_s0"}
SEN = ["paket_kaybi_p30", "paket_kaybi_p50", "paket_kaybi_p30_gri", "paket_kaybi_p50_gri", "paket_kaybi_p30_satir", "paket_kaybi_p50_satir"]
KATMAN = (21, 22, 23)


def m(run):
    return json.loads((WS / "runs" / run / "metrics.json").read_text(encoding="utf-8"))


def preds(run, s):
    with gzip.open(WS / "runs" / run / "degerlendirme" / f"preds_{s}.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)["tespitler"]


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(a[0], b[:, 0]), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(a[1], b[:, 1]), 0, None)
    k = iw * ih
    return k / np.maximum(a[2] * a[3] + b[:, 2] * b[:, 3] - k, 1e-9)


def grupla(T):
    g = {}
    for t in T:
        g.setdefault((t[0], t[1]), []).append(t[2:])
    return {k: np.array(v, dtype=float) for k, v in g.items()}


def bolum_A():
    out = {}
    for kol in R:
        for sd in (0, 1, 2):
            M, N = m(R[kol][sd]), m(R["noop"][sd])
            for s in SEN:
                out[f"{kol}|s{sd}|{s}"] = {
                    "n_tespit": M[f"h13_n_tespit__{s}"], "oran": M[f"h13_n_tespit__{s}"] / N[f"h13_n_tespit__{s}"],
                    "map50": M[f"val_map50__{s}"], "map50_rgb_dustu": M.get(f"val_map50__{s}__rgb_dustu"),
                    "map50_ir_dustu": M.get(f"val_map50__{s}__ir_dustu"),
                    "duy_saglam": M.get(f"h13_duy_saglam__{s}"), "duy_kayip": M.get(f"h13_duy_kayip__{s}"),
                    "fppi": M.get(f"val_fppi__{s}")}
    return out


def bolum_B():
    out = {}
    for sd in (0, 1, 2):
        for s in ("paket_kaybi_p30", "paket_kaybi_p50", "paket_kaybi_p30_gri", "paket_kaybi_p50_gri"):
            N = grupla(preds(R["noop"][sd], s))
            for kol in ("Kp", "Kpters", "Kpikisi"):
                K = grupla(preds(R[kol][sd], s))
                n_ref = n_es = 0
                oranlar = []
                for key, a in N.items():
                    a = a[a[:, 0] >= 0.25]
                    if not len(a):
                        continue
                    b = K.get(key)
                    for r in a:
                        n_ref += 1
                        if b is None or not len(b):
                            continue
                        io = iou(r[1:], b[:, 1:])
                        j = np.where(io >= 0.5)[0]
                        if len(j):
                            n_es += 1
                            oranlar.append(b[j, 0].max() / r[0])
                tum_n = np.concatenate([v[:, 0] for v in N.values()])
                tum_k = np.concatenate([v[:, 0] for v in K.values()]) if K else np.zeros(0)
                out[f"{kol}|s{sd}|{s}"] = {"noop_ge025": n_ref, "eslesen_oran": n_es / max(n_ref, 1),
                                           "es_guven_orani_medyan": float(np.median(oranlar)) if oranlar else None,
                                           "n_ge025_kol_noop_orani": float((tum_k >= 0.25).sum() / max((tum_n >= 0.25).sum(), 1)),
                                           "n_ge001_kol_noop_orani": float(len(tum_k) / max(len(tum_n), 1))}
    return out


class Kanca:
    def __init__(self):
        self.c, self.hedef, self.dusen, self.norm = 1.0, "yok", None, []

    def __call__(self, mod, inp):
        x = inp[0]
        f_rgb, f_ir = x[0], x[1]
        if self.hedef == "yok" or self.c == 1.0:
            return None
        hed = {"ikisi": ("rgb", "ir"), "rgb": ("rgb",), "ir": ("ir",),
               "dusen": (self.dusen,), "kalan": ({"rgb": "ir", "ir": "rgb"}.get(self.dusen),)}[self.hedef]
        assert None not in hed, (self.hedef, self.dusen)
        g_rgb = f_rgb * self.c if "rgb" in hed else f_rgb
        g_ir = f_ir * self.c if "ir" in hed else f_ir
        self.norm.append(float((g_rgb.norm() ** 2 + g_ir.norm() ** 2).sqrt() / (f_rgb.norm() ** 2 + f_ir.norm() ** 2).sqrt()))
        return ([g_rgb, g_ir],)


def bolum_C():
    import cv2
    import torch
    import rakip_degerlendir as RD
    from bozulma import boz
    import h09_gate_intervention as H9          # yalnız kimlik/örnek yardımcıları (değiştirilmez)
    torch.set_grad_enabled(False)
    U = RD.uyarlayici_kur("yolov8_dual", str(WS / "baselines" / "yolov11rgbt"),
                          str(WS / "runs" / AGIRLIK[0] / "egitim" / "weights" / "best.pt"), "cpu")
    for i in KATMAN:
        assert type(U.model.model[i]).__name__ == "Concat" and list(U.model.model[i].f) in ([6, 16], [8, 18], [10, 20])
    K = Kanca()
    hs = [U.model.model[i].register_forward_pre_hook(K) for i in KATMAN]

    def calis(bolum, g, s):
        rgb0 = cv2.imread(str(bolum / "images_rgb" / g["file_name"]), cv2.IMREAD_COLOR)
        ir0 = cv2.imread(str(bolum / "images_ir" / g["file_name"]), cv2.IMREAD_GRAYSCALE)
        h0, w0 = rgb0.shape[:2]
        rgb1, ir1 = U.boyutla(rgb0, ir0, 640)
        r2, i2, bilgi = boz(rgb1, ir1, s, g["id"], 0)
        K.dusen = bilgi.get("dusen_modalite")
        h1, w1 = r2.shape[:2]
        sekil = RD.val_sekli(h0, w0, 640, U.stride)
        x, _ = U.girdi(r2, i2, sekil)
        det = U.ileri(x).cpu().numpy().astype(np.float64)
        dw, dh = (sekil[1] - w1) / 2, (sekil[0] - h1) / 2
        if len(det):
            det[:, [0, 2]] = ((det[:, [0, 2]] - dw) * (w0 / w1)).clip(0, w0)
            det[:, [1, 3]] = ((det[:, [1, 3]] - dh) * (h0 / h1)).clip(0, h0)
        return det

    out = {"C1": {}, "C2": {}}
    # C1 yeniden üretim
    vbol = H9.VAL_DIR
    _, _, vims = H9.kimlikler(vbol)
    vims = sorted(vims, key=lambda g: int(g["id"]))[::42][:10]
    for kol, hedef in (("Kpikisi", "ikisi"), ("Kpters", "kalan")):
        for s in ("paket_kaybi_p50", "paket_kaybi_p50_gri"):
            P = grupla(preds(R[kol][0], s))
            fark, n_bizim, n_kayit, es_yok = [], 0, 0, 0
            for g in vims:
                K.c, K.hedef = 0.5, hedef
                det = calis(vbol, g, s)
                det = det[det[:, 4] >= 0.01]
                n_bizim += len(det)
                kay = {c: v for (iid, c), v in P.items() if iid == int(g["id"])}
                n_kayit += sum(len(v) for v in kay.values())
                for d in det:
                    b = kay.get(int(d[5]))
                    kutu = np.array([d[0], d[1], d[2] - d[0], d[3] - d[1]])
                    if b is None:
                        es_yok += 1; continue
                    io = iou(kutu, b[:, 1:])
                    j = int(np.argmax(io))
                    if io[j] < 0.9:
                        es_yok += 1; continue
                    fark.append(abs(b[j, 0] - d[4]))
            out["C1"][f"{kol}|{s}"] = {"n_kare": len(vims), "n_bizim_ge001": n_bizim, "n_kayit_ge001": n_kayit,
                                       "es_yok": es_yok, "guven_fark_maks": float(max(fark)) if fark else None,
                                       "guven_fark_medyan": float(np.median(fark)) if fark else None}
    # C2 doz-yanıt (train)
    tims, kes = H9.egitim_ornegi(30, 2026)
    out["C2_kesisim"] = kes
    for s, hedefler in (("temiz", ("ikisi", "rgb", "ir")), ("paket_kaybi_p50", ("ikisi", "rgb", "ir", "dusen", "kalan"))):
        K.c, K.hedef = 1.0, "yok"
        ref = [calis(H9.TRAIN_DIR, g, s) for g in tims]
        nref = sum(len(d) for d in ref); n25ref = sum(int((d[:, 4] >= 0.25).sum()) for d in ref)
        mxref = float(np.mean([d[:, 4].max() if len(d) else 0 for d in ref]))
        out["C2"][f"{s}|ref"] = {"n": nref, "n_ge025": n25ref, "maks_guven_ort": mxref}
        for h in hedefler:
            for c in (0.85, 0.7, 0.5):
                K.c, K.hedef, K.norm = c, h, []
                D = [calis(H9.TRAIN_DIR, g, s) for g in tims]
                n = sum(len(d) for d in D); n25 = sum(int((d[:, 4] >= 0.25).sum()) for d in D)
                mx = float(np.mean([d[:, 4].max() if len(d) else 0 for d in D]))
                out["C2"][f"{s}|{h}|{c}"] = {"n_oran": n / max(nref, 1), "n_ge025_oran": n25 / max(n25ref, 1),
                                             "maks_guven_ort": mx, "norm_orani_ort": float(np.mean(K.norm))}
    for h_ in hs:
        h_.remove()
    return out


def main():
    t0 = time.time()
    J = {"aciklama": __doc__.strip().splitlines()[0], "A": bolum_A(), "B": bolum_B()}
    if "--atla-c" not in sys.argv:
        J.update(bolum_C())
    J["sure_sn"] = round(time.time() - t0, 1)
    p = WS / "results" / "analysis" / "h13b_tavan_e_tani.json"
    p.write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")
    print(p)


if __name__ == "__main__":
    main()
