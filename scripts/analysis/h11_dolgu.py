# -*- coding: utf-8 -*-
"""H11 — paket kaybında DOLGU DUYARLILIĞI (kart: hypotheses/H11.md). Yeniden eğitim YOK; ağırlıklar sabit.

Ortak değerlendirici (`scripts/rakip_degerlendir.py`) aynı süreçte, H09 deseniyle modül düzeyi yamalarla (boz / val_sekli /
fp_say / coco_degerlendir; yalnız GÖZLEM, girdi ve çıktı değişmez) koşar → boru hattı, metrikler ve preds dosyaları bir
eğitim koşumunun değerlendirmesiyle aynı. H02/H06 best.pt'leri `--ek-modul` (pickle sınıf yolu) içe aktarılarak yüklenir
(kendi metrics.json'larını üreten `variants/h02_spatial_gate/degerlendir.py` yoluyla aynı).

Alt komutlar:
  degerlendir  --model <anahtar> --kume sifir|ek → {RUN_DIR}/degerlendirme/ (eval_ozet.json, preds_*.json.gz) + metrics.json
               sifir: paket_kaybi_p30, paket_kaybi_p50 (yerel yeniden değerlendirme; tavan (a) referansı)
               ek   : paket_kaybi_p{30,50}_gri, paket_kaybi_p{30,50}_satir (bozulma.EK_SENARYOLAR)
               Her karede tavan (c) eşleme denetimi (ek: bozulma.ek_esleme_denetle), düşen-modalite kırılımı,
               kayıp-şerit / sağlam-şerit nesne duyarlılığı (H05 mekanizma metriği; güven ≥ 0.25, IoU ≥ 0.5, kutu merkezi),
               kayıp şeritte sahte tespit (FP) sayısı.
  ozet         --dalga 1|2|3|4 (kümülatif) → results/analysis/h11_padding.json (D_f, Δ_f, R_f, etiketler, tavan (a)–(f),
               GF ∪+NMS / WBF satırları, betimleyiciler; karar dışı blok-bootstrap).
Kullanım: variants/h11_padding/README.md
"""
import argparse
import contextlib
import hashlib
import importlib
import io
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(WS / "variants" / "h11_padding")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from modeller import MODELLER  # noqa: E402

SIFIR = ("paket_kaybi_p30", "paket_kaybi_p50")
DOLGU_SEN = {"sifir": {"p30": "paket_kaybi_p30", "p50": "paket_kaybi_p50"},
             "gri": {"p30": "paket_kaybi_p30_gri", "p50": "paket_kaybi_p50_gri"},
             "satir": {"p30": "paket_kaybi_p30_satir", "p50": "paket_kaybi_p50_satir"}}
EK = tuple(DOLGU_SEN["gri"].values()) + tuple(DOLGU_SEN["satir"].values())
REPO = {"cft": WS / "baselines" / "cft", "yolov8": WS / "baselines" / "yolov11rgbt"}
VAL_DIR = WS / "data" / "m3fd" / "sahne" / "val"
AGIRLIK_KAYIT = WS / "variants" / "h11_padding" / "agirliklar.json"
FP_GUVEN, IOU_ESIK, SERIT = 0.25, 0.5, 16
# kart eşikleri (AYNEN)
TAVAN_A, TAVAN_D_TUTMA, TAVAN_D_TEMIZ, TAVAN_E, TAVAN_F = 0.01, 0.95, 1.0, 2.0, 5.0
R_KORU, R_COKME, MDE_PAKET, PAYDA_MIN, YAKIN = 0.6, 0.3, 2.15, 1.0, 0.05


def simdi():
    return datetime.now().isoformat(timespec="seconds")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for parca in iter(lambda: f.read(1 << 22), b""):
            h.update(parca)
    return h.hexdigest()


def atomik_json(yol, veri):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, yol)


def _utf8():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass


def kayip_seritleri(h, senaryo, goruntu_id, bozulma_seed=0):
    """(ana senaryo, düşen modalite, kayıp şerit indeksleri) — bozulma.py'nin KENDİ RNG dizisi, bağımsız yeniden üretim."""
    import numpy as np
    import bozulma as BZ
    ana = BZ.EK_SENARYOLAR[senaryo][0] if senaryo in BZ.EK_SENARYOLAR else senaryo
    rng = BZ._rng(bozulma_seed, ana, goruntu_id)
    d = "rgb" if rng.integers(0, 2) == 0 else "ir"
    pr = BZ.PARAM[ana]
    n = int(np.ceil(h / pr["serit_yukseklik"])); k = int(round(pr["p"] * n))
    kayip = sorted(int(s) for s in rng.choice(n, size=k, replace=False)) if k > 0 else []
    return ana, d, kayip


def eslesme_bayrak(det, gt, esik=FP_GUVEN, iou_esik=IOU_ESIK):
    """rakip_degerlendir.fp_say ile AYNI açgözlü sınıf-duyarlı eşleme; GT ve tespit başına bayrak döndürür.
    det: (n,6) xyxy,conf,cls (özgün piksel); gt: (m,5) cls,xyxy. Dönüş (gt_eslesti[m], d_secili (k,6), d_tp[k])."""
    import numpy as np
    import rakip_degerlendir as RD
    d = det[det[:, 4] >= esik] if len(det) else np.zeros((0, 6))
    gt_ok = np.zeros(len(gt), bool)
    d_tp = np.zeros(len(d), bool)
    for c in np.unique(np.concatenate([d[:, 5] if len(d) else [], gt[:, 0] if len(gt) else []])):
        di = np.where(d[:, 5] == c)[0] if len(d) else np.zeros(0, int)
        gi = np.where(gt[:, 0] == c)[0] if len(gt) else np.zeros(0, int)
        di = di[np.argsort(-d[di, 4])] if len(di) else di
        gc = gt[gi][:, 1:] if len(gi) else np.zeros((0, 4))
        eslesen = np.zeros(len(gc), bool)
        iou = RD.iou_matris(d[di, :4] if len(di) else np.zeros((0, 4)), gc)
        for i in range(len(di)):
            if len(gc):
                j = np.where(~eslesen, iou[i], -1).argmax()
                if iou[i, j] >= iou_esik and not eslesen[j]:
                    eslesen[j] = True
                    d_tp[di[i]] = True
                    gt_ok[gi[j]] = True
    return gt_ok, d, d_tp


# ------------------------------------------------------------------ değerlendirme
def agirlik_bul(run):
    E = json.loads((WS / "runs" / run / "degerlendirme" / "eval_ozet.json").read_text(encoding="utf-8"))
    ad = Path(E["agirlik"].replace("\\", "/")).name
    return WS / "runs" / run / "egitim" / "weights" / ad, E


def coco_alt(coco_gt, sonuclar, img_ids):
    from pycocotools.cocoeval import COCOeval
    sec = [d for d in sonuclar if d["image_id"] in img_ids]
    if not sec or not img_ids:
        return 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        dt = coco_gt.loadRes(sec)
        e = COCOeval(coco_gt, dt, "bbox")
        e.params.imgIds = sorted(img_ids)
        e.evaluate(); e.accumulate(); e.summarize()
    return float(e.stats[1] * 100)


def cmd_degerlendir(a):
    import numpy as np
    t0 = time.time()
    M = MODELLER[a.model]
    run_dir = Path(a.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    agirlik, E_ref = (Path(a.agirlik).resolve(), None) if a.agirlik else agirlik_bul(M["run"])
    assert agirlik.exists(), f"ağırlık yok: {agirlik} (variants/h11_padding/agirlik_kopyala.py)"
    sha = sha256(agirlik)
    kayit = json.loads(AGIRLIK_KAYIT.read_text(encoding="utf-8")) if AGIRLIK_KAYIT.exists() else {}
    if M["run"] in kayit and not a.agirlik:
        assert kayit[M["run"]]["sha256"] == sha, f"ağırlık sha256 kayıtla uyuşmuyor ({M['run']}) — DUR"
    ref_yol = Path(a.referans_metrics) if a.referans_metrics else WS / "runs" / M["run"] / "metrics.json"
    R = json.loads(ref_yol.read_text(encoding="utf-8"))
    senaryolar = SIFIR if a.kume == "sifir" else EK
    if a.senaryolar:
        senaryolar = tuple(a.senaryolar.split(","))
    if M["ek_modul"]:
        importlib.import_module(M["ek_modul"])
    import bozulma as BZ
    import rakip_degerlendir as RD
    durum = {"s": None, "id": None, "h0": None, "w0": None, "h1": None, "d": None, "kayip": None}
    dusen_kayit, alt_map, esleme = {}, {}, {"denetlenen": 0, "ihlal": 0, "ornek": []}
    mek = {}   # (s, d) → sayaçlar
    tutarsiz = {"tp": 0}
    orij_boz, orij_sekil, orij_fp, orij_coco = RD.boz, RD.val_sekli, RD.fp_say, RD.coco_degerlendir

    def boz(rgb, ir, senaryo, goruntu_id, bozulma_seed=0):
        r2, i2, bilgi = orij_boz(rgb, ir, senaryo, goruntu_id, bozulma_seed)
        assert senaryo in SIFIR or senaryo in BZ.EK_SENARYOLAR, f"H11 yalnız paket kaybı senaryoları: {senaryo}"
        ana, d, kayip = kayip_seritleri(rgb.shape[0], senaryo, goruntu_id, bozulma_seed)
        if bilgi.get("dusen_modalite") != d or bilgi.get("kayip_serit") != len(kayip):
            esleme["ihlal"] += 1
            if len(esleme["ornek"]) < 10:
                esleme["ornek"].append(f"{senaryo}/{goruntu_id}: bilgi {bilgi} ≠ yeniden üretim ({d}, {len(kayip)})")
        if senaryo in BZ.EK_SENARYOLAR:
            H = BZ.ek_esleme_denetle(rgb, ir, senaryo, goruntu_id, bozulma_seed)
            esleme["denetlenen"] += 1
            if H:
                esleme["ihlal"] += 1
                if len(esleme["ornek"]) < 10:
                    esleme["ornek"].append(H[0])
        dusen_kayit.setdefault(senaryo, {})[int(goruntu_id)] = d
        durum.update({"s": senaryo, "id": int(goruntu_id), "h1": rgb.shape[0], "d": d, "kayip": set(kayip)})
        return r2, i2, bilgi

    def val_sekli(h0, w0, *x, **k):
        durum["h0"], durum["w0"] = h0, w0
        return orij_sekil(h0, w0, *x, **k)

    def fp_say(det, gt, *x, **k):
        r = orij_fp(det, gt, *x, **k)
        gt_ok, d_sec, d_tp = eslesme_bayrak(det, gt)
        if int(d_tp.sum()) != r[0]:
            tutarsiz["tp"] += 1
        olcek = durum["h1"] / durum["h0"]
        T = mek.setdefault((durum["s"], durum["d"]), {"gt_kayip": 0, "tp_kayip": 0, "gt_saglam": 0, "tp_saglam": 0,
                                                       "fp_kayip": 0, "fp_saglam": 0, "kare": 0})
        T["kare"] += 1
        for j in range(len(gt)):
            cy = (gt[j, 2] + gt[j, 4]) / 2 * olcek
            ky = "kayip" if int(cy // SERIT) in durum["kayip"] else "saglam"
            T[f"gt_{ky}"] += 1
            T[f"tp_{ky}"] += int(gt_ok[j])
        for i in range(len(d_sec)):
            if not d_tp[i]:
                cy = (d_sec[i, 1] + d_sec[i, 3]) / 2 * olcek
                T["fp_kayip" if int(cy // SERIT) in durum["kayip"] else "fp_saglam"] += 1
        return r

    def coco_degerlendir(coco_gt, sonuclar):
        r = orij_coco(coco_gt, sonuclar)
        s = durum["s"]
        D = dusen_kayit.get(s, {})
        alt_map[s] = {f"{d}_dustu": coco_alt(coco_gt, sonuclar, {i for i, v in D.items() if v == d}) for d in ("rgb", "ir")}
        alt_map[s].update({f"n_{d}_dustu": sum(1 for v in D.values() if v == d) for d in ("rgb", "ir")})
        return r

    RD.boz, RD.val_sekli, RD.fp_say, RD.coco_degerlendir = boz, val_sekli, fp_say, coco_degerlendir
    eval_dir = run_dir / "degerlendirme"
    aile = "cft" if M["rakip"] == "cft" else "yolov8"
    sys.argv = ["rakip_degerlendir.py", "--rakip", M["rakip"], "--repo", str(REPO[aile]), "--agirlik", str(agirlik),
                "--bolum-dir", str(a.bolum_dir), "--imgsz", str(a.imgsz), "--senaryolar", ",".join(senaryolar),
                "--bozulma-seed", "0", "--cihaz", a.cihaz, "--cikti", str(eval_dir), "--ilerleme", str(run_dir / "progress.json")]
    print(f"[h11] {a.model} ({M['run']}) · {a.kume} · {','.join(senaryolar)} · ağırlık {agirlik.name} sha256 {sha[:12]}…", flush=True)
    RD.main()
    E = json.loads((eval_dir / "eval_ozet.json").read_text(encoding="utf-8"))
    S = E["senaryo"]
    m = {}
    temiz_ref = R.get("val_map50")
    for s in senaryolar:
        e = S[s]
        m[f"val_map50__{s}"] = e["map50"]
        m[f"val_map5095__{s}"] = e["map5095"]
        m[f"val_fppi__{s}"] = e["fppi"]
        m[f"val_duyarlilik_c25__{s}"] = e["duyarlilik_c25"]
        m[f"h11_n_tespit__{s}"] = e["n_tespit"]
        for c in ("People", "Car"):
            v = e["ap50_sinif"].get(c)
            if v is not None and math.isfinite(v):
                m[f"val_ap50_{c.lower()}__{s}"] = v
        if s in alt_map:
            for d in ("rgb", "ir"):
                m[f"val_map50__{s}__{d}_dustu"] = alt_map[s][f"{d}_dustu"]
                m[f"n__{s}__{d}_dustu"] = alt_map[s][f"n_{d}_dustu"]
        if temiz_ref:
            m[f"val_tutma__{s}"] = e["map50"] / temiz_ref
            m[f"h11_temiz_fark__{s}"] = e["map50"] - temiz_ref
        # mekanizma: kayıp / sağlam şerit nesne duyarlılığı (havuz + düşen modaliteye göre)
        top = {"gt_kayip": 0, "tp_kayip": 0, "gt_saglam": 0, "tp_saglam": 0, "fp_kayip": 0, "fp_saglam": 0}
        for d in ("rgb", "ir"):
            T = mek.get((s, d))
            if not T:
                continue
            for kk in top:
                top[kk] += T[kk]
            if T["gt_kayip"]:
                m[f"h11_duy_kayip__{s}__{d}_dustu"] = T["tp_kayip"] / T["gt_kayip"]
            if T["gt_saglam"]:
                m[f"h11_duy_saglam__{s}__{d}_dustu"] = T["tp_saglam"] / T["gt_saglam"]
        if top["gt_kayip"]:
            m[f"h11_duy_kayip__{s}"] = top["tp_kayip"] / top["gt_kayip"]
        if top["gt_saglam"]:
            m[f"h11_duy_saglam__{s}"] = top["tp_saglam"] / top["gt_saglam"]
        m[f"h11_gt_kayip__{s}"] = top["gt_kayip"]
        m[f"h11_gt_saglam__{s}"] = top["gt_saglam"]
        m[f"h11_fp_kayip_serit__{s}"] = top["fp_kayip"]
        m[f"h11_fp_saglam_serit__{s}"] = top["fp_saglam"]
    for f, sp in DOLGU_SEN.items():
        if all(f"val_map50__{x}" in m for x in sp.values()):
            m[f"h11_paket_ort__{f}"] = (m[f"val_map50__{sp['p30']}"] + m[f"val_map50__{sp['p50']}"]) / 2
            m[f"h11_p30_eksi_p50__{f}"] = m[f"val_map50__{sp['p30']}"] - m[f"val_map50__{sp['p50']}"]
    if a.kume == "ek" and a.bolum_dir == str(VAL_DIR):   # D_f = paket_f − paket_0 (aynı cihazdaki sıfır yeniden değerlendirmesine göre)
        rd0 = kosum_bul(WS, f"h11_{M['model']}_ref", M["seed"])
        if rd0 is not None:
            m0 = json.loads((rd0 / "metrics.json").read_text(encoding="utf-8"))
            if "h11_paket_ort__sifir" in m0:
                m["h11_paket_ort__sifir_ref"] = m0["h11_paket_ort__sifir"]
                for f in ("gri", "satir"):
                    if f"h11_paket_ort__{f}" in m:
                        m[f"h11_D__{f}"] = m[f"h11_paket_ort__{f}"] - m0["h11_paket_ort__sifir"]
                m["h11_sifir_run"] = rd0.name
    if a.kume == "sifir" and "h11_paket_ort__sifir" in m:
        m["h11_ana"] = m["h11_paket_ort__sifir"]
    elif all(f"h11_paket_ort__{f}" in m for f in ("gri", "satir")):
        m["h11_ana"] = (m["h11_paket_ort__gri"] + m["h11_paket_ort__satir"]) / 2
    # tavan (a): sıfır-dolgu yeniden değerlendirmesi ↔ modelin kendi metrics.json'ı
    for s in SIFIR:
        k = f"val_map50__{s}"
        if k in m and k in R:
            m[f"h11_ref_fark__{k}"] = m[k] - R[k]
    if temiz_ref:
        m["h11_ref_temiz"] = temiz_ref
    if "val_map50_paket_ort" in R:
        m["h11_ref_paket_ort"] = R["val_map50_paket_ort"]
    m.update({"h11_esleme_ihlal": esleme["ihlal"], "h11_esleme_denetlenen": esleme["denetlenen"],
              "h11_tp_tutarsiz": tutarsiz["tp"], "h11_seed": M["seed"],
              "egitim_sure_sn": 0.0, "param_sayisi": E["param_sayisi"], "degerlendirme_sure_sn": E["degerlendirme_sure_sn"],
              "cihaz": E["cihaz"]})
    ana = S[senaryolar[0]]
    m["alt_grup"] = {f"ap50_{c}": v for c, v in ana["ap50_sinif"].items() if v is not None and math.isfinite(v)}
    m = {k: v for k, v in m.items() if not (isinstance(v, float) and not math.isfinite(v))}
    assert not any(k.startswith("test") for k in m), "test metriği metrics.json'a giremez"
    atomik_json(run_dir / "h11_ayar.json", {
        "kart": "hypotheses/H11.md", "model": a.model, "ebeveyn_run": M["run"], "rakip": M["rakip"], "ek_modul": M["ek_modul"],
        "kume": a.kume, "senaryolar": list(senaryolar), "agirlik": str(agirlik.relative_to(WS)).replace("\\", "/")
        if str(agirlik.resolve()).startswith(str(WS)) else str(agirlik), "agirlik_sha256": sha,
        "referans_metrics": str(ref_yol), "bozulma_surum": E["bozulma_surum"], "bozulma_ek_surum": E.get("bozulma_ek_surum"),
        "bozulma_sha256": sha256(WS / "scripts" / "bozulma.py"), "bolum_dir": str(a.bolum_dir),
        "mekanizma_tanim": f"GT kutu merkezi (model girdi ölçeğinde y) düşen modalitenin kayıp {SERIT}-satır şeridinde mi; "
                           f"eşleme rakip_degerlendir.fp_say ile aynı (güven ≥ {FP_GUVEN}, IoU ≥ {IOU_ESIK}, sınıf-duyarlı açgözlü)",
        "mekanizma_ham": {f"{s}|{d}": v for (s, d), v in mek.items()}, "dusen_alt": alt_map, "esleme": esleme,
        "zaman": simdi(), "sure_sn": round(time.time() - t0, 1)})
    atomik_json(run_dir / "metrics.json", m)
    print(f"[h11] {a.model} {a.kume} metrics.json yazıldı · " + " ".join(f"{s}={S[s]['map50']:.2f}" for s in senaryolar)
          + f" · eşleme ihlali {esleme['ihlal']} · tp tutarsız {tutarsiz['tp']}", flush=True)
    if esleme["ihlal"] or tutarsiz["tp"]:
        raise SystemExit("KIRMIZI BAYRAK (H11 tavan (c)): eşleme/denetim ihlali → DUR, İNCELE (metrics.json yazıldı)")


# ------------------------------------------------------------------ özet
def kosum_bul(kok, varyant, seed):
    en = None
    for d in sorted((kok / "runs").glob(f"*_{varyant}_s{seed}")):
        dn = d / ".done"
        if dn.exists() and json.loads(dn.read_text(encoding="utf-8")).get("rc") == 0 and (d / "metrics.json").exists():
            en = d
    return en


def cmd_ozet(a):
    import numpy as np
    kok = Path(a.kok).resolve()
    dalgalar = list(range(1, a.dalga + 1))
    modeller = [k for k, v in MODELLER.items() if v["dalga"] in dalgalar]
    V, eksik = {}, []          # anahtar → {"sifir": m, "ek": m, "run_sifir", "run_ek"}
    for k in modeller:
        M = MODELLER[k]
        e = {}
        for kume, var in (("sifir", f"h11_{M['model']}_ref"), ("ek", f"h11_{M['model']}")):
            d = kosum_bul(kok, var, M["seed"])
            if d is None:
                eksik.append(f"{var}_s{M['seed']}"); continue
            e[kume] = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            e[f"run_{kume}"] = d.name
        if "sifir" in e and "ek" in e:
            V[k] = e
    bayt = kosum_bul(kok, "h11_bayt", 0)
    B = json.loads((bayt / "metrics.json").read_text(encoding="utf-8")) if bayt else None

    def paket(k, f):
        m = V[k]["sifir" if f == "sifir" else "ek"]
        return m.get(f"h11_paket_ort__{f}")

    def p(k, f, q):
        m = V[k]["sifir" if f == "sifir" else "ek"]
        return m.get(f"val_map50__{DOLGU_SEN[f][q]}")

    satir = {}
    for k in V:
        M = MODELLER[k]
        r = {"model": M["model"], "seed": M["seed"], "run_sifir": V[k]["run_sifir"], "run_ek": V[k]["run_ek"],
             "temiz_ref": V[k]["sifir"].get("h11_ref_temiz")}
        for f in DOLGU_SEN:
            r[f"paket_{f}"] = paket(k, f)
            r[f"p30_{f}"], r[f"p50_{f}"] = p(k, f, "p30"), p(k, f, "p50")
            r[f"p30_eksi_p50_{f}"] = r[f"p30_{f}"] - r[f"p50_{f}"]
            mm = V[k]["sifir" if f == "sifir" else "ek"]
            sp = DOLGU_SEN[f]
            r[f"betim_{f}"] = {q: {"fppi": mm.get(f"val_fppi__{sp[q]}"), "n_tespit": mm.get(f"h11_n_tespit__{sp[q]}"),
                                   "people": mm.get(f"val_ap50_people__{sp[q]}"), "car": mm.get(f"val_ap50_car__{sp[q]}"),
                                   "rgb_dustu": mm.get(f"val_map50__{sp[q]}__rgb_dustu"), "ir_dustu": mm.get(f"val_map50__{sp[q]}__ir_dustu"),
                                   "duy_kayip": mm.get(f"h11_duy_kayip__{sp[q]}"), "duy_saglam": mm.get(f"h11_duy_saglam__{sp[q]}"),
                                   "fp_kayip_serit": mm.get(f"h11_fp_kayip_serit__{sp[q]}")} for q in ("p30", "p50")}
        for f in ("gri", "satir"):
            r[f"D_{f}"] = r[f"paket_{f}"] - r["paket_sifir"]
        r["ref_fark"] = {s: V[k]["sifir"].get(f"h11_ref_fark__val_map50__{s}") for s in SIFIR}
        r["esleme_ihlal"] = V[k]["ek"].get("h11_esleme_ihlal", 0) + V[k]["sifir"].get("h11_esleme_ihlal", 0)
        satir[k] = r

    # ---- GF (∪+NMS birincil, WBF ikincil) tek-modalite preds'lerinden (gec_fuzyon.py parametreleri değişmeden)
    gf_satir = {}
    if any(MODELLER[k]["model"] in ("rgb", "ir") for k in V):
        import gec_fuzyon as GF
        import hata_kirilim as hk
        coco_gt = hk.coco_yukle(kok / "data/m3fd/sahne/val/coco.json")
        for sd in (0, 1, 2):
            kr, ki = f"rgb_s{sd}", f"ir_s{sd}"
            if kr not in V or ki not in V:
                continue
            g = {"seed": sd, "nms": {}, "wbf": {}}
            for f, sp in DOLGU_SEN.items():
                for q, s in sp.items():
                    yr = kok / "runs" / V[kr]["run_sifir" if f == "sifir" else "run_ek"] / "degerlendirme" / f"preds_{s}.json.gz"
                    yi = kok / "runs" / V[ki]["run_sifir" if f == "sifir" else "run_ek"] / "degerlendirme" / f"preds_{s}.json.gz"
                    dr, di = hk.preds_oku(yr), hk.preds_oku(yi)
                    g["nms"][s] = hk.Eslesme(coco_gt, GF.gf_nms(dr, di)).ap()[0]
                    g["wbf"][s] = hk.Eslesme(coco_gt, GF.gf_wbf(dr, di)).ap()[0]
            for tur in ("nms", "wbf"):
                for f, sp in DOLGU_SEN.items():
                    g[f"{tur}_paket_{f}"] = (g[tur][sp["p30"]] + g[tur][sp["p50"]]) / 2
                    g[f"{tur}_p30_eksi_p50_{f}"] = g[tur][sp["p30"]] - g[tur][sp["p50"]]
                for f in ("gri", "satir"):
                    g[f"{tur}_D_{f}"] = g[f"{tur}_paket_{f}"] - g[f"{tur}_paket_sifir"]
            gf_satir[sd] = g
            for k in V:
                if MODELLER[k]["seed"] == sd:
                    satir[k]["delta_vs_gf_nms"] = {f: satir[k][f"paket_{f}"] - g[f"nms_paket_{f}"] for f in DOLGU_SEN}

    # ---- çift etiketleri
    def cift(A, Bm, birincil=False):
        seeds = sorted(set(MODELLER[k]["seed"] for k in V if MODELLER[k]["model"] == A)
                       & set(MODELLER[k]["seed"] for k in V if MODELLER[k]["model"] == Bm))
        if not seeds:
            return None
        ps = {}
        for sd in seeds:
            a_, b_ = satir[f"{A}_s{sd}"], satir[f"{Bm}_s{sd}"]
            d = {f: a_[f"paket_{f}"] - b_[f"paket_{f}"] for f in DOLGU_SEN}
            ps[sd] = {"delta": d, "R": {f: (d[f] / d["sifir"] if d["sifir"] > PAYDA_MIN else None) for f in ("gri", "satir")},
                      "D_fark": {f: a_[f"D_{f}"] - b_[f"D_{f}"] for f in ("gri", "satir")},
                      "duy_kayip_fark_p50": {f: _fark(a_[f"betim_{f}"]["p50"]["duy_kayip"], b_[f"betim_{f}"]["p50"]["duy_kayip"]) for f in DOLGU_SEN},
                      "duy_saglam_fark_p50": {f: _fark(a_[f"betim_{f}"]["p50"]["duy_saglam"], b_[f"betim_{f}"]["p50"]["duy_saglam"]) for f in DOLGU_SEN}}
        n = len(seeds)
        dbar = {f: float(np.mean([ps[s]["delta"][f] for s in seeds])) for f in DOLGU_SEN}
        R = {f: (dbar[f] / dbar["sifir"] if dbar["sifir"] > PAYDA_MIN else None) for f in ("gri", "satir")}
        o = {"A": A, "B": Bm, "seedler": seeds, "n": n, "seed_basi": ps, "delta_ort": dbar, "R": R,
             "R_oranlarin_ortalamasi": {f: (float(np.mean([ps[s]["R"][f] for s in seeds])) if all(ps[s]["R"][f] is not None for s in seeds) else None)
                                        for f in ("gri", "satir")},
             "R_tanim": "R_f = Δ̄_f / Δ̄_0 (seed-eşli ortalamaların oranı; etikette bu kullanılır)"}
        if R["gri"] is None:
            o["etiket"] = f"R HESAPLANMAZ (Δ̄_0 = {dbar['sifir']:.2f} ≤ {PAYDA_MIN}; betimleyici)"
            return o
        tum_poz = all(ps[s]["delta"][f] > 0 for s in seeds for f in ("gri", "satir"))
        koru = all(R[f] >= R_KORU and dbar[f] >= MDE_PAKET for f in ("gri", "satir")) and (n < 3 or tum_poz)
        cokme = all(R[f] < R_COKME for f in ("gri", "satir"))
        et = "KORUNDU" if koru else ("ÇÖKTÜ" if cokme else "ARA")
        alt = []
        if R["gri"] >= R_KORU and R["satir"] < R_COKME:
            alt.append("DÜZLÜK deseni")
        if R["satir"] >= R_KORU and R["gri"] < R_COKME:
            alt.append("beklenmeyen desen (tahlilde ayrıca incelenir)")
        yakin = []
        for f in ("gri", "satir"):
            for ad, deg, esik in ((f"R_{f}", R[f], R_KORU), (f"R_{f}", R[f], R_COKME), (f"Δ_{f}", dbar[f], MDE_PAKET)):
                if abs(deg - esik) < YAKIN:
                    yakin.append(f"{ad} = {deg:.3f} eşiğe ({esik}) < {YAKIN} uzak (yalnız not)")
        o.update({"etiket_ham": et, "alt_not": alt, "esik_yakin_not": yakin, "n3_tum_seed_delta_pozitif": tum_poz if n >= 3 else None})
        o["etiket"] = et + (f" — n = {n}, tanısal" if n < 3 else "") + (f" ({'; '.join(alt)})" if alt else "")
        return o

    ciftler = {}
    for A, Bm, ad in (("h05", "h01", "H05|H01 (birincil)"), ("h01", "dual", "H01|dual (ikincil)"),
                      ("kolA", "kolB", "KolA|KolB (ikincil)"), ("h06", "h05", "H06|H05 (betimleyici)"),
                      ("h02", "h01", "H02|H01 (betimleyici)")):
        c = cift(A, Bm)
        if c:
            ciftler[ad] = c

    # ---- tavanlar
    bay = {}
    bay["a"] = {k: r["ref_fark"] for k, r in satir.items() if any(v is None or abs(v) > TAVAN_A for v in r["ref_fark"].values())}
    bay["b"] = "bayt testi koşumu yok" if B is None else (None if (B.get("h11_ana") == 0 and B.get("h11_oztest_gecti") == 1) else
                                                         {k: B.get(k) for k in ("h11_ana", "h11_bayt_fark_toplam", "h11_esleme_ihlal", "h11_sabit_degisti", "h11_oztest_gecti")})
    bay["c"] = {k: r["esleme_ihlal"] for k, r in satir.items() if r["esleme_ihlal"]}
    d_ = {}
    for k, r in satir.items():
        for f in DOLGU_SEN:
            if r["temiz_ref"] and (r[f"p50_{f}"] / r["temiz_ref"] > TAVAN_D_TUTMA or r[f"p50_{f}"] > r["temiz_ref"] + TAVAN_D_TEMIZ):
                d_[f"{k}/{f}"] = {"p50": r[f"p50_{f}"], "temiz": r["temiz_ref"]}
    bay["d"] = d_
    e_ = {}
    cb = ciftler.get("H05|H01 (birincil)")
    if cb:
        for f in ("gri", "satir"):
            dd = float(np.mean([cb["seed_basi"][s]["D_fark"][f] for s in cb["seedler"]]))
            if dd > TAVAN_E:
                e_[f] = dd
    bay["e"] = e_
    bay["f"] = {f"{k}/{f}": r[f"D_{f}"] for k, r in satir.items() if r["model"] == "dual" for f in ("gri", "satir") if r[f"D_{f}"] > TAVAN_F}
    kirmizi = [x for x, v in bay.items() if v]
    for ad, c in ciftler.items():
        if kirmizi and "etiket_ham" in c:
            c["etiket_kart"] = c["etiket"]
            c["etiket"] = "KIRMIZI BAYRAK — etiket yok, İNCELE: tavan " + ",".join(kirmizi)

    # ---- karar dışı blok-bootstrap (birincil çift, seed başına; 10 sahne bloğu, H09b ile aynı tasarım)
    boot = {}
    if a.bootstrap and cb:
        boot = blok_bootstrap(kok, cb, V, a.bootstrap, a.rng)

    cikti = {"kart": "hypotheses/H11.md", "zaman": simdi(), "dalga": a.dalga, "eksik": eksik,
             "bayt_testi": {"run": bayt.name if bayt else None, "metrics": B},
             "modeller": satir, "gf": gf_satir, "ciftler": ciftler, "tavan_bayraklari": bay, "kirmizi_bayrak": kirmizi,
             "blok_bootstrap_karar_disi": boot,
             "not": "Etiketler betikle hesaplanır (kart 'Karar kuralı', eşikler AYNEN); karar ve yorum deney-tahlilci'nindir. "
                    "Kart bantları (Beklenen sonuç) kural değildir; kuyruk beklenti dosyasında ön-kayıt kopyası var."}
    atomik_json(Path(a.cikti), cikti)
    kisa = {ad: {"etiket": c["etiket"], "delta_ort": c["delta_ort"], "R": c["R"], "n": c["n"]} for ad, c in ciftler.items()}
    print(json.dumps({"ciftler": kisa, "tavan": {k: bool(v) for k, v in bay.items()}, "eksik": eksik}, ensure_ascii=False, indent=1))
    print(f"yazıldı: {a.cikti}")


def _fark(x, y):
    return None if x is None or y is None else x - y


def blok_bootstrap(kok, c, V, n_boot, rng_seed):
    import numpy as np
    import hata_kirilim as hk
    from tur_tahlil import BlokAP
    coco_gt = hk.coco_yukle(kok / "data/m3fd/sahne/val/coco.json")
    img_ids = sorted(coco_gt.getImgIds())
    bm = json.loads((kok / "data/splits/m3fd_bolme_meta.json").read_text(encoding="utf-8"))["sahne"]["val_bloklari_ilk_son_n"]
    bloklar = [[i for i in img_ids if int(ilk) <= i <= int(son)] for (ilk, son, n) in bm]
    out = {}
    for sd in c["seedler"]:
        BA = {}
        for mod in (c["A"], c["B"]):
            k = f"{mod}_s{sd}"
            for f, sp in DOLGU_SEN.items():
                run = V[k]["run_sifir" if f == "sifir" else "run_ek"]
                for q, s in sp.items():
                    E = hk.Eslesme(coco_gt, hk.preds_oku(kok / "runs" / run / "degerlendirme" / f"preds_{s}.json.gz"))
                    BA[(mod, s)] = BlokAP(E, bloklar)

        def olc(bl):
            pk = {(mod, f): (BA[(mod, sp["p30"])].ap(bl) + BA[(mod, sp["p50"])].ap(bl)) / 2
                  for mod in (c["A"], c["B"]) for f, sp in DOLGU_SEN.items()}
            d = {f: pk[(c["A"], f)] - pk[(c["B"], f)] for f in DOLGU_SEN}
            r = {f"delta_{f}": d[f] for f in DOLGU_SEN}
            for f in ("gri", "satir"):
                r[f"R_{f}"] = d[f] / d["sifir"] if abs(d["sifir"]) > 1e-9 else float("nan")
            return r
        nokta = olc(list(range(10)))
        rng = np.random.default_rng(rng_seed)
        orn = [olc(list(rng.choice(10, size=10, replace=True))) for _ in range(n_boot)]
        o = {"nokta": nokta, "bootstrap": {}}
        for mm in nokta:
            D = np.array([x[mm] for x in orn], float); D = D[np.isfinite(D)]
            o["bootstrap"][mm] = {"n": int(D.size), "GA95": [float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))]}
        for f in ("gri", "satir"):
            D = np.array([x[f"R_{f}"] for x in orn], float)
            o["bootstrap"][f"P(R_{f}>=0.6)"] = float(np.nanmean(D >= R_KORU))
            o["bootstrap"][f"P(R_{f}<0.3)"] = float(np.nanmean(D < R_COKME))
        out[f"s{sd}"] = o
    out["_aciklama"] = (f"karar dışı; 10 sahne bloğu (data/splits/m3fd_bolme_meta.json), {n_boot} yeniden örnekleme, rng {rng_seed}; "
                        "preds düzeyi mAP50 (hata_kirilim.Eslesme + tur_tahlil.BlokAP); seed gürültüsünü ölçmez")
    return out


def main():
    _utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="komut", required=True)
    d = sp.add_parser("degerlendir")
    d.add_argument("--model", required=True, choices=sorted(MODELLER))
    d.add_argument("--kume", required=True, choices=("sifir", "ek"))
    d.add_argument("--senaryolar", default=None, help="(yalnız duman) kümeyi ez: virgüllü liste")
    d.add_argument("--agirlik", default=None, help="(yalnız duman) ağırlık yolu; vars. koşumun eval_ozet 'agirlik' adı")
    d.add_argument("--referans-metrics", default=None, help="vars. runs/<model koşumu>/metrics.json")
    d.add_argument("--bolum-dir", default=str(VAL_DIR))
    d.add_argument("--cihaz", default="cuda:0")
    d.add_argument("--imgsz", type=int, default=640)
    d.add_argument("--run-dir", required=True)
    o = sp.add_parser("ozet")
    o.add_argument("--kok", default=str(WS))
    o.add_argument("--dalga", type=int, default=1)
    o.add_argument("--bootstrap", type=int, default=2000)
    o.add_argument("--rng", type=int, default=0)
    o.add_argument("--cikti", default=str(WS / "results" / "analysis" / "h11_padding.json"))
    a = ap.parse_args()
    {"degerlendir": cmd_degerlendir, "ozet": cmd_ozet}[a.komut](a)


if __name__ == "__main__":
    main()
