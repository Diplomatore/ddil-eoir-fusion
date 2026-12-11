# -*- coding: utf-8 -*-
"""K5 OOD FPPI düzeltmesi — birim test + M3FD val bayt-aynılık (CPU, test kümesine/OOD'ye DOKUNMAZ).

Karşılaştırılan: ESKİ = scripts/rakip_degerlendir.py (k4 sürümü, sha 43ef2153…) · YENİ = --yeni (vars. scripts/k5/_ready/rakip_degerlendir.py;
uygula.py kurduktan sonra scripts/rakip_degerlendir.py).

Bölümler:
  birim     sentetik: (a) varsayılan argümanlarla 3000 rastgele durumda ESKİ ≡ YENİ; (b) kategori süzgeci; (c) crowd yok-sayma
            (içte/kısmi/başka sınıf/eşleşen GT önceliği); (d) crowd payda dışı; (e) pycocotools evaluateImg ile çapraz denetim
            (IoU .5, güven ≥ .25, crowd'lu rastgele 1500 görüntü: TP ve FP sayıları birebir)
  m3fd      M3FD VAL kayıtlı preds_*.json.gz (score ≥ .01) üzerinde, her görüntü × senaryo × koşum için ESKİ fp_say ≡ YENİ fp_say
            (hem eski çağrı hem kategoriler=0..5 + boş yoksay) — YENİ main'in M3FD'de seçtiği yol ile aynı sonuç
  uctan     (isteğe bağlı, --uctan) ESKİ ve YENİ betik M3FD duman val (32 kare) × 9 + 4 ek senaryo, CPU, aynı ağırlık:
            eval_ozet.json (zaman alanları hariç) ve preds_*.json.gz içerikleri bayt-aynı
Kullanım: env/.venv/Scripts/python.exe scripts/k5/test_fppi_ood.py [--uctan] [--cikti results/analysis/k5_fppi_test.json]
"""
import argparse
import gzip
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))


def yukle(ad, yol):
    sp = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def rastgele_kutu(rng, n, w=640, h=512):
    x1 = rng.uniform(0, w - 20, n); y1 = rng.uniform(0, h - 20, n)
    bw = rng.uniform(5, 150, n); bh = rng.uniform(5, 150, n)
    return np.stack([x1, y1, np.minimum(x1 + bw, w), np.minimum(y1 + bh, h)], 1)


def gecerli(k):
    """Gürültü eklenmiş kutuları geçerli kıl (x1 < x2, y1 < y2, en az 2 px) — gerçek dedektör çıktısı ters kutu üretmez."""
    k = k.copy()
    x1, x2 = np.minimum(k[:, 0], k[:, 2]), np.maximum(k[:, 0], k[:, 2])
    y1, y2 = np.minimum(k[:, 1], k[:, 3]), np.maximum(k[:, 1], k[:, 3])
    return np.stack([x1, y1, np.maximum(x2, x1 + 2), np.maximum(y2, y1 + 2)], 1)


def birim(ESKI, YENI):
    S = {}
    rng = np.random.default_rng(20261209)
    # (a) varsayılanlar: eski ≡ yeni
    fark = 0
    for _ in range(3000):
        m, n = rng.integers(0, 12), rng.integers(0, 25)
        gt = np.concatenate([rng.integers(0, 6, (m, 1)).astype(float), rastgele_kutu(rng, m)], 1) if m else np.zeros((0, 5))
        k = rastgele_kutu(rng, n)
        if m and n:  # bazı tespitleri GT'ye yakın üret
            j = rng.integers(0, m, n // 2)
            k[: n // 2] = gt[j, 1:] + rng.normal(0, 6, (n // 2, 4))
        det = np.concatenate([k, rng.uniform(0, 1, (n, 1)), rng.integers(0, 6, (n, 1)).astype(float)], 1) if n else np.zeros((0, 6))
        if m and n:
            det[: n // 2, 5] = np.where(rng.uniform(size=n // 2) < .8, gt[j, 0], det[: n // 2, 5])
        a, b = ESKI.fp_say(det, gt), YENI.fp_say(det, gt)
        c = YENI.fp_say(det, gt, kategoriler=list(range(6)), yoksay=np.zeros((0, 5)))
        fark += int(a != b) + int(a != c)
    S["a_varsayilan_esdeger_3000"] = fark == 0
    # (b) kategori süzgeci: GT yalnız People(0); Car(1) tahmini sayılmaz
    gt = np.array([[0, 10, 10, 50, 90]], float)
    det = np.array([[10, 10, 50, 90, .9, 0], [200, 200, 260, 240, .8, 1], [300, 300, 340, 380, .7, 0]], float)
    S["b_eski"] = list(YENI.fp_say(det, gt))
    S["b_yeni"] = list(YENI.fp_say(det, gt, kategoriler=[0]))
    S["b_ok"] = S["b_eski"] == [1, 2, 1] and S["b_yeni"] == [1, 1, 1]
    # (c) crowd: içte (ioa 1) yok, kısmi (ioa .4) FP, başka sınıf bölgesi yok saymaz, GT önceliği
    gt = np.array([[0, 10, 10, 50, 90]], float)
    crowd = np.array([[0, 100, 100, 200, 200], [1, 400, 400, 500, 500]], float)
    det = np.array([[10, 10, 50, 90, .9, 0],      # TP
                    [110, 110, 150, 150, .8, 0],  # crowd içinde → yok
                    [170, 100, 270, 200, .7, 0],  # ioa = 30/100 = .3 → FP
                    [410, 410, 450, 450, .6, 0],  # yalnız Car crowd'u var → FP (People)
                    [410, 410, 450, 450, .6, 1],  # Car crowd içinde → yok
                    [12, 12, 50, 90, .5, 0]],     # GT zaten eşleşti, ama crowd'la kesişmiyor → FP
                   float)
    r = YENI.fp_say(det, gt, kategoriler=[0, 1], yoksay=crowd)
    S["c_sonuc"] = list(r)
    S["c_ok"] = list(r) == [1, 3, 1]
    # (d) crowd payda dışı: fp_say'e gt yalnız crowd'suz verilir → gt_sayisi 1
    S["d_ok"] = r[2] == 1
    # (e) pycocotools çapraz denetim
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import contextlib, io
    imgs, anns, dts = [], [], []
    aid = 1
    G = {}
    for i in range(1500):
        imgs.append({"id": i, "width": 640, "height": 512, "file_name": f"{i}.jpg"})
        m, kc, n = rng.integers(0, 8), rng.integers(0, 3), rng.integers(0, 15)
        gtk = rastgele_kutu(rng, m); gc = rng.integers(0, 2, m)
        ck = rastgele_kutu(rng, kc) * np.array([1, 1, 1, 1])
        cc = rng.integers(0, 2, kc)
        for b, c in zip(gtk, gc):
            anns.append({"id": aid, "image_id": i, "category_id": int(c), "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                         "area": float((b[2] - b[0]) * (b[3] - b[1])), "iscrowd": 0}); aid += 1
        for b, c in zip(ck, cc):
            anns.append({"id": aid, "image_id": i, "category_id": int(c), "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]],
                         "area": float((b[2] - b[0]) * (b[3] - b[1])), "iscrowd": 1}); aid += 1
        k = rastgele_kutu(rng, n)
        if m and n:
            j = rng.integers(0, m, n // 2); k[: n // 2] = gtk[j] + rng.normal(0, 5, (n // 2, 4))
        if kc and n > 2:
            k[-1] = ck[0] + np.array([5, 5, -5, -5])
        k = gecerli(k) if n else k
        sc = rng.uniform(0.25, 1, n); cl = rng.integers(0, 3, n)  # sınıf 2 = GT dışı kategori
        for b, s, c in zip(k, sc, cl):
            dts.append({"image_id": i, "category_id": int(c), "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                        "score": float(s)})
        G[i] = (np.concatenate([gc[:, None].astype(float), gtk], 1) if m else np.zeros((0, 5)),
                np.concatenate([cc[:, None].astype(float), ck], 1) if kc else np.zeros((0, 5)),
                np.concatenate([k, sc[:, None], cl[:, None].astype(float)], 1) if n else np.zeros((0, 6)))
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(); cg.dataset = {"images": imgs, "annotations": anns, "categories": [{"id": 0, "name": "People"}, {"id": 1, "name": "Car"}]}
        cg.createIndex()
        cd = cg.loadRes(dts)
        E = COCOeval(cg, cd, "bbox"); E.params.iouThrs = np.array([0.5]); E.params.maxDets = [1000]
        E.params.areaRng = [[0, 1e10]]; E.params.areaRngLbl = ["all"]; E.params.useCats = 1
        E.evaluate()
    tp_c = fp_c = 0
    for e in E.evalImgs:
        if e is None:
            continue
        m_ = e["dtMatches"][0]; ig = e["dtIgnore"][0]
        tp_c += int(((m_ > 0) & ~ig).sum()); fp_c += int(((m_ == 0) & ~ig).sum())
    tp_b = fp_b = 0
    for i, (g, c, d) in G.items():
        t, f, _ = YENI.fp_say(d, g, esik=0.25, kategoriler=[0, 1], yoksay=c)
        tp_b += t; fp_b += f
    S["e_pycocotools"] = {"tp": tp_c, "fp": fp_c}
    S["e_biz"] = {"tp": tp_b, "fp": fp_b}
    S["e_ok"] = (tp_c, fp_c) == (tp_b, fp_b)
    S["gecti"] = all(S[k] for k in ("a_varsayilan_esdeger_3000", "b_ok", "c_ok", "d_ok", "e_ok"))
    return S


M3FD_KOSUMLAR = ["20261206-145017_yolov8_dual_s0", "20261206-170559_yolov8_dual_s1", "20261206-192142_yolov8_dual_s2",
                 "20261207-044840_yolov8_dual_md_s0", "20261206-133058_yolov8_rgb_s0", "20261206-141059_yolov8_ir_s0",
                 "20261207-081613_cft_s0", "20261207-220321_cft_ft20_md_s0"]


def m3fd(ESKI, YENI):
    from pycocotools.coco import COCO
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        cg = COCO(str(WS / "data" / "m3fd" / "sahne" / "val" / "coco.json"))
    gt = {}
    for g in cg.dataset["images"]:
        ann = cg.loadAnns(cg.getAnnIds(imgIds=[g["id"]], iscrowd=None))
        gt[g["id"]] = np.array([[x["category_id"], x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]]
                                for x in ann], float).reshape(-1, 5)
    assert sum(a.get("iscrowd", 0) for a in cg.dataset["annotations"]) == 0 and sorted(cg.getCatIds()) == list(range(6))
    sonuc, n_karsilastirma, n_fark = {}, 0, 0
    for run in M3FD_KOSUMLAR:
        dd = WS / "runs" / run / "degerlendirme"
        if not dd.exists():
            sonuc[run] = "yok"; continue
        for p in sorted(dd.glob("preds_*.json.gz")):
            T = json.load(gzip.open(p, "rt", encoding="utf-8"))["tespitler"]
            by = {}
            for r in T:
                by.setdefault(r[0], []).append([r[3], r[4], r[3] + r[5], r[4] + r[6], r[2], r[1]])
            top_e = [0, 0, 0]; top_y = [0, 0, 0]
            for gid, g in gt.items():
                det = np.array(by.get(gid, []), float).reshape(-1, 6)
                a = ESKI.fp_say(det, g); b = YENI.fp_say(det, g)
                c = YENI.fp_say(det, g, kategoriler=list(range(6)), yoksay=np.zeros((0, 5)))
                n_karsilastirma += 1
                n_fark += int(a != b) + int(a != c)
                top_e = [x + y for x, y in zip(top_e, a)]; top_y = [x + y for x, y in zip(top_y, b)]
            sonuc[f"{run}/{p.name}"] = {"eski": top_e, "yeni": top_y}
    return {"karsilastirma_goruntu_senaryo": n_karsilastirma, "fark": n_fark, "gecti": n_fark == 0 and n_karsilastirma > 0,
            "toplamlar": sonuc}


def uctan(yeni_yol):
    """ESKİ ve YENİ betik aynı ağırlıkla M3FD duman val (32 kare) × 13 senaryo, CPU (GPU görünmez)."""
    py = WS / "env" / ".venv" / "Scripts" / "python.exe"
    agirlik = WS / "runs" / "20261206-145017_yolov8_dual_s0" / "egitim" / "weights" / "best.pt"
    bolum = WS / "data" / "m3fd_duman" / "val"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONIOENCODING": "utf-8",
           "PYTHONPATH": str(WS / "scripts"), "MPLBACKEND": "Agg"}
    tmp = Path(tempfile.mkdtemp(prefix="k5_fppi_"))
    cikti = {}
    for ad, betik in (("eski", WS / "scripts" / "rakip_degerlendir.py"), ("yeni", Path(yeni_yol))):
        t0 = time.time()
        r = subprocess.run([str(py), str(betik), "--rakip", "yolov8_dual", "--repo", str(WS / "baselines" / "yolov11rgbt"),
                            "--agirlik", str(agirlik), "--bolum-dir", str(bolum), "--senaryolar", "hepsi", "--ek-senaryolar", "hepsi",
                            "--cihaz", "cpu", "--gecikme-n", "5", "--cikti", str(tmp / ad)], env=env, capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            return {"gecti": False, "hata": ad, "stderr": r.stderr[-2000:]}
        cikti[ad] = time.time() - t0
    ZAMAN = {"gecikme_ms", "gecikme_ucuca_ms", "gecikme_n", "degerlendirme_sure_sn"}
    E = {ad: {k: v for k, v in json.loads((tmp / ad / "eval_ozet.json").read_text(encoding="utf-8")).items() if k not in ZAMAN}
         for ad in ("eski", "yeni")}
    for ad in E:
        E[ad]["agirlik"] = "-"
    ozet_ayni = json.dumps(E["eski"], sort_keys=True) == json.dumps(E["yeni"], sort_keys=True)
    preds = sorted(p.name for p in (tmp / "eski").glob("preds_*.json.gz"))
    preds_ayni = all(gzip.open(tmp / "eski" / p).read() == gzip.open(tmp / "yeni" / p).read() for p in preds)
    return {"gecti": ozet_ayni and preds_ayni and len(preds) == 13, "eval_ozet_ayni_zaman_haric": ozet_ayni,
            "preds_icerik_ayni": preds_ayni, "preds_sayisi": len(preds), "sure_sn": {k: round(v, 1) for k, v in cikti.items()},
            "anahtarlar_yeni": sorted(E["yeni"]), "fp_temiz": [E[a]["senaryo"]["temiz"]["fp"] for a in ("eski", "yeni")],
            "gecici": str(tmp)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yeni", default=str(WS / "scripts" / "k5" / "_ready" / "rakip_degerlendir.py"))
    ap.add_argument("--eski", default=str(WS / "scripts" / "rakip_degerlendir.py"))
    ap.add_argument("--uctan", action="store_true")
    ap.add_argument("--cikti", default=str(WS / "results" / "analysis" / "k5_fppi_test.json"))
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ESKI, YENI = yukle("rd_eski", a.eski), yukle("rd_yeni", a.yeni)
    import hashlib
    R = {"eski": a.eski, "eski_sha256": hashlib.sha256(Path(a.eski).read_bytes()).hexdigest(),
         "yeni": a.yeni, "yeni_sha256": hashlib.sha256(Path(a.yeni).read_bytes()).hexdigest(),
         "zaman": time.strftime("%Y-%m-%dT%H:%M:%S"), "test_kumesi_kullanildi": False}
    R["birim"] = birim(ESKI, YENI)
    print("birim:", json.dumps({k: v for k, v in R["birim"].items()}, ensure_ascii=False), flush=True)
    R["m3fd_val"] = m3fd(ESKI, YENI)
    print("m3fd val:", R["m3fd_val"]["karsilastirma_goruntu_senaryo"], "karşılaştırma, fark", R["m3fd_val"]["fark"], flush=True)
    if a.uctan:
        R["uctan_cpu"] = uctan(a.yeni)
        print("uçtan uca:", json.dumps({k: v for k, v in R["uctan_cpu"].items() if k != "anahtarlar_yeni"}, ensure_ascii=False))
    R["gecti"] = R["birim"]["gecti"] and R["m3fd_val"]["gecti"] and (R.get("uctan_cpu", {"gecti": True})["gecti"])
    Path(a.cikti).parent.mkdir(parents=True, exist_ok=True)
    Path(a.cikti).write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print("GEÇTİ" if R["gecti"] else "KALDI", "→", a.cikti)
    sys.exit(0 if R["gecti"] else 1)


if __name__ == "__main__":
    main()
