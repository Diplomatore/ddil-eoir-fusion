# -*- coding: utf-8 -*-
"""K3.5 HATA KIRILIMI — sahne/val üzerinde rakip (YOLOv8n dual / RGB-only / IR-only) tahminlerinin kırılımı.

Tekrar üretilebilir: yalnız diskteki preds_*.json.gz + val coco.json + bölme listeleri okunur (yeniden çıkarım yok).
K5'te kazanan varyant için aynı betik `--kosum-deseni` ile koşulur → "önce/sonra" figürü.
TEST KÜMESİNE (sahne/test) DOKUNMAZ.

Üretilenler (--cikti, varsayılan results/):
  hata-kirilim.csv            uzun biçim: kosum, kol, seed, senaryo, kirilim, grup, sinif, metrik, deger, n
  analysis/kirilim_ozet.json    rapor için toplu sayılar (seed ortalaması/std, Lamp analizi, eğriler, bootstrap)
  analysis/goruntu_meta.csv     val+train kare meta (blok, segment, parlaklık, gece bayrağı, boyut)

Kırılımlar:
  sınıf AP50 · nesne boyutu (COCO alan: küçük<32², orta, büyük>96², özgün piksel) · val bloğu (10 segment) ·
  gündüz/gece (RGB ortalama parlaklık eşiği, aşağıda) · çözünürlük · TIDE-benzeri hata ayrışımı (güven≥0.25, IoU≥0.5) ·
  karışıklık matrisi · tespit kalibrasyonu (D-ECE, IoU≥0.5) · bozulma×sınıf · paket kaybında düşen modaliteye göre ·
  geç-füzyon (RGB-only ∪ IR-only + NMS) ve modalite-seçim kâhini (üst sınır) · seed ve görüntü/blok bootstrap gürültüsü ·
  eğitim eğrileri (results.csv).

Kullanım:
  PYTHONIOENCODING=utf-8 env/.venv/Scripts/python.exe -I scripts/analysis/hata_kirilim.py --ws .
"""
import argparse
import contextlib
import csv
import gzip
import io
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SINIFLAR = ["People", "Car", "Bus", "Motorcycle", "Lamp", "Truck"]
SENARYOLAR = ["temiz", "rgb_karartma", "ir_karartma", "paket_kaybi_p30", "paket_kaybi_p50", "gurultu",
              "bulaniklik", "sis", "ir_kontrast_kaybi"]
ALAN = {"kucuk": (0, 32 ** 2), "orta": (32 ** 2, 96 ** 2), "buyuk": (96 ** 2, 1e10)}
GECE_ESIK = 50.0   # RGB gri ortalama (0-255) < 50 → "gece/karanlık" (dağılım raporda; eşik histogram vadisinden)
FP_GUVEN = 0.25
R101 = np.linspace(0, 1, 101)


# ------------------------------------------------------------------ yardımcılar
def ws_yol(ws, *p):
    return Path(ws).joinpath(*p)


def coco_yukle(yol):
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(str(yol))


def preds_oku(yol):
    with gzip.open(yol, "rt", encoding="utf-8") as f:
        d = json.load(f)
    return [{"image_id": int(t[0]), "category_id": int(t[1]), "score": float(t[2]), "bbox": [float(v) for v in t[3:7]]}
            for t in d["tespitler"]]


class Eslesme:
    """COCOeval.evaluate() bir kez → görüntü/sınıf başına (skor, tp, yoksay) listeleri; alt küme ve bootstrap AP'si
    pycocotools accumulate ile AYNI formülle (101 nokta, zarf) hesaplanır."""

    def __init__(self, coco_gt, dets, alan="all"):
        from pycocotools.cocoeval import COCOeval
        self.img_ids = sorted(coco_gt.getImgIds())
        self.cat_ids = sorted(coco_gt.getCatIds())
        self.veri = {}  # (img, cat) -> (scores, tp, ignore_dt, npos)
        if not dets:
            for i in self.img_ids:
                for c in self.cat_ids:
                    npos = len([a for a in coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[i], catIds=[c]))])
                    self.veri[(i, c)] = (np.zeros(0), np.zeros(0, bool), np.zeros(0, bool), npos)
            return
        with contextlib.redirect_stdout(io.StringIO()):
            dt = coco_gt.loadRes(dets)
            e = COCOeval(coco_gt, dt, "bbox")
            e.params.imgIds = self.img_ids
            e.params.areaRng = [[0, 1e10]] if alan == "all" else [list(ALAN[alan])]
            e.params.areaRngLbl = [alan]
            e.evaluate()
        for ev in e.evalImgs:
            if ev is None:
                continue
            i, c = ev["image_id"], ev["category_id"]
            gi = np.asarray(ev["gtIgnore"]).astype(bool)
            npos = int((~gi).sum())
            sc = np.asarray(ev["dtScores"], float)
            if sc.size:
                tp = np.asarray(ev["dtMatches"])[0] > 0
                ig = np.asarray(ev["dtIgnore"])[0].astype(bool)
            else:
                tp = np.zeros(0, bool); ig = np.zeros(0, bool)
            self.veri[(i, c)] = (sc, tp, ig, npos)

    def ap(self, imgler=None, cat=None):
        """imgler: görüntü id listesi (TEKRAR olabilir → bootstrap). cat None → sınıf ortalaması (npos>0 olanlar)."""
        imgler = self.img_ids if imgler is None else imgler
        cats = self.cat_ids if cat is None else [cat]
        aplar = {}
        for c in cats:
            S, T, I, N = [], [], [], 0
            for i in imgler:
                v = self.veri.get((i, c))
                if v is None:
                    continue
                S.append(v[0]); T.append(v[1]); I.append(v[2]); N += v[3]
            if N == 0:
                aplar[c] = np.nan
                continue
            s = np.concatenate(S) if S else np.zeros(0)
            t = np.concatenate(T) if T else np.zeros(0, bool)
            ig = np.concatenate(I) if I else np.zeros(0, bool)
            o = np.argsort(-s, kind="mergesort")
            t, ig = t[o], ig[o]
            tps = np.cumsum(t & ~ig); fps = np.cumsum(~t & ~ig)
            rc = tps / N
            pr = tps / np.maximum(tps + fps, np.spacing(1))
            pr = pr.tolist()
            for k in range(len(pr) - 1, 0, -1):
                if pr[k] > pr[k - 1]:
                    pr[k - 1] = pr[k]
            q = np.zeros(101)
            inds = np.searchsorted(rc, R101, side="left")
            for ri, pi in enumerate(inds):
                if pi < len(pr):
                    q[ri] = pr[pi]
            aplar[c] = float(q.mean() * 100)
        if cat is not None:
            return aplar[cat]
        vals = [v for v in aplar.values() if not np.isnan(v)]
        return float(np.mean(vals)) if vals else np.nan, {SINIFLAR[c]: aplar[c] for c in cats}


def iou_mat(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    k = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return k / np.maximum(aa[:, None] + bb[None, :] - k, 1e-9)


def xyxy(b):
    return [b[0], b[1], b[0] + b[2], b[1] + b[3]]


def gt_dizi(coco_gt):
    g = defaultdict(list)
    for a in coco_gt.dataset["annotations"]:
        g[a["image_id"]].append([a["category_id"]] + xyxy(a["bbox"]) + [a["bbox"][2] * a["bbox"][3], a["id"]])
    return {i: np.array(v, float).reshape(-1, 7) for i, v in g.items()}


def det_dizi(dets, esik=0.0):
    g = defaultdict(list)
    for d in dets:
        if d["score"] >= esik:
            g[d["image_id"]].append(xyxy(d["bbox"]) + [d["score"], d["category_id"]])
    return {i: np.array(v, float).reshape(-1, 6) for i, v in g.items()}


def tide_lite(gts, dets, img_ids, esik=FP_GUVEN):
    """GT tarafı: TP / sınıf-karışıklığı / konum / kaçırma; FP tarafı: çift / yanlış-sınıf / konum / arka plan.
    Sınıf-duyarlı açgözlü eşleme (rakip_degerlendir.fp_say ile aynı), sonra eşleşmeyenler için ayrışım.
    Ayrıca karışıklık matrisi (satır GT sınıfı + 'arka plan', sütun tahmin sınıfı + 'kaçırma')."""
    D = det_dizi(dets, esik)
    gt_s = {c: defaultdict(int) for c in range(6)}
    fp_s = {c: defaultdict(int) for c in range(6)}
    km = np.zeros((7, 7), int)  # [gt 0..5, arka plan 6] x [pred 0..5, kaçırma 6]
    for i in img_ids:
        g = gts.get(i, np.zeros((0, 7))); d = D.get(i, np.zeros((0, 6)))
        d = d[np.argsort(-d[:, 4])] if len(d) else d
        gt_tp = np.zeros(len(g), bool); dt_tp = np.zeros(len(d), bool)
        iou = iou_mat(d[:, :4], g[:, 1:5]) if len(d) and len(g) else np.zeros((len(d), len(g)))
        for c in range(6):
            di = np.where(d[:, 5] == c)[0] if len(d) else []
            gi = np.where(g[:, 0] == c)[0] if len(g) else []
            for k in di:
                if len(gi) == 0:
                    break
                cand = [(iou[k, j], j) for j in gi if not gt_tp[j]]
                if not cand:
                    continue
                v, j = max(cand)
                if v >= 0.5:
                    gt_tp[j] = True; dt_tp[k] = True
        for j in range(len(g)):
            c = int(g[j, 0])
            if gt_tp[j]:
                gt_s[c]["tp"] += 1; km[c, c] += 1; continue
            col = iou[:, j] if len(d) else np.zeros(0)
            diger = [k for k in range(len(d)) if d[k, 5] != c and col[k] >= 0.5]
            ayni_zayif = [k for k in range(len(d)) if d[k, 5] == c and 0.1 <= col[k] < 0.5]
            if diger:
                gt_s[c]["sinif_karisikligi"] += 1
                km[c, int(d[max(diger, key=lambda k: col[k]), 5])] += 1
            elif ayni_zayif:
                gt_s[c]["konum"] += 1; km[c, 6] += 1
            else:
                gt_s[c]["kacirma"] += 1; km[c, 6] += 1
        for k in range(len(d)):
            if dt_tp[k]:
                continue
            c = int(d[k, 5])
            row = iou[k] if len(g) else np.zeros(0)
            ayni = [j for j in range(len(g)) if g[j, 0] == c]
            diger = [j for j in range(len(g)) if g[j, 0] != c and row[j] >= 0.5]
            if any(row[j] >= 0.5 for j in ayni):
                fp_s[c]["cift"] += 1
            elif diger:
                fp_s[c]["yanlis_sinif"] += 1
            elif any(row[j] >= 0.1 for j in ayni):
                fp_s[c]["konum"] += 1
            else:
                fp_s[c]["arka_plan"] += 1; km[6, c] += 1
    return gt_s, fp_s, km


def d_ece(gts, dets, img_ids, n_bin=10, alt=0.05):
    """Tespit kalibrasyonu: güven≥alt tespitler, sınıf-duyarlı açgözlü eşleme IoU≥0.5 ile TP; ECE = Σ |isabet−güven|·pay."""
    D = det_dizi(dets, alt)
    sc, tp = [], []
    for i in img_ids:
        g = gts.get(i, np.zeros((0, 7))); d = D.get(i, np.zeros((0, 6)))
        if not len(d):
            continue
        d = d[np.argsort(-d[:, 4])]
        iou = iou_mat(d[:, :4], g[:, 1:5]) if len(g) else np.zeros((len(d), 0))
        kul = np.zeros(len(g), bool)
        for k in range(len(d)):
            ok = False
            if len(g):
                m = (g[:, 0] == d[k, 5]) & ~kul
                if m.any():
                    v = np.where(m, iou[k], -1)
                    j = v.argmax()
                    if v[j] >= 0.5:
                        kul[j] = True; ok = True
            sc.append(d[k, 4]); tp.append(ok)
    sc, tp = np.array(sc), np.array(tp, float)
    if not len(sc):
        return np.nan, []
    kenar = np.linspace(alt, 1, n_bin + 1)
    ece, hist = 0.0, []
    for b in range(n_bin):
        m = (sc >= kenar[b]) & (sc < kenar[b + 1] if b < n_bin - 1 else sc <= 1)
        if m.sum():
            ece += m.mean() * abs(tp[m].mean() - sc[m].mean())
            hist.append([round(kenar[b], 3), int(m.sum()), round(float(sc[m].mean()), 3), round(float(tp[m].mean()), 3)])
    return float(ece), hist


def nms_birlesim(d1, d2, iou_esik=0.7):
    """Geç füzyon: iki modelin tespitlerini birleştir, sınıf başına açgözlü NMS (skor sırası)."""
    out = []
    by = defaultdict(list)
    for d in d1 + d2:
        by[(d["image_id"], d["category_id"])].append(d)
    for (i, c), L in by.items():
        L = sorted(L, key=lambda x: -x["score"])
        b = np.array([xyxy(x["bbox"]) for x in L])
        tut = np.ones(len(L), bool)
        for k in range(len(L)):
            if not tut[k]:
                continue
            out.append(L[k])
            if k + 1 < len(L):
                v = iou_mat(b[k:k + 1], b[k + 1:])[0]
                tut[k + 1:] &= v < iou_esik
        # en fazla 300/görüntü sınırı pratikte aşılmıyor (tespit≥0.01)
    return out


def kahin_secim(gts, d_rgb, d_ir, img_ids):
    """Modalite-seçim KÂHİNİ (GT kullanır → yalnız üst sınır): her görüntüde F1@0.25'i yüksek olan tek-modalite
    modelinin TÜM tespitleri alınır."""
    Dr, Di = det_dizi(d_rgb, 0), det_dizi(d_ir, 0)
    secim = {}
    for i in img_ids:
        g = gts.get(i, np.zeros((0, 7)))
        f = []
        for D in (Dr, Di):
            d = D.get(i, np.zeros((0, 6)))
            d = d[d[:, 4] >= FP_GUVEN] if len(d) else d
            tp = 0
            if len(d) and len(g):
                iou = iou_mat(d[:, :4], g[:, 1:5]); kul = np.zeros(len(g), bool)
                for k in np.argsort(-d[:, 4]):
                    m = (g[:, 0] == d[k, 5]) & ~kul
                    if m.any():
                        v = np.where(m, iou[k], -1); j = v.argmax()
                        if v[j] >= 0.5:
                            kul[j] = True; tp += 1
            f.append(2 * tp / max(len(d) + len(g), 1))
        secim[i] = "rgb" if f[0] > f[1] else "ir"
    out = [d for d in d_rgb if secim.get(d["image_id"]) == "rgb"] + [d for d in d_ir if secim.get(d["image_id"]) == "ir"]
    return out, secim


def parlaklik(yol_rgb, yol_ir):
    import cv2
    r = cv2.imread(str(yol_rgb), cv2.IMREAD_GRAYSCALE); i = cv2.imread(str(yol_ir), cv2.IMREAD_GRAYSCALE)
    r = cv2.resize(r, (128, 96), interpolation=cv2.INTER_AREA); i = cv2.resize(i, (128, 96), interpolation=cv2.INTER_AREA)
    return float(r.mean()), float(i.mean()), float(i.std())


def eme_segmentleri(ws):
    k = ws_yol(ws, "data/splits/kaynak")
    tr = [Path(x.strip()).stem for x in (k / "eme_zxsplit_train.txt").read_text().split() if x.strip()]
    te = [Path(x.strip()).stem for x in (k / "eme_zxsplit_test.txt").read_text().split() if x.strip()]
    et = {i: "tr" for i in tr}; et.update({i: "te" for i in te})
    ids = sorted(et, key=int); seg, s = {}, 0
    for n, i in enumerate(ids):
        if n > 0 and (et[ids[n - 1]] == "te" and et[i] == "tr" or int(i) != int(ids[n - 1]) + 1):
            s += 1
        seg[int(i)] = s
    return seg


def hamming(a, b):
    return bin(int(a, 16) ^ int(b, 16)).count("1")


# ------------------------------------------------------------------ ana
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ws", default=".")
    ap.add_argument("--kosum-deseni", default=r"^\d{8}-\d{6}_yolov8_(rgb|ir|dual)_s\d$",
                    help="runs/ altındaki koşum adları için regex (kuyruk k3-yolo-v3 config'iyle süzülür)")
    ap.add_argument("--kuyruk", default="k3-yolo-v3")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--cikti", default="sonuclar")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ws = Path(a.ws).resolve()
    out_dir = ws / a.cikti; (out_dir / "analysis").mkdir(parents=True, exist_ok=True)
    val_dir = ws / "data/m3fd/sahne/val"; tr_dir = ws / "data/m3fd/sahne/train"
    coco_gt = coco_yukle(val_dir / "coco.json")
    img_ids = sorted(coco_gt.getImgIds())
    gts = gt_dizi(coco_gt)
    rng = np.random.default_rng(0)

    # ---- kare meta (val + train): blok, segment, parlaklık, boyut
    meta_yol = out_dir / "analysis/goruntu_meta.csv"
    seg = eme_segmentleri(ws)
    bm = json.loads((ws / "data/splits/m3fd_bolme_meta.json").read_text(encoding="utf-8"))["sahne"]["val_bloklari_ilk_son_n"]
    blok = {}
    for k, (ilk, son, n) in enumerate(bm):
        for i in range(int(ilk), int(son) + 1):
            blok[i] = f"B{k + 1:02d}:{ilk}-{son}"
    coco_tr = coco_yukle(tr_dir / "coco.json")
    meta = {}
    if meta_yol.exists():
        for r in csv.DictReader(meta_yol.open(encoding="utf-8")):
            meta[(r["bolum"], int(r["id"]))] = r
    else:
        for bolum, C, d in (("val", coco_gt, val_dir), ("train", coco_tr, tr_dir)):
            for g in C.dataset["images"]:
                rm, im, isd = parlaklik(d / "images_rgb" / g["file_name"], d / "images_ir" / g["file_name"])
                meta[(bolum, g["id"])] = {"bolum": bolum, "id": g["id"], "blok": blok.get(g["id"], ""),
                                          "segment": seg.get(g["id"], -1), "w": g["width"], "h": g["height"],
                                          "rgb_parlaklik": round(rm, 2), "ir_parlaklik": round(im, 2), "ir_std": round(isd, 2)}
        with meta_yol.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(next(iter(meta.values())).keys())); w.writeheader()
            for r in meta.values():
                w.writerow(r)
    for r in meta.values():
        r["gece"] = float(r["rgb_parlaklik"]) < GECE_ESIK
    vmeta = {i: meta[("val", i)] for i in img_ids}

    # ---- koşumlar
    kosumlar = []
    for d in sorted((ws / "runs").iterdir()):
        if not re.match(a.kosum_deseni, d.name) or not (d / "metrics.json").exists():
            continue
        try:
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        except Exception:
            continue
        if a.kuyruk and cfg.get("kuyruk") != a.kuyruk:
            continue
        m = re.search(r"_yolov8_(rgb|ir|dual)_s(\d)$", d.name)
        kosumlar.append({"ad": d.name, "kol": m.group(1), "seed": int(m.group(2)), "dir": d})
    print(f"[kirilim] {len(kosumlar)} koşum: {[k['ad'] for k in kosumlar]}")

    satirlar = []

    def yaz(k, senaryo, kirilim, grup, sinif, metrik, deger, n=""):
        satirlar.append([k["ad"] if isinstance(k, dict) else k, k["kol"] if isinstance(k, dict) else "",
                         k["seed"] if isinstance(k, dict) else "", senaryo, kirilim, grup, sinif, metrik,
                         None if deger is None or (isinstance(deger, float) and np.isnan(deger)) else round(float(deger), 4), n])

    gruplar = {
        "blok": defaultdict(list), "gece": defaultdict(list), "cozunurluk": defaultdict(list)}
    for i in img_ids:
        gruplar["blok"][vmeta[i]["blok"]].append(i)
        gruplar["gece"]["gece" if vmeta[i]["gece"] else "gunduz"].append(i)
        gruplar["cozunurluk"][f"{vmeta[i]['w']}x{vmeta[i]['h']}"].append(i)

    # paket kaybında düşen modalite (bozulma.py deterministik RNG ile birebir)
    sys.path.insert(0, str(ws / "scripts"))
    from bozulma import _rng  # noqa: E402
    dusen = {s: {i: ("rgb" if _rng(0, s, i).integers(0, 2) == 0 else "ir") for i in img_ids}
             for s in ("paket_kaybi_p30", "paket_kaybi_p50")}

    O = {"kosumlar": [k["ad"] for k in kosumlar], "gece_esik": GECE_ESIK}
    preds_cache = {}
    tum = defaultdict(dict)  # tum[ad][anahtar] = değer
    for k in kosumlar:
        for s in SENARYOLAR:
            p = k["dir"] / "degerlendirme" / f"preds_{s}.json.gz"
            if not p.exists():
                continue
            dets = preds_oku(p)
            if s in ("temiz", "ir_karartma", "rgb_karartma"):
                preds_cache[(k["ad"], s)] = dets
            E = Eslesme(coco_gt, dets)
            m, sin = E.ap()
            yaz(k, s, "hepsi", "hepsi", "hepsi", "ap50", m, len(img_ids))
            tum[k["ad"]][f"{s}|map50"] = m
            for c, v in sin.items():
                yaz(k, s, "sinif", "hepsi", c, "ap50", v)
                tum[k["ad"]][f"{s}|ap50|{c}"] = v
            if s in dusen:
                for mod in ("rgb", "ir"):
                    alt = [i for i in img_ids if dusen[s][i] == mod]
                    v, _ = E.ap(alt)
                    yaz(k, s, "dusen_modalite", mod, "hepsi", "ap50", v, len(alt))
                    tum[k["ad"]][f"{s}|dusen_{mod}"] = v
                    vt, _ = Eslesme_cache_temiz[k["ad"]].ap(alt) if k["ad"] in Eslesme_cache_temiz else (np.nan, None)
                    tum[k["ad"]][f"temiz|altkume_dusen_{s}_{mod}"] = vt
            if s == "temiz":
                Eslesme_cache_temiz[k["ad"]] = E
                for kir, G in gruplar.items():
                    for gname, alt in G.items():
                        v, sin2 = E.ap(alt)
                        yaz(k, s, kir, gname, "hepsi", "ap50", v, len(alt))
                        tum[k["ad"]][f"temiz|{kir}|{gname}"] = v
                        for c, vv in sin2.items():
                            yaz(k, s, kir, gname, c, "ap50", vv)
                            tum[k["ad"]][f"temiz|{kir}|{gname}|{c}"] = vv
                for al in ALAN:
                    Ea = Eslesme(coco_gt, dets, alan=al)
                    v, sin3 = Ea.ap()
                    yaz(k, s, "boyut", al, "hepsi", "ap50", v)
                    tum[k["ad"]][f"temiz|boyut|{al}"] = v
                    for c, vv in sin3.items():
                        yaz(k, s, "boyut", al, c, "ap50", vv)
                        tum[k["ad"]][f"temiz|boyut|{al}|{c}"] = vv
                # alternatif seçim metrikleri
                for ad_, cs in (("map50_5sinif_lampsiz", [0, 1, 2, 3, 5]), ("map50_yaygin_people_car", [0, 1]),
                                ("map50_nadir_bus_moto_truck", [2, 3, 5])):
                    v = float(np.nanmean([sin[SINIFLAR[c]] for c in cs]))
                    yaz(k, s, "alternatif", ad_, "hepsi", "ap50", v)
                    tum[k["ad"]][f"temiz|{ad_}"] = v
                gt_s, fp_s, km = tide_lite(gts, dets, img_ids)
                tum[k["ad"]]["tide_gt"] = {SINIFLAR[c]: dict(gt_s[c]) for c in range(6)}
                tum[k["ad"]]["tide_fp"] = {SINIFLAR[c]: dict(fp_s[c]) for c in range(6)}
                tum[k["ad"]]["karisiklik"] = km.tolist()
                for c in range(6):
                    for t, v in gt_s[c].items():
                        yaz(k, s, "tide_gt", t, SINIFLAR[c], "sayi", v)
                    for t, v in fp_s[c].items():
                        yaz(k, s, "tide_fp", t, SINIFLAR[c], "sayi", v)
                ece, hist = d_ece(gts, dets, img_ids)
                tum[k["ad"]]["d_ece"] = ece; tum[k["ad"]]["d_ece_hist"] = hist
                yaz(k, s, "kalibrasyon", "d_ece", "hepsi", "ece", ece)
        print(f"[kirilim] {k['ad']} tamam", flush=True)

    # metrics.json ile tutarlılık (preds score≥0.01 kesik → küçük fark beklenir)
    O["metrics_tutarlilik"] = {k["ad"]: {"metrics_json": json.loads((k["dir"] / "metrics.json").read_text())["val_map50"],
                                         "preds_yeniden": tum[k["ad"]]["temiz|map50"]} for k in kosumlar}

    # ---- seed ortalamaları
    def ort_std(kol, anahtar):
        v = [tum[k["ad"]].get(anahtar, np.nan) for k in kosumlar if k["kol"] == kol]
        v = np.array([x for x in v if x is not None], float)
        return [float(np.nanmean(v)), float(np.nanstd(v, ddof=1)) if np.sum(~np.isnan(v)) > 1 else np.nan, int(np.sum(~np.isnan(v)))]
    anahtarlar = sorted({x for k in kosumlar for x, v in tum[k["ad"]].items() if isinstance(v, (int, float))})
    O["seed_ozet"] = {kol: {an: ort_std(kol, an) for an in anahtarlar} for kol in ("rgb", "ir", "dual")}
    O["tide"] = {k["ad"]: {"gt": tum[k["ad"]]["tide_gt"], "fp": tum[k["ad"]]["tide_fp"], "karisiklik": tum[k["ad"]]["karisiklik"]}
                 for k in kosumlar}
    O["d_ece"] = {k["ad"]: [tum[k["ad"]]["d_ece"], tum[k["ad"]]["d_ece_hist"]] for k in kosumlar}

    # ---- geç füzyon ve kâhin (seed eşli RGB s_i + IR s_i)
    O["gec_fuzyon"] = {}
    for sd in sorted({k["seed"] for k in kosumlar}):
        kr = next((k for k in kosumlar if k["kol"] == "rgb" and k["seed"] == sd), None)
        ki = next((k for k in kosumlar if k["kol"] == "ir" and k["seed"] == sd), None)
        kd = next((k for k in kosumlar if k["kol"] == "dual" and k["seed"] == sd), None)
        if not (kr and ki):
            continue
        r = {}
        for s in ("temiz", "ir_karartma", "rgb_karartma"):
            dr, di = preds_cache[(kr["ad"], s)], preds_cache[(ki["ad"], s)]
            birl = nms_birlesim(dr, di)
            m, sin = Eslesme(coco_gt, birl).ap()
            r[f"{s}|union_nms"] = [m, sin]
            yaz(f"gecfuzyon_s{sd}", s, "gec_fuzyon", "union_nms", "hepsi", "ap50", m)
        kh, secim = kahin_secim(gts, preds_cache[(kr["ad"], "temiz")], preds_cache[(ki["ad"], "temiz")], img_ids)
        m, sin = Eslesme(coco_gt, kh).ap()
        r["temiz|kahin_secim"] = [m, sin]
        r["kahin_rgb_secilen_kare"] = sum(1 for v in secim.values() if v == "rgb")
        r["kahin_rgb_secilen_gece"] = sum(1 for i, v in secim.items() if v == "rgb" and vmeta[i]["gece"])
        r["kahin_rgb_secilen_gunduz"] = sum(1 for i, v in secim.items() if v == "rgb" and not vmeta[i]["gece"])
        yaz(f"kahin_s{sd}", "temiz", "gec_fuzyon", "kahin_secim", "hepsi", "ap50", m)
        O["gec_fuzyon"][f"s{sd}"] = r

    # ---- bootstrap: değerlendirme örnekleme gürültüsü (sabit model) + eşli fark
    O["bootstrap"] = {}
    blok_ids = defaultdict(list)
    for i in img_ids:
        blok_ids[vmeta[i]["blok"]].append(i)
    bl = list(blok_ids)
    for sd in sorted({k["seed"] for k in kosumlar}):
        kd = next((k for k in kosumlar if k["kol"] == "dual" and k["seed"] == sd), None)
        ki = next((k for k in kosumlar if k["kol"] == "ir" and k["seed"] == sd), None)
        if not (kd and ki):
            continue
        Ed, Ei = Eslesme_cache_temiz[kd["ad"]], Eslesme_cache_temiz[ki["ad"]]
        res = {"goruntu": [], "blok": []}
        for _ in range(a.bootstrap):
            ornek = list(rng.choice(img_ids, size=len(img_ids), replace=True))
            res["goruntu"].append((Ed.ap(ornek)[0], Ei.ap(ornek)[0]))
            bs = rng.choice(len(bl), size=len(bl), replace=True)
            ornek_b = [i for b in bs for i in blok_ids[bl[b]]]
            res["blok"].append((Ed.ap(ornek_b)[0], Ei.ap(ornek_b)[0]))
        oz = {}
        for t, L in res.items():
            L = np.array(L)
            fark = L[:, 0] - L[:, 1]
            oz[t] = {"dual_std": float(np.nanstd(L[:, 0])), "ir_std": float(np.nanstd(L[:, 1])),
                     "fark_ort": float(np.nanmean(fark)), "fark_std": float(np.nanstd(fark)),
                     "fark_ci95": [float(np.nanpercentile(fark, 2.5)), float(np.nanpercentile(fark, 97.5))]}
        O["bootstrap"][f"s{sd}"] = oz
        print(f"[kirilim] bootstrap s{sd} tamam", flush=True)

    # ---- Lamp analizi
    L = {}
    lamp_val = [a_ for a_ in coco_gt.dataset["annotations"] if a_["category_id"] == 4]
    lamp_tr = [a_ for a_ in coco_tr.dataset["annotations"] if a_["category_id"] == 4]

    def boy_ozet(anns):
        ar = np.array([x["bbox"][2] * x["bbox"][3] for x in anns]); hh = np.array([x["bbox"][3] for x in anns])
        ww = np.array([x["bbox"][2] for x in anns])
        return {"n": len(anns), "alan_medyan": float(np.median(ar)) if len(ar) else None,
                "alan_p10_p90": [float(np.percentile(ar, 10)), float(np.percentile(ar, 90))] if len(ar) else None,
                "h_medyan": float(np.median(hh)) if len(hh) else None, "w_medyan": float(np.median(ww)) if len(ww) else None,
                "kucuk_oran": float(np.mean(ar < 32 ** 2)) if len(ar) else None,
                "en_boy_medyan(h/w)": float(np.median(hh / np.maximum(ww, 1))) if len(hh) else None}
    L["val_boyut"] = boy_ozet(lamp_val); L["train_boyut"] = boy_ozet(lamp_tr)
    L["val_blok_dagilimi"] = dict(sorted(defaultdict(int, {}).items()))
    bd = defaultdict(int)
    for x in lamp_val:
        bd[vmeta[x["image_id"]]["blok"]] += 1
    L["val_blok_dagilimi"] = dict(bd)
    L["val_lamp_kare_gece_orani"] = float(np.mean([vmeta[x["image_id"]]["gece"] for x in lamp_val]))
    L["train_lamp_kare_gece_orani"] = float(np.mean([meta[("train", x["image_id"])]["gece"] for x in lamp_tr]))
    trseg = defaultdict(int)
    for x in lamp_tr:
        trseg[int(meta[("train", x["image_id"])]["segment"])] += 1
    L["train_lamp_segment_sayisi"] = len(trseg)
    L["train_lamp_en_yogun_5_segment"] = sorted(trseg.items(), key=lambda t: -t[1])[:5]
    # pHash: val lamp karelerinin en yakın train (lamp içeren) karesine mesafesi
    ph = {int(r["id"]): (r["phash_vis"], r["phash_ir"]) for r in csv.DictReader((ws / "data/splits/m3fd_phash.csv").open())}
    tr_lamp_img = sorted({x["image_id"] for x in lamp_tr}); tr_all = sorted(coco_tr.getImgIds())
    vl_img = sorted({x["image_id"] for x in lamp_val})
    L["val_lamp_kare_nn_phash_rgb_lampli_train_medyan"] = float(np.median([min(hamming(ph[i][0], ph[j][0]) for j in tr_lamp_img) for i in vl_img]))
    L["val_lamp_kare_nn_phash_rgb_tum_train_medyan"] = float(np.median([min(hamming(ph[i][0], ph[j][0]) for j in tr_all) for i in vl_img]))
    # tahminler: her val Lamp GT için dual temiz (her seed) en iyi Lamp IoU ve skoru; başka sınıf IoU≥0.5
    L["gt_tahmin"] = {}
    for k in kosumlar:
        D = det_dizi(preds_cache[(k["ad"], "temiz")], 0.0)
        iou_l, skor_l, diger = [], [], 0
        for x in lamp_val:
            d = D.get(x["image_id"], np.zeros((0, 6)))
            gb = np.array([xyxy(x["bbox"])])
            dl = d[d[:, 5] == 4] if len(d) else d
            if len(dl):
                v = iou_mat(dl[:, :4], gb)[:, 0]; j = v.argmax()
                iou_l.append(float(v[j])); skor_l.append(float(dl[j, 4]))
            else:
                iou_l.append(0.0); skor_l.append(0.0)
            do = d[d[:, 5] != 4] if len(d) else d
            if len(do) and (iou_mat(do[:, :4], gb)[:, 0] >= 0.5).any():
                diger += 1
        iou_l, skor_l = np.array(iou_l), np.array(skor_l)
        Dl = det_dizi(preds_cache[(k["ad"], "temiz")], FP_GUVEN)
        n_lamp25 = sum(int((v[:, 5] == 4).sum()) for v in Dl.values())
        L["gt_tahmin"][k["ad"]] = {"iou>=0.5_herhangi_skor": float(np.mean(iou_l >= 0.5)),
                                   "iou>=0.5_ve_skor>=0.25": float(np.mean((iou_l >= 0.5) & (skor_l >= 0.25))),
                                   "iou_0.1-0.5": float(np.mean((iou_l >= 0.1) & (iou_l < 0.5))),
                                   "hic_lamp_tahmini_yok_yakininda(iou<0.1)": float(np.mean(iou_l < 0.1)),
                                   "baska_sinif_iou>=0.5": diger / len(lamp_val),
                                   "lamp_tahmin_sayisi_c25": n_lamp25,
                                   "eslesen_skor_medyan": float(np.median(skor_l[iou_l >= 0.5])) if (iou_l >= 0.5).any() else None}
    O["lamp"] = L

    # ---- sınıf × blok GT sayıları (val) ve sınıf × gece (val/train)
    sb = defaultdict(lambda: defaultdict(int))
    for x in coco_gt.dataset["annotations"]:
        sb[vmeta[x["image_id"]]["blok"]][SINIFLAR[x["category_id"]]] += 1
    O["val_blok_sinif_sayilari"] = {b: dict(v) for b, v in sb.items()}
    O["val_blok_kare"] = {b: len(v) for b, v in blok_ids.items()}
    O["val_blok_gece_orani"] = {b: float(np.mean([vmeta[i]["gece"] for i in v])) for b, v in blok_ids.items()}
    O["val_blok_rgb_parlaklik_medyan"] = {b: float(np.median([float(vmeta[i]["rgb_parlaklik"]) for i in v])) for b, v in blok_ids.items()}
    for bolum, C in (("val", coco_gt), ("train", coco_tr)):
        gc = defaultdict(lambda: [0, 0])
        for x in C.dataset["annotations"]:
            gc[SINIFLAR[x["category_id"]]][1 if meta[(bolum, x["image_id"])]["gece"] else 0] += 1
        O[f"{bolum}_sinif_gunduz_gece"] = dict(gc)
        O[f"{bolum}_gece_kare_orani"] = float(np.mean([meta[(bolum, g)]["gece"] for g in C.getImgIds()]))
        bo = defaultdict(lambda: [0, 0, 0])
        for x in C.dataset["annotations"]:
            ar = x["bbox"][2] * x["bbox"][3]
            bo[SINIFLAR[x["category_id"]]][0 if ar < 32 ** 2 else (1 if ar < 96 ** 2 else 2)] += 1
        O[f"{bolum}_sinif_boyut_kucuk_orta_buyuk"] = dict(bo)
    pr = np.array([float(meta[("val", i)]["rgb_parlaklik"]) for i in img_ids])
    ptr = np.array([float(meta[("train", i)]["rgb_parlaklik"]) for i in coco_tr.getImgIds()])
    O["parlaklik_hist"] = {"kenar": list(range(0, 260, 20)), "val": np.histogram(pr, bins=range(0, 260, 20))[0].tolist(),
                           "train": np.histogram(ptr, bins=range(0, 260, 20))[0].tolist()}

    # ---- eğitim eğrileri
    E_ = {}
    for k in kosumlar + [{"ad": "20261206-092116_yolov8_dual_kalib_v2_s0", "dir": ws / "runs/20261206-092116_yolov8_dual_kalib_v2_s0"}]:
        rc = k["dir"] / "egitim/results.csv"
        if not rc.exists():
            continue
        rows = list(csv.DictReader(rc.open()))
        rows = [{kk.strip(): float(v) for kk, v in r.items()} for r in rows]
        vl = np.array([r["val/box_loss"] + r["val/cls_loss"] + r["val/dfl_loss"] for r in rows])
        tl = np.array([r["train/box_loss"] + r["train/cls_loss"] + r["train/dfl_loss"] for r in rows])
        mp = np.array([r["metrics/mAP50(B)"] for r in rows]) * 100
        ep = np.array([r["epoch"] for r in rows])
        sec = lambda e: {"ep": int(e), "val_kayip": round(float(vl[ep == e][0]), 3), "egitim_kayip": round(float(tl[ep == e][0]), 3),
                         "map50_ic": round(float(mp[ep == e][0]), 2), "val_cls": round(float(rows[int(e) - 1]["val/cls_loss"]), 3),
                         "egitim_cls": round(float(rows[int(e) - 1]["train/cls_loss"]), 3)} if (ep == e).any() else None
        E_[k["ad"]] = {"min_val_kayip_ep": int(ep[vl.argmin()]), "min_val_kayip": round(float(vl.min()), 3),
                       "en_iyi_map_ep": int(ep[mp.argmax()]), "en_iyi_map_ic": round(float(mp.max()), 2),
                       "noktalar": [sec(e) for e in (10, 20, 30, 50, 75, 100, 200, 300) if (ep == e).any()],
                       "son10_map_std": round(float(mp[-10:].std()), 2),
                       "ep20_100_val_kayip_degisim": round(float(vl[ep == 100][0] - vl[ep == 20][0]), 3) if (ep == 100).any() else None}
    O["egriler"] = E_

    # ---- ezber denetimi (varsa; scripts/analysis/kos_ezber çıktıları)
    ez = {}
    for p in sorted((ws / "cache/analysis/eval").glob("*/eval_ozet.json")):
        ez[p.parent.name] = json.loads(p.read_text(encoding="utf-8"))["senaryo"]["temiz"]
    O["ezber"] = ez
    # kalib_v2 modeli sahne val'de: lit8020 train'de olan / olmayan val kareleri
    kp = ws / "cache/analysis/eval/sahneval_kalib_v2/preds_temiz.json.gz"
    if kp.exists():
        trl = {int(x.strip()) for x in (ws / "data/splits/m3fd_lituyum8020_train.txt").read_text().split() if x.strip()}
        Ek = Eslesme(coco_gt, preds_oku(kp))
        ic = [i for i in img_ids if i in trl]; dis = [i for i in img_ids if i not in trl]
        O["kalib_v2_sahneval"] = {"hepsi": Ek.ap(), "lit8020_trainde": [Ek.ap(ic), len(ic)], "lit8020_testte": [Ek.ap(dis), len(dis)]}

    # ---- yaz
    with (out_dir / "hata-kirilim.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kosum", "kol", "seed", "senaryo", "kirilim", "grup", "sinif", "metrik", "deger", "n"])
        w.writerows(satirlar)
    (out_dir / "analysis/kirilim_ozet.json").write_text(json.dumps(O, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"[kirilim] yazıldı: {out_dir / 'hata-kirilim.csv'} ({len(satirlar)} satır), {out_dir / 'analysis/kirilim_ozet.json'}")


Eslesme_cache_temiz = {}

if __name__ == "__main__":
    main()
