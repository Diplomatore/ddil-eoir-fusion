# -*- coding: utf-8 -*-
"""Ortak DEĞERLENDİRİCİ — CFT ve YOLOv8 (dual/rgb/ir) AYNI boru hattından geçer:

  oku (RGB BGR, IR gri) → rakibin KENDİ doğrulama yeniden-boyutlaması (uzun kenar = imgsz; CFT: INTER_AREA küçültmede,
  çatal: INTER_LINEAR) → bozulma.boz(...) (model-girdi ölçeğinde, deterministik) → rakibin KENDİ letterbox'ı (rect
  doğrulama şekli: ceil(oran·imgsz/32 + 0.5)·32, dolgu 114, scaleup yok) → ileri geçiş (FP32) → rakibin KENDİ NMS'i
  (CFT test.py: conf 0.001, IoU 0.6, multi_label; çatal val: conf 0.001, IoU 0.7, multi_label, max_det 300)
  → kutular özgün piksel koordinatına → pycocotools (K2'nin COCO json'ı; DAMSDet ile aynı değerlendirici ailesi).

Ek ölçüler: sınıf başına AP50; sabit güven eşiğinde (0.25) FP sayısı / FPPI / duyarlılık (IoU≥0.5, sınıf-duyarlı
açgözlü eşleme); batch-1 gecikme (ileri+NMS, CUDA senkron, ilk 10 ısınma sonrası medyan; ayrıca önişleme dahil uçtan uca).

Bu betik rakibin kendi ortamında (sys.path'e repo) AYRI süreçte koşar: CFT `models/utils` paketleri ile çatalın
`ultralytics`'i aynı süreçte çakışır.

Kullanım:
  python rakip_degerlendir.py --rakip yolov8_dual --repo baselines/yolov11rgbt --agirlik best.pt \
      --bolum-dir data/m3fd/sahne/val --imgsz 640 --senaryolar hepsi --cikti RUN/degerlendirme

H11 (2026-12-08) SEÇMELİ ek dolgu senaryoları (bozulma.EK_SENARYOLAR: paket_kaybi_p{30,50}_{gri,satir}): `--ek-senaryolar
hepsi|<liste>` ile ya da adlarıyla `--senaryolar` içinde istenir; 'hepsi' YALNIZ 9 ana senaryodur (değişmedi). Ek senaryo
koşulunca eval_ozet.json'a `bozulma_ek_surum` yazılır. Bayrak verilmezse davranış ve çıktılar öncekiyle aynı.
H14 (2026-12-09): ek senaryo `paket_kaybi_p{30,50}_zaman` (zamansal kopya) yalnız ADIYLA istenir (`--ek-senaryolar hepsi` H11'in
4 senaryosu olarak KALIR: bozulma.EK_H11). Zaman senaryosu istenince komşu eşlemesi `--komsu-esleme` (vars.
data/splits/m3fd_sahne_val_komsu.json) okunur; komşu görüntü aynı bölümden, uyarlayıcının KENDİ `boyutla`'sıyla model ölçeğine
getirilip bozulma.zaman_kaynagi_ayarla ile verilir; eval_ozet.json'a `komsu_esleme_sha256`.
K5 (2026-12-09) OOD FPPI düzeltmesi: bölümün coco.json'unda GT kategorileri model sınıflarının alt kümesiyse (LLVIP: People;
FLIR: People, Car) ya da iscrowd=1 yok-sayma bölgesi varsa (FLIR bicycle/dog) `fp_say` GT dışı sınıf tahminlerini saymaz ve
crowd bölgesine düşen eşleşmemiş tahmini FP saymaz; crowd duyarlılık paydasına girmez; eval_ozet.json'a `fp_kurali` yazılır.
M3FD (6 kategori, crowd 0) için kod yolu ESKİ çağrıdır → sayılar ve eval_ozet.json anahtarları değişmez
(scripts/k5/test_fppi_ood.py: birim + M3FD val preds bayt-aynılık + uçtan uca CPU duman). mAP tarafı zaten doğruydu (pycocotools).
"""
import argparse
import contextlib
import gzip
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Y1/Y6 (baselines/PATCHES.md): kaldırılmış numpy takma adları (aynı davranış) — np.object yalnız yoksa eklenir
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
for _ad, _tip in (("int", int), ("float", float), ("bool", bool)):  # CFT eski numpy takma adları
    if not hasattr(np, _ad):
        setattr(np, _ad, _tip)

import cv2  # noqa: E402

BURADA = Path(__file__).resolve().parent
sys.path.insert(0, str(BURADA))
from bozulma import SENARYOLAR, SURUM as BOZULMA_SURUM, boz  # noqa: E402
from bozulma import EK_SENARYOLAR, EK_SURUM as BOZULMA_EK_SURUM  # noqa: E402  (H11 dolgu duyarlılığı; seçmeli)
from bozulma import EK_H11  # noqa: E402  (--ek-senaryolar 'hepsi' = H11'in 4 senaryosu; H14 zaman yalnız adıyla)

SINIFLAR = ["People", "Car", "Bus", "Motorcycle", "Lamp", "Truck"]
FP_GUVEN = 0.25
KAYIT_GUVEN = 0.01  # preds.json.gz'ye yazılan alt güven (hata analizi için; mAP tam listeyle hesaplanır)


def val_sekli(h0, w0, imgsz, stride=32, pad=0.5):
    """YOLOv5/Ultralytics rect doğrulama 'batch_shapes' formülünün tek-görüntü hâli."""
    ar = h0 / w0
    sekil = [ar, 1.0] if ar < 1 else ([1.0, 1.0 / ar] if ar > 1 else [1.0, 1.0])
    return tuple(int(x) for x in (np.ceil(np.array(sekil) * imgsz / stride + pad).astype(int) * stride))


# ------------------------------------------------------------------ uyarlayıcılar
class CftUyarlayici:
    ad = "cft"

    def __init__(self, repo, agirlik, cihaz):
        sys.path.insert(0, str(Path(repo).resolve()))
        import torch
        from models.experimental import attempt_load
        from utils.datasets import letterbox
        from utils.general import non_max_suppression
        self.torch, self.letterbox, self.nms = torch, letterbox, non_max_suppression
        self.cihaz = torch.device(cihaz)
        self.model = attempt_load(str(agirlik), map_location=self.cihaz).float().eval()
        self.stride = max(int(self.model.stride.max()), 32)
        self.param = int(sum(p.numel() for p in self.model.parameters()))

    def boyutla(self, rgb, ir, imgsz):  # utils/datasets.py load_image_rgb_ir (augment=False)
        h0, w0 = rgb.shape[:2]
        r = imgsz / max(h0, w0)
        if r != 1:
            interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR
            boy = (int(w0 * r), int(h0 * r))
            rgb, ir = cv2.resize(rgb, boy, interpolation=interp), cv2.resize(ir, boy, interpolation=interp)
        return rgb, ir

    def girdi(self, rgb, ir, sekil):
        ir3 = cv2.merge([ir, ir, ir])  # CFT IR'ı cv2.imread ile 3 kanal okur
        a, _, pad = self.letterbox(rgb, sekil, auto=False, scaleup=False)
        b, _, _ = self.letterbox(ir3, sekil, auto=False, scaleup=False)
        t = self.torch
        xa = t.from_numpy(np.ascontiguousarray(a[:, :, ::-1].transpose(2, 0, 1))).to(self.cihaz).float()[None] / 255.0
        xb = t.from_numpy(np.ascontiguousarray(b[:, :, ::-1].transpose(2, 0, 1))).to(self.cihaz).float()[None] / 255.0
        return (xa, xb), pad

    def ileri(self, x):
        with self.torch.no_grad():
            out = self.model(x[0], x[1])[0]
            det = self.nms(out, conf_thres=0.001, iou_thres=0.6, multi_label=True)[0]
        return det


class RgbtUyarlayici:
    def __init__(self, repo, agirlik, cihaz, kol):
        repo = str(Path(repo).resolve())
        sys.path.insert(0, repo)
        import torch
        import ultralytics
        if not os.path.abspath(ultralytics.__file__).startswith(repo):
            raise SystemExit(f"HATA: ultralytics çataldan değil: {ultralytics.__file__}")
        from ultralytics.data.augment import LetterBox
        from ultralytics.nn.tasks import attempt_load_one_weight
        from ultralytics.utils import ops
        self.torch, self.LetterBox, self.ops, self.kol = torch, LetterBox, ops, kol
        self.ad = f"yolov8_{kol}"
        self.cihaz = torch.device(cihaz)
        model, _ = attempt_load_one_weight(str(agirlik), device=self.cihaz, inplace=True, fuse=True)
        self.model = model.float().eval()
        self.stride = max(int(self.model.stride.max()), 32)
        self.nc = int(getattr(self.model, "nc", len(SINIFLAR)))
        self.param = int(sum(p.numel() for p in self.model.parameters()))

    def boyutla(self, rgb, ir, imgsz):  # çatal ultralytics/data/base.py load_image (rect_mode=True)
        h0, w0 = rgb.shape[:2]
        r = imgsz / max(h0, w0)
        if r != 1:
            boy = (min(int(np.ceil(w0 * r)), imgsz), min(int(np.ceil(h0 * r)), imgsz))
            rgb = cv2.resize(rgb, boy, interpolation=cv2.INTER_LINEAR)
            ir = cv2.resize(ir, boy, interpolation=cv2.INTER_LINEAR)
        return rgb, ir

    def girdi(self, rgb, ir, sekil):
        if self.kol == "dual":
            b, g, r = cv2.split(rgb)
            im = cv2.merge((b, g, r, ir))               # base.py _merge_channels
        elif self.kol == "rgb":
            im = rgb
        else:
            im = cv2.merge([ir, ir, ir])                # IR PNG 3 kanal okunur (use_simotm=RGB)
        lb = self.LetterBox(new_shape=sekil, auto=False, scaleup=False)
        im = lb(image=im)
        pad = None  # dolgu ana döngüde (sekil - yeniden boyut)/2 olarak hesaplanır (LetterBox center=True)
        if im.shape[2] == 4:                            # augment.py Format._format_img: ilk 3 kanal BGR→RGB, IR aynen
            ch = np.concatenate((im.transpose(2, 0, 1)[:3][::-1], im.transpose(2, 0, 1)[3:]), axis=0)
        else:
            ch = im.transpose(2, 0, 1)[::-1]
        x = self.torch.from_numpy(np.ascontiguousarray(ch)).to(self.cihaz).float()[None] / 255.0
        return x, pad

    def ileri(self, x):
        with self.torch.no_grad():
            p = self.model(x)
            p = p[0] if isinstance(p, (list, tuple)) else p
            det = self.ops.non_max_suppression(p, 0.001, 0.7, multi_label=True, max_det=300, nc=self.nc)[0]
        return det


def uyarlayici_kur(rakip, repo, agirlik, cihaz):
    if rakip == "cft":
        return CftUyarlayici(repo, agirlik, cihaz)
    return RgbtUyarlayici(repo, agirlik, cihaz, rakip.split("_", 1)[1])


# ------------------------------------------------------------------ ölçüm yardımcıları
def iou_matris(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return kes / np.maximum(aa[:, None] + bb[None, :] - kes, 1e-9)


def ioa_matris(a, b):
    """a (n,4) tespit, b (k,4) yok-sayma bölgesi → kesişim / TESPİT alanı (pycocotools iscrowd=1 tanımı)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return kes / np.maximum(aa[:, None], 1e-9)


def fp_say(det, gt, esik=FP_GUVEN, iou_esik=0.5, kategoriler=None, yoksay=None):
    """det: (n,6) xyxy,conf,cls; gt: (m,5) cls,xyxy. Dönüş (tp, fp, gt_sayisi).

    K5 OOD düzeltmesi (2026-12-09; varsayılanlar ESKİ davranış — iki argüman da None iken kod yolu ve sonuç değişmez):
      kategoriler: değerlendirilen GT kategori kimlikleri (coco.json 'categories'); verilirse bu kümede OLMAYAN sınıfın
                   tahminleri sayılmaz (pycocotools catIds davranışı; LLVIP'te Car/Bus/..., FLIR'de Bus/Motorcycle/... tahminleri).
      yoksay:      (k,5) cls,xyxy iscrowd=1 bölgeleri (FLIR bicycle/dog; ood_hazirla her ortak kategori için bir kopya yazar).
                   gt'ye DAHİL EDİLMEZ (gt_sayisi'na girmez); hiçbir GT ile eşleşmeyen tahmin, aynı sınıftaki bir bölgeyle
                   kesişim/tespit-alanı ≥ iou_esik ise FP sayılmaz (pycocotools: önce normal GT, sonra crowd; crowd çok eşleşir)."""
    d = det[det[:, 4] >= esik] if len(det) else det
    if kategoriler is not None and len(d):
        d = d[np.isin(d[:, 5], np.asarray(sorted(kategoriler), dtype=np.float64))]
    yk = yoksay if (yoksay is not None and len(yoksay)) else None
    tp = fp = 0
    for c in np.unique(np.concatenate([d[:, 5] if len(d) else [], gt[:, 0] if len(gt) else []])):
        dc = d[d[:, 5] == c] if len(d) else np.zeros((0, 6))
        gc = gt[gt[:, 0] == c][:, 1:] if len(gt) else np.zeros((0, 4))
        dc = dc[np.argsort(-dc[:, 4])]
        eslesen = np.zeros(len(gc), bool)
        iou = iou_matris(dc[:, :4], gc)
        ioa = ioa_matris(dc[:, :4], yk[yk[:, 0] == c][:, 1:]) if yk is not None else None
        for i in range(len(dc)):
            if len(gc):
                j = np.where(~eslesen, iou[i], -1).argmax()
                if iou[i, j] >= iou_esik and not eslesen[j]:
                    eslesen[j] = True; tp += 1; continue
            if ioa is not None and ioa.shape[1] and ioa[i].max() >= iou_esik:
                continue                                   # yok-sayma bölgesinde: ne TP ne FP
            fp += 1
    return tp, fp, len(gt)


def coco_degerlendir(coco_gt, sonuclar):
    from pycocotools.cocoeval import COCOeval
    if not sonuclar:
        return 0.0, 0.0, {c: 0.0 for c in SINIFLAR}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = coco_gt.loadRes(sonuclar)
        e = COCOeval(coco_gt, dt, "bbox")
        e.params.imgIds = sorted(coco_gt.getImgIds())
        e.evaluate(); e.accumulate(); e.summarize()
    p = e.eval["precision"]  # [T, R, K, A, M]
    sinif = {}
    for k_i, cid in enumerate(e.params.catIds):
        pr = p[0, :, k_i, 0, 2]
        pr = pr[pr > -1]
        sinif[SINIFLAR[cid]] = float(pr.mean() * 100) if pr.size else float("nan")
    return float(e.stats[1] * 100), float(e.stats[0] * 100), sinif


# ------------------------------------------------------------------ ana döngü
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rakip", choices=["cft", "yolov8_dual", "yolov8_rgb", "yolov8_ir"], required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--agirlik", required=True)
    ap.add_argument("--bolum-dir", required=True, help="images_rgb/, images_ir/, coco.json içeren K2 bölüm klasörü")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--senaryolar", default="hepsi", help="'hepsi' | 'temiz' | virgüllü liste")
    ap.add_argument("--ek-senaryolar", default="", help="H11 ek dolgu senaryoları: 'hepsi' (4) | virgüllü liste; "
                    "--senaryolar listesinin SONUNA eklenir (varsayılan boş: yok)")
    ap.add_argument("--bozulma-seed", type=int, default=0)
    ap.add_argument("--komsu-esleme", default=str(BURADA.parent / "data" / "splits" / "m3fd_sahne_val_komsu.json"),
                    help="H14 zaman senaryosu: komşu eşlemesi (yalnız zaman senaryosu istenince okunur)")
    ap.add_argument("--cihaz", default="cuda:0")
    ap.add_argument("--gecikme-n", type=int, default=100)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--ilerleme", default=None, help="her senaryo sonunda güncellenecek progress.json (isteğe bağlı)")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    from pycocotools.coco import COCO
    senaryolar = SENARYOLAR if a.senaryolar == "hepsi" else a.senaryolar.split(",")
    if a.ek_senaryolar:
        ek = list(EK_H11) if a.ek_senaryolar == "hepsi" else a.ek_senaryolar.split(",")
        for s in ek:
            assert s in EK_SENARYOLAR, s
        senaryolar = list(senaryolar) + [s for s in ek if s not in senaryolar]
    for s in senaryolar:
        assert s in SENARYOLAR or s in EK_SENARYOLAR, s
    bolum = Path(a.bolum_dir)
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(bolum / "coco.json"))
    goruntuler = sorted(coco_gt.dataset["images"], key=lambda x: x["id"])
    gt_kutu, yoksay_kutu = {}, {}

    def _kutular(ann):
        return np.array([[x["category_id"], x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2],
                          x["bbox"][1] + x["bbox"][3]] for x in ann], dtype=np.float64).reshape(-1, 5)
    for g in goruntuler:
        ann = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[g["id"]], iscrowd=None))
        gt_kutu[g["id"]] = _kutular([x for x in ann if not x.get("iscrowd", 0)])
        yoksay_kutu[g["id"]] = _kutular([x for x in ann if x.get("iscrowd", 0)])
    # K5 OOD FPPI kuralı (2026-12-09): yalnız GT kategorileri ⊊ model sınıfları ya da iscrowd bölgesi varsa devreye girer.
    # M3FD (6 kategori, crowd 0) → fp_say ESKİ çağrıyla (kategoriler/yoksay None) → sayılar ve eval_ozet.json anahtarları aynı.
    deg_kat = sorted(int(c) for c in coco_gt.getCatIds())
    n_yoksay = int(sum(len(v) for v in yoksay_kutu.values()))
    ood_fp = n_yoksay > 0 or deg_kat != list(range(len(SINIFLAR)))

    U = uyarlayici_kur(a.rakip, a.repo, a.agirlik, a.cihaz)
    torch = U.torch
    cuda = U.cihaz.type == "cuda"
    cikti = Path(a.cikti); cikti.mkdir(parents=True, exist_ok=True)
    ozet = {"rakip": a.rakip, "agirlik": str(a.agirlik), "bolum": str(bolum), "n_goruntu": len(goruntuler),
            "imgsz": a.imgsz, "bozulma_surum": BOZULMA_SURUM, "bozulma_seed": a.bozulma_seed,
            "cihaz": (torch.cuda.get_device_name(U.cihaz) if cuda else "cpu"), "param_sayisi": U.param,
            "fp_guven_esigi": FP_GUVEN, "senaryo": {}}
    if ood_fp:  # yalnız OOD/eksik kategori/crowd bölümlerinde (M3FD eval_ozet.json'u bayt düzeyinde aynı anahtarlar)
        ozet["fp_kurali"] = {"surum": "k5-ood-fppi-v1 (2026-12-09)", "degerlendirilen_kategoriler": deg_kat,
                             "yoksay_bolge_sayisi": n_yoksay,
                             "kural": "GT kategorisi dışı tahmin sayılmaz; iscrowd bölgesiyle kesişim/tespit-alanı ≥ 0.5 olan "
                                      "eşleşmemiş tahmin FP sayılmaz; crowd GT duyarlılık paydasına girmez (pycocotools ile aynı)"}
    if any(s in EK_SENARYOLAR for s in senaryolar):
        ozet["bozulma_ek_surum"] = BOZULMA_EK_SURUM
    if any(EK_SENARYOLAR.get(s, ("", ""))[1] == "zaman" for s in senaryolar):   # H14: komşu kaynağı
        import hashlib
        import bozulma as _BZ
        kyol = Path(a.komsu_esleme)
        komsu = {int(k): int(v) for k, v in json.loads(kyol.read_text(encoding="utf-8"))["komsu"].items()}
        dosya = {int(g["id"]): g["file_name"] for g in goruntuler}
        assert set(komsu) == set(dosya) and set(komsu.values()) <= set(dosya), \
            f"komşu eşlemesi bu bölümle uyuşmuyor ({kyol}; {len(komsu)} / {len(dosya)} kare)"
        _onbellek = {}

        def _komsu_kaynak(gid):
            kid = komsu[int(gid)]
            if kid not in _onbellek:
                r0 = cv2.imread(str(bolum / "images_rgb" / dosya[kid]), cv2.IMREAD_COLOR)
                i0 = cv2.imread(str(bolum / "images_ir" / dosya[kid]), cv2.IMREAD_GRAYSCALE)
                assert r0 is not None and i0 is not None, dosya[kid]
                _onbellek.clear()
                _onbellek[kid] = U.boyutla(r0, i0, a.imgsz)
            r1, i1 = _onbellek[kid]
            return kid, r1, i1
        _BZ.zaman_kaynagi_ayarla(_komsu_kaynak)
        ozet["komsu_esleme"] = str(kyol)
        ozet["komsu_esleme_sha256"] = hashlib.sha256(kyol.read_bytes()).hexdigest()
    t_bas = time.time()
    for s in senaryolar:
        sonuclar, kayit, sure_ileri, sure_uc = [], [], [], []
        tp = fp = ngt = 0
        dusen = {"rgb": 0, "ir": 0}
        for k, g in enumerate(goruntuler):
            rgb0 = cv2.imread(str(bolum / "images_rgb" / g["file_name"]), cv2.IMREAD_COLOR)
            ir0 = cv2.imread(str(bolum / "images_ir" / g["file_name"]), cv2.IMREAD_GRAYSCALE)
            assert rgb0 is not None and ir0 is not None, g["file_name"]
            h0, w0 = rgb0.shape[:2]
            t_u0 = time.perf_counter()
            rgb1, ir1 = U.boyutla(rgb0, ir0, a.imgsz)
            rgb2, ir2, bilgi = boz(rgb1, ir1, s, g["id"], a.bozulma_seed)
            if "dusen_modalite" in bilgi:
                dusen[bilgi["dusen_modalite"]] += 1
            h1, w1 = rgb2.shape[:2]
            sekil = val_sekli(h0, w0, a.imgsz, U.stride)
            x, _ = U.girdi(rgb2, ir2, sekil)
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            det = U.ileri(x)
            if cuda:
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            if s == "temiz" and k >= 10 and len(sure_ileri) < a.gecikme_n:
                sure_ileri.append((t1 - t0) * 1000); sure_uc.append((t1 - t_u0) * 1000)
            det = det.detach().cpu().numpy().astype(np.float64) if len(det) else np.zeros((0, 6))
            # letterbox → model-ölçeği → özgün koordinat
            dw, dh = (sekil[1] - w1) / 2, (sekil[0] - h1) / 2
            if len(det):
                det[:, [0, 2]] = (det[:, [0, 2]] - dw) * (w0 / w1)
                det[:, [1, 3]] = (det[:, [1, 3]] - dh) * (h0 / h1)
                det[:, [0, 2]] = det[:, [0, 2]].clip(0, w0)
                det[:, [1, 3]] = det[:, [1, 3]].clip(0, h0)
            if ood_fp:
                a_tp, a_fp, a_gt = fp_say(det, gt_kutu[g["id"]], kategoriler=deg_kat, yoksay=yoksay_kutu[g["id"]])
            else:
                a_tp, a_fp, a_gt = fp_say(det, gt_kutu[g["id"]])
            tp += a_tp; fp += a_fp; ngt += a_gt
            for d in det:
                kutu = [float(d[0]), float(d[1]), float(d[2] - d[0]), float(d[3] - d[1])]
                sonuclar.append({"image_id": int(g["id"]), "category_id": int(d[5]), "bbox": kutu, "score": float(d[4])})
                if d[4] >= KAYIT_GUVEN:
                    kayit.append([int(g["id"]), int(d[5]), round(float(d[4]), 4)] + [round(v, 1) for v in kutu])
        m50, m5095, sinif = coco_degerlendir(coco_gt, sonuclar)
        n = len(goruntuler)
        ozet["senaryo"][s] = {"map50": m50, "map5095": m5095, "ap50_sinif": sinif, "fp": fp, "fppi": fp / max(n, 1),
                              "duyarlilik_c25": tp / max(ngt, 1), "n_tespit": len(sonuclar), "dusen_modalite": dusen}
        if s == "temiz" and sure_ileri:
            ozet["gecikme_ms"] = float(np.median(sure_ileri))
            ozet["gecikme_ucuca_ms"] = float(np.median(sure_uc))
            ozet["gecikme_n"] = len(sure_ileri)
        with gzip.open(cikti / f"preds_{s}.json.gz", "wt", encoding="utf-8") as f:
            json.dump({"bicim": "[image_id, category_id, score, x, y, w, h] (özgün piksel; score≥%.2f)" % KAYIT_GUVEN,
                       "senaryo": s, "rakip": a.rakip, "tespitler": kayit}, f)
        print(f"[degerlendir] {a.rakip} {s:<18} mAP50={m50:6.2f} mAP50:95={m5095:6.2f} FPPI@{FP_GUVEN}={fp / max(n, 1):.3f} "
              f"({time.time() - t_bas:.0f}s)", flush=True)
        if a.ilerleme:
            try:
                pj = Path(a.ilerleme)
                eski = json.loads(pj.read_text(encoding="utf-8")) if pj.exists() else {}
                eski.update({"asama": "degerlendirme", f"val_map50__{s}": m50})
                tmp = pj.with_suffix(".tmp"); tmp.write_text(json.dumps(eski), encoding="utf-8"); os.replace(tmp, pj)
            except Exception:
                pass
    ozet["degerlendirme_sure_sn"] = round(time.time() - t_bas, 1)
    (cikti / "eval_ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[degerlendir] yazıldı: {cikti / 'eval_ozet.json'}")


if __name__ == "__main__":
    main()
