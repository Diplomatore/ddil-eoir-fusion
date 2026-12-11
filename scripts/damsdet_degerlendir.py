# -*- coding: utf-8 -*-
"""DAMSDet (Guo vd. 2024, ECCV) ÇIKARIM UYARLAYICISI — ortak değerlendirme sözleşmesiyle (rakip_degerlendir.py) aynı çıktı.

Rakip kodu DEĞİŞMEZ (baselines/damsdet @ faeed361, Apache-2.0). Bu betik PaddlePaddle ortamında (env/.venv-paddle) AYRI
süreçte koşar; modeli resmî config'ten (`configs/damsdet/damsdet_r50vd_m3fd.yml`) ppdet `create` ile kurar, yayımlı
`m3fd_best_model.pdparams` ağırlığını ppdet `load_weight` ile yükler (EĞİTİM YOK).

Boru hattı (resmî EvalReader'ın operatör SINIFLARI aynen, config'ten okunur; tek ek: bozulma):
  Multi_Decode (cv2.imdecode BGR→RGB; IR 3 kanal) → Multi_Resize (640×640, keep_ratio=False, interp=2 CUBIC)
  → [bozulma.boz(...) — model-girdi ölçeğinde (640×640), deterministik, CFT/YOLO ile AYNI fonksiyon]
  → Multi_NormalizeImage (/255, mean 0 std 1) → Multi_Permute → model (batch 1, FP32)
  → DETRPostProcess (resmî: top-300 sorgu×sınıf, NMS yok, eşik yok; kutular im_shape/scale_factor ile ÖZGÜN piksel)
  → COCO sonuç (resmî get_det_res: w = x2−x1, kırpma yok; sınıf kimliği = etiket indeksi, eşleme aşağıda doğrulanır)
Bozulma girişi: RGB BGR sırasına çevrilip verilir (CFT/YOLO ile aynı kanal→gürültü çekilişi eşlemesi), IR tek kanal
(3 kanal eşit olduğu denetlenir), sonra resmî biçime geri döndürülür.

Sınıf eşlemesi (DAMSDet `dataset/coco_m3fd/annotations/label_list.txt` + m3fd_*_new.json `categories` id 0..5
→ ppdet COCODataSet catid2clsid = {cat_id: sıra} = özdeşlik): 0 People · 1 Car · 2 Bus · 3 Motorcycle · 4 Lamp · 5 Truck
= bizim SINIFLAR (K2 coco.json category_id 0..5). Betik bunu çalışma anında label_list.txt ve config num_classes'tan
DENETLER (uyuşmazsa DURUR).

KİLİTLER:
  * Ağırlık DAMSDet train'inde (3.368 kare) eğitildi → bizim val (420) eğitimde GÖRÜLDÜ. Görülmüş bölümde mAP
    HESAPLANMAZ (--metrik var reddedilir); yalnız tahmin + boru hattı tanıları yazılır.
  * TEST (sahne/test, 831) yalnız DDIL_TEST_KILIDI=ACIK ile (K5, bir kez).

Çıktılar (--cikti): preds_<senaryo>.json.gz ([image_id, category_id, score, x, y, w, h], özgün piksel, score≥0.01 —
rakip_degerlendir.py ile AYNI biçim), eval_ozet.json (metrik ancak --metrik var ise; aksi hâlde tanılar).

K5 EKİ (2026-12-09, deney-yürütücü; şef isteği "bozulma özgün ölçekte, YOLO/CFT ile aynı nokta"):
  --geometri resmi (VARSAYILAN, eski davranış bayt-bayt aynı): yukarıdaki boru; bozulma 640×640'ta (D6).
  --geometri ortak: özgün kare cv2.imread (RGB BGR renkli, IR IMREAD_GRAYSCALE — YOLO/CFT ile aynı okuma) → YOLO çatal
      boyutla (uzun kenar 640, ceil, INTER_LINEAR = rakip_degerlendir.RgbtUyarlayici.boyutla AYNEN) → bozulma.boz (YOLO'nun
      gördüğü bozuk görüntüyle PİKSEL DÜZEYİNDE AYNI) → resmî Multi_Resize (640×640 kübik) → Normalize → Permute.
      scale_factor = 640/özgün (kutular özgün piksele döner). Ek senaryolar (H11 gri/satır, H14 zaman --komsu-esleme,
      H15 kodek --kodek-onbellek; kodek önbelleği YOLO borusunun boyutla çıktısından üretildi → girdi sha'sı denetlenir)
      YALNIZ ortak geometride (resmî ölçekte bu dizilerin karşılığı yok).
  OOD bölümleri (data/ood/<llvip|flir>/test): kilitli test sayılır; FPPI K5 OOD kuralıyla (ortak sınıflar + iscrowd yok-sayma;
      rakip_degerlendir.fp_say kategoriler/yoksay — K5 sürümü kurulduktan sonra).

Kullanım:
  <paddle-python> damsdet_degerlendir.py --bolum-dir data/m3fd/sahne/val --n-kare 50 --senaryolar hepsi \
      --cikti RUN/degerlendirme --metrik yok --tani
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

sys.dont_write_bytecode = True  # baselines/damsdet ağacına __pycache__ yazma

BURADA = Path(__file__).resolve().parent
WS = BURADA.parent
VARS_REPO = WS / "baselines" / "damsdet"
VARS_CONFIG = "configs/damsdet/damsdet_r50vd_m3fd.yml"
VARS_AGIRLIK = WS / "baselines" / "agirliklar" / "damsdet" / "m3fd_best_model.pdparams"
AGIRLIK_SHA256 = "e1a37c649d69437d3a35c545db395fdd02e18b94a8e40f0ebc70237b2a7624d3"
REPO_COMMIT = "faeed361a0ff668550339fcf48a3b4eeeb128eb8"
BEKLENEN_OPS = ["Multi_Decode", "Multi_Resize", "Multi_NormalizeImage", "Multi_Permute"]


def _nvidia_dll_yolu():
    """Windows: paddlepaddle-gpu 2.5.2.post120 CUDA 12.0/cuDNN 8.9 DLL'lerini sistemde arar; sistemde CUDA
    araç takımı yok → venv'deki nvidia-* pip paketlerinin bin/ klasörleri PATH'e eklenir (rakip kodu değişmez)."""
    if os.name != "nt":
        return []
    import site
    eklenen = []
    for sp in site.getsitepackages():
        kok = Path(sp) / "nvidia"
        for alt in ("cudnn", "cublas", "cuda_runtime", "cuda_nvrtc"):
            b = kok / alt / "bin"
            if b.is_dir():
                os.environ["PATH"] = str(b) + os.pathsep + os.environ.get("PATH", "")
                try:
                    os.add_dll_directory(str(b))
                except (AttributeError, OSError):
                    pass
                eklenen.append(str(b))
    return eklenen


DLL = _nvidia_dll_yolu()

import numpy as np  # noqa: E402
import cv2  # noqa: E402

sys.path.insert(0, str(BURADA))
from bozulma import SENARYOLAR, SURUM as BOZULMA_SURUM, boz, EK_SENARYOLAR  # noqa: E402
from rakip_degerlendir import FP_GUVEN, KAYIT_GUVEN, SINIFLAR, coco_degerlendir, fp_say, iou_matris  # noqa: E402
from rakip_degerlendir import RgbtUyarlayici as _Rgbt  # noqa: E402  (yalnız boyutla: YOLO çatal geometrisi, torch gerektirmez)

KODEK_SEN = ("kodek_temiz", "kodek_p30_U", "kodek_p50_U", "kodek_p30_Z", "kodek_p50_Z", "kodek_p30_sifir", "kodek_p50_sifir")
OOD_LISTE = {"llvip": "ood_llvip_test.txt", "flir": "ood_flir_test.txt"}


def yolo_boyutla(rgb, ir, imgsz=640):
    """rakip_degerlendir.RgbtUyarlayici.boyutla AYNEN (self kullanmaz)."""
    return _Rgbt.boyutla(None, rgb, ir, imgsz)


def sha256(yol, blok=1 << 20):
    import hashlib
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for b in iter(lambda: f.read(blok), b""):
            h.update(b)
    return h.hexdigest()


def bolum_turu(bolum: Path):
    """Bölümün görüntü kimliklerini bölme listeleriyle karşılaştırır: 'test' | 'egitimde_goruldu' | 'bilinmiyor'."""
    with open(bolum / "coco.json", encoding="utf-8") as f:
        ids = {Path(g["file_name"]).stem for g in json.load(f)["images"]}
    sp = WS / "data" / "splits"
    test = set((sp / "m3fd_sahne_test.txt").read_text().split())
    dams_train = set((sp / "source" / "damsdet_train.txt").read_text().split()) if (sp / "source" / "damsdet_train.txt").exists() else set()
    dams_train = {Path(x).stem for x in dams_train}
    if ids and ids <= test:
        return "test", ids
    for ad, f in OOD_LISTE.items():   # K5: OOD resmî test listeleri (dosya adı kökü) → kilitli test
        if (sp / f).exists() and ids and ids <= set((sp / f).read_text().split()):
            return "test", ids
    if ids & dams_train:
        return "egitimde_goruldu", ids
    return "bilinmiyor", ids


class DamsdetUyarlayici:
    ad = "damsdet"

    def __init__(self, repo, config, agirlik, cihaz):
        repo = str(Path(repo).resolve())
        sys.path.insert(0, repo)
        import paddle
        self.paddle = paddle
        if cihaz == "gpu":
            if not paddle.is_compiled_with_cuda() or paddle.device.cuda.device_count() < 1:
                print("[damsdet] DUR: GPU yok ama --cihaz gpu (sessiz CPU düşüşü yasak)", flush=True)
                sys.exit(97)
            paddle.set_device("gpu:0")
        else:
            paddle.set_device("cpu")
        eski = os.getcwd()
        os.chdir(repo)  # config _BASE_ göreli yolları + ppdet göreli kaynakları
        try:
            from ppdet.core.workspace import load_config, create
            from ppdet.utils.checkpoint import load_weight
            import ppdet.data.transform.operators as O
            self.cfg = load_config(os.path.join(repo, config))
            # --- sınıf eşlemesi denetimi (resmî label_list + num_classes)
            ll = Path(repo) / "dataset" / "coco_m3fd" / "annotations" / "label_list.txt"
            etiketler = [x.strip() for x in ll.read_text(encoding="utf-8").splitlines() if x.strip()]
            if etiketler != SINIFLAR or int(self.cfg.num_classes) != len(SINIFLAR):
                raise SystemExit(f"HATA: sınıf eşlemesi uyuşmuyor: DAMSDet {etiketler} (nc={self.cfg.num_classes}) ↔ biz {SINIFLAR}")
            self.etiketler = etiketler
            # --- resmî EvalReader operatörleri (sıra ve argümanlar config'ten)
            st = self.cfg["EvalReader"]["sample_transforms"]
            adlar = [list(d.keys())[0] for d in st]
            if adlar != BEKLENEN_OPS:
                raise SystemExit(f"HATA: EvalReader beklenmeyen: {adlar}")
            self.ops = [(ad, getattr(O, ad)(**(list(d.values())[0] or {}))) for ad, d in zip(adlar, st)]
            self.eval_reader = st
            # --- model + ağırlık (resmî yükleyici) + katı anahtar denetimi
            self.model = create(self.cfg.architecture)
            sd = paddle.load(str(agirlik))
            msd = self.model.state_dict()
            eslesen = [k for k in msd if k in sd and list(sd[k].shape) == list(msd[k].shape)]
            self.agirlik_eslesme = {"model_anahtar": len(msd), "dosya_anahtar": len(sd), "eslesen": len(eslesen),
                                    "eksik": sorted(set(msd) - set(eslesen))[:20], "fazla": sorted(set(sd) - set(msd))[:20]}
            if len(eslesen) != len(msd):
                raise SystemExit(f"HATA: ağırlık tam eşleşmiyor: {self.agirlik_eslesme}")
            del sd
            load_weight(self.model, str(agirlik))
            self.model.eval()
        finally:
            os.chdir(eski)
        self.param = int(sum(int(np.prod(p.shape)) for p in self.model.parameters()))

    def hazirla_ortak(self, rgb_yol, ir_yol, senaryo, goruntu_id, bozulma_seed, kodek=None):
        """K5 ortak geometri: YOLO/CFT ile aynı okuma + YOLO boyutla + bozulma (aynı piksel dizisi) → resmî Multi_Resize/Norm/Permute."""
        r0 = cv2.imread(str(rgb_yol), cv2.IMREAD_COLOR)
        i0 = cv2.imread(str(ir_yol), cv2.IMREAD_GRAYSCALE)
        assert r0 is not None and i0 is not None, rgb_yol
        h0, w0 = r0.shape[:2]
        rgb, ir = yolo_boyutla(r0, i0, 640)
        if senaryo in KODEK_SEN:
            bgr2, ir2, bilgi = kodek.goruntu(rgb, ir, senaryo, goruntu_id, bozulma_seed)
        else:
            bgr2, ir2, bilgi = boz(rgb, ir, senaryo, goruntu_id, bozulma_seed)
        self.son_bozuk = (bgr2, ir2)   # tanı/duman: YOLO dizisiyle eşitlik denetimi
        sample = {"vis_image": np.ascontiguousarray(bgr2[..., ::-1]), "ir_image": np.repeat(ir2[..., None], 3, axis=2),
                  "h": rgb.shape[0], "w": rgb.shape[1]}
        for ad, op in self.ops:
            if ad == "Multi_Decode":
                continue
            sample = op.apply(sample)
            if ad == "Multi_Resize":
                sample["scale_factor"] = np.asarray([float(sample["im_shape"][0]) / h0, float(sample["im_shape"][1]) / w0],
                                                    np.float32)   # kutular ÖZGÜN piksele (DETRPostProcess: im_shape/scale_factor)
        girdi = {"vis_image": sample["vis_image"][None].astype(np.float32),
                 "ir_image": sample["ir_image"][None].astype(np.float32),
                 "im_shape": np.asarray(sample["im_shape"], np.float32)[None],
                 "scale_factor": np.asarray(sample["scale_factor"], np.float32)[None]}
        return girdi, bilgi

    def hazirla(self, rgb_yol, ir_yol, senaryo, goruntu_id, bozulma_seed, kanal_takas=False, geometri="resmi", kodek=None):
        """Resmî operatörler + bozulma. Dönüş: (girdi sözlüğü numpy, bilgi)."""
        if geometri == "ortak":
            assert not kanal_takas
            return self.hazirla_ortak(rgb_yol, ir_yol, senaryo, goruntu_id, bozulma_seed, kodek)
        sample = {"vis_im_file": str(rgb_yol), "ir_im_file": str(ir_yol)}
        bilgi = {}
        for ad, op in self.ops:
            sample = op.apply(sample)
            if ad == "Multi_Resize":
                v, r = sample["vis_image"], sample["ir_image"]  # float32, RGB, tamsayı değerli (cv2 uint8 → float32)
                v8, r8 = v.astype(np.uint8), r.astype(np.uint8)
                assert np.array_equal(v8, v) and np.array_equal(r8, r), "Resize çıktısı tamsayı değil (beklenmeyen)"
                assert np.array_equal(r8[..., 0], r8[..., 1]) and np.array_equal(r8[..., 1], r8[..., 2]), \
                    f"IR kanalları eşit değil: {ir_yol}"
                bgr2, ir2, bilgi = boz(np.ascontiguousarray(v8[..., ::-1]), np.ascontiguousarray(r8[..., 0]), senaryo,
                                       goruntu_id, bozulma_seed)
                vis_yeni = np.ascontiguousarray(bgr2[..., ::-1]).astype(np.float32)
                ir_yeni = np.repeat(ir2[..., None], 3, axis=2).astype(np.float32)
                if kanal_takas:  # TANI: RGB↔IR girdilerini yer değiştir (kanal sırası denetimi)
                    vis_yeni, ir_yeni = ir_yeni, vis_yeni
                sample["vis_image"], sample["ir_image"] = vis_yeni, ir_yeni
        girdi = {"vis_image": sample["vis_image"][None].astype(np.float32),
                 "ir_image": sample["ir_image"][None].astype(np.float32),
                 "im_shape": np.asarray(sample["im_shape"], np.float32)[None],
                 "scale_factor": np.asarray(sample["scale_factor"], np.float32)[None]}
        return girdi, bilgi

    def ileri(self, girdi):
        P = self.paddle
        with P.no_grad():
            t = {k: P.to_tensor(v) for k, v in girdi.items()}
            out = self.model(t)
            bbox = out["bbox"].numpy()
            n = int(out["bbox_num"].numpy()[0])
        return bbox[:n]  # [label, score, x1, y1, x2, y2] özgün piksel

    def senkron(self):
        try:
            self.paddle.device.cuda.synchronize()
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=str(VARS_REPO))
    ap.add_argument("--config", default=VARS_CONFIG)
    ap.add_argument("--agirlik", default=str(VARS_AGIRLIK))
    ap.add_argument("--bolum-dir", required=True, help="images_rgb/, images_ir/, coco.json içeren K2 bölüm klasörü")
    ap.add_argument("--senaryolar", default="hepsi")
    ap.add_argument("--bozulma-seed", type=int, default=0)
    ap.add_argument("--cihaz", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--n-kare", type=int, default=0, help="yalnız N görüntü, id sırasında eşit aralıklı (0 = hepsi) — duman")
    ap.add_argument("--metrik", choices=["var", "yok"], default="yok",
                    help="mAP hesapla (yalnız ağırlığın GÖRMEDİĞİ bölümde; val'de reddedilir)")
    ap.add_argument("--tani", action="store_true", help="duman tanıları: kanal takası + sınıf eşlemesi (GT ile kutu eşleşme)")
    ap.add_argument("--gecikme-n", type=int, default=100)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--ilerleme", default=None)
    ap.add_argument("--geometri", choices=["resmi", "ortak"], default="resmi",
                    help="resmi: bozulma 640×640 Multi_Resize sonrası (D6, eski davranış); ortak: YOLO/CFT ile aynı nokta (K5)")
    ap.add_argument("--komsu-esleme", default=None, help="zaman senaryoları için komşu eşlemesi (H14 kuralı)")
    ap.add_argument("--kodek-onbellek", default=None, help="kodek_* senaryoları için H15 YOLO önbelleği")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

    bolum = Path(a.bolum_dir).resolve()
    tur, _ = bolum_turu(bolum)
    if tur == "test" and os.environ.get("DDIL_TEST_KILIDI") != "ACIK":
        raise SystemExit("TEST KİLİTLİ: test bölümü yalnız K5'te DDIL_TEST_KILIDI=ACIK ile değerlendirilir")
    if a.metrik == "var" and tur != "test":
        raise SystemExit(f"RED: bölüm '{tur}' — DAMSDet ağırlığı bu kareleri eğitimde gördü/bilinmiyor; mAP HESAPLANMAZ")
    agirlik = Path(a.agirlik).resolve()
    ag_sha = sha256(agirlik)
    if ag_sha != AGIRLIK_SHA256:
        raise SystemExit(f"HATA: ağırlık sha256 uyuşmuyor: {ag_sha}")

    from pycocotools.coco import COCO
    senaryolar = SENARYOLAR if a.senaryolar == "hepsi" else a.senaryolar.split(",")
    for s in senaryolar:
        if a.geometri == "resmi":
            assert s in SENARYOLAR, s
        else:
            assert s in SENARYOLAR or s in EK_SENARYOLAR or s in KODEK_SEN, s
    if a.tani:
        assert a.geometri == "resmi", "--tani yalnız resmî geometride (resmî okuyucu eşdeğerliği)"
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(bolum / "coco.json"))
    goruntuler = sorted(coco_gt.dataset["images"], key=lambda x: x["id"])
    if 0 < a.n_kare < len(goruntuler):  # eşit aralıklı alt örnek (segment/sınıf çeşitliliği için; deterministik)
        sec = np.linspace(0, len(goruntuler) - 1, a.n_kare).round().astype(int)
        goruntuler = [goruntuler[i] for i in sec]
    gt_kutu, yoksay_kutu = {}, {}
    deg_kat = sorted(coco_gt.getCatIds())
    n_crowd = sum(1 for x in coco_gt.dataset["annotations"] if x.get("iscrowd", 0))
    ood_fp = n_crowd > 0 or deg_kat != list(range(len(SINIFLAR)))   # K5 OOD FPPI kuralı (rakip_degerlendir K5 sürümüyle aynı)
    if ood_fp:
        import inspect
        assert "yoksay" in inspect.signature(fp_say).parameters, \
            "OOD FPPI için rakip_degerlendir K5 sürümü (fp_say kategoriler/yoksay) kurulu olmalı (scripts/k5/uygula.py)"
    for g in goruntuler:
        ann_c = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[g["id"]], iscrowd=True))
        yoksay_kutu[g["id"]] = np.array([[x["category_id"], x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2],
                                          x["bbox"][1] + x["bbox"][3]] for x in ann_c if x.get("iscrowd", 0)],
                                        dtype=np.float64).reshape(-1, 5)
        ann = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[g["id"]], iscrowd=False if ood_fp else None))
        gt_kutu[g["id"]] = np.array([[x["category_id"], x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2],
                                      x["bbox"][1] + x["bbox"][3]] for x in ann], dtype=np.float64).reshape(-1, 5)

    t_kur = time.time()
    U = DamsdetUyarlayici(a.repo, a.config, agirlik, a.cihaz)
    P = U.paddle
    cihaz_ad = "cpu"
    if a.cihaz == "gpu":
        cihaz_ad = P.device.cuda.get_device_name(0)
    cikti = Path(a.cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    ozet = {"rakip": "damsdet", "repo_commit": REPO_COMMIT, "config": a.config, "agirlik": str(agirlik),
            "agirlik_sha256": ag_sha, "agirlik_eslesme": U.agirlik_eslesme, "bolum": str(bolum), "bolum_turu": tur,
            "n_goruntu": len(goruntuler), "eval_reader": U.eval_reader, "sinif_eslemesi": dict(enumerate(U.etiketler)),
            "bozulma_surum": BOZULMA_SURUM, "bozulma_seed": a.bozulma_seed,
            "bozulma_olcegi": ("640x640 (Multi_Resize sonrası)" if a.geometri == "resmi"
                               else "YOLO model-girdi ölçeği (uzun kenar 640, ceil, INTER_LINEAR) → sonra resmî Multi_Resize 640x640"),
            "geometri": a.geometri,
            "cihaz": f"gpu:0 / {cihaz_ad}" if a.cihaz == "gpu" else "cpu", "paddle": P.__version__,
            "param_sayisi": U.param, "fp_guven_esigi": FP_GUVEN, "metrik": a.metrik, "kurulum_sn": round(time.time() - t_kur, 1),
            "dll_yollari": DLL, "senaryo": {}}
    if ood_fp:
        ozet["fp_kurali"] = {"surum": "k5-ood-fppi-v1 (2026-12-09)", "kategoriler": deg_kat, "yoksay_sayisi": n_crowd}
    kodek = None
    if any(s in KODEK_SEN for s in senaryolar):
        sys.path.insert(0, str(BURADA / "analysis"))
        import h15_codec as H15
        kodek = H15.KodekKaynak("yolo", a.kodek_onbellek)
        ozet["kodek_onbellek"] = str(kodek.kok)
        ozet["kodek_manifest_sha256"] = sha256(kodek.kok / "manifest.json")
    if any(EK_SENARYOLAR.get(s, ("", ""))[1] == "zaman" for s in senaryolar):   # H14: komşu kaynağı (rakip_degerlendir ile aynı)
        import hashlib
        import bozulma as _BZ
        kyol = Path(a.komsu_esleme)
        komsu = {int(k): int(v) for k, v in json.loads(kyol.read_text(encoding="utf-8"))["komsu"].items()}
        dosya = {int(g["id"]): g["file_name"] for g in coco_gt.dataset["images"]}
        assert set(komsu) == set(dosya) and set(komsu.values()) <= set(dosya), f"komşu eşlemesi bölümle uyuşmuyor ({kyol})"
        _onb = {}

        def _komsu_kaynak(gid):
            kid = komsu[int(gid)]
            if kid not in _onb:
                r0 = cv2.imread(str(bolum / "images_rgb" / dosya[kid]), cv2.IMREAD_COLOR)
                i0 = cv2.imread(str(bolum / "images_ir" / dosya[kid]), cv2.IMREAD_GRAYSCALE)
                _onb.clear()
                _onb[kid] = yolo_boyutla(r0, i0, 640)
            return (kid,) + _onb[kid]
        _BZ.zaman_kaynagi_ayarla(_komsu_kaynak)
        ozet["komsu_esleme"] = str(kyol)
        ozet["komsu_esleme_sha256"] = hashlib.sha256(kyol.read_bytes()).hexdigest()
    if a.metrik == "yok":
        ozet["uyari"] = "mAP HESAPLANMADI (ağırlık bu bölümü eğitimde gördü ya da --metrik yok); yalnız tahmin + tanı"
    t_bas = time.time()
    tani_kutu = {}
    for s in senaryolar:
        sonuclar, kayit, sure_ileri, sure_uc = [], [], [], []
        tp = fp = ngt = 0
        dusen = {"rgb": 0, "ir": 0}
        n_ust = 0
        t_s = time.time()
        for k, g in enumerate(goruntuler):
            t_u0 = time.perf_counter()
            girdi, bilgi = U.hazirla(bolum / "images_rgb" / g["file_name"], bolum / "images_ir" / g["file_name"], s,
                                     g["id"], a.bozulma_seed, geometri=a.geometri, kodek=kodek)
            if "dusen_modalite" in bilgi:
                dusen[bilgi["dusen_modalite"]] += 1
            U.senkron()
            t0 = time.perf_counter()
            det = U.ileri(girdi)
            U.senkron()
            t1 = time.perf_counter()
            if s == "temiz" and k >= 10 and len(sure_ileri) < a.gecikme_n:
                sure_ileri.append((t1 - t0) * 1000)
                sure_uc.append((t1 - t_u0) * 1000)
            assert det.shape[1] == 6
            lab = det[:, 0].astype(int)
            assert ((lab >= 0) & (lab < len(SINIFLAR))).all(), f"etiket aralık dışı: {np.unique(lab)}"
            # rakip_degerlendir biçimi: (n,6) xyxy, conf, cls
            d6 = np.concatenate([det[:, 2:6], det[:, 1:2], det[:, 0:1]], axis=1).astype(np.float64)
            n_ust += int((d6[:, 4] >= 0.5).sum())
            if a.metrik == "var":
                if ood_fp:
                    a_tp, a_fp, a_gt = fp_say(d6, gt_kutu[g["id"]], kategoriler=deg_kat, yoksay=yoksay_kutu[g["id"]])
                else:
                    a_tp, a_fp, a_gt = fp_say(d6, gt_kutu[g["id"]])
                tp += a_tp; fp += a_fp; ngt += a_gt
            if a.tani and s == "temiz":
                tani_kutu[g["id"]] = d6
            for d in d6:
                kutu = [float(d[0]), float(d[1]), float(d[2] - d[0]), float(d[3] - d[1])]  # get_det_res, bias=0
                sonuclar.append({"image_id": int(g["id"]), "category_id": int(d[5]), "bbox": kutu, "score": float(d[4])})
                if d[4] >= KAYIT_GUVEN:
                    kayit.append([int(g["id"]), int(d[5]), round(float(d[4]), 4)] + [round(v, 1) for v in kutu])
        n = len(goruntuler)
        S = {"n_tespit": len(sonuclar), "n_tespit_c50": n_ust, "dusen_modalite": dusen,
             "sure_sn": round(time.time() - t_s, 1)}
        if a.metrik == "var":
            m50, m5095, sinif = coco_degerlendir(coco_gt, sonuclar)
            S.update({"map50": m50, "map5095": m5095, "ap50_sinif": sinif, "fp": fp, "fppi": fp / max(n, 1),
                      "duyarlilik_c25": tp / max(ngt, 1)})
        ozet["senaryo"][s] = S
        if s == "temiz" and sure_ileri:
            ozet["gecikme_ms"] = float(np.median(sure_ileri))
            ozet["gecikme_ucuca_ms"] = float(np.median(sure_uc))
            ozet["gecikme_n"] = len(sure_ileri)
        with gzip.open(cikti / f"preds_{s}.json.gz", "wt", encoding="utf-8") as f:
            json.dump({"bicim": "[image_id, category_id, score, x, y, w, h] (özgün piksel; score≥%.2f)" % KAYIT_GUVEN,
                       "senaryo": s, "rakip": "damsdet", "tespitler": kayit}, f)
        msg = f"mAP50={S['map50']:6.2f} mAP50:95={S['map5095']:6.2f}" if a.metrik == "var" else "mAP=—(hesaplanmadı)"
        print(f"[damsdet] {s:<18} {msg} tespit={len(sonuclar)} (≥0.5: {n_ust}) {S['sure_sn']:.0f}s "
              f"(toplam {time.time() - t_bas:.0f}s)", flush=True)
        if a.ilerleme:
            try:
                pj = Path(a.ilerleme)
                eski = json.loads(pj.read_text(encoding="utf-8")) if pj.exists() else {}
                eski.update({"asama": "degerlendirme", "adim": len(ozet["senaryo"]), "senaryo": s,
                             **({f"test_map50__{s}": S["map50"]} if a.metrik == "var" else {})})
                tmp = pj.with_suffix(".tmp"); tmp.write_text(json.dumps(eski), encoding="utf-8"); os.replace(tmp, pj)
            except Exception:
                pass

    # ------------------------------------------------ duman tanıları (performans metriği DEĞİL)
    if a.tani and "temiz" in senaryolar:
        T = {}
        # (1) sınıf eşlemesi: her GT sınıfı için IoU≥0.5 ile örtüşen en yüksek güvenli tahminin sınıf dağılımı → argmax
        karisik = np.zeros((len(SINIFLAR), len(SINIFLAR)), int)
        for gid, d6 in tani_kutu.items():
            gt = gt_kutu[gid]
            d = d6[d6[:, 4] >= 0.3]
            if not len(gt) or not len(d):
                continue
            iou = iou_matris(gt[:, 1:], d[:, :4])
            for i in range(len(gt)):
                j = np.where(iou[i] >= 0.5)[0]
                if len(j):
                    jj = j[np.argmax(d[j, 4])]
                    karisik[int(gt[i, 0]), int(d[jj, 5])] += 1
        T["sinif_eslemesi_argmax"] = {SINIFLAR[i]: (SINIFLAR[int(karisik[i].argmax())] if karisik[i].sum() else None)
                                      for i in range(len(SINIFLAR))}
        T["sinif_eslemesi_sayim"] = {SINIFLAR[i]: karisik[i].tolist() for i in range(len(SINIFLAR))}
        T["sinif_eslemesi_ozdes"] = all(v in (None, k) for k, v in T["sinif_eslemesi_argmax"].items())

        # (2) kanal sırası: doğru sıra ↔ RGB/IR takaslı girdi; GT ile örtüşen (IoU≥0.5, aynı sınıf, güven≥0.5) kutu sayısı
        def eslesen(dets):
            say = 0
            for gid, d6 in dets.items():
                t_, _, _ = fp_say(d6, gt_kutu[gid], esik=0.5)
                say += t_
            return say
        takas = {}
        for g in goruntuler:
            girdi, _ = U.hazirla(bolum / "images_rgb" / g["file_name"], bolum / "images_ir" / g["file_name"], "temiz",
                                 g["id"], a.bozulma_seed, kanal_takas=True)
            det = U.ileri(girdi)
            takas[g["id"]] = np.concatenate([det[:, 2:6], det[:, 1:2], det[:, 0:1]], axis=1).astype(np.float64)
        T["kanal_sirasi"] = {"gt_kutu": int(sum(len(v) for v in gt_kutu.values())),
                             "eslesen_c50_dogru_sira": eslesen(tani_kutu), "eslesen_c50_takasli": eslesen(takas),
                             "not": "TANI — performans metriği değil; doğru sıra takaslıdan belirgin yüksek olmalı"}
        # (3) kutu geometrisi
        tum = np.concatenate([v for v in tani_kutu.values()]) if tani_kutu else np.zeros((0, 6))
        wh = {g["id"]: (g["width"], g["height"]) for g in goruntuler}
        disari = 0
        for gid, d6 in tani_kutu.items():
            w0, h0 = wh[gid]
            u = d6[d6[:, 4] >= 0.5]
            disari += int(((u[:, 0] < -5) | (u[:, 1] < -5) | (u[:, 2] > w0 + 5) | (u[:, 3] > h0 + 5)).sum())
        T["kutu"] = {"tespit_per_kare": float(len(tum) / max(len(tani_kutu), 1)),
                     "skor_max": float(tum[:, 4].max()) if len(tum) else None,
                     "c50_kare_basi": float((tum[:, 4] >= 0.5).sum() / max(len(tani_kutu), 1)) if len(tum) else 0.0,
                     "c50_goruntu_disi_5px": disari,
                     "pozitif_genislik_yukseklik": bool(((tum[:, 2] > tum[:, 0]) & (tum[:, 3] > tum[:, 1])).all()) if len(tum) else None}
        ozet["tani"] = T
        print("[damsdet] TANI " + json.dumps(T, ensure_ascii=False), flush=True)

    ozet["degerlendirme_sure_sn"] = round(time.time() - t_bas, 1)
    (cikti / "eval_ozet.json").write_text(json.dumps(ozet, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[damsdet] yazıldı: {cikti / 'eval_ozet.json'}", flush=True)


if __name__ == "__main__":
    main()
