# -*- coding: utf-8 -*-
"""K3 METRİK KÖPRÜSÜ — rakibi resmî koduyla eğitir, ortak değerlendiriciyle (temiz + DDIL bozulmaları) ölçer ve
{RUN_DIR}/metrics.json'a deney sözleşmesinin STANDART düz sözlüğünü yazar. Rakip koduna dokunmaz.

Rakipler:
  cft          CFT (Fang vd. 2021) — DocF/multispectral-object-detection @ fb591c9, yolov5l + 3×transformer füzyon
  yolov8_dual  çift-akış YOLOv8n orta-füzyon (P3/P4/P5 kanal BİRLEŞTİRME) — wandahangFY/YOLOv11-RGBT @ 9cc2e20
  yolov8_rgb   YOLOv8n yalnız RGB (aynı çatal, aynı eğitim ayarları)
  yolov8_ir    YOLOv8n yalnız IR  (aynı çatal, aynı eğitim ayarları)
  yolov8_dual_md  K4 H01: yolov8_dual + eğitimde modalite-dropout (varyantlar/h01_modalite_dropout/egit.py;
               --modalite-dropout p_d, vars. 0.30 = RGB %15 + IR %15). Değerlendirme yolov8_dual ile AYNI yoldan.
               Yalnız bu kolda metrics.json'a türetilmiş alanlar eklenir (aşağıda); diğer kolların çıktısı değişmez.
  yolov8_dual_kapi  K4 H02: yolov8_dual_md (AYNI modalite-dropout) + katman 21–23 Concat → UzamsalKapiConcat
               (varyantlar/h02_uzamsal_kapi/egit.py). Değerlendirme aynı ortak değerlendiriciyle, best.pt'nin kapı
               sınıfını içe aktaran sarmalayıcıdan (varyantlar/h02_uzamsal_kapi/degerlendir.py; ek çıktı
               degerlendirme/kapi_ozet.json). metrics.json: H01 türetilmiş alanları + kapi_ozdeslik_maks_fark +
               val_kapi_orani_p3__paket_kaybi_p50 (mekanizma metriği). Diğer kolların çıktısı değişmez.
  yolov8_dual_md_dilim  K4 H05: yolov8_dual_md ile AYNI u çekilişi, eşit bütçe (p_d 0.30); her modalitenin bozulduğu
               görüntülerin yarısında (--dilim-pay 0.5) tam sıfırlama yerine kare-blok ızgarası kısmen sıfırlanır
               (varyantlar/h05_dilim_dropout/egit.py DilimTrainer). Değerlendirme yolov8_dual ile AYNI yoldan.
               metrics.json: H01 türetilmiş alanları + val_map50_paket_p30_eksi_p50 (kart tavanı (f)) + md_* sayaçları
               (egitim/md_sayim.json'dan: mod oranları, ikisi birden, blok piksel oranı, tam genişlik bant oranı).
  yolov8_dual_md_dilim_kapi  K4 H06: yolov8_dual_md_dilim (H05 DilimTrainer.preprocess_batch, AYNI argümanlar) + H02 kapısı
               (KapiTrainer.get_model) → varyantlar/h06_dilim_kapi/egit.py. Değerlendirme H02 sarmalayıcısıyla (kapi_ozet.json).
               metrics.json: H05 alanları + H02 kapı alanları.
  yolov8_dual_rgbcoco / yolov8_dual_rgbcoco_md / yolov8_rgb_coco  K4 H07: RGB dalı (katman 2–10) COCO yolov8n.pt ile
               başlatılır (Kol N dropout'suz, Kol D H01 dropout'lu); tanı kolu RGB-only, Ultralytics standart aktarımı
               (varyantlar/h07_baskinlik_rgbcoco/egit.py, sha256 pinli ağırlık). Değerlendirme yolov8_dual / yolov8_rgb ile
               aynı yoldan. metrics.json: + h07_yuklenen_tensor, h07_agirlik_pin_ok; dual kollarda val_baskinlik_D =
               tutma(rgb_karartma) − tutma(ir_karartma) (H07 kartı D).
Bölmeler: sahne (ANA) · lit8020 (yalnız YOLOv8n kalibrasyonu; val = rastgele %20) · duman (m3fd_duman, kod yolu)

metrics.json (mAP'ler YÜZDE, 0–100; R2 kapı komutu yüzde ölçeğinde):
  val_map50, val_map5095                 pycocotools, temiz val (ANA)
  val_ap50_<sınıf> (+ alt_grup)          sınıf başına AP50
  val_fp_sayisi, val_fppi, val_duyarlilik_c25   güven ≥0.25, IoU≥0.5
  val_map50__<senaryo>, val_map5095__<senaryo>, val_fppi__<senaryo>, val_tutma__<senaryo> (= mAP50_s / mAP50_temiz)
  val_map50_bozulma_ort (mPC), val_rpc, val_map50_ddil_ort, val_map50_foto_ort
  val_map50_ic, val_map5095_ic           rakibin KENDİ doğrulayıcısı (en iyi epoch; Ultralytics/YOLOv5 ap_per_class)
  gecikme_ms (batch 1, ileri+NMS, FP32), gecikme_ucuca_ms, param_sayisi, epoch_sure_sn, egitim_sure_sn,
  degerlendirme_sure_sn, en_iyi_epoch, epoch_sayisi, cihaz (metin)
  [yalnız yolov8_dual_md] val_map50_karartma_ort = ort(rgb_karartma, ir_karartma); val_map50_paket_ort =
  ort(paket_kaybi_p30, p50); val_map50_gorulmemis_ort = ort(p30, p50, gurultu, bulaniklik, sis, ir_kontrast_kaybi)
  (H01 kartı: s0 kapısı + "eğitimde görülmemiş bozulma ort."; kuyruk/k4-h01.beklenti.json bunlara bağlı)
TEST metriği bu dosyaya ASLA yazılmaz. `--test` (K5) yalnız DDIL_TEST_KILIDI=ACIK ortam değişkeniyle açılır ve
sonuçları {RUN_DIR}/test_kilitli.json'a yazar.

Çıktılar: {RUN_DIR}/metrics.json, progress.json (canlı: adim/loss/val_map50), kosum_ayar.json, egitim/ (log, sonuç
dosyaları, weights/best.pt), degerlendirme/ (eval_ozet.json, preds_<senaryo>.json.gz).

Kullanım (kuyruk satırı; kosum.py {RUN_DIR}'i doldurur):
  python scripts/rakip_kos.py --rakip yolov8_dual --bolme sahne --seed 0 --run-dir {RUN_DIR}
  python scripts/rakip_kos.py --rakip cft --bolme duman --seed 0 --epochs 1 --imgsz 320 --batch 2 --amp kapali --run-dir {RUN_DIR}
Ortam değişkenleri: DDIL_VERI_KOK (vars. WS/data), DDIL_GORUNUM_KOK (vars. WS/cache/gorunum),
  DDIL_YEREL_CALISMA (eğitim çıktılarının yazılacağı yerel disk; Colab'da /content/calisma — Drive'a her epoch
  checkpoint yazmamak için; bitince sonuç dosyaları + best.pt RUN_DIR'e kopyalanır).
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parent
sys.path.insert(0, str(BURADA))
from bozulma import BOZULMALAR, SENARYOLAR, ozet_metrikleri  # noqa: E402
import m3fd_gorunum  # noqa: E402

REPO = {"cft": WS / "rakip" / "cft", "yolov8": WS / "rakip" / "yolov11rgbt"}
MD_EGIT = WS / "varyantlar" / "h01_modalite_dropout" / "egit.py"   # K4 H01 (yolov8_dual_md)
MD_VARSAYILAN = 0.30                                               # H01 kartı p_d
KAPI_EGIT = WS / "varyantlar" / "h02_uzamsal_kapi" / "egit.py"          # K4 H02 (yolov8_dual_kapi)
KAPI_DEGERLENDIR = WS / "varyantlar" / "h02_uzamsal_kapi" / "degerlendir.py"
KAPI_MODUL = "varyantlar.h02_uzamsal_kapi.moduller"                     # best.pt pickle sınıf yolu (--ek-modul)
DILIM_EGIT = WS / "varyantlar" / "h05_dilim_dropout" / "egit.py"        # K4 H05 (yolov8_dual_md_dilim)
DILIM_PAY_VARSAYILAN = 0.5                                              # H05 kartı: bozma bütçesinin blok payı
DILIMKAPI_EGIT = WS / "varyantlar" / "h06_dilim_kapi" / "egit.py"       # K4 H06 (yolov8_dual_md_dilim_kapi)
H07_EGIT = WS / "varyantlar" / "h07_baskinlik_rgbcoco" / "egit.py"      # K4 H07 (yolov8_dual_rgbcoco[_md], yolov8_rgb_coco)
H07_KOLLAR = {"yolov8_dual_rgbcoco": ("dual", "rgbdal"), "yolov8_dual_rgbcoco_md": ("dual", "rgbdal"),
              "yolov8_rgb_coco": ("rgb", "tum")}                         # rakip → (kol, --h07-mod)
CFT_AGIRLIK = WS / "rakip" / "agirliklar" / "yolov5l.pt"   # README "yolov5 weights (pre-train)" — yolov5l (Drive)
CFT_MODEL = REPO["cft"] / "models" / "transformer" / "yolov5l_fusion_transformerx3_FLIR_aligned.yaml"  # nc yeniden yazılır
CFT_HYP = REPO["cft"] / "data" / "hyp.scratch.yaml"
SINIFLAR = m3fd_gorunum.SINIFLAR

# Literatür protokolü varsayılanları (R3): CFT train.py argparse; YOLOv11-RGBT train_RGBT.py + makale (300 ep)
VARSAYILAN = {
    "cft": {"epochs": 100, "imgsz": 640, "batch": 16},
    "yolov8": {"epochs": 300, "imgsz": 640, "batch": 16},
}


def simdi():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def atomik_json(yol: Path, veri):
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, yol)


# ------------------------------------------------------------------ eğitim sonuç dosyası ayrıştırıcıları
def cft_sonuclari(yol: Path):
    """CFT train.py results.txt: s(epoch, mem, box, obj, cls, total, labels, img) + P, R, mAP50, mAP75, mAP, 3 val kaybı."""
    satirlar = []
    if not yol.exists():
        return satirlar
    for ln in yol.read_text(encoding="utf-8", errors="replace").splitlines():
        t = ln.split()
        if len(t) < 13 or "/" not in t[0]:
            continue
        try:
            ep = int(t[0].split("/")[0])
            satirlar.append({"epoch": ep + 1, "loss": float(t[5]), "P": float(t[8]), "R": float(t[9]),
                             "map50": float(t[10]) * 100, "map75": float(t[11]) * 100, "map5095": float(t[12]) * 100,
                             "bellek": t[1]})
        except (ValueError, IndexError):
            continue
    return satirlar


def rgbt_sonuclari(yol: Path):
    """Ultralytics results.csv."""
    satirlar = []
    if not yol.exists():
        return satirlar
    try:
        with open(yol, encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                r = {k.strip(): v.strip() for k, v in r.items() if k}
                loss = sum(float(r[k]) for k in ("train/box_loss", "train/cls_loss", "train/dfl_loss") if r.get(k))
                satirlar.append({"epoch": int(float(r["epoch"])), "loss": loss,
                                 "map50": float(r["metrics/mAP50(B)"]) * 100,
                                 "map5095": float(r["metrics/mAP50-95(B)"]) * 100,
                                 "P": float(r.get("metrics/precision(B)", "nan")), "R": float(r.get("metrics/recall(B)", "nan"))})
    except (KeyError, ValueError, OSError):
        pass
    return satirlar


def en_iyi_satir(rakip, satirlar):
    if not satirlar:
        return None
    if rakip == "cft":  # CFT utils.general.fitness: w=[0,0,0.1,0.9]·[P,R,mAP50,mAP75] (repo davranışı, aynen)
        return max(satirlar, key=lambda s: 0.1 * s["map50"] + 0.9 * s["map75"])
    return max(satirlar, key=lambda s: 0.1 * s["map50"] + 0.9 * s["map5095"])  # Ultralytics fitness


class IlerlemeYazici(threading.Thread):
    """Rakibin sonuç dosyasını okuyup {RUN_DIR}/progress.json'a {adim, loss, val_map50, ...} yazar (kosum.py --kural)."""

    def __init__(self, rakip, sonuc_yolu, progress, epoch_toplam):
        super().__init__(daemon=True)
        self.rakip, self.sonuc_yolu, self.progress, self.toplam = rakip, sonuc_yolu, progress, epoch_toplam
        self.dur = threading.Event()
        self.zamanlar = {}  # epoch → dosyada görüldüğü an

    def oku(self):
        return (cft_sonuclari if self.rakip == "cft" else rgbt_sonuclari)(self.sonuc_yolu)

    def run(self):
        son = 0
        while not self.dur.wait(10):
            s = self.oku()
            if s and s[-1]["epoch"] != son:
                son = s[-1]["epoch"]
                for x in s:
                    self.zamanlar.setdefault(x["epoch"], time.time())
                atomik_json(self.progress, {"adim": son, "epoch_toplam": self.toplam, "loss": s[-1]["loss"],
                                            "val_map50": s[-1]["map50"], "val_map5095": s[-1]["map5095"],
                                            "asama": "egitim", "zaman": simdi()})


def akit(komut, cwd, log_on_ek, env=None):
    """Alt süreci koşar, çıktısını satır satır kendi stdout'una (kosum.py → stdout.log) aktarır."""
    print(f"[rakip_kos] $ {' '.join(map(str, komut))}", flush=True)
    p = subprocess.Popen(list(map(str, komut)), cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env={**os.environ, **(env or {}), "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
                              "MPLBACKEND": "Agg"},  # Colab inline backend venv311'de yok (arıza 2026-12-01)
                         text=True, encoding="utf-8", errors="replace", bufsize=1)
    for ln in p.stdout:
        # tqdm satır içi ilerlemesi çok uzun log üretir; \r parçalarının yalnız sonunu yaz
        if "\r" in ln:
            ln = ln.rsplit("\r", 1)[-1]
        sys.stdout.write(f"{log_on_ek}{ln}" if not ln.endswith("\n") else f"{log_on_ek}{ln}")
    return p.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rakip", choices=["cft", "yolov8_dual", "yolov8_rgb", "yolov8_ir", "yolov8_dual_md", "yolov8_dual_kapi",
                                        "yolov8_dual_md_dilim", "yolov8_dual_md_dilim_kapi", "yolov8_dual_rgbcoco",
                                        "yolov8_dual_rgbcoco_md", "yolov8_rgb_coco"],
                    required=True)
    ap.add_argument("--bolme", choices=["sahne", "lit8020", "duman"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=None, help="vars.: CFT 100, YOLOv8 300 (literatür protokolü)")
    ap.add_argument("--imgsz", type=int, default=None, help="vars. 640")
    ap.add_argument("--batch", type=int, default=None, help="vars. 16")
    ap.add_argument("--workers", type=int, default=None, help="vars. Colab 8, Windows 2")
    ap.add_argument("--amp", choices=["acik", "kapali"], default="acik",
                    help="L4: acik (repo varsayılanı). Yerel GTX 1650: kapali (FP16 NaN/yavaşlık riski)")
    ap.add_argument("--cache", default=None,
                    help="YOLOv8: False|ram|disk (vars. False — Wan vd. 2025 checkpoint train_args ile aynı). "
                         "DİKKAT: 'ram' çatalda mozaik eş tamponunu dondurur ve sonucu DEĞİŞTİRİR "
                         "(rakip/TESHIS-kalib-2026-12-06.md; upstream düzeltmesi 8.3.129 PR #20474 çatalda yok)")
    ap.add_argument("--close-mosaic", type=int, default=None,
                    help="YOLOv8: vars. 10 (train_RGBT.py örneği). Wan'ın yayımlanan M3FD checkpoint'leri: 0")
    ap.add_argument("--modalite-dropout", type=float, default=None,
                    help="yalnız --rakip yolov8_dual_md / yolov8_dual_kapi / yolov8_dual_md_dilim: eğitimde toplam modalite sıfırlama olasılığı p_d (vars. 0.30)")
    ap.add_argument("--dilim-pay", type=float, default=None,
                    help="yalnız --rakip yolov8_dual_md_dilim (H05): bozma bütçesinin blok moduna ayrılan payı (vars. 0.5)")
    ap.add_argument("--bozulma", default="hepsi", help="'hepsi' | 'yok' | virgüllü senaryo listesi (yalnız değerlendirmede)")
    ap.add_argument("--bozulma-seed", type=int, default=0)
    ap.add_argument("--cihaz", default="cuda", choices=["cuda", "cpu"],
                    help="cuda yoksa DURUR (sessiz CPU düşüşü yok); cpu yalnız açıkça istenirse")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--out", default=None, help="{RUN_DIR}/metrics.json (uyumluluk; --run-dir yerine)")
    ap.add_argument("--sadece-degerlendir", default=None, help="eğitim yapma; verilen best.pt'yi değerlendir")
    ap.add_argument("--test", action="store_true",
                    help="K5: kilitli test bölümünü de değerlendir (DDIL_TEST_KILIDI=ACIK gerekir) → test_kilitli.json")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass

    run_dir = Path(a.run_dir or (Path(a.out).parent if a.out else os.environ.get("RUN_DIR", ""))).resolve()
    if not str(run_dir) or not run_dir.exists():
        raise SystemExit("HATA: --run-dir (ya da --out / RUN_DIR) gerekli ve var olmalı")
    if a.test and os.environ.get("DDIL_TEST_KILIDI") != "ACIK":
        raise SystemExit("TEST KİLİTLİ: --test yalnız K5'te, DDIL_TEST_KILIDI=ACIK ile açılır (deney-sozlesmesi M4/D1)")
    dilimkapi = a.rakip == "yolov8_dual_md_dilim_kapi"   # K4 H06: H05 + H02 kapısı
    h07 = a.rakip in H07_KOLLAR                           # K4 H07: RGB dalı / RGB-only COCO başlatma
    kapi = a.rakip == "yolov8_dual_kapi" or dilimkapi   # K4 H02: H01 dropout'u + uzamsal kapı
    dilim = a.rakip == "yolov8_dual_md_dilim" or dilimkapi   # K4 H05: H01 u çekilişi + blok modu (eşit bütçe)
    md = a.rakip in ("yolov8_dual_md", "yolov8_dual_rgbcoco_md") or kapi or dilim
    md_egit = H07_EGIT if h07 else DILIMKAPI_EGIT if dilimkapi else KAPI_EGIT if kapi else DILIM_EGIT if dilim else MD_EGIT
    if a.dilim_pay is not None and not dilim:
        raise SystemExit("HATA: --dilim-pay yalnız --rakip yolov8_dual_md_dilim ile kullanılır")
    dilim_pay = (DILIM_PAY_VARSAYILAN if a.dilim_pay is None else a.dilim_pay) if dilim else None
    if a.modalite_dropout is not None and not md:
        raise SystemExit("HATA: --modalite-dropout yalnız --rakip yolov8_dual_md / yolov8_dual_kapi ile kullanılır")
    md_p = (MD_VARSAYILAN if a.modalite_dropout is None else a.modalite_dropout) if md else None
    aile = "cft" if a.rakip == "cft" else "yolov8"
    vs = VARSAYILAN[aile]
    epochs, imgsz, batch = a.epochs or vs["epochs"], a.imgsz or vs["imgsz"], a.batch or vs["batch"]
    colab = Path("/content").exists()
    workers = a.workers if a.workers is not None else (8 if colab else 2)
    # 2026-12-06 TESHIS: eski varsayılan Colab'da 'ram' idi → çatal Mosaic tamponu donuyordu (kalibrasyon KIRMIZI kök nedeni)
    cache = a.cache or "False"
    close_mosaic = 10 if a.close_mosaic is None else a.close_mosaic
    veri = Path(os.environ.get("DDIL_VERI_KOK", WS / "data")).resolve()
    gorunum = Path(os.environ.get("DDIL_GORUNUM_KOK", WS / "cache" / "gorunum")).resolve()
    yerel = Path(os.environ["DDIL_YEREL_CALISMA"]).resolve() / run_dir.name if os.environ.get("DDIL_YEREL_CALISMA") else run_dir

    # cihaz — sessiz düşüş yok
    import torch
    if a.cihaz == "cuda" and not torch.cuda.is_available():
        print("[rakip_kos] DUR: CUDA yok ama --cihaz cuda (sessiz CPU düşüşü yasak)", flush=True)
        sys.exit(97)
    cihaz_ad = torch.cuda.get_device_name(0) if a.cihaz == "cuda" else "cpu"
    cihaz_metin = f"cuda:0 / {cihaz_ad}" if a.cihaz == "cuda" else "cpu"

    gor = m3fd_gorunum.kur(veri, gorunum, a.bolme, test=a.test)
    ayar = {"rakip": a.rakip, "bolme": a.bolme, "seed": a.seed, "epochs": epochs, "imgsz": imgsz, "batch": batch,
            "workers": workers, "amp": a.amp, "cache": cache,
            "close_mosaic": close_mosaic if aile == "yolov8" else None,
            "bozulma": a.bozulma, "bozulma_seed": a.bozulma_seed,
            "cihaz": cihaz_metin, "torch": torch.__version__, "veri": str(veri), "gorunum": gor,
            "yerel_calisma": str(yerel), "baslangic": simdi(), "colab": colab,
            "repo_commit": {"cft": "fb591c9b163177c0e950db08e213e24ddc912d41",
                            "yolov11rgbt": "9cc2e208a3d3e8452e15b5ef47e1c536766aa1f7"}[
                "cft" if aile == "cft" else "yolov11rgbt"]}
    if md:  # yalnız H01/H02 kollarında (diğer kolların kosum_ayar.json'u aynen)
        ayar["modalite_dropout"] = md_p
        ayar["egit_betigi"] = str(md_egit.relative_to(WS).as_posix())
    if kapi:
        ayar["uzamsal_kapi"] = {"katmanlar": [21, 22, 23], "gizli": 16, "ek_modul": KAPI_MODUL,
                                "degerlendirici": str(KAPI_DEGERLENDIR.relative_to(WS).as_posix())}
    if dilim:
        ayar["dilim"] = {"mod": "blok", "pay": dilim_pay, "hucre": [32, 48, 64], "q_aralik": [0.2, 0.6]}
    if h07:
        sys.path.insert(0, str(H07_EGIT.parent))
        import coco_agirlik  # noqa: E402  (stdlib)
        ayar["egit_betigi"] = str(H07_EGIT.relative_to(WS).as_posix())
        ayar["h07"] = {"kol": H07_KOLLAR[a.rakip][0], "mod": H07_KOLLAR[a.rakip][1], "agirlik": "yolov8n.pt (Ultralytics COCO)",
                       "sha256": coco_agirlik.SHA256}
    atomik_json(run_dir / "kosum_ayar.json", ayar)
    progress = run_dir / "progress.json"

    # ------------------------------------------------ EĞİTİM
    egitim_dir = yerel / "egitim"
    egitim_sure = None
    zamanlar = {}
    if a.sadece_degerlendir:
        best = Path(a.sadece_degerlendir).resolve()
    else:
        yerel.mkdir(parents=True, exist_ok=True)
        if aile == "cft":
            if not CFT_AGIRLIK.exists():
                raise SystemExit(f"HATA: CFT ön-eğitim ağırlığı yok: {CFT_AGIRLIK} (rakip/KURULUM.md: gdown 12OFGLF73CqTgOCMJAycZ8lB4eW19D0nb)")
            # model yaml: repo yaml'ı nc=6 ile yerel kopyaya yazılır (rakip/ değişmez)
            import yaml
            my = yaml.safe_load(CFT_MODEL.read_text(encoding="utf-8"))
            my["nc"] = len(SINIFLAR)
            cfg = yerel / "cft_m3fd_transformerx3.yaml"
            cfg.write_text(yaml.safe_dump(my, sort_keys=False), encoding="utf-8")
            sonuc_yolu = egitim_dir / "results.txt"
            komut = [sys.executable, BURADA / "_egit_cft.py", "--repo", REPO["cft"], "--seed", a.seed, "--amp", a.amp, "--",
                     "--weights", CFT_AGIRLIK, "--cfg", cfg, "--data", gor["yaml"]["cft"], "--hyp", CFT_HYP,
                     "--epochs", epochs, "--batch-size", batch, "--img-size", imgsz, imgsz,
                     "--device", "0" if a.cihaz == "cuda" else "cpu", "--workers", workers,
                     "--project", yerel, "--name", "egitim", "--exist-ok"]
        else:
            kol = H07_KOLLAR[a.rakip][0] if h07 else "dual" if md else a.rakip.split("_", 1)[1]
            sonuc_yolu = egitim_dir / "results.csv"
            komut = [sys.executable, md_egit if (md or h07) else BURADA / "_egit_rgbt.py", "--repo", REPO["yolov8"], "--kol", kol,
                     "--data", gor["yaml"][kol], "--epochs", epochs, "--imgsz", imgsz, "--batch", batch,
                     "--seed", a.seed, "--workers", workers, "--amp", a.amp, "--cache", cache,
                     "--close-mosaic", close_mosaic,
                     "--device", "0" if a.cihaz == "cuda" else "cpu", "--project", yerel, "--name", "egitim"]
            if md:
                komut += ["--modalite-dropout", md_p]
            if dilim:
                komut += ["--dilim-modu", "blok", "--dilim-pay", dilim_pay]
            if h07:
                komut += ["--h07-mod", H07_KOLLAR[a.rakip][1]]
        iy = IlerlemeYazici("cft" if aile == "cft" else "rgbt", sonuc_yolu, progress, epochs)
        iy.start()
        t0 = time.time()
        rc = akit(komut, cwd=yerel, log_on_ek="")
        egitim_sure = time.time() - t0
        iy.dur.set(); iy.join(timeout=15)
        zamanlar = iy.zamanlar
        if rc != 0:
            print(f"[rakip_kos] EĞİTİM BAŞARISIZ rc={rc}", flush=True)
            sys.exit(rc if 0 < rc < 256 else 1)
        best = egitim_dir / "weights" / "best.pt"
        if not best.exists():
            best = egitim_dir / "weights" / "last.pt"
        if not best.exists():
            raise SystemExit(f"HATA: ağırlık yok: {egitim_dir / 'weights'}")
        # yerel çalışma → RUN_DIR (Drive): sonuç dosyaları + best.pt (K3.5/K5 yeniden değerlendirme için)
        if yerel != run_dir:
            hedef = run_dir / "egitim"
            hedef.mkdir(parents=True, exist_ok=True)
            for f in egitim_dir.iterdir():
                if f.is_file():
                    shutil.copy2(f, hedef / f.name)
            (hedef / "weights").mkdir(exist_ok=True)
            shutil.copy2(best, hedef / "weights" / "best.pt")
            best = hedef / "weights" / "best.pt"

    # ------------------------------------------------ DEĞERLENDİRME (ortak; ayrı süreç)
    senaryolar = "temiz" if a.bozulma == "yok" else ("hepsi" if a.bozulma == "hepsi" else "temiz," + a.bozulma)
    bolum_dir = Path(gor["bolumler"]["val"]["kaynak"])
    eval_dir = run_dir / "degerlendirme"
    ek = [sys.executable, KAPI_DEGERLENDIR, "--ek-modul", KAPI_MODUL] if kapi else [sys.executable, BURADA / "rakip_degerlendir.py"]
    ek += ["--rakip", "yolov8_dual" if (md or a.rakip == "yolov8_dual_rgbcoco") else "yolov8_rgb" if a.rakip == "yolov8_rgb_coco" else a.rakip,
          "--repo", REPO[aile], "--agirlik", best, "--imgsz", imgsz, "--senaryolar", senaryolar,
          "--bozulma-seed", a.bozulma_seed, "--cihaz", "cuda:0" if a.cihaz == "cuda" else "cpu"]
    rc = akit(ek + ["--bolum-dir", bolum_dir, "--cikti", eval_dir, "--ilerleme", progress], cwd=run_dir, log_on_ek="")
    if rc != 0:
        print(f"[rakip_kos] DEĞERLENDİRME BAŞARISIZ rc={rc}", flush=True)
        sys.exit(rc if 0 < rc < 256 else 1)
    E = json.loads((eval_dir / "eval_ozet.json").read_text(encoding="utf-8"))

    # ------------------------------------------------ metrics.json (standart düz sözlük; TEST YOK)
    S = E["senaryo"]
    t = S["temiz"]
    m = {"val_map50": t["map50"], "val_map5095": t["map5095"]}
    for c in SINIFLAR:
        m[f"val_ap50_{c.lower()}"] = t["ap50_sinif"].get(c)
    m.update({"val_fp_sayisi": t["fp"], "val_fppi": t["fppi"], "val_duyarlilik_c25": t["duyarlilik_c25"]})
    for s in SENARYOLAR[1:]:
        if s in S:
            m[f"val_map50__{s}"] = S[s]["map50"]
            m[f"val_map5095__{s}"] = S[s]["map5095"]
            m[f"val_fppi__{s}"] = S[s]["fppi"]
            m[f"val_tutma__{s}"] = S[s]["map50"] / t["map50"] if t["map50"] > 0 else 0.0
    m.update(ozet_metrikleri({s: v["map50"] for s, v in S.items()}))
    if md:  # H01 türetilmiş alanları (yalnız H01/H02/H05 kolları; diğer kolların metrics.json'u aynen)
        for ad, ss in (("val_map50_karartma_ort", ("rgb_karartma", "ir_karartma")),
                       ("val_map50_paket_ort", ("paket_kaybi_p30", "paket_kaybi_p50")),
                       ("val_map50_gorulmemis_ort", ("paket_kaybi_p30", "paket_kaybi_p50", "gurultu", "bulaniklik",
                                                     "sis", "ir_kontrast_kaybi"))):
            if all(s in S for s in ss):
                m[ad] = sum(S[s]["map50"] for s in ss) / len(ss)
    if dilim:  # H05: kart tavanı (f) için p30 − p50 + 'Değişen tek şey' / plasebo denetimi sayaçları (md_sayim.json)
        if all(s in S for s in ("paket_kaybi_p30", "paket_kaybi_p50")):
            m["val_map50_paket_p30_eksi_p50"] = S["paket_kaybi_p30"]["map50"] - S["paket_kaybi_p50"]["map50"]
        ms = run_dir / "egitim" / "md_sayim.json"
        if ms.exists():
            E_ = json.loads(ms.read_text(encoding="utf-8"))["epochlar"].values()
            top = {k: sum(e.get(k, 0) for e in E_) for k in ("goruntu", "rgb_tam", "rgb_blok", "ir_tam", "ir_blok", "ikisi",
                                                            "blok_piksel_toplam", "bant")}
            g, nb = max(1, top["goruntu"]), max(1, top["rgb_blok"] + top["ir_blok"])
            m.update({"md_goruntu_toplam": top["goruntu"], "md_oran_rgb_tam": top["rgb_tam"] / g,
                      "md_oran_rgb_blok": top["rgb_blok"] / g, "md_oran_ir_tam": top["ir_tam"] / g,
                      "md_oran_ir_blok": top["ir_blok"] / g,
                      "md_oran_temiz": (top["goruntu"] - top["rgb_tam"] - top["rgb_blok"] - top["ir_tam"] - top["ir_blok"]) / g,
                      "md_ikisi_birden": top["ikisi"], "md_blok_piksel_orani_ort": top["blok_piksel_toplam"] / nb,
                      "md_tam_genislik_bant_orani": top["bant"] / nb})
    if kapi:  # H02: özdeşlik denetimi (eğitim) + mekanizma metriği (değerlendirme kancası)
        oz = run_dir / "egitim" / "kapi_ozdeslik.json"
        if oz.exists():
            O = json.loads(oz.read_text(encoding="utf-8"))["ozdeslik"]
            m["kapi_ozdeslik_maks_fark"] = max(O["eval"]["maks_mutlak_fark"], O["train"]["maks_mutlak_fark"])
        ko = eval_dir / "kapi_ozet.json"
        if ko.exists():
            orn = json.loads(ko.read_text(encoding="utf-8")).get("mekanizma_p3_p50", {}).get("oran")
            if orn is not None:
                m["val_kapi_orani_p3__paket_kaybi_p50"] = orn
    if h07:  # H07: yükleme denetimi + baskınlık endeksi D (kart tanımı; dual kollarda)
        yj = run_dir / "egitim" / "h07_yukleme.json"
        if yj.exists():
            Y = json.loads(yj.read_text(encoding="utf-8"))
            m["h07_yuklenen_tensor"] = Y.get("yuklenen_tensor")
            m["h07_agirlik_pin_ok"] = int(Y.get("agirlik_sha256") == Y.get("pin"))
        if H07_KOLLAR[a.rakip][0] == "dual" and all(f"val_tutma__{s}" in m for s in ("rgb_karartma", "ir_karartma")):
            m["val_baskinlik_D"] = m["val_tutma__rgb_karartma"] - m["val_tutma__ir_karartma"]
    sonuc_dosyasi = (run_dir / "egitim" / ("results.txt" if aile == "cft" else "results.csv"))
    satirlar = (cft_sonuclari if aile == "cft" else rgbt_sonuclari)(sonuc_dosyasi)
    eb = en_iyi_satir(aile, satirlar)
    if eb:
        m.update({"val_map50_ic": eb["map50"], "val_map5095_ic": eb["map5095"], "en_iyi_epoch": eb["epoch"]})
    m["epoch_sayisi"] = len(satirlar) if satirlar else 0
    if egitim_sure is not None:
        m["egitim_sure_sn"] = round(egitim_sure, 1)
        ep = sorted(zamanlar)
        if len(ep) >= 3:  # ilk epoch (önbellek/ısınma) hariç, ardışık epoch arası (doğrulama dahil)
            m["epoch_sure_sn"] = round((zamanlar[ep[-1]] - zamanlar[ep[1]]) / (ep[-1] - ep[1]), 2)
        elif satirlar:
            m["epoch_sure_sn"] = round(egitim_sure / len(satirlar), 2)
    else:
        m["egitim_sure_sn"] = 0.0
    m.update({"gecikme_ms": E.get("gecikme_ms"), "gecikme_ucuca_ms": E.get("gecikme_ucuca_ms"),
              "param_sayisi": E["param_sayisi"], "degerlendirme_sure_sn": E["degerlendirme_sure_sn"],
              "cihaz": cihaz_metin})
    import math

    def sonlu(v):  # GT'si olmayan sınıfın AP'si NaN → yazılmaz (katı JSON; "sonlu" kapısı ana metriği denetler)
        return v is not None and not (isinstance(v, float) and not math.isfinite(v))
    m["alt_grup"] = {f"ap50_{c}": t["ap50_sinif"].get(c) for c in SINIFLAR if sonlu(t["ap50_sinif"].get(c))}
    m = {k: v for k, v in m.items() if sonlu(v)}
    assert not any(k.startswith("test") for k in m), "test metriği metrics.json'a giremez"
    atomik_json(run_dir / "metrics.json", m)
    print(f"[rakip_kos] metrics.json yazıldı: val_map50={m['val_map50']:.2f} val_map5095={m['val_map5095']:.2f} "
          f"mPC={m.get('val_map50_bozulma_ort', float('nan')):.2f}", flush=True)

    # ------------------------------------------------ K5: kilitli test (yalnız --test + DDIL_TEST_KILIDI=ACIK)
    if a.test:
        test_dir = Path(gor["bolumler"]["test"]["kaynak"])
        rc = akit(ek + ["--bolum-dir", test_dir, "--cikti", run_dir / "test_degerlendirme"], cwd=run_dir, log_on_ek="")
        if rc == 0:
            T = json.loads((run_dir / "test_degerlendirme" / "eval_ozet.json").read_text(encoding="utf-8"))
            tk = {f"test_map50__{s}" if s != "temiz" else "test_map50": v["map50"] for s, v in T["senaryo"].items()}
            tk.update({f"test_map5095__{s}" if s != "temiz" else "test_map5095": v["map5095"] for s, v in T["senaryo"].items()})
            atomik_json(run_dir / "test_kilitli.json", {"uyari": "K5 kilitli test — metrics.json'a ALINMAZ", **tk})
    ayar["bitis"] = simdi()
    atomik_json(run_dir / "kosum_ayar.json", ayar)


if __name__ == "__main__":
    main()
