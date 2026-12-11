# -*- coding: utf-8 -*-
"""DDIL EO/IR — OOD test setleri (K2 eki): LLVIP + FLIR-aligned, YALNIZ resmî TEST bölmesi.

veri_hazirla.py desenini izler (idempotent, işaret dosyaları, sabit sha256). Model çıkarımı / metrik YOK (test kilitli).

Adımlar (--adim, virgüllü; 'hepsi' = hepsi sırayla):
  dogrula   zip boyut + sha256 (sabit değer; işaret dosyası)
  ac        yalnız test üyelerini aç → data/raw/ood/<ad>_test/  (train üyeleri AÇILMAZ)
  tara      eşleşme, çözülebilirlik, çözünürlük, kanal/IR biçimi, XML↔görüntü boyutu, sınıf sayıları,
            zip içi train∩test (CRC32+boyut), RGB↔IR hizalama vekili (gradyan faz korelasyonu; M3FD train referansı
            + karıştırılmış-çift negatif kontrol), pHash: OOD test ↔ M3FD (çapraz-veri kopya) ve test içi yakın kopya
  donustur  data/ood/<ad>/test/{images_rgb, images_ir, labels, coco.json, coco_cikar.json, istatistik.json}
            + data/ood/<ad>/{classes.txt, data.yaml, ood_esleme.json}; sınıf kimlikleri M3FD uzayında (People=0, Car=1)
  bozulma_uyum  değerlendirici okuma yolu + bozulma.py 9 senaryo biçim/ölçek denetimi (model YOK) + README.md
  damsdet   kutu düzeyi karşılaştırma: DAMSDet (gjj45/DAMSDet @ faeed361) coco_LLVIP / coco_FLIR_align val.json
  paketle   Colab zip'i: data/ood_paket/ood_<ad>_test.zip (arcname ood/<ad>/..., data.yaml path=/content/data/ood/<ad>)

Kullanım (WS kökünden):
  env/.venv/Scripts/python.exe -I scripts/ood_hazirla.py --adim hepsi
"""
import argparse
import hashlib
import json
import random
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

BURADA = Path(__file__).resolve().parent
sys.path.insert(0, str(BURADA))
from veri_hazirla import (SINIFLAR, bagla, json_oku, json_yaz, liste_oku, liste_yaz, log, phash,  # noqa: E402
                          sha256_dosya, sha256_metin)

WS = BURADA.parent

# ---------------------------------------------------------------- sabitler
# Zip'ler kullanıcı tarafından tarayıcıda Drive "Kopyasını oluştur" ile alındı (R7; yerel gdown "Too many users"
# kotasına takıldı). Hash'ler 2026-12-08'de ölçüldü (resmî hash yayımlanmamış) ve burada sabitlendi.
OOD = {
    "llvip": {
        "zip": "raw/ood/LLVIP.zip", "bayt": 4003858172,
        "sha256": "b3b55475c093ac54663c467859eb31a82b840b53a7196ad1887cb547e4518b45",
        "kaynak": "github.com/bupt-ai-cz/LLVIP download_dataset.md → Google Drive id 1VTlT3Y7e1h-Zsne4zahjx5q0TK2ClMVv",
        "lisans": "https://github.com/bupt-ai-cz/LLVIP/blob/main/Term%20of%20Use%20and%20License.md",
        "test_kaynak": "arşivdeki resmî bölme: LLVIP/{visible,infrared}/test/ (README: 12025 train / 3463 test)",
    },
    "flir": {
        "zip": "raw/ood/aligned.zip", "bayt": 1358345083,
        "sha256": "1771794405fcbbb90a7d898845bfe551e3f3f52b5ffae7185a88cb8c356e74ff",
        "kaynak": "Zhang vd. 2020 (arXiv 2009.12664) FLIR-aligned → Google Drive id 1xHDMGl6HJZwtarNWkEV3T4O9X4ZQYz2Y",
        "lisans": "https://www.flir.com/oem/adas/adas-dataset-form/ (FLIR ADAS v1.3 türevi)",
        "test_kaynak": "arşivdeki align/align_validation.txt (1013; FLIR ADAS v1.3 'validation' klasörü). CFT FLIR_aligned.yaml "
                       "val_*: align_validation.txt; DAMSDet coco_FLIR_align/val.txt aynı liste → literatürde 'test' = bu bölme",
    },
}
# Sınıf eşlemesi (OOD GT → M3FD kimliği). Ortak olmayan GT sınıfları ana coco.json'da yok-sayma bölgesi olur.
ESLEME = {"person": 0, "car": 1}          # People=0, Car=1 (SINIFLAR sırası)
YOKSAY = {"bicycle", "dog"}              # FLIR: M3FD karşılığı yok
KATEGORI = {"llvip": [0], "flir": [0, 1]}
COLAB_KOK = "/content/data/ood"
HIZA_GENISLIK = 320                      # hizalama vekili için ortak çözünürlük (genişlik, px)
REF_N = 300                              # M3FD referans / karıştırılmış kontrol çift sayısı
SEED = 0


def kok_yol(a, rel):
    return a.kok / rel


# ---------------------------------------------------------------- dogrula
def adim_dogrula(a):
    durum = {}
    for ad, info in OOD.items():
        zp = kok_yol(a, info["zip"])
        if not zp.exists():
            sys.exit(f"{ad}: zip yok: {zp} (kullanıcı adımı: Drive kopyası → data/raw/ood/)")
        if zp.stat().st_size != info["bayt"]:
            sys.exit(f"{ad}: boyut {zp.stat().st_size} != {info['bayt']}")
        isaret = zp.with_suffix(".sha256")
        if isaret.exists() and isaret.read_text().split()[0] == info["sha256"] and zp.stat().st_mtime <= isaret.stat().st_mtime:
            log(f"{ad}: sha256 daha önce doğrulandı (işaret).")
        else:
            log(f"{ad}: sha256 hesaplanıyor ...")
            s = sha256_dosya(zp)
            if s != info["sha256"]:
                sys.exit(f"{ad}: SHA256 UYUŞMUYOR {s}")
            isaret.write_text(f"{s}  {zp.name}\n")
            log(f"{ad}: sha256 OK {s}")
        with zipfile.ZipFile(zp) as z:
            n = len(z.infolist())
        durum[ad] = {"zip": info["zip"], "bayt": info["bayt"], "sha256": info["sha256"], "zip_uye_sayisi": n}
    return durum


# ---------------------------------------------------------------- test üyeleri (yalnız test)
def test_uyeleri(ad, z):
    """(id → {rgb, ir, xml} üye adı) ve tüm üye listesi; yalnız resmî test bölmesi."""
    adlar = [i.filename for i in z.infolist()]
    kume = set(adlar)
    uye = {}
    if ad == "llvip":
        vis = {Path(n).stem for n in adlar if n.startswith("LLVIP/visible/test/") and n.endswith(".jpg")}
        ir = {Path(n).stem for n in adlar if n.startswith("LLVIP/infrared/test/") and n.endswith(".jpg")}
        for i in sorted(vis | ir):
            uye[i] = {"rgb": f"LLVIP/visible/test/{i}.jpg", "ir": f"LLVIP/infrared/test/{i}.jpg",
                      "xml": f"LLVIP/Annotations/{i}.xml"}
        ekler = ["LLVIP/README.md"]
    else:
        liste = z.read("align/align_validation.txt").decode("utf-8").split()
        for s in liste:
            k = s.replace("_PreviewData", "")          # FLIR_xxxxx
            uye[k] = {"rgb": f"align/JPEGImages/{k}_RGB.jpg", "ir": f"align/JPEGImages/{k}_PreviewData.jpeg",
                      "xml": f"align/Annotations/{k}_PreviewData.xml"}
        ekler = ["align/align_validation.txt", "align/align_train.txt"]
    return uye, kume, ekler


def adim_ac(a):
    out = {}
    for ad, info in OOD.items():
        hedef = a.kok / "raw" / "ood" / f"{ad}_test"
        isaret = hedef / ".acildi"
        with zipfile.ZipFile(kok_yol(a, info["zip"])) as z:
            uye, kume, ekler = test_uyeleri(ad, z)
            if isaret.exists():
                log(f"{ad}: test üyeleri zaten açılmış → {hedef}")
            else:
                hedef.mkdir(parents=True, exist_ok=True)
                cek = [m for d in uye.values() for m in d.values() if m in kume] + [e for e in ekler if e in kume]
                for m in cek:
                    if m.startswith("/") or ".." in m.split("/"):
                        sys.exit(f"Güvensiz zip yolu: {m}")
                log(f"{ad}: {len(cek)} test üyesi açılıyor → {hedef}")
                for m in cek:
                    z.extract(m, hedef)
                isaret.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        out[ad] = hedef
    return out


# ---------------------------------------------------------------- tara
def hiza_kaydirma(g_rgb, g_ir):
    """RGB↔IR hizalama vekili: ortak çözünürlükte Sobel gradyan büyüklüğü + Hanning pencereli faz korelasyonu.
    Dönüş: (dx, dy) ÖZGÜN piksel cinsinden, yanıt (0–1; tepe keskinliği)."""
    import cv2
    import numpy as np
    h, w = g_rgb.shape[:2]
    s = HIZA_GENISLIK / w
    boy = (HIZA_GENISLIK, int(round(h * s)))
    res = []
    for g in (g_rgb, g_ir):
        k = cv2.resize(g, boy, interpolation=cv2.INTER_AREA).astype(np.float32)
        gx = cv2.Sobel(k, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(k, cv2.CV_32F, 0, 1, ksize=3)
        m = cv2.magnitude(gx, gy)
        m = (m - m.mean()) / (m.std() + 1e-6)
        res.append(m)
    pen = cv2.createHanningWindow((boy[0], boy[1]), cv2.CV_32F)
    (dx, dy), yanit = cv2.phaseCorrelate(res[0], res[1], pen)
    return dx / s, dy / s, float(yanit)


def dagilim(v):
    import numpy as np
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size), "min": round(float(v.min()), 3), "p05": round(float(np.percentile(v, 5)), 3),
            "p25": round(float(np.percentile(v, 25)), 3), "medyan": round(float(np.median(v)), 3),
            "p75": round(float(np.percentile(v, 75)), 3), "p95": round(float(np.percentile(v, 95)), 3),
            "max": round(float(v.max()), 3), "ort": round(float(v.mean()), 3)}


def hiza_ozet(kayitlar, w_ref):
    """kayitlar: [(dx, dy, yanit)] özgün px. Göreli eşikler: |kayma| ≤ genişliğin %1'i / %2'si."""
    import numpy as np
    if not kayitlar:
        return {"n": 0}
    d = np.array([np.hypot(x, y) for x, y, _ in kayitlar])
    r = np.array([y for _, _, y in kayitlar])
    return {"kayma_px": dagilim(d), "kayma_genislik_orani": dagilim(d / w_ref), "yanit": dagilim(r),
            "oran_kayma_le_%1": round(float((d / w_ref <= 0.01).mean()), 4),
            "oran_kayma_le_%2": round(float((d / w_ref <= 0.02).mean()), 4)}


def xml_oku(b):
    r = ET.fromstring(b)
    sz = r.find("size")
    wh = (int(float(sz.findtext("width"))), int(float(sz.findtext("height"))),
          int(float(sz.findtext("depth") or 0))) if sz is not None else None
    nes = []
    for o in r.findall("object"):
        bb = o.find("bndbox")
        nes.append([o.findtext("name").strip(), *(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")),
                    int(o.findtext("difficult") or 0)])
    return wh, nes


def crc_cakisma(ad, z, uye):
    """Zip başlığındaki CRC32+boyut ile test↔train tam-kopya sayımı (train AÇILMADAN)."""
    tr_on = ("LLVIP/visible/train/", "LLVIP/infrared/train/") if ad == "llvip" else None
    info = {i.filename: i for i in z.infolist()}
    if ad == "llvip":
        tr = [i for n, i in info.items() if n.startswith(tr_on) and not n.endswith("/")]
    else:
        trl = z.read("align/align_train.txt").decode("utf-8").split()
        tr = []
        for s in trl:
            k = s.replace("_PreviewData", "")
            for m in (f"align/JPEGImages/{k}_RGB.jpg", f"align/JPEGImages/{k}_PreviewData.jpeg"):
                if m in info:
                    tr.append(info[m])
    tr_imza = Counter((i.CRC, i.file_size) for i in tr)
    te = [info[m] for d in uye.values() for k, m in d.items() if k != "xml" and m in info]
    te_imza = Counter((i.CRC, i.file_size) for i in te)
    return {"train_goruntu_uye": len(tr), "test_goruntu_uye": len(te),
            "test_train_crc_boyut_esit": sum(1 for s in te_imza if s in tr_imza),
            "test_ici_tekrar_eden_imza": sum(1 for c in te_imza.values() if c > 1)}


def adim_tara(a):
    import cv2
    import numpy as np
    m3fd_ph = {}
    tablo = a.splits / "m3fd_phash.csv"
    for l in tablo.read_text(encoding="utf-8").splitlines()[1:]:
        i, v, r = l.split(",")
        m3fd_ph[i] = (int(v, 16), int(r, 16))
    m3fd_gorulen = liste_oku(a.splits / "m3fd_sahne_train.txt") + liste_oku(a.splits / "m3fd_sahne_val.txt")
    sonuc = {}
    for ad, info in OOD.items():
        cikti = a.kok / "meta" / f"ood_{ad}_tarama.json"
        if cikti.exists() and not a.zorla:
            log(f"{ad}: tarama mevcut → {cikti}")
            sonuc[ad] = json_oku(cikti)
            continue
        ham = a.kok / "raw" / "ood" / f"{ad}_test"
        with zipfile.ZipFile(kok_yol(a, info["zip"])) as z:
            uye, kume, _ = test_uyeleri(ad, z)
            crc = crc_cakisma(ad, z, uye)
        eksik = {"rgb": [], "ir": [], "xml": []}
        bozuk, boyut_farkli, xml_farkli = [], [], []
        kanal = Counter()
        ir_kanal_esit = ir_kanal_farkli = 0
        ir_kanal_maxfark = []
        cozunurluk = Counter()
        parlak_rgb, parlak_ir = [], []
        hiza, ph = [], {}
        kayit = {}
        sinif = Counter()
        zor = 0
        nesnesiz = []
        kutu_disari = 0
        kutu_dejenere = 0
        for n, (i, m) in enumerate(sorted(uye.items())):
            yok = [k for k in ("rgb", "ir", "xml") if m[k] not in kume]
            for k in yok:
                eksik[k].append(i)
            if "rgb" in yok or "ir" in yok:
                continue
            rgb = cv2.imread(str(ham / m["rgb"]), cv2.IMREAD_UNCHANGED)
            ir = cv2.imread(str(ham / m["ir"]), cv2.IMREAD_UNCHANGED)
            if rgb is None or ir is None:
                bozuk.append(i)
                continue
            hr, wr = rgb.shape[:2]
            hi, wi = ir.shape[:2]
            cr = 1 if rgb.ndim == 2 else rgb.shape[2]
            ci = 1 if ir.ndim == 2 else ir.shape[2]
            kanal[f"rgb_c{cr}_{rgb.dtype}|ir_c{ci}_{ir.dtype}"] += 1
            cozunurluk[f"rgb{wr}x{hr}|ir{wi}x{hi}"] += 1
            if (wr, hr) != (wi, hi):
                boyut_farkli.append(i)
            if ci == 3:
                f = int(max(np.abs(ir[..., 0].astype(np.int16) - ir[..., 1]).max(),
                            np.abs(ir[..., 1].astype(np.int16) - ir[..., 2]).max()))
                ir_kanal_maxfark.append(f)
                if f == 0:
                    ir_kanal_esit += 1
                else:
                    ir_kanal_farkli += 1
            g_rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY) if cr == 3 else rgb
            g_ir = cv2.cvtColor(ir, cv2.COLOR_BGR2GRAY) if ci == 3 else ir
            parlak_rgb.append(float(g_rgb.mean()))
            parlak_ir.append(float(g_ir.mean()))
            if (wr, hr) == (wi, hi):
                hiza.append(hiza_kaydirma(g_rgb, g_ir))
            ph[i] = (phash(g_rgb), phash(g_ir))
            nes = []
            if "xml" not in yok:
                wh, nes = xml_oku((ham / m["xml"]).read_bytes())
                if wh is not None and (wh[0], wh[1]) != (wr, hr):
                    xml_farkli.append(i)
                for o in nes:
                    sinif[o[0]] += 1
                    zor += o[5]
                    if o[1] < 0 or o[2] < 0 or o[3] > wr or o[4] > hr:
                        kutu_disari += 1
                    if min(o[3], wr) - max(o[1], 0) < 1 or min(o[4], hr) - max(o[2], 0) < 1:
                        kutu_dejenere += 1
            if not nes:
                nesnesiz.append(i)
            kayit[i] = {"w": wr, "h": hr, "nesne": nes}
            if n % 500 == 0:
                log(f"{ad}: tara {n}/{len(uye)}")
        # hizalama referansları: M3FD sahne/train (yayımcı hizalı diyor) + karıştırılmış (yanlış) çift negatif kontrol
        rnd = random.Random(SEED)
        ref_ids = sorted(rnd.sample(liste_oku(a.splits / "m3fd_sahne_train.txt"), REF_N))
        m3 = a.kok / "raw" / "m3fd"
        ref, ref_w = [], []
        for i in ref_ids:
            gv = cv2.imread(str(m3 / "Vis" / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
            gi = cv2.imread(str(m3 / "Ir" / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
            ref.append(hiza_kaydirma(gv, gi))
            ref_w.append(gv.shape[1])
        idler = sorted(kayit)
        kar = idler[:]
        rnd.shuffle(kar)
        orneklem = sorted(rnd.sample(idler, min(REF_N, len(idler))))
        karisik = []
        for i in orneklem:
            j = kar[idler.index(i)]
            if j == i:
                continue
            gv = cv2.imread(str(ham / uye[i]["rgb"]), cv2.IMREAD_GRAYSCALE)
            gi = cv2.imread(str(ham / uye[j]["ir"]), cv2.IMREAD_GRAYSCALE)
            if gv.shape == gi.shape:
                karisik.append(hiza_kaydirma(gv, gi))
        w0 = Counter(k["w"] for k in kayit.values()).most_common(1)[0][0]
        kar_yanit = np.array([y for _, _, y in karisik])
        esik = float(np.percentile(kar_yanit, 95)) if kar_yanit.size else None
        gercek_yanit = np.array([y for _, _, y in hiza])
        # pHash: OOD test ↔ M3FD (çapraz-veri kopya) ve test içi en yakın komşu
        def nn_min(sorgu, ref_deg):
            r = np.array(ref_deg, dtype=np.uint64)
            o = []
            for q in sorgu:
                x = np.bitwise_xor(r, np.uint64(q))
                o.append(np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1))
            return o
        m3_rgb = [m3fd_ph[i][0] for i in m3fd_gorulen]
        m3_ir = [m3fd_ph[i][1] for i in m3fd_gorulen]
        m3_tum_rgb = [v[0] for v in m3fd_ph.values()]
        q_rgb = [ph[i][0] for i in idler]
        q_ir = [ph[i][1] for i in idler]
        nn_m3_rgb = [int(x.min()) for x in nn_min(q_rgb, m3_rgb)]
        nn_m3_ir = [int(x.min()) for x in nn_min(q_ir, m3_ir)]
        nn_m3tum_rgb = [int(x.min()) for x in nn_min(q_rgb, m3_tum_rgb)]
        ici = []
        for k, x in enumerate(nn_min(q_rgb, q_rgb)):
            x = x.copy()
            x[k] = 99
            ici.append(int(x.min()))
        ici = np.array(ici)
        # kutu boyu (COCO alan kovaları, özgün piksel)
        kova = defaultdict(Counter)
        for k in kayit.values():
            for o in k["nesne"]:
                ar = max(0.0, o[3] - o[1]) * max(0.0, o[4] - o[2])
                kova[o[0]]["kucuk<32²" if ar < 32 ** 2 else ("orta<96²" if ar < 96 ** 2 else "buyuk")] += 1
        r = {
            "test_cift_uye": len(uye),
            "eksik": {k: len(v) for k, v in eksik.items()}, "eksik_ornek": {k: v[:10] for k, v in eksik.items()},
            "cozulemeyen_cift": bozuk, "rgb_ir_boyut_farkli": len(boyut_farkli), "xml_boyut_farkli": len(xml_farkli),
            "xml_boyut_farkli_ornek": xml_farkli[:10],
            "gecerli_cift": len(kayit), "cozunurluk": dict(cozunurluk), "kanal_tipi": dict(kanal),
            "ir_3kanal_kanallar_esit": ir_kanal_esit, "ir_3kanal_kanallar_farkli": ir_kanal_farkli,
            "ir_kanal_maxfark": dagilim(ir_kanal_maxfark) if ir_kanal_maxfark else None,
            "ortalama_parlaklik_rgb": dagilim(parlak_rgb), "ortalama_parlaklik_ir": dagilim(parlak_ir),
            "sinif_nesne_ham": dict(sinif), "nesne_ham_toplam": sum(sinif.values()), "difficult": zor,
            "nesnesiz_goruntu": len(nesnesiz), "kutu_goruntu_disina_tasan": kutu_disari, "kutu_dejenere_kirpma_sonrasi": kutu_dejenere,
            "kutu_alan_kovasi": {c: dict(v) for c, v in kova.items()},
            "zip_ici_test_train": crc,
            "hizalama": {
                "yontem": f"gri→{HIZA_GENISLIK}px genişlik, Sobel büyüklüğü (z-skor), Hanning pencereli cv2.phaseCorrelate; "
                          f"kayma özgün piksele ölçeklendi. Vekil ölçüdür (çapraz-modal kenar uyumu), piksel-doğru kayıt değil.",
                "ood_test": hiza_ozet(hiza, w0),
                "m3fd_sahne_train_referans": dict(hiza_ozet(ref, float(np.median(ref_w))), n_kaynak=f"random.Random({SEED}).sample({REF_N})"),
                "karisik_cift_negatif_kontrol": hiza_ozet(karisik, w0),
                "esik_yanit_karisik_p95": round(esik, 4) if esik is not None else None,
                "oran_yanit_gt_karisik_p95": round(float((gercek_yanit > esik).mean()), 4) if esik is not None else None,
            },
            "phash": {
                "nn_m3fd_gorulen_rgb": dict(dagilim(nn_m3_rgb), le4=int((np.array(nn_m3_rgb) <= 4).sum())),
                "nn_m3fd_gorulen_ir": dict(dagilim(nn_m3_ir), le4=int((np.array(nn_m3_ir) <= 4).sum())),
                "nn_m3fd_tum4200_rgb": dict(dagilim(nn_m3tum_rgb), le4=int((np.array(nn_m3tum_rgb) <= 4).sum())),
                "test_ici_nn_rgb": dict(dagilim(ici), le4_oran=round(float((ici <= 4).mean()), 4), esit0=int((ici == 0).sum())),
                "m3fd_gorulen_tanim": "M3FD sahne train+val (modellerin gördüğü 3.368 kare)",
            },
            "kayit": kayit,
        }
        json_yaz(cikti, r)
        log(f"{ad}: tarama yazıldı → {cikti} | geçerli {len(kayit)} | çözünürlük {dict(cozunurluk)} | sınıf {dict(sinif)}")
        sonuc[ad] = r
    return sonuc


# ---------------------------------------------------------------- dönüştür
def ad_esle(ad, i):
    """Ortak dosya adı (RGB ve IR aynı ad; değerlendirici images_rgb/ ve images_ir/'den aynı file_name okur)."""
    return f"{i}.jpg"


def img_id(ad, i):
    return int(i) if ad == "llvip" else int(i.split("_")[1])


def adim_donustur(a, tarama):
    out = {}
    for ad, info in OOD.items():
        t = tarama[ad]
        ham = a.kok / "raw" / "ood" / f"{ad}_test"
        kok = a.kok / "ood" / ad
        hedef = kok / "test"
        ids = sorted(t["kayit"])
        liste_p = a.splits / f"ood_{ad}_test.txt"
        if liste_p.exists():
            assert liste_oku(liste_p) == ids, f"{ad}: sabit test listesi ile taranan küme farklı — DUR"
        else:
            liste_yaz(liste_p, ids)
        imz = sha256_metin("\n".join(ids))
        isaret = hedef / ".tamam"
        if isaret.exists() and isaret.read_text().strip() == imz and not a.zorla:
            log(f"{ad}: dönüşüm mevcut ({imz[:12]})")
            out[ad] = json_oku(hedef / "istatistik.json")
            continue
        if hedef.exists():
            import shutil
            shutil.rmtree(hedef)
        for d in ("images_rgb", "images_ir", "labels"):
            (hedef / d).mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(kok_yol(a, info["zip"])) as z:
            uye, _, _ = test_uyeleri(ad, z)
        kats = [{"id": c, "name": SINIFLAR[c], "ood_kaynak": [k for k, v in ESLEME.items() if v == c][0]} for c in KATEGORI[ad]]
        bas = {"description": f"{ad} resmî test — M3FD sınıf uzayında sıfır-atış OOD", "bbox": "VOC xmin,ymin,xmax,ymax → COCO [x,y,w,h] (piksel, kaydırma yok, görüntüye kırpılmış)"}
        coco = {"info": dict(bas, varyant="ANA: ortak olmayan GT (bicycle, dog) her ortak kategori için iscrowd=1 yok-sayma bölgesi"),
                "images": [], "annotations": [], "categories": kats}
        coco_c = {"info": dict(bas, varyant="EK: ortak olmayan GT tamamen çıkarıldı"), "images": [], "annotations": [], "categories": kats}
        say, yok_say, atlanan, bos = Counter(), Counter(), 0, 0
        aid = aid_c = 1
        for i in ids:
            k = t["kayit"][i]
            w, h = k["w"], k["h"]
            fn = ad_esle(ad, i)
            bagla(ham / uye[i]["rgb"], hedef / "images_rgb" / fn, a.bagla)
            bagla(ham / uye[i]["ir"], hedef / "images_ir" / fn, a.bagla)
            iid = img_id(ad, i)
            im = {"id": iid, "file_name": fn, "width": w, "height": h, "ood_kaynak_id": i}
            coco["images"].append(im)
            coco_c["images"].append(dict(im))
            satir = []
            for ad_s, x1, y1, x2, y2, _ in k["nesne"]:
                x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
                y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
                if x2 - x1 < 1 or y2 - y1 < 1:
                    atlanan += 1
                    continue
                bb = [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)]
                alan = round((x2 - x1) * (y2 - y1), 2)
                if ad_s in ESLEME:
                    c = ESLEME[ad_s]
                    if c not in KATEGORI[ad]:
                        sys.exit(f"{ad}: {ad_s} beklenmiyordu (kategori listesi dışında)")
                    say[SINIFLAR[c]] += 1
                    satir.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
                    for cc, idref in ((coco, "a"), (coco_c, "c")):
                        cc["annotations"].append({"id": aid if idref == "a" else aid_c, "image_id": iid, "category_id": c,
                                                  "bbox": bb, "area": alan, "iscrowd": 0})
                        if idref == "a":
                            aid += 1
                        else:
                            aid_c += 1
                elif ad_s in YOKSAY:
                    yok_say[ad_s] += 1
                    for c in KATEGORI[ad]:
                        coco["annotations"].append({"id": aid, "image_id": iid, "category_id": c, "bbox": bb, "area": alan,
                                                    "iscrowd": 1, "ignore": 1, "ood_kaynak_sinif": ad_s})
                        aid += 1
                else:
                    sys.exit(f"{ad}: beklenmeyen sınıf {ad_s} ({i})")
            if not satir:
                bos += 1
            (hedef / "labels" / f"{Path(fn).stem}.txt").write_text("\n".join(satir) + ("\n" if satir else ""), encoding="utf-8")
        json_yaz(hedef / "coco.json", coco)
        json_yaz(hedef / "coco_cikar.json", coco_c)
        ist = {"cift": len(ids), "nesne_ortak_toplam": sum(say.values()),
               "sinif_nesne_m3fd_uzayi": {SINIFLAR[c]: say.get(SINIFLAR[c], 0) for c in KATEGORI[ad]},
               "yoksay_bolgesi_kaynak": dict(yok_say),
               "coco_ana_annotation": len(coco["annotations"]), "coco_ana_iscrowd": sum(x["iscrowd"] for x in coco["annotations"]),
               "coco_cikar_annotation": len(coco_c["annotations"]),
               "ortak_sinif_nesnesiz_goruntu": bos, "atlanan_dejenere_kutu": atlanan,
               "cozunurluk": t["cozunurluk"], "liste_sha256": imz,
               "coco_sha256": sha256_dosya(hedef / "coco.json"), "coco_cikar_sha256": sha256_dosya(hedef / "coco_cikar.json")}
        json_yaz(hedef / "istatistik.json", ist)
        (kok / "classes.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")
        (kok / "data.yaml").write_text(yaml_metin(kok.as_posix(), ad), encoding="utf-8")
        json_yaz(kok / "ood_esleme.json", esleme_belgesi(ad))
        isaret.write_text(imz)
        log(f"{ad}: dönüştürüldü → {hedef} | {ist['cift']} çift | {ist['sinif_nesne_m3fd_uzayi']} | yok-say {dict(yok_say)}")
        out[ad] = ist
    return out


def yaml_metin(path_deger, ad):
    y = [f"# OOD {ad} — YALNIZ resmî test (ood_hazirla.py üretti). RGB ve IR aynı dosya adı; tek etiket.",
         "# Etiket kimlikleri M3FD uzayında (nc=6, modeller 6 sınıfla eğitildi); GT yalnız ortak sınıfları içerir:",
         f"#   {', '.join(SINIFLAR[c] for c in KATEGORI[ad])}. mAP yalnız bu sınıflar üzerinden alınır (diğer tahminler yok sayılır).",
         "# train/val YOK: val ve test aynı klasörü gösterir (yalnız değerlendirme; seçim/ayar YAPILMAZ).",
         f"path: {path_deger}", "val: test/images_rgb", "val_ir: test/images_ir", "test: test/images_rgb", "test_ir: test/images_ir",
         f"nc: {len(SINIFLAR)}", "names: [" + ", ".join(f"'{c}'" for c in SINIFLAR) + "]"]
    return "\n".join(y) + "\n"


def esleme_belgesi(ad):
    return {
        "veri": ad, "model_sinif_sirasi": SINIFLAR,
        "gt_esleme": {"person": "People (0)", "car": "Car (1)"} if ad == "flir" else {"person": "People (0)"},
        "gt_yoksay_ana": sorted(YOKSAY) if ad == "flir" else [],
        "degerlendirme_kategorileri": [SINIFLAR[c] for c in KATEGORI[ad]],
        "tahmin_kurali": "Model 6 sınıf üretir; yalnız degerlendirme_kategorileri kimlikli tahminler puanlanır "
                         "(pycocotools catIds=GT kategorileri). Bus/Motorcycle/Lamp/Truck (ve LLVIP'te Car) tahminleri atılır.",
        "eslenmeyen": {"Motorcycle↔bicycle": "EŞLENMEZ: motorlu iki teker ile bisiklet farklı nesne; M3FD Motorcycle sınıfı "
                                             "bisiklet içermediği tanımlıdır; eşleme sıfır-atış AP'yi anlamsal olarak kirletir",
                       "Bus/Truck↔car": "ANA'da eşlenmez (FLIR 'car' tanımı); duyarlılık satırı K5'te tahmin yeniden-adlandırmasıyla, "
                                        "GT değişmeden"},
        "coco_json": {"coco.json": "ANA — ortak olmayan GT (bicycle, dog) iscrowd=1 yok-sayma bölgesi (her ortak kategori için bir kopya)",
                      "coco_cikar.json": "EK — ortak olmayan GT tamamen çıkarıldı (üzerindeki tahminler FP sayılabilir)"},
    }


# ---------------------------------------------------------------- DAMSDet karşılaştırması
def adim_damsdet(a, tarama):
    kok = WS / "baselines" / "damsdet" / "dataset"
    yol = {"llvip": kok / "coco_LLVIP" / "annotations" / "val.json", "flir": kok / "coco_FLIR_align" / "annotations" / "val.json"}
    out = {}
    for ad, p in yol.items():
        if not p.exists():
            out[ad] = "DAMSDet json yok"
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        kat = {c["id"]: c["name"] for c in d["categories"]}
        fn = {im["id"]: Path(im["file_name"]).stem for im in d["images"]}
        biz = Counter()
        for i, k in tarama[ad]["kayit"].items():
            for o in k["nesne"]:
                biz[(i, o[0], round(o[1], 1), round(o[2], 1), round(o[3] - o[1], 1), round(o[4] - o[2], 1))] += 1
        onlar = Counter((fn[x["image_id"]], kat[x["category_id"]], *(round(v, 1) for v in x["bbox"])) for x in d["annotations"])
        ortak = sum((biz & onlar).values())
        sadece_biz = biz - onlar
        out[ad] = {"damsdet_goruntu": len(d["images"]), "damsdet_kutu": len(d["annotations"]), "bizim_ham_kutu": sum(biz.values()),
                   "eslesen_kutu": ortak, "yalniz_bizde": dict(Counter(k[1] for k in sadece_biz.elements())),
                   "yalniz_damsdette": sum((onlar - biz).values()),
                   "goruntu_kumesi_ayni": set(fn.values()) == set(tarama[ad]["kayit"]),
                   "kaynak": "gjj45/DAMSDet @ faeed361a0ff668550339fcf48a3b4eeeb128eb8"}
        log(f"{ad}: DAMSDet karşılaştırma {out[ad]}")
    json_yaz(a.kok / "meta" / "ood_damsdet_karsilastirma.json", out)
    return out



# ---------------------------------------------------------------- bozulma.py uyumu (model YOK; yalnız biçim/ölçek)
def boyut_cft(h0, w0, imgsz):      # rakip_degerlendir.CftUyarlayici.boyutla
    r = imgsz / max(h0, w0)
    return (int(h0 * r), int(w0 * r)) if r != 1 else (h0, w0)


def boyut_catal(h0, w0, imgsz):    # rakip_degerlendir.RgbtUyarlayici.boyutla
    import numpy as np
    r = imgsz / max(h0, w0)
    return (min(int(np.ceil(h0 * r)), imgsz), min(int(np.ceil(w0 * r)), imgsz)) if r != 1 else (h0, w0)


def adim_bozulma_uyum(a, tarama, n_ornek=40, imgsz=640):
    """Değerlendiricinin okuma yolu (RGB IMREAD_COLOR, IR IMREAD_GRAYSCALE) + iki rakibin yeniden boyutlaması +
    bozulma.boz'un 9 senaryosu: biçim hatası yok mu; şerit (16 px, model ölçeği) sayısı ve etkin kayıp oranı."""
    import math
    import cv2
    import numpy as np
    from bozulma import PARAM, SENARYOLAR, SURUM, boz
    out = {"bozulma_surum": SURUM, "senaryolar": SENARYOLAR, "imgsz": imgsz}
    def serit(h1):
        r = {}
        for s in ("paket_kaybi_p30", "paket_kaybi_p50"):
            n = math.ceil(h1 / PARAM[s]["serit_yukseklik"])
            k = int(round(PARAM[s]["p"] * n))
            r[s] = {"serit_sayisi": n, "kayip_serit": k, "etkin_oran": round(k / n, 4)}
        return r
    m3 = Counter((k["h"], k["w"]) for k in json_oku(a.kok / "meta" / "m3fd_tarama.json")["kayit"].values())
    (h0, w0), _ = m3.most_common(1)[0]
    out["m3fd_referans"] = {"ozgun": f"{w0}x{h0}", "model_olcegi_cft": boyut_cft(h0, w0, imgsz),
                            "model_olcegi_catal": boyut_catal(h0, w0, imgsz),
                            "serit": serit(boyut_cft(h0, w0, imgsz)[0]),
                            "serit_ozgun_px": round(16 * h0 / boyut_cft(h0, w0, imgsz)[0], 2)}
    for ad in OOD:
        hedef = a.kok / "ood" / ad / "test"
        coco = json_oku(hedef / "coco.json")
        ims = sorted(coco["images"], key=lambda x: x["id"])
        sec = random.Random(SEED).sample(ims, min(n_ornek, len(ims)))
        hata, ir_gri_kanal0_ayni, ir_gri_kanal0_farkli = [], 0, 0
        olc = Counter()
        dusen = Counter()
        for g in sec:
            rgb0 = cv2.imread(str(hedef / "images_rgb" / g["file_name"]), cv2.IMREAD_COLOR)
            ir0 = cv2.imread(str(hedef / "images_ir" / g["file_name"]), cv2.IMREAD_GRAYSCALE)
            irh = cv2.imread(str(hedef / "images_ir" / g["file_name"]), cv2.IMREAD_UNCHANGED)
            k0 = irh if irh.ndim == 2 else irh[..., 0]
            if np.array_equal(ir0, k0):
                ir_gri_kanal0_ayni += 1
            else:
                ir_gri_kanal0_farkli += 1
            h0, w0 = rgb0.shape[:2]
            for ad_r, fn, interp in (("cft", boyut_cft, cv2.INTER_AREA), ("catal", boyut_catal, cv2.INTER_LINEAR)):
                h1, w1 = fn(h0, w0, imgsz)
                olc[f"{ad_r}:{w0}x{h0}->{w1}x{h1}"] += 1
                if (h1, w1) != (h0, w0):
                    rgb1 = cv2.resize(rgb0, (w1, h1), interpolation=interp)
                    ir1 = cv2.resize(ir0, (w1, h1), interpolation=interp)
                else:
                    rgb1, ir1 = rgb0, ir0
                for s in SENARYOLAR:
                    try:
                        r2, i2, bil = boz(rgb1, ir1, s, g["id"], 0)
                        assert r2.shape == rgb1.shape and i2.shape == ir1.shape and r2.dtype == np.uint8 and i2.dtype == np.uint8
                        if "dusen_modalite" in bil and ad_r == "cft":
                            dusen[f"{s}:{bil['dusen_modalite']}"] += 1
                    except Exception as e:  # noqa
                        hata.append(f"{g['file_name']} {ad_r} {s}: {e}")
        h0, w0 = ims[0]["height"], ims[0]["width"]
        h1 = boyut_cft(h0, w0, imgsz)[0]
        out[ad] = {"ornek": len(sec), "hata": hata[:20], "hata_sayisi": len(hata), "olcek": dict(olc),
                   "ir_okuma": {"IMREAD_GRAYSCALE==kanal0": ir_gri_kanal0_ayni, "farkli": ir_gri_kanal0_farkli},
                   "serit": serit(h1), "serit_ozgun_px": round(16 * h0 / h1, 2), "dusen_modalite_ornek": dict(dusen)}
        log(f"{ad}: bozulma uyumu — hata {len(hata)}, ölçek {dict(olc)}, şerit {out[ad]['serit']}")
    json_yaz(a.kok / "meta" / "ood_bozulma_uyum.json", out)
    return out


def readme_yaz(a, ad, ist, tar, uyum):
    """data/ood/<ad>/README.md — paketle Colab zip'ine girer."""
    kat = ", ".join(SINIFLAR[c] for c in KATEGORI[ad])
    u = uyum.get(ad, {}) if uyum else {}
    m = uyum.get("m3fd_referans", {}) if uyum else {}
    ser = u.get("serit", {})
    satir = [
        f"# OOD test seti — {ad.upper()} (yalnız resmî test bölmesi)",
        "",
        "Üreten: `env/.venv/Scripts/python.exe -I scripts/ood_hazirla.py --adim hepsi` (WS kökünden). Ayrıntı: `data/data_manifest.md` §2–4.",
        "",
        f"- Kaynak: {OOD[ad]['kaynak']}; zip sha256 `{OOD[ad]['sha256']}`.",
        f"- Test bölmesi: {OOD[ad]['test_kaynak']}.",
        f"- Lisans: {OOD[ad]['lisans']} — yalnız akademik, yalnız test bölmesi, OOD (kullanıcı kabulü 2026-11-23). Yeniden dağıtılmaz.",
        f"- Çift: {ist['cift']} · çözünürlük {', '.join(tar['cozunurluk'])} · kanal {', '.join(tar['kanal_tipi'])}.",
        f"- GT (M3FD sınıf uzayında): {ist['sinif_nesne_m3fd_uzayi']}; yok-sayma bölgesi kaynağı: {ist['yoksay_bolgesi_kaynak'] or 'yok'}.",
        f"- Liste imzası (sha256, sıralı id): `{ist['liste_sha256']}` (= `test/.tamam`, `data/splits/ood_{ad}_test.txt`).",
        "",
        "## Biçim",
        "`test/images_rgb/<ad>.jpg` ve `test/images_ir/<ad>.jpg` aynı dosya adı; `test/labels/<ad>.txt` YOLO (yalnız ortak sınıflar, M3FD kimlikleri);",
        "`test/coco.json` ANA (ortak olmayan GT → `iscrowd=1` yok-sayma), `test/coco_cikar.json` EK (ortak olmayan GT çıkarılmış).",
        f"Kategori kimlikleri M3FD sırasıyla aynı: {kat} (`0 People`, `1 Car`). `data.yaml` nc=6 (modeller 6 sınıfla eğitildi).",
        "",
        "## Değerlendirme kuralı (sıfır-atış, test kilitli)",
        f"- Yalnız ortak sınıfların AP'si: {kat}. Diğer sınıf tahminleri (Bus, Motorcycle, Lamp, Truck"
        + (", Car" if ad == "llvip" else "") + ") puanlanmaz (pycocotools `catIds` = GT kategorileri; ek kod gerekmez).",
        "- Motorcycle↔bicycle EŞLENMEZ; Bus/Truck→Car yalnız K5 duyarlılık satırı (tahmin yeniden-adlandırma, GT değişmez).",
        "- Seçim/ayar/eşik bu sette YAPILMAZ; her model bir kez değerlendirilir.",
        "",
        "## Bozulma senaryoları (kullanıcı onayı 2026-12-08)",
        "M3FD protokolündeki 9 senaryonun TAMAMI koşulur: temiz, rgb_karartma, ir_karartma, paket_kaybi_p30, paket_kaybi_p50,",
        "gurultu, bulaniklik, sis, ir_kontrast_kaybi. Bozulmalar DEĞERLENDİRME ANINDA `scripts/bozulma.py` ile uygulanır",
        "(`rakip_degerlendir.py --senaryolar hepsi`, bozulma_seed=0, model giriş ölçeğinde); veriye GÖMÜLMEZ — bu klasördeki görüntüler temizdir.",
        "",
        "## bozulma.py uyumu (ölçüldü: `data/meta/ood_bozulma_uyum.json`)",
        f"- IR okuma: değerlendirici IR'ı `IMREAD_GRAYSCALE` okur; {u.get('ir_okuma')} (örneklem {u.get('ornek')}).",
        f"- Model ölçeği (imgsz 640): {u.get('olcek')}; M3FD referansı {m.get('ozgun')} → {m.get('model_olcegi_cft')}.",
        f"- Paket kaybı şeridi 16 px MODEL ölçeğinde: {ad} {ser.get('paket_kaybi_p30', {}).get('serit_sayisi')} şerit "
        f"(özgün ≈{u.get('serit_ozgun_px')} px) vs M3FD {m.get('serit', {}).get('paket_kaybi_p30', {}).get('serit_sayisi')} şerit "
        f"(özgün ≈{m.get('serit_ozgun_px')} px). Etkin kayıp oranı p30: {ser.get('paket_kaybi_p30', {}).get('etkin_oran')} "
        f"(M3FD {m.get('serit', {}).get('paket_kaybi_p30', {}).get('etkin_oran')}), p50: {ser.get('paket_kaybi_p50', {}).get('etkin_oran')}.",
        f"- 9 senaryo × 2 rakip yeniden-boyutlaması biçim hatası: {u.get('hata_sayisi')}.",
        "",
        "## Değerlendirici notu (K5 öncesi deney-yürütücü)",
        "mAP50 / mAP50:95 `rakip_degerlendir.py` ile değişiklik GEREKTİRMEZ. FPPI/duyarlılık (`fp_say`) ise (i) GT dışı sınıf",
        "tahminlerini FP sayar, (ii) `iscrowd=1` bölgelerini GT sayar → OOD'de FPPI için tahminler GT kategorilerine süzülmeli ve",
        "crowd bölgeleri GT'den çıkarılıp üzerine düşen tahminler yok sayılmalı.",
    ]
    (a.kok / "ood" / ad / "README.md").write_text("\n".join(satir) + "\n", encoding="utf-8")

# ---------------------------------------------------------------- paketle (Colab)
def adim_paketle(a):
    out = {}
    pd = a.kok / "ood_paket"
    pd.mkdir(parents=True, exist_ok=True)
    for ad in OOD:
        kok = a.kok / "ood" / ad
        zp = pd / f"ood_{ad}_test.zip"
        imz = (kok / "test" / ".tamam").read_text().strip()
        isaret = zp.with_suffix(".imza")
        if zp.exists() and isaret.exists() and isaret.read_text().split()[0] == imz and not a.zorla:
            log(f"{ad}: paket mevcut → {zp}")
        else:
            tmp = zp.with_suffix(".zip.tmp")
            with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
                for p in sorted(kok.rglob("*")):
                    if not p.is_file():
                        continue
                    arc = f"ood/{ad}/{p.relative_to(kok).as_posix()}"
                    if p.name == "data.yaml":
                        continue
                    comp = zipfile.ZIP_DEFLATED if p.suffix in (".json", ".txt") else zipfile.ZIP_STORED
                    z.write(p, arc, compress_type=comp)
                z.writestr(f"ood/{ad}/data.yaml", yaml_metin(f"{COLAB_KOK}/{ad}", ad), compress_type=zipfile.ZIP_DEFLATED)
            tmp.replace(zp)
            isaret.write_text(f"{imz}  test-liste-imzası\n")
        s = sha256_dosya(zp)
        with zipfile.ZipFile(zp) as z:
            n = len(z.infolist())
        out[ad] = {"zip": f"data/ood_paket/{zp.name}", "bayt": zp.stat().st_size, "sha256": s, "uye": n,
                   "colab_acma": f"unzip -q {zp.name} -d /content/data  → {COLAB_KOK}/{ad}/test", "liste_imzasi": imz}
        (zp.with_suffix(".sha256")).write_text(f"{s}  {zp.name}\n")
        log(f"{ad}: paket {zp} {out[ad]['bayt']} bayt sha256 {s[:12]}")
    json_yaz(a.kok / "meta" / "ood_paket.json", out)
    return out


# ---------------------------------------------------------------- manifest json güncelle
def manifest_guncelle(a, parca):
    p = a.kok / "data_manifest.json"
    man = json_oku(p) if p.exists() else {}
    ood = man.get("ood") if isinstance(man.get("ood"), dict) else {}
    for ad in OOD:
        d = ood.get(ad) if isinstance(ood.get(ad), dict) else {}
        for k, v in parca.items():
            if v and ad in v:
                d[k] = v[ad]
        d["kaynak"] = OOD[ad]["kaynak"]
        d["lisans"] = OOD[ad]["lisans"]
        d["test_kaynak"] = OOD[ad]["test_kaynak"]
        ood[ad] = d
    ood["esleme"] = {"gt": ESLEME, "yoksay": sorted(YOKSAY), "kategori": {k: [SINIFLAR[c] for c in v] for k, v in KATEGORI.items()}}
    ood["guncelleme"] = time.strftime("%Y-%m-%d %H:%M")
    man["ood"] = ood
    json_yaz(p, man)
    log("manifest json güncellendi:", p)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kok", type=Path, default=WS / "data")
    p.add_argument("--splits", type=Path, default=None)
    p.add_argument("--adim", default="hepsi")
    p.add_argument("--bagla", choices=["hardlink", "copy"], default="hardlink")
    p.add_argument("--zorla", action="store_true")
    a = p.parse_args()
    a.kok = a.kok.resolve()
    a.splits = (a.splits or a.kok / "splits").resolve()
    ad = set(a.adim.split(","))
    hepsi = "hepsi" in ad
    t0 = time.time()
    parca = {}
    if hepsi or "dogrula" in ad:
        parca["zip"] = adim_dogrula(a)
    if hepsi or "ac" in ad:
        adim_ac(a)
    tarama = adim_tara(a) if (hepsi or ad & {"tara", "donustur", "damsdet", "bozulma_uyum"}) else None
    if tarama:
        parca["tarama"] = {k: {kk: vv for kk, vv in v.items() if kk != "kayit"} for k, v in tarama.items()}
    if hepsi or "donustur" in ad:
        parca["donustur"] = adim_donustur(a, tarama)
    if hepsi or "damsdet" in ad:
        parca["damsdet"] = adim_damsdet(a, tarama)
    if hepsi or "bozulma_uyum" in ad:
        parca["bozulma_uyum"] = adim_bozulma_uyum(a, tarama)
        for k in OOD:
            readme_yaz(a, k, json_oku(a.kok / "ood" / k / "test" / "istatistik.json"), tarama[k],
                       parca["bozulma_uyum"])
    if hepsi or "paketle" in ad:
        parca["paket"] = adim_paketle(a)
    manifest_guncelle(a, parca)
    log(f"bitti ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
