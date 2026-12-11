# -*- coding: utf-8 -*-
"""DDIL EO/IR — veri hazırlama (K2): M3FD indir + doğrula + aç + bölme + YOLO/COCO dönüştür + sızıntı denetimi.

Idempotent: her adım çıktısı varsa ve doğrulanıyorsa atlar. Yerelde ve Colab'da aynı bölmeyi üretir;
bölme listeleri (`splits/*.txt`) WS'de saklanır, varsa YENİDEN ÜRETİLMEZ, yalnız okunur ve sha256'ları
manifestteki değerle karşılaştırılır.

Kullanım (yerel):
  env/.venv/Scripts/python.exe -I scripts/veri_hazirla.py --adim hepsi
Kullanım (Colab; zip Drive'dan /content'e kopyalanmış ya da gdown ile indirilecek):
  python -I veri_hazirla.py --kok /content/data --splits <DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon/data/splits \
         --zip <DRIVE_KOK>/DDIL-eoir-guvenilirlik-fuzyon/data/raw/M3FD_Detection.zip --adim hepsi --bagla copy

Adımlar: indir, ac, tara (anotasyon+eşleşme+boyut), phash, bolme, donustur, sizinti, duman, manifest; `hepsi` hepsini sırayla.
LLVIP / FLIR-aligned: lisans/form kabulü gerektirir → `--lisans-kabul llvip,flir` VERİLMEDEN indirilmez (kullanıcı kararı).
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import struct
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
try:  # -I modu PYTHONIOENCODING'i yok sayar
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# ---------------------------------------------------------------- sabitler (kaynak + hash)
M3FD = {
    "ad": "M3FD_Detection",
    "gdrive_klasor": "https://drive.google.com/drive/folders/1H-oO7bgRuVFYDcMGvxstT1nmy0WF_Y_6",
    "gdrive_id": "1C8kkYkj1Xls6UtvJ4h6UajiPcvaQ7eeI",
    "dosya": "M3FD_Detection.zip",
    "bayt": 6117900029,
    # ölçülen (resmî hash yayımlanmamış; 2026-11-23 indirmesi)
    "sha256": "62780f67569cd35e631aba449a45781e4eff4f3e2a4bb962dd02551f110a3407",
    "md5": "f0fc19e5357bdcd0cebbf3ebfc6ed403",
}
SINIFLAR = ["People", "Car", "Bus", "Motorcycle", "Lamp", "Truck"]  # DAMSDet label_list.txt ile aynı sıra
N_M3FD = 4200

# Literatürde paylaşılmış bölme listeleri (sabit commit; sha256 ölçülen)
LIT_LISTELER = {
    "damsdet_train": ("https://raw.githubusercontent.com/gjj45/DAMSDet/faeed361a0ff668550339fcf48a3b4eeeb128eb8/dataset/coco_m3fd/train.txt", None),
    "damsdet_val": ("https://raw.githubusercontent.com/gjj45/DAMSDet/faeed361a0ff668550339fcf48a3b4eeeb128eb8/dataset/coco_m3fd/val.txt", None),
    "e2emfd_trainval": ("https://raw.githubusercontent.com/icey-zhang/E2E-MFD-HOD/49b72b631b40485cdf86492711ee379d0c5df6bb/datasets/M3FD/ImageSets/Main/trainval.txt", None),
    "e2emfd_test": ("https://raw.githubusercontent.com/icey-zhang/E2E-MFD-HOD/49b72b631b40485cdf86492711ee379d0c5df6bb/datasets/M3FD/ImageSets/Main/test.txt", None),
    "eme_zxsplit_train": ("https://raw.githubusercontent.com/XueZ-phd/Efficient-RGB-T-Early-Fusion-Detection/603fb7ee5b395dc95955f8888f99cf9f3d9442de/dataset/m3fd-zxSplit/train.txt", None),
    "eme_zxsplit_test": ("https://raw.githubusercontent.com/XueZ-phd/Efficient-RGB-T-Early-Fusion-Detection/603fb7ee5b395dc95955f8888f99cf9f3d9442de/dataset/m3fd-zxSplit/test.txt", None),
}
SEMALAR_DONUSTUR = ("sahne", "lituyum8020")   # zxsplit yalnız liste (şef kararı 2026-11-23)

# Lisans kabulü gerektiren OOD setleri (yalnız --lisans-kabul ile)
LLVIP = {
    "gdrive_id": "1VTlT3Y7e1h-Zsne4zahjx5q0TK2ClMVv",
    "dosya": "LLVIP.zip",
    "lisans": "https://github.com/bupt-ai-cz/LLVIP/blob/main/Term%20of%20Use%20and%20License.md",
}
FLIR = {
    "gdrive_id": "1xHDMGl6HJZwtarNWkEV3T4O9X4ZQYz2Y",  # Zhang vd. 2020 (arXiv 2009.12664) özgün bağlantısı
    "dosya": "FLIR_aligned.zip",
    "lisans": "https://www.flir.com/oem/adas/adas-dataset-form/",
}

SEED = 0
BLOK_TAVAN = 1 / 3      # val bloğu en fazla hedefin 1/3ü (çeşitlilik)
VAL_ORAN = 0.10          # toplam havuzun %10'u kadar val (blok bazlı, train havuzundan)
DUMAN = {"train": 64, "val": 32}


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def sha256_dosya(p, blok=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(blok)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_metin(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def json_yaz(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def json_oku(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def liste_yaz(p, ids):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")


def liste_oku(p):
    return [l.strip() for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def png_boyut(p):
    """PNG IHDR'den (genişlik, yükseklik, renk tipi, bit derinliği) — görüntüyü çözmeden."""
    with open(p, "rb") as f:
        h = f.read(33)
    if h[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"PNG değil: {p}")
    w, hh = struct.unpack(">II", h[16:24])
    return w, hh, h[25], h[24]


# ---------------------------------------------------------------- adım: indir
def adim_indir(a):
    hedef = a.kok / "raw" / "m3fd_zip" / M3FD["dosya"]
    if a.zip:
        hedef = Path(a.zip)
        if not hedef.exists():
            sys.exit(f"--zip yok: {hedef}")
    if hedef.exists() and hedef.stat().st_size == M3FD["bayt"]:
        log("zip mevcut, boyut tutuyor:", hedef)
    else:
        hedef.parent.mkdir(parents=True, exist_ok=True)
        import gdown  # noqa
        log("gdown ile indiriliyor:", M3FD["gdrive_id"])
        gdown.download(id=M3FD["gdrive_id"], output=str(hedef), quiet=False, resume=True)
    isaret = hedef.with_suffix(".sha256")
    if isaret.exists() and isaret.read_text().split()[0] == M3FD["sha256"] and \
            hedef.stat().st_mtime <= isaret.stat().st_mtime:
        log("sha256 daha önce doğrulandı (işaret dosyası).")
    else:
        log("sha256 hesaplanıyor ...")
        s = sha256_dosya(hedef)
        if s != M3FD["sha256"]:
            sys.exit(f"SHA256 UYUŞMUYOR: {s} != {M3FD['sha256']}")
        isaret.write_text(f"{s}  {hedef.name}\n")
        log("sha256 OK", s)
    a.zip_yol = hedef
    return hedef


# ---------------------------------------------------------------- adım: aç
def adim_ac(a):
    ham = a.kok / "raw" / "m3fd"
    isaret = ham / ".acildi"
    if isaret.exists():
        log("zaten açılmış:", ham)
        return ham
    zp = getattr(a, "zip_yol", None) or adim_indir(a)
    ham.mkdir(parents=True, exist_ok=True)
    log("açılıyor →", ham)
    with zipfile.ZipFile(zp) as z:
        for i in z.infolist():
            ad = i.filename
            if ad.startswith("/") or ".." in ad.split("/"):
                sys.exit(f"Güvensiz zip yolu: {ad}")
        z.extractall(ham)
    for d, uz in (("Vis", ".png"), ("Ir", ".png"), ("Annotation", ".xml")):
        n = len(list((ham / d).glob("*" + uz)))
        if n != N_M3FD:
            sys.exit(f"{d}: {n} dosya (beklenen {N_M3FD})")
    isaret.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return ham


# ---------------------------------------------------------------- adım: tara
def adim_tara(a):
    ham = a.kok / "raw" / "m3fd"
    cikti = a.kok / "meta" / "m3fd_tarama.json"
    if cikti.exists() and not a.zorla:
        log("tarama mevcut:", cikti)
        return json_oku(cikti)
    vis = {p.stem for p in (ham / "Vis").glob("*.png")}
    ir = {p.stem for p in (ham / "Ir").glob("*.png")}
    ann = {p.stem for p in (ham / "Annotation").glob("*.xml")}
    eslesme = {
        "vis": len(vis), "ir": len(ir), "ann": len(ann),
        "vis_eksik_ir": sorted(vis - ir), "ir_eksik_vis": sorted(ir - vis),
        "ann_eksik_goruntu": sorted(ann - vis), "goruntu_eksik_ann": sorted(vis - ann),
    }
    kayit = {}
    boyut_sayac = Counter()
    boyut_uyumsuz = []
    renk = Counter()
    adlar = Counter()
    zor = 0
    bozuk_kutu = []
    for i in sorted(vis & ir):
        wv, hv, ctv, bdv = png_boyut(ham / "Vis" / f"{i}.png")
        wi, hi, cti, bdi = png_boyut(ham / "Ir" / f"{i}.png")
        renk[(f"vis_ct{ctv}_bd{bdv}", f"ir_ct{cti}_bd{bdi}")] += 1
        boyut_sayac[f"{wv}x{hv}"] += 1
        if (wv, hv) != (wi, hi):
            boyut_uyumsuz.append(i)
        objs = []
        xmlw = xmlh = None
        if i in ann:
            r = ET.parse(ham / "Annotation" / f"{i}.xml").getroot()
            sz = r.find("size")
            if sz is not None:
                xmlw, xmlh = int(float(sz.findtext("width"))), int(float(sz.findtext("height")))
            for o in r.findall("object"):
                ad = o.findtext("name").strip()
                adlar[ad] += 1
                d = int(o.findtext("difficult") or 0)
                zor += d
                bb = o.find("bndbox")
                x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
                objs.append([ad, x1, y1, x2, y2, d])
        kayit[i] = {"w": wv, "h": hv, "xml_wh": [xmlw, xmlh], "nesne": objs}
    xml_boyut_farkli = [i for i, k in kayit.items() if k["xml_wh"][0] is not None and k["xml_wh"] != [k["w"], k["h"]]]
    sonuc = {
        "eslesme": eslesme, "boyut_dagilimi": dict(boyut_sayac), "vis_ir_boyut_uyumsuz": boyut_uyumsuz,
        "png_renk_tipleri": {f"{k[0]}|{k[1]}": v for k, v in renk.items()},
        "xml_boyut_farkli": xml_boyut_farkli, "sinif_adlari_ham": dict(adlar), "difficult_toplam": zor,
        "kayit": kayit,
    }
    json_yaz(cikti, sonuc)
    log("tarama yazıldı:", cikti, "| boyutlar:", dict(boyut_sayac), "| sınıf adları:", dict(adlar))
    return sonuc


# ---------------------------------------------------------------- adım: phash (sızıntı + sahne segmentasyonu)
def phash(gri):
    import cv2
    import numpy as np
    k = cv2.resize(gri, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(k)[:8, :8]
    m = np.median(d)
    bits = (d > m).flatten()
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def adim_phash(a):
    """Her görüntü için 64-bit pHash (RGB→gri ve IR). Tablo splits/ altında saklanır → bölme deterministik."""
    import cv2
    ham = a.kok / "raw" / "m3fd"
    tablo = a.splits / "m3fd_phash.csv"
    if tablo.exists() and not a.zorla:
        log("phash tablosu mevcut:", tablo)
    else:
        satir = ["id,phash_vis,phash_ir"]
        ids = sorted(p.stem for p in (ham / "Vis").glob("*.png"))
        for n, i in enumerate(ids):
            gv = cv2.imread(str(ham / "Vis" / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
            gi = cv2.imread(str(ham / "Ir" / f"{i}.png"), cv2.IMREAD_GRAYSCALE)
            satir.append(f"{i},{phash(gv):016x},{phash(gi):016x}")
            if n % 500 == 0:
                log("phash", n, "/", len(ids))
        a.splits.mkdir(parents=True, exist_ok=True)
        tablo.write_text("\n".join(satir) + "\n", encoding="utf-8")
        log("phash tablosu yazıldı:", tablo)
    ph = {}
    for l in tablo.read_text(encoding="utf-8").splitlines()[1:]:
        i, v, r = l.split(",")
        ph[i] = (int(v, 16), int(r, 16))
    return ph


def ham_mesafe(x, y):
    return bin(x ^ y).count("1")


# ---------------------------------------------------------------- adım: bölme
def lit_listeleri_getir(a):
    """Literatür listelerini sabit commit URL'sinden indirir (yoksa), ID'leri 5 haneli köke normalleştirir."""
    kd = a.splits / "source"
    kd.mkdir(parents=True, exist_ok=True)
    out = {}
    for ad, (url, _) in LIT_LISTELER.items():
        p = kd / f"{ad}.txt"
        if not p.exists():
            log("liste indiriliyor:", url)
            with urllib.request.urlopen(url, timeout=60) as r:
                p.write_bytes(r.read())
        out[ad] = [Path(x).stem if x.endswith(".png") else x for x in liste_oku(p)]
    return out


def eme_segmentleri(eme_train, eme_test):
    """EME zxSplit örtük segmentleri: her video segmenti = ardışık train koşusu + onu izleyen test koşusu
    ([zhang_2025_eme]: 'her segmentin ilk %70'i train'). Bir test→train geçişi yeni segment başlatır.
    TarDAL meta/scenario.json arşivde olmadığından sahne vekili olarak kullanılır."""
    etiket = {i: "tr" for i in eme_train}
    etiket.update({i: "te" for i in eme_test})
    ids = sorted(etiket, key=int)
    seg_no, s = {}, 0
    for k, i in enumerate(ids):
        if k > 0 and (etiket[ids[k - 1]] == "te" and etiket[i] == "tr" or int(i) != int(ids[k - 1]) + 1):
            s += 1
        seg_no[i] = s
    return seg_no


def segment_bloklari(havuz, seg_no):
    """Havuzdaki kareleri EME video segmentine göre gruplar (segment başına tek blok; blok, segmentin bu
    havuzdaki TÜM karelerini içerir → bir video segmenti asla train ile val arasında bölünmez)."""
    g = defaultdict(list)
    for i in sorted(havuz, key=int):
        g[seg_no[i]].append(i)
    return [g[k] for k in sorted(g)]


def blok_val_ayir(havuz, hedef_n, seed, seg_no):
    """Train havuzundan blok bazlı val: bloklar seed'li karıştırılır, hedef_n'e ulaşana dek bütün blok eklenir
    (rastgele kare değil). Hedefi %15'ten fazla aşacak blok atlanır."""
    seg = segment_bloklari(havuz, seg_no)
    sira = list(range(len(seg)))
    random.Random(seed).shuffle(sira)
    val, secilen = [], []
    for k in sira:
        if len(val) >= hedef_n:
            break
        if len(val) + len(seg[k]) > hedef_n * 1.15 or len(seg[k]) > hedef_n * BLOK_TAVAN:
            continue  # val tek sahneye yaslanmasın: blok ≤ hedef×BLOK_TAVAN
        val.extend(seg[k])
        secilen.append(k)
    val_s = set(val)
    return sorted(set(havuz) - val_s, key=int), sorted(val_s, key=int), seg, secilen


SEMA_BOLUMLERI = {"sahne": ("train", "val", "test"), "lituyum8020": ("train", "test"), "zxsplit": ("train", "test")}


def adim_bolme(a, ph):
    """Şemalar (şef kararı 2026-11-23):
      sahne       — ANA. test = DAMSDet val (831, Guo vd. ECCV 2024); val = DAMSDet train'den ~%10 ardışık-kare blokları (seed=0)
      lituyum8020 — seed=0 rastgele 80/20 (3360/840); yalnız dual-stream YOLOv8 uygulama kalibrasyonu (Liang 8:2 listesi yayımlı değil)
      zxsplit     — YEDEK, EME (Zhang vd. 2025) yayımlı listesi 2905/1295; yalnız liste, dönüştürülmez."""
    lit = lit_listeleri_getir(a)
    hepsi = [f"{i:05d}" for i in range(N_M3FD)]
    seg_no = eme_segmentleri(lit["eme_zxsplit_train"], lit["eme_zxsplit_test"])
    semalar = {}
    meta_p = a.splits / "m3fd_bolme_meta.json"
    mevcut = all((a.splits / f"m3fd_{s}_{b}.txt").exists() for s, bl in SEMA_BOLUMLERI.items() for b in bl)
    if mevcut and not a.yeniden_bol:
        log("bölme listeleri mevcut — okunuyor (yeniden üretilmez).")
        for s, bl in SEMA_BOLUMLERI.items():
            semalar[s] = {b: liste_oku(a.splits / f"m3fd_{s}_{b}.txt") for b in bl}
    else:
        d_tr, d_te = lit["damsdet_train"], lit["damsdet_val"]
        hedef = round(VAL_ORAN * (len(d_tr) + len(d_te)))
        tr, va, seg, secilen = blok_val_ayir(d_tr, hedef, SEED, seg_no)
        semalar["sahne"] = {"train": tr, "val": va, "test": sorted(d_te, key=int)}
        rr = hepsi[:]
        random.Random(SEED).shuffle(rr)
        n_tr = int(0.8 * len(rr))
        semalar["lituyum8020"] = {"train": sorted(rr[:n_tr], key=int), "test": sorted(rr[n_tr:], key=int)}
        semalar["zxsplit"] = {"train": sorted(lit["eme_zxsplit_train"], key=int), "test": sorted(lit["eme_zxsplit_test"], key=int)}
        for s, d in semalar.items():
            for b, ids in d.items():
                liste_yaz(a.splits / f"m3fd_{s}_{b}.txt", ids)
        bloklar = [seg[k] for k in sorted(secilen, key=lambda k: int(seg[k][0]))]
        json_yaz(meta_p, {
            "seed": SEED, "val_oran_hedef": VAL_ORAN,
            "sinif_sirasi": SINIFLAR,
            "sahne": {"rol": "ANA",
                      "test_kaynak": LIT_LISTELER["damsdet_val"][0], "train_havuz_kaynak": LIT_LISTELER["damsdet_train"][0],
                      "val_yontem": (f"DAMSDet train havuzu EME video segmentlerine (73 segment; zxSplit listesinden örtük; "
                                     f"test→train geçişi = yeni segment) göre bloklandı; bloklar random.Random({SEED}).shuffle ile "
                                     f"karıştırılıp hedef {hedef} çifte ulaşana dek BÜTÜN blok olarak val'e alındı (hedefi %15'ten "
                                     f"fazla aşan ya da hedefin 1/3'ünden büyük blok atlandı). Bir segment train ile val arasında bölünmez."),
                      "train_havuz_blok_sayisi": len(seg), "val_blok_sayisi": len(secilen),
                      "val_bloklari_ilk_son_n": [[b[0], b[-1], len(b)] for b in bloklar],
                      "dislanan": sorted(set(hepsi) - set(d_tr) - set(d_te))},
            "lituyum8020": {"rol": "kalibrasyon (tek koşum)", "yontem": f"random.Random({SEED}).shuffle(00000..04199); ilk %80 train",
                            "not": "Literatür geleneği val=test; ayrı val yok (yalnız kalibrasyon, seçim yapılmaz)"},
            "zxsplit": {"rol": "YEDEK (yalnız liste)", "kaynak": [LIT_LISTELER["eme_zxsplit_train"][0], LIT_LISTELER["eme_zxsplit_test"][0]],
                        "eme_segment_sayisi": len(set(seg_no.values()))},
        })
    for s, d in semalar.items():
        k = list(d.values())
        for x in range(len(k)):
            for y in range(x + 1, len(k)):
                assert not (set(k[x]) & set(k[y])), f"{s}: bölmeler kesişiyor"
    hashler = {f"m3fd_{s}_{b}.txt": sha256_dosya(a.splits / f"m3fd_{s}_{b}.txt") for s, d in semalar.items() for b in d}
    log("bölme sayıları:", {s: {b: len(v) for b, v in d.items()} for s, d in semalar.items()})
    a.seg_no = seg_no
    a.lit = lit
    return semalar, hashler


# ---------------------------------------------------------------- adım: dönüştür (YOLO + COCO)
def bagla(src, dst, yontem):
    if dst.exists():
        return
    if yontem == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def yolo_satir(nesne, w, h):
    ad, x1, y1, x2, y2, _ = nesne
    x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
    y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None, None
    c = SINIFLAR.index(ad)
    return (f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}",
            [c, x1, y1, x2 - x1, y2 - y1])


def donustur_bolme(a, tarama, ids, hedef, ad_etiketi):
    ham = a.kok / "raw" / "m3fd"
    isaret = hedef / ".tamam"
    imz = sha256_metin("\n".join(ids))
    if isaret.exists() and isaret.read_text().strip() == imz and not a.zorla:
        return json_oku(hedef / "istatistik.json")
    if hedef.exists():
        shutil.rmtree(hedef)
    for d in ("images_rgb", "images_ir", "labels"):
        (hedef / d).mkdir(parents=True, exist_ok=True)
    coco = {"info": {"description": f"M3FD {ad_etiketi}", "bbox": "VOC xmin,ymin,xmax,ymax → COCO [x,y,w,h] (piksel, kaydırma yok, görüntüye kırpılmış)"},
            "images": [], "annotations": [], "categories": [{"id": k, "name": n} for k, n in enumerate(SINIFLAR)]}
    say = Counter()
    atlanan = 0
    bos = 0
    aid = 1
    boyut = Counter()
    for i in ids:
        k = tarama["kayit"][i]
        w, h = k["w"], k["h"]
        boyut[f"{w}x{h}"] += 1
        bagla(ham / "Vis" / f"{i}.png", hedef / "images_rgb" / f"{i}.png", a.bagla)
        bagla(ham / "Ir" / f"{i}.png", hedef / "images_ir" / f"{i}.png", a.bagla)
        satirlar = []
        coco["images"].append({"id": int(i), "file_name": f"{i}.png", "width": w, "height": h})
        for o in k["nesne"]:
            s, bb = yolo_satir(o, w, h)
            if s is None:
                atlanan += 1
                continue
            satirlar.append(s)
            say[SINIFLAR[bb[0]]] += 1
            coco["annotations"].append({"id": aid, "image_id": int(i), "category_id": bb[0],
                                        "bbox": [round(v, 2) for v in bb[1:]], "area": round(bb[3] * bb[4], 2),
                                        "iscrowd": 0})
            aid += 1
        if not satirlar:
            bos += 1
        (hedef / "labels" / f"{i}.txt").write_text("\n".join(satirlar) + ("\n" if satirlar else ""), encoding="utf-8")
    json_yaz(hedef / "coco.json", coco)
    ist = {"cift": len(ids), "nesne_toplam": sum(say.values()), "sinif_nesne": {c: say.get(c, 0) for c in SINIFLAR},
           "etiketsiz_goruntu": bos, "atlanan_dejenere_kutu": atlanan, "boyut_dagilimi": dict(boyut),
           "liste_sha256": imz}
    json_yaz(hedef / "istatistik.json", ist)
    isaret.write_text(imz)
    return ist


def adim_donustur(a, tarama, semalar):
    istat = {}
    for s, d in semalar.items():
        if s not in SEMALAR_DONUSTUR:
            continue
        kok = a.kok / "m3fd" / s
        kok.mkdir(parents=True, exist_ok=True)
        (kok / "classes.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")
        yaml = [f"# M3FD — şema '{s}' (veri_hazirla.py üretti). RGB ve IR aynı dosya adı; tek etiket (hizalı).",
                f"path: {kok.as_posix()}"]
        for b in ("train", "val", "test"):
            g = b if b in d else "test"   # lituyum8020: val yok → literatür geleneği val=test (yalnız kalibrasyon)
            yaml += [f"{b}: {g}/images_rgb", f"{b}_ir: {g}/images_ir"]
        yaml += [f"nc: {len(SINIFLAR)}", "names: [" + ", ".join(f"'{c}'" for c in SINIFLAR) + "]"]
        (kok / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
        istat[s] = {}
        for b, ids in d.items():
            istat[s][b] = donustur_bolme(a, tarama, ids, kok / b, f"{s}/{b}")
            log(f"{s}/{b}:", istat[s][b]["cift"], "çift,", istat[s][b]["nesne_toplam"], "nesne")
    return istat


# ---------------------------------------------------------------- adım: duman alt kümesi
def adim_duman(a, tarama, semalar):
    d = semalar["sahne"]
    rnd = random.Random(SEED)
    sec = {b: sorted(rnd.sample(d[b], DUMAN[b]), key=int) for b in ("train", "val")}
    kok = a.kok / "m3fd_duman"
    kok.mkdir(parents=True, exist_ok=True)
    (kok / "classes.txt").write_text("\n".join(SINIFLAR) + "\n", encoding="utf-8")
    yaml = ["# M3FD duman alt kümesi (sahne şemasının train/val'inden seed=0)", f"path: {kok.as_posix()}",
            "train: train/images_rgb", "train_ir: train/images_ir", "val: val/images_rgb", "val_ir: val/images_ir",
            f"nc: {len(SINIFLAR)}", "names: [" + ", ".join(f"'{c}'" for c in SINIFLAR) + "]"]
    (kok / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")
    ist = {}
    for b, ids in sec.items():
        liste_yaz(a.splits / f"m3fd_duman_{b}.txt", ids)
        ist[b] = donustur_bolme(a, tarama, ids, kok / b, f"smoke/{b}")
    log("duman:", {b: v["cift"] for b, v in ist.items()})
    return ist


# ---------------------------------------------------------------- adım: sızıntı denetimi
def nn_dagilim(sorgu, ref, ph, kanal):
    import numpy as np
    r = np.array([ph[i][kanal] for i in ref], dtype=np.uint64)
    out = []
    for q in sorgu:
        x = np.bitwise_xor(r, np.uint64(ph[q][kanal]))
        # popcount
        b = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
        out.append(int(b.min()))
    return out


def ozet(ds):
    import numpy as np
    v = np.array(ds)
    return {"n": len(ds), "min": int(v.min()), "p05": float(np.percentile(v, 5)), "p25": float(np.percentile(v, 25)),
            "medyan": float(np.median(v)), "p75": float(np.percentile(v, 75)), "ort": round(float(v.mean()), 2),
            "oran_le4": round(float((v <= 4).mean()), 4), "oran_le8": round(float((v <= 8).mean()), 4),
            "oran_le12": round(float((v <= 12).mean()), 4), "esit0": int((v == 0).sum())}


def adim_sizinti(a, semalar, ph):
    ham = a.kok / "raw" / "m3fd"
    cikti = a.kok / "meta" / "m3fd_sizinti.json"
    # dosya-içerik sha256 (tam kopya)
    hp = a.kok / "meta" / "m3fd_dosya_sha256.json"
    if hp.exists():
        fh = json_oku(hp)
    else:
        fh = {}
        for i in sorted(ph):
            fh[i] = [sha256_dosya(ham / "Vis" / f"{i}.png"), sha256_dosya(ham / "Ir" / f"{i}.png")]
        json_yaz(hp, fh)
    tum_vis = Counter(v[0] for v in fh.values())
    tum_ir = Counter(v[1] for v in fh.values())
    gruplar = {}
    for k, ad in ((0, "vis"), (1, "ir")):
        g = defaultdict(list)
        for i, v in fh.items():
            g[v[k]].append(i)
        gruplar[ad] = sorted(sorted(x) for x in g.values() if len(x) > 1)
    sonuc = {"veri_ici_tam_kopya": {"vis_tekrar_eden_hash": sum(1 for c in tum_vis.values() if c > 1),
                                    "ir_tekrar_eden_hash": sum(1 for c in tum_ir.values() if c > 1),
                                    "gruplar": gruplar,
                                    "not": "01300 bozuk çift: RGB=00536 RGB, IR=00539 IR (bayt düzeyinde); XML farklı → DAMSDet'te dışlanmış, sahne şemasında dışlandı"}}
    hepsi = sorted(ph, key=int)
    n = len(hepsi)
    olcum = dict(semalar)
    lit = getattr(a, "lit", None)
    if lit:  # ek referans: E2E-MFD (NeurIPS 2024) yayımlı rastgele 2940/1260 listesi (yalnız ölçüm)
        olcum["_e2emfd_rastgele_olcum"] = {"train": lit["e2emfd_trainval"], "test": lit["e2emfd_test"]}
    seg_no = getattr(a, "seg_no", {})
    for s, d in olcum.items():
        r = {}
        for b in ("val", "test"):
            if b not in d:
                continue
            r[f"{b}_train_tam_kopya_vis"] = len({fh[i][0] for i in d[b]} & {fh[i][0] for i in d["train"]})
            r[f"{b}_train_tam_kopya_ir"] = len({fh[i][1] for i in d[b]} & {fh[i][1] for i in d["train"]})
            r[f"{b}_train_id_cakisma"] = len(set(d[b]) & set(d["train"]))
            r[f"{b}_nn_phash_vis"] = ozet(nn_dagilim(d[b], d["train"], ph, 0))
            r[f"{b}_nn_phash_ir"] = ozet(nn_dagilim(d[b], d["train"], ph, 1))
            trs = set(int(x) for x in d["train"])
            r[f"{b}_idkomsu_trainde"] = sum(1 for x in d[b] if (int(x) - 1 in trs or int(x) + 1 in trs))
            if seg_no:  # EME video segmenti (sahne vekili) düzeyinde çakışma
                seg_tr = {seg_no[i] for i in d["train"] if i in seg_no}
                seg_b = {seg_no[i] for i in d[b] if i in seg_no}
                r[f"{b}_eme_segment_sayisi"] = len(seg_b)
                r[f"{b}_eme_segment_trainle_ortak"] = len(seg_b & seg_tr)
                r[f"{b}_kare_ortak_segmentte"] = sum(1 for i in d[b] if seg_no.get(i) in seg_tr)
        sonuc[s] = r
    # referans: ardışık ID'ler arası (i, i+1) pHash mesafe dağılımı ve tüm veri içi rastgele çift mesafesi
    ard = [ham_mesafe(ph[f"{k:05d}"][0], ph[f"{k + 1:05d}"][0]) for k in range(N_M3FD - 1)]
    rnd = random.Random(1)
    rc = [ham_mesafe(ph[hepsi[rnd.randrange(n)]][0], ph[hepsi[rnd.randrange(n)]][0]) for _ in range(20000)]
    sonuc["referans"] = {"ardisik_id_vis": ozet(ard), "rastgele_cift_vis": ozet(rc)}
    json_yaz(cikti, sonuc)
    for s in olcum:
        t = sonuc[s]["test_nn_phash_vis"]
        log(f"sızıntı {s}: test→train NN pHash(vis) medyan={t['medyan']} ≤4={t['oran_le4']} ≤8={t['oran_le8']} "
            f"tam-kopya={sonuc[s]['test_train_tam_kopya_vis']} ortak-segment-kare={sonuc[s].get('test_kare_ortak_segmentte')}")
    return sonuc


# ---------------------------------------------------------------- OOD (lisans kapısı)
def adim_ood(a):
    kabul = {x.strip() for x in (a.lisans_kabul or "").split(",") if x.strip()}
    durum = {}
    for ad, info in (("llvip", LLVIP), ("flir", FLIR)):
        hazir = a.kok / "raw" / "ood" / ("LLVIP.zip" if ad == "llvip" else "aligned.zip")
        if hazir.exists():  # K2 eki (2026-12-08): kullanıcı Drive kopyası; test dönüşümü scripts/ood_hazirla.py'de
            durum[ad] = {"dosya": str(hazir), "bayt": hazir.stat().st_size,
                         "not": "Mevcut — doğrulama/dönüşüm: scripts/ood_hazirla.py --adim hepsi (sha256 orada sabit)"}
            continue
        if ad not in kabul:
            durum[ad] = f"İNDİRİLMEDİ — lisans/form kabulü kullanıcı kararı ({info['lisans']}); kabulden sonra --lisans-kabul {ad}"
            continue
        hedef = a.kok / "raw" / f"{ad}_zip" / info["dosya"]
        hedef.parent.mkdir(parents=True, exist_ok=True)
        if not hedef.exists():
            import gdown  # noqa
            gdown.download(id=info["gdrive_id"], output=str(hedef), quiet=False, resume=True)
        durum[ad] = {"dosya": str(hedef), "bayt": hedef.stat().st_size, "sha256": sha256_dosya(hedef),
                     "not": "Dönüştürme (test bölmesi → YOLO/COCO) arşiv yapısı görüldükten sonra eklenecek (K2 ek adım)."}
    json_yaz(a.kok / "meta" / "ood_durum.json", durum)
    log("OOD durum:", durum)
    return durum


# ---------------------------------------------------------------- manifest json
def adim_manifest(a, tarama, semalar, hashler, istat, duman, sizinti, ood):
    zp = a.kok / "raw" / "m3fd_zip" / M3FD["dosya"]
    ham = a.kok / "raw" / "m3fd"
    top = sum(p.stat().st_size for p in ham.rglob("*") if p.is_file() and not p.name.startswith("."))
    nf = sum(1 for p in ham.rglob("*") if p.is_file() and not p.name.startswith("."))
    tar = {k: v for k, v in tarama.items() if k != "kayit"}
    tum = Counter()
    for k in tarama["kayit"].values():
        for o in k["nesne"]:
            tum[o[0]] += 1
    man = {
        "tarih": time.strftime("%Y-%m-%d"),
        "m3fd": {"kaynak": M3FD["gdrive_klasor"], "gdrive_id": M3FD["gdrive_id"], "zip": M3FD["dosya"],
                 "zip_bayt": zp.stat().st_size if zp.exists() else None, "zip_sha256": M3FD["sha256"], "zip_md5": M3FD["md5"],
                 "acilmis_dosya": nf, "acilmis_bayt": top, "tarama": tar,
                 "sinif_nesne_tum": {c: tum.get(c, 0) for c in SINIFLAR}, "nesne_tum": sum(tum.values()),
                 "bolme_sha256": hashler, "bolme": {s: {b: len(v) for b, v in d.items()} for s, d in semalar.items()},
                 "istatistik": istat, "duman": duman, "sizinti": sizinti,
                 "bolme_meta": json_oku(a.splits / "m3fd_bolme_meta.json")},
        "ood": ood,
    }
    eski = a.kok / "data_manifest.json"
    if eski.exists():  # ood_hazirla.py'nin yazdığı OOD ayrıntısını koru (yalnız durum alanını güncelle)
        e = json_oku(eski).get("ood")
        if isinstance(e, dict) and any(isinstance(v, dict) and "donustur" in v for v in e.values()):
            e["indirme_durumu"] = ood
            man["ood"] = e
    json_yaz(a.kok / "data_manifest.json", man)
    log("manifest json:", a.kok / "data_manifest.json")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kok", type=Path, default=WS / "data")
    p.add_argument("--splits", type=Path, default=None, help="bölme listeleri dizini (varsayılan <kok>/splits)")
    p.add_argument("--zip", default=None, help="hazır M3FD_Detection.zip yolu (Colab: Drive'dan)")
    p.add_argument("--adim", default="hepsi")
    p.add_argument("--bagla", choices=["hardlink", "copy"], default="hardlink")
    p.add_argument("--lisans-kabul", default="", help="llvip,flir — yalnız kullanıcı lisansı kabul ettiyse")
    p.add_argument("--zorla", action="store_true")
    p.add_argument("--yeniden-bol", action="store_true", help="bölme listelerini yeniden üret (normalde YAPILMAZ; listeler sabittir)")
    a = p.parse_args()
    a.kok = a.kok.resolve()
    a.splits = (a.splits or a.kok / "splits").resolve()
    adimlar = a.adim.split(",")
    hepsi = "hepsi" in adimlar
    t0 = time.time()
    if hepsi or "indir" in adimlar:
        adim_indir(a)
    if hepsi or "ac" in adimlar:
        adim_ac(a)
    tarama = adim_tara(a)
    ph = adim_phash(a)
    if not hepsi and set(adimlar) <= {"indir", "ac", "tara", "phash"}:
        return
    semalar, hashler = adim_bolme(a, ph)
    if not hepsi and set(adimlar) <= {"indir", "ac", "tara", "phash", "bolme"}:
        return
    istat = adim_donustur(a, tarama, semalar) if (hepsi or "donustur" in adimlar) else None
    duman = adim_duman(a, tarama, semalar) if (hepsi or "duman" in adimlar) else None
    siz = adim_sizinti(a, semalar, ph) if (hepsi or "sizinti" in adimlar) else None
    ood = adim_ood(a)
    if hepsi or "manifest" in adimlar:
        adim_manifest(a, tarama, semalar, hashler, istat, duman, siz, ood)
    log(f"bitti ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
