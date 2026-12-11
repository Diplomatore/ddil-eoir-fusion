# -*- coding: utf-8 -*-
"""DDIL / sensör bozulması protokolü — TEK kaynak (CFT, YOLOv8 ve K4 varyantları AYNI fonksiyonu çağırır).

Bozulma YALNIZ DEĞERLENDİRMEDE uygulanır (eğitim temiz). Gerekçe ve şiddet seçimi: scripts/DEGRADATION.md.

Uygulama noktası: görüntü modelin GİRİŞ ÖLÇEĞİNE (uzun kenar = imgsz) yeniden boyutlandırıldıktan SONRA,
letterbox dolgusundan ÖNCE. Böylece piksel-ölçekli parametreler (σ, şerit yüksekliği) Michaelis vd. (2019)
COCO-C'deki gibi ~640 px'lik model girdisine göre tanımlıdır ve iki rakip aynı bozulmayı görür.

Girdi: rgb  — HxWx3 uint8 (OpenCV BGR sırası; renk sırası bozulmaları etkilemez)
       ir   — HxW   uint8 (tek kanal; 3 kanallı verilirse ilk kanal alınır)
Çıktı: (rgb', ir', bilgi) — yeni diziler; girdi değiştirilmez.

Determinizm: her (bozulma_seed, senaryo, görüntü_id) üçlüsü için numpy SeedSequence → aynı görüntü her modelde,
her eğitim seed'inde ve her makinede AYNI bozulmayı alır. bozulma_seed eğitim seed'inden BAĞIMSIZDIR (varsayılan 0).

Kullanım:
  from bozulma import boz, SENARYOLAR, BOZULMALAR
  rgb2, ir2, bilgi = boz(rgb, ir, "paket_kaybi_p50", goruntu_id=17, bozulma_seed=0)
Öz-test (ana senaryolar + H11 ek senaryoları):
  python bozulma.py --oztest
H11 ek senaryoları (EK_SENARYOLAR; SENARYOLAR'a girmez, mPC/DDIL tanımlarını değiştirmez): paket_kaybi_p{30,50}_{gri,satir}
H14 ek senaryoları (2026-12-09, kullanıcı onaylı): paket_kaybi_p{30,50}_zaman — kayıp şerit, aynı val segmentindeki komşu
karenin konumdaş pikselleriyle gizlenir; komşu görüntüyü DEĞERLENDİRİCİ sağlar (zaman_kaynagi_ayarla; rakip_degerlendir.py
--komsu-esleme). Kaynak ayarlanmadan zaman senaryosu çağrılırsa RuntimeError (sessiz sıfır yok).
Görsel örnek (duman denetimi):
  python bozulma.py --ornek <rgb.png> <ir.png> --cikti <klasör> [--imgsz 640]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

SURUM = "bozulma-v1 (2026-11-23)"

# Senaryo listesi SABİT sıralıdır; kod numarası RNG tohumuna girer (hash() kullanılmaz — oturuma göre tuzlanır).
SENARYOLAR = [
    "temiz",
    "rgb_karartma",       # (i)  RGB kanalı tamamen 0 — EO sensörü/bağlantısı kayıp
    "ir_karartma",        # (i)  IR kanalı tamamen 0 — IR sensörü/bağlantısı kayıp
    "paket_kaybi_p30",    # (ii) seçilen modalitede satır-dilimlerinin %30'u kayıp (0)
    "paket_kaybi_p50",    # (ii) seçilen modalitede satır-dilimlerinin %50'si kayıp (0)
    "gurultu",            # (iii) Gauss gürültüsü, İKİ modalite (COCO-C şiddet 3)
    "bulaniklik",         # (iii) Gauss bulanıklığı, İKİ modalite (COCO-C şiddet 3)
    "sis",                # (iii) sis, YALNIZ RGB (COCO-C şiddet 3; LWIR sise karşı görece dayanıklı)
    "ir_kontrast_kaybi",  # (iii) kontrast kaybı, YALNIZ IR (COCO-C şiddet 3)
]
BOZULMALAR = SENARYOLAR[1:]
SENARYO_KODU = {s: i for i, s in enumerate(SENARYOLAR)}

# Alt kümeler (raporlama): DDIL = bağlantı/iletim kaynaklı; FOTO = algılayıcı/ortam kaynaklı
DDIL_ALT = ["rgb_karartma", "ir_karartma", "paket_kaybi_p30", "paket_kaybi_p50"]
FOTO_ALT = ["gurultu", "bulaniklik", "sis", "ir_kontrast_kaybi"]

PARAM = {
    # Hendrycks & Dietterich (2019) / Michaelis vd. (2019) imagecorruptions, şiddet 3 (5 kademenin ortası)
    "gurultu": {"sigma": 0.18},                 # gaussian_noise c=[.08,.12,.18,.26,.38][2], [0,1] ölçeğinde
    "bulaniklik": {"sigma": 3.0},               # gaussian_blur c=[1,2,3,4,6][2] piksel (model girdisi ölçeği)
    "sis": {"c0": 2.5, "c1": 1.7},              # fog c=[(1.5,2),(2,2),(2.5,1.7),(2.5,1.5),(3,1.4)][2]
    "ir_kontrast_kaybi": {"c": 0.2},            # contrast c=[.4,.3,.2,.1,.05][2]
    # DDIL paket kaybı: satır-dilimi (slice) kaybı. 16 satır = H.264/JPEG makroblok/MCU satırı yüksekliği.
    "paket_kaybi_p30": {"p": 0.30, "serit_yukseklik": 16},
    "paket_kaybi_p50": {"p": 0.50, "serit_yukseklik": 16},
}

# ------------------------------------------------------------------ EK SENARYOLAR (H11, 2026-12-08; kullanıcı onaylı protokol eki)
# Paket kaybında DOLGU DUYARLILIĞI. SENARYOLAR'a EKLENMEZ: mPC / DDIL / paket ort. tanımları, SENARYO_KODU, PARAM, SURUM
# ve ozet_metrikleri DEĞİŞMEZ. Ek senaryo, ANA senaryonun RNG'sini (_rng(seed, ana, id)) ve aynı çekiliş sırasını
# (modalite → şerit seçimi) kullanır → düşen modalite, kayıp şerit kümesi ve şerit dışındaki pikseller sıfır-dolgulu ana
# senaryoyla BAYT-AYNI; yalnız kayıp şeridin dolgusu değişir. Kart: hypotheses/H11.md.
#   gri   : kayıp şeridin bütün pikselleri 128 (RGB'de üç kanal, IR'de tek kanal)
#   satir : kayıp şeridin her satırı, şeridin hemen üstündeki son sağlam satırın kopyası (şeritler yukarıdan aşağı
#           işlenir → art arda kayıp şeritlerde aynı satır yayılır); en üstteki kayıp şerit(ler)de altındaki ilk sağlam satır
#   zaman : (H14, 2026-12-09; kart hypotheses/H14.md 'Yeni değerlendirme senaryosu', kullanıcı onaylı) kayıp şeridin pikselleri,
#           AYNI modalitede komşu karenin (aynı EME video segmentinde M3FD kimliği bir önceki val karesi; segmentin ilk
#           karesinde bir sonraki — data/splits/m3fd_sahne_val_komsu.json, DONDURULMUŞ) model ölçeğindeki konumdaş pikselleri.
#           Komşu temiz alınır (basitleştirme, kartta beyanlı). v1'in 4 senaryosu bayt-aynı kalır (scripts/analysis/h14_asama0.py bayt).
EK_SURUM = "bozulma-ek-dolgu-v2 (2026-12-09; v1 gri/satir bayt-aynı + H14 zaman)"
EK_SENARYOLAR = {
    "paket_kaybi_p30_gri": ("paket_kaybi_p30", "gri"),
    "paket_kaybi_p50_gri": ("paket_kaybi_p50", "gri"),
    "paket_kaybi_p30_satir": ("paket_kaybi_p30", "satir"),
    "paket_kaybi_p50_satir": ("paket_kaybi_p50", "satir"),
    "paket_kaybi_p30_zaman": ("paket_kaybi_p30", "zaman"),
    "paket_kaybi_p50_zaman": ("paket_kaybi_p50", "zaman"),
}
EK_H11 = ("paket_kaybi_p30_gri", "paket_kaybi_p50_gri", "paket_kaybi_p30_satir", "paket_kaybi_p50_satir")  # rakip_degerlendir 'hepsi'
GRI_DOLGU = 128
_ZAMAN_KAYNAK = {"fn": None}   # fn(goruntu_id) → (komsu_id, rgb_komsu HxWx3 uint8, ir_komsu HxW uint8), model ölçeğinde


def zaman_kaynagi_ayarla(fn):
    """H14: zaman dolgusunun komşu görüntü sağlayıcısını ayarlar (None → kaldırır). Değerlendirici çağırır."""
    _ZAMAN_KAYNAK["fn"] = fn


def _zaman_komsu(goruntu_id, modalite, sekil):
    fn = _ZAMAN_KAYNAK["fn"]
    if fn is None:
        raise RuntimeError("zaman dolgusu: komşu kaynağı ayarlanmadı (bozulma.zaman_kaynagi_ayarla / rakip_degerlendir --komsu-esleme)")
    kid, rk, ik = fn(goruntu_id)
    x = rk if modalite == "rgb" else _gri(ik)
    assert int(kid) != int(goruntu_id), f"zaman: komşu kendisi ({goruntu_id})"
    assert x.dtype == np.uint8 and x.shape == tuple(sekil), f"zaman: komşu {kid} boyutu {x.shape} ≠ {tuple(sekil)} ({goruntu_id})"
    return int(kid), x


def _rng(bozulma_seed, senaryo, goruntu_id):
    return np.random.default_rng(np.random.SeedSequence([int(bozulma_seed), SENARYO_KODU[senaryo], int(goruntu_id)]))


def _gri(ir):
    if ir.ndim == 3:
        return np.ascontiguousarray(ir[..., 0])
    return ir


def _gauss_gurultu(x, sigma, rng):
    y = x.astype(np.float32) / 255.0
    y = y + rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
    return (np.clip(y, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _gauss_bulaniklik(x, sigma):
    if cv2 is None:
        raise RuntimeError("opencv gerekli")
    k = int(2 * round(4 * sigma) + 1)  # skimage.filters.gaussian truncate=4.0 ile aynı çekirdek yarıçapı
    return cv2.GaussianBlur(x, (k, k), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT)


def _plasma_fractal(mapsize, wibbledecay, rng):
    """Hendrycks & Dietterich (2019) imagecorruptions plasma_fractal — np.random yerine seed'li rng."""
    assert (mapsize & (mapsize - 1) == 0)
    maparray = np.empty((mapsize, mapsize), dtype=np.float64)
    maparray[0, 0] = 0
    stepsize = mapsize
    wibble = 100.0

    def wibbledmean(array):
        return array / 4 + wibble * rng.uniform(-wibble, wibble, array.shape)

    def fillsquares():
        cornerref = maparray[0:mapsize:stepsize, 0:mapsize:stepsize]
        squareaccum = cornerref + np.roll(cornerref, shift=-1, axis=0)
        squareaccum += np.roll(squareaccum, shift=-1, axis=1)
        maparray[stepsize // 2:mapsize:stepsize, stepsize // 2:mapsize:stepsize] = wibbledmean(squareaccum)

    def filldiamonds():
        msize = maparray.shape[0]
        drgrid = maparray[stepsize // 2:msize:stepsize, stepsize // 2:msize:stepsize]
        ulgrid = maparray[0:msize:stepsize, 0:msize:stepsize]
        ldrsum = drgrid + np.roll(drgrid, 1, axis=0)
        lulsum = ulgrid + np.roll(ulgrid, -1, axis=1)
        ltsum = ldrsum + lulsum
        maparray[0:msize:stepsize, stepsize // 2:msize:stepsize] = wibbledmean(ltsum)
        tdrsum = drgrid + np.roll(drgrid, 1, axis=1)
        tulsum = ulgrid + np.roll(ulgrid, -1, axis=0)
        ttsum = tdrsum + tulsum
        maparray[stepsize // 2:msize:stepsize, 0:msize:stepsize] = wibbledmean(ttsum)

    while stepsize >= 2:
        fillsquares()
        filldiamonds()
        stepsize //= 2
        wibble /= wibbledecay
    maparray -= maparray.min()
    return maparray / maparray.max()


def _sis(x, c0, c1, rng):
    h, w = x.shape[:2]
    mapsize = 1 << int(np.ceil(np.log2(max(h, w, 2))))
    y = x.astype(np.float64) / 255.0
    max_val = y.max()
    plasma = _plasma_fractal(mapsize, c1, rng)[:h, :w]
    y = y + c0 * (plasma[..., None] if y.ndim == 3 else plasma)
    y = np.clip(y * max_val / (max_val + c0), 0.0, 1.0)
    return (y * 255.0 + 0.5).astype(np.uint8)


def _kontrast(x, c):
    y = x.astype(np.float32) / 255.0
    ort = y.mean(axis=(0, 1), keepdims=True)
    y = np.clip((y - ort) * c + ort, 0.0, 1.0)
    return (y * 255.0 + 0.5).astype(np.uint8)


def _serit_kaybi(x, p, yukseklik, rng, dolgu="sifir", komsu=None):
    h = x.shape[0]
    n = int(np.ceil(h / yukseklik))
    k = int(round(p * n))
    kayip = np.sort(rng.choice(n, size=k, replace=False)) if k > 0 else np.array([], dtype=int)
    y = x.copy()
    if dolgu != "sifir":  # H11 ek senaryoları (EK_SENARYOLAR); varsayılan yol aşağıda, değişmedi
        return _serit_dolgu(y, kayip, yukseklik, dolgu, komsu), kayip
    for s in kayip:
        y[s * yukseklik:min(h, (s + 1) * yukseklik)] = 0
    return y, kayip


def _serit_dolgu(y, kayip, yukseklik, dolgu, komsu=None):
    """H11: kayıp şeritleri (artan sırada) gri 128 ya da önceki-sağlam-satır kopyasıyla doldurur. y yerinde değişir.
    H14: dolgu 'zaman' → komşu karenin (aynı modalite, aynı boyut) konumdaş satırları."""
    h = y.shape[0]
    if dolgu == "zaman":
        assert komsu is not None and komsu.shape == y.shape and komsu.dtype == y.dtype, "zaman: komşu görüntü yok/uyumsuz"
        for s in kayip:
            r0, r1 = int(s) * yukseklik, min(h, (int(s) + 1) * yukseklik)
            y[r0:r1] = komsu[r0:r1]
        return y
    if dolgu == "gri":
        for s in kayip:
            y[s * yukseklik:min(h, (s + 1) * yukseklik)] = GRI_DOLGU
        return y
    if dolgu == "satir":
        kume = set(int(s) for s in kayip)
        for s in kayip:  # np.sort → yukarıdan aşağı
            r0, r1 = int(s) * yukseklik, min(h, (int(s) + 1) * yukseklik)
            if r0 > 0:
                y[r0:r1] = y[r0 - 1]          # üstteki satır: sağlam ya da (art arda kayıpta) zaten yayılmış kopya
            else:
                j = 0
                while j in kume:               # en üstte: altındaki ilk sağlam şeridin ilk satırı
                    j += 1
                assert j * yukseklik < h, "bütün şeritler kayıp (p < 1 için olamaz)"
                y[r0:r1] = y[j * yukseklik]
        return y
    raise ValueError(f"bilinmeyen dolgu: {dolgu}")


def _boz_ek(rgb, ir, senaryo, goruntu_id, bozulma_seed=0):
    """H11 ek senaryosu: ana paket-kaybı senaryosunun RNG'si ve çekiliş sırası AYNEN, yalnız dolgu farklı."""
    ana, dolgu = EK_SENARYOLAR[senaryo]
    assert rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3, f"rgb HxWx3 uint8 olmalı: {rgb.shape} {rgb.dtype}"
    ir = _gri(ir)
    assert ir.dtype == np.uint8 and ir.shape == rgb.shape[:2], f"ir HxW uint8 ve rgb ile aynı boyutta olmalı: {ir.shape} vs {rgb.shape}"
    rng = _rng(bozulma_seed, ana, goruntu_id)
    pr = PARAM[ana]
    modalite = "rgb" if rng.integers(0, 2) == 0 else "ir"
    kid, komsu = (None, None)
    if dolgu == "zaman":   # H14: komşu getirme RNG'ye DOKUNMAZ (çekiliş sırası ana senaryoyla aynı kalır)
        kid, komsu = _zaman_komsu(goruntu_id, modalite, (rgb if modalite == "rgb" else ir).shape)
    if modalite == "rgb":
        rgb2, kayip = _serit_kaybi(rgb, pr["p"], pr["serit_yukseklik"], rng, dolgu=dolgu, komsu=komsu)
        ir2 = ir.copy()
    else:
        ir2, kayip = _serit_kaybi(ir, pr["p"], pr["serit_yukseklik"], rng, dolgu=dolgu, komsu=komsu)
        rgb2 = rgb.copy()
    bilgi = {"senaryo": senaryo, "dusen_modalite": modalite, "kayip_serit": int(len(kayip)),
             "dolgu": dolgu, "ana_senaryo": ana}
    if kid is not None:
        bilgi["komsu_id"] = kid
    return rgb2, ir2, bilgi


def boz(rgb, ir, senaryo, goruntu_id, bozulma_seed=0):
    """Bir görüntü çiftine senaryoyu uygular. Dönüş: (rgb', ir', bilgi sözlüğü).
    EK_SENARYOLAR (H11) adları da kabul edilir (ana senaryonun RNG'si; yalnız dolgu farklı)."""
    if senaryo in EK_SENARYOLAR:
        return _boz_ek(rgb, ir, senaryo, goruntu_id, bozulma_seed)
    if senaryo not in SENARYO_KODU:
        raise ValueError(f"bilinmeyen senaryo: {senaryo} (geçerli: {SENARYOLAR})")
    assert rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3, f"rgb HxWx3 uint8 olmalı: {rgb.shape} {rgb.dtype}"
    ir = _gri(ir)
    assert ir.dtype == np.uint8 and ir.shape == rgb.shape[:2], f"ir HxW uint8 ve rgb ile aynı boyutta olmalı: {ir.shape} vs {rgb.shape}"
    bilgi = {"senaryo": senaryo}
    if senaryo == "temiz":
        return rgb.copy(), ir.copy(), bilgi
    rng = _rng(bozulma_seed, senaryo, goruntu_id)
    if senaryo == "rgb_karartma":
        return np.zeros_like(rgb), ir.copy(), bilgi
    if senaryo == "ir_karartma":
        return rgb.copy(), np.zeros_like(ir), bilgi
    if senaryo.startswith("paket_kaybi"):
        pr = PARAM[senaryo]
        modalite = "rgb" if rng.integers(0, 2) == 0 else "ir"
        if modalite == "rgb":
            rgb2, kayip = _serit_kaybi(rgb, pr["p"], pr["serit_yukseklik"], rng)
            ir2 = ir.copy()
        else:
            ir2, kayip = _serit_kaybi(ir, pr["p"], pr["serit_yukseklik"], rng)
            rgb2 = rgb.copy()
        bilgi.update({"dusen_modalite": modalite, "kayip_serit": int(len(kayip))})
        return rgb2, ir2, bilgi
    if senaryo == "gurultu":
        s = PARAM["gurultu"]["sigma"]
        return _gauss_gurultu(rgb, s, rng), _gauss_gurultu(ir, s, rng), bilgi
    if senaryo == "bulaniklik":
        s = PARAM["bulaniklik"]["sigma"]
        return _gauss_bulaniklik(rgb, s), _gauss_bulaniklik(ir, s), bilgi
    if senaryo == "sis":
        pr = PARAM["sis"]
        return _sis(rgb, pr["c0"], pr["c1"], rng), ir.copy(), bilgi
    if senaryo == "ir_kontrast_kaybi":
        return rgb.copy(), _kontrast(ir, PARAM["ir_kontrast_kaybi"]["c"]), bilgi
    raise AssertionError(senaryo)


def ozet_metrikleri(map50):
    """Senaryo → mAP50 (yüzde) sözlüğünden bozulma-ortalaması türevlerini hesaplar.
    mPC = 8 bozulma senaryosunun eşit ağırlıklı ortalaması (Michaelis vd. 2019 mPC'nin tek-şiddet hâli);
    rPC = mPC / temiz; DDIL ve FOTO alt-ortalamaları. mCE (referans modele göre) leaderboard'da hesaplanır."""
    out = {}
    if all(s in map50 for s in BOZULMALAR):
        mpc = float(np.mean([map50[s] for s in BOZULMALAR]))
        out["val_map50_bozulma_ort"] = mpc
        out["val_map50_ddil_ort"] = float(np.mean([map50[s] for s in DDIL_ALT]))
        out["val_map50_foto_ort"] = float(np.mean([map50[s] for s in FOTO_ALT]))
        if map50.get("temiz", 0) > 0:
            out["val_rpc"] = mpc / map50["temiz"]
    return out


# ------------------------------------------------------------------ öz-test
def oztest():
    r = np.random.default_rng(123)
    rgb = r.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    ir = r.integers(0, 256, size=(480, 640), dtype=np.uint8)
    hatalar = []
    for s in SENARYOLAR:
        a = boz(rgb, ir, s, 7)
        b = boz(rgb, ir, s, 7)
        c = boz(rgb, ir, s, 8)
        if not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])):
            hatalar.append(f"{s}: aynı id'de deterministik değil")
        if a[0].shape != rgb.shape or a[1].shape != ir.shape or a[0].dtype != np.uint8 or a[1].dtype != np.uint8:
            hatalar.append(f"{s}: biçim bozuldu")
        if s in ("rgb_karartma",) and (a[0].any() or not np.array_equal(a[1], ir)):
            hatalar.append(f"{s}: karartma yanlış")
        if s in ("ir_karartma",) and (a[1].any() or not np.array_equal(a[0], rgb)):
            hatalar.append(f"{s}: karartma yanlış")
        if s in ("gurultu", "sis", "paket_kaybi_p30", "paket_kaybi_p50") and \
                np.array_equal(a[0], c[0]) and np.array_equal(a[1], c[1]):
            hatalar.append(f"{s}: farklı id'ler aynı bozulmayı aldı (rastgelelik bağlı değil)")
        if s == "temiz" and not (np.array_equal(a[0], rgb) and np.array_equal(a[1], ir)):
            hatalar.append("temiz: girdi değişti")
    # paket kaybı oranı ve modalite dengesi
    for s, p in (("paket_kaybi_p30", 0.30), ("paket_kaybi_p50", 0.50)):
        mods, oran = [], []
        for i in range(400):
            a, b, bil = boz(np.full((480, 640, 3), 200, np.uint8), np.full((480, 640), 200, np.uint8), s, i)
            mods.append(bil["dusen_modalite"])
            hedef = a if bil["dusen_modalite"] == "rgb" else b
            oran.append(float((hedef.reshape(480, -1) == 0).all(axis=1).mean()))
        po = float(np.mean(oran))
        pr = mods.count("rgb") / len(mods)
        if abs(po - p) > 0.02:
            hatalar.append(f"{s}: kayıp oranı {po:.3f} ≠ {p}")
        if not 0.4 < pr < 0.6:
            hatalar.append(f"{s}: modalite seçimi dengesiz (rgb oranı {pr:.2f})")
        print(f"  {s}: ort. kayıp satır oranı {po:.3f} (hedef {p}), RGB düşme oranı {pr:.2f}")
    # şiddet ölçüleri (bilgi)
    for s in ("gurultu", "bulaniklik", "sis", "ir_kontrast_kaybi"):
        a, b, _ = boz(rgb, ir, s, 1)
        print(f"  {s}: |Δrgb| ort {np.abs(a.astype(int) - rgb).mean():.1f}, |Δir| ort {np.abs(b.astype(int) - ir).mean():.1f}")
    # ozet_metrikleri
    om = ozet_metrikleri({s: 50.0 for s in SENARYOLAR})
    if abs(om["val_rpc"] - 1.0) > 1e-9:
        hatalar.append("ozet_metrikleri rPC hatalı")
    hatalar += oztest_ek()
    if hatalar:
        print("ÖZ-TEST BAŞARISIZ:\n  " + "\n  ".join(hatalar))
        return 1
    print(f"ÖZ-TEST GEÇTİ ({SURUM}; {len(SENARYOLAR)} senaryo)")
    print(f"ÖZ-TEST GEÇTİ ({EK_SURUM}; {len(EK_SENARYOLAR)} ek senaryo: deterministiklik, eşleme, dolgu)")
    return 0


def ek_esleme_denetle(rgb, ir, ek, goruntu_id, bozulma_seed=0):
    """H11 tavan (c): ek senaryonun çıktısını ana (sıfır) senaryoyla ve BAĞIMSIZ bir yeniden üretimle karşılaştırır.
    Girdi model-ölçeğinde (rgb HxWx3, ir HxW uint8). Dönüş: hata iletileri listesi (boş = geçti)."""
    ana, dolgu = EK_SENARYOLAR[ek]
    ir = _gri(ir)
    h = rgb.shape[0]
    ra, ia, ba = boz(rgb, ir, ana, goruntu_id, bozulma_seed)
    re, ie, be = boz(rgb, ir, ek, goruntu_id, bozulma_seed)
    H = []
    # bağımsız yeniden üretim: ana senaryonun RNG dizisi (modalite → şerit seçimi), _serit_kaybi'ye girmeden
    rng = _rng(bozulma_seed, ana, goruntu_id)
    d = "rgb" if rng.integers(0, 2) == 0 else "ir"
    Y = PARAM[ana]["serit_yukseklik"]
    n = int(np.ceil(h / Y)); k = int(round(PARAM[ana]["p"] * n))
    kayip = sorted(int(s) for s in rng.choice(n, size=k, replace=False)) if k > 0 else []
    if not (ba.get("dusen_modalite") == be.get("dusen_modalite") == d):
        H.append(f"{ek}/{goruntu_id}: düşen modalite farklı (ana {ba.get('dusen_modalite')}, ek {be.get('dusen_modalite')}, bağımsız {d})")
    if not (ba.get("kayip_serit") == be.get("kayip_serit") == len(kayip)):
        H.append(f"{ek}/{goruntu_id}: kayıp şerit sayısı farklı")
    if be.get("dolgu") != dolgu or be.get("ana_senaryo") != ana:
        H.append(f"{ek}/{goruntu_id}: bilgi alanları (dolgu/ana_senaryo) yanlış")
    satir_kayip = np.zeros(h, bool)
    for s in kayip:
        satir_kayip[s * Y:min(h, (s + 1) * Y)] = True
    x0, xa, xe = (rgb, ra, re) if d == "rgb" else (ir, ia, ie)
    o0, oa, oe = (ir, ia, ie) if d == "rgb" else (rgb, ra, re)
    if not (np.array_equal(oa, o0) and np.array_equal(oe, o0)):
        H.append(f"{ek}/{goruntu_id}: düşmeyen modalite değişti")
    if not (np.array_equal(xe[~satir_kayip], x0[~satir_kayip]) and np.array_equal(xa[~satir_kayip], x0[~satir_kayip])):
        H.append(f"{ek}/{goruntu_id}: şerit dışı pikseller bayt-aynı değil")
    if xa[satir_kayip].any():
        H.append(f"{ek}/{goruntu_id}: ana senaryoda kayıp şerit sıfır değil (şerit kümesi uyuşmuyor)")
    if dolgu == "gri" and not (xe[satir_kayip] == GRI_DOLGU).all():
        H.append(f"{ek}/{goruntu_id}: gri dolguda kayıp piksel ≠ {GRI_DOLGU}")
    if dolgu == "zaman":
        # H14 duman testi (6): kayıp şerit pikselleri komşunun konumdaş pikselleriyle bayt-aynı (komşu BAĞIMSIZ getirilir)
        kid, kx = _zaman_komsu(goruntu_id, d, x0.shape)
        if be.get("komsu_id") != kid:
            H.append(f"{ek}/{goruntu_id}: bilgi komsu_id {be.get('komsu_id')} ≠ {kid}")
        if not np.array_equal(xe[satir_kayip], kx[satir_kayip]):
            H.append(f"{ek}/{goruntu_id}: kayıp şerit komşu {kid}'in konumdaş pikselleri değil")
    if dolgu == "satir":
        # bağımsız kaynak satırı: r'nin kaynağı = r'den yukarıdaki ilk sağlam satır; yoksa aşağıdaki ilk sağlam satır
        saglam = np.where(~satir_kayip)[0]
        for r in np.where(satir_kayip)[0]:
            ust = saglam[saglam < r]
            kaynak = int(ust[-1]) if len(ust) else int(saglam[saglam > r][0])
            if not np.array_equal(xe[r], x0[kaynak]):
                H.append(f"{ek}/{goruntu_id}: satır {r} kaynak satırı {kaynak} ile aynı değil"); break
    return H


def oztest_ek():
    """H11 ek senaryolarının öz-testi (ana senaryoların testleri yukarıda AYNEN)."""
    hatalar = []
    r = np.random.default_rng(321)
    rgb = r.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    ir = r.integers(0, 256, size=(480, 640), dtype=np.uint8)
    if set(EK_SENARYOLAR) & set(SENARYOLAR) or any(a not in SENARYO_KODU for a, _ in EK_SENARYOLAR.values()):
        hatalar.append("EK_SENARYOLAR SENARYOLAR ile kesişiyor ya da ana senaryo bilinmiyor")
    ust_kayip = 0
    onceki_kaynak = _ZAMAN_KAYNAK["fn"]
    zaman_ek = [e for e, (_, dg) in EK_SENARYOLAR.items() if dg == "zaman"]
    _ZAMAN_KAYNAK["fn"] = None
    for e in zaman_ek:
        try:
            boz(rgb, ir, e, 0)
            hatalar.append(f"{e}: komşu kaynağı yokken çalıştı (sessiz dolgu)")
        except RuntimeError:
            pass

    def _sentetik(gid):
        rr = np.random.default_rng(10_000 + int(gid))
        sh = _ZAMAN_SEKIL["sekil"]
        return int(gid) + 1, rr.integers(0, 256, size=sh + (3,), dtype=np.uint8), rr.integers(0, 256, size=sh, dtype=np.uint8)
    _ZAMAN_SEKIL = {"sekil": rgb.shape[:2]}
    _ZAMAN_KAYNAK["fn"] = _sentetik
    for ek in EK_SENARYOLAR:
        _ZAMAN_SEKIL["sekil"] = rgb.shape[:2]
        a = boz(rgb, ir, ek, 7); b = boz(rgb, ir, ek, 7)
        if not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]):
            hatalar.append(f"{ek}: aynı id'de deterministik değil")
        if a[0].shape != rgb.shape or a[1].shape != ir.shape or a[0].dtype != np.uint8 or a[1].dtype != np.uint8:
            hatalar.append(f"{ek}: biçim bozuldu")
        for i in range(200):
            hatalar += ek_esleme_denetle(rgb, ir, ek, i)
            ana = EK_SENARYOLAR[ek][0]
            rng = _rng(0, ana, i); rng.integers(0, 2)
            n = int(np.ceil(480 / 16)); k = int(round(PARAM[ana]["p"] * n))
            ust_kayip += int(0 in rng.choice(n, size=k, replace=False))
        # tek satırlık olmayan yükseklik (son şerit kısmi) + IR 3 kanal girişi
        r2 = rgb[:470]; i2 = np.stack([ir[:470]] * 3, -1)
        _ZAMAN_SEKIL["sekil"] = r2.shape[:2]
        for i in range(20):
            hatalar += ek_esleme_denetle(r2, i2, ek, i)
    _ZAMAN_KAYNAK["fn"] = onceki_kaynak
    if ust_kayip == 0:
        hatalar.append("ek: en üst şeridin kayıp olduğu örnek yok (satır dolgusunun alt-kaynak dalı sınanmadı)")
    try:
        boz(rgb, ir, "paket_kaybi_p40_gri", 0)
        hatalar.append("bilinmeyen ek ad kabul edildi")
    except ValueError:
        pass
    print(f"  ek: {len(EK_SENARYOLAR)} senaryo × 220 id eşleme denetimi; en üst şerit kayıp örnek sayısı {ust_kayip}")
    return hatalar


def ornek(rgb_yol, ir_yol, cikti, imgsz=640, goruntu_id=0, ek=False):
    rgb = cv2.imread(str(rgb_yol), cv2.IMREAD_COLOR)
    ir = cv2.imread(str(ir_yol), cv2.IMREAD_GRAYSCALE)
    h, w = rgb.shape[:2]
    r = imgsz / max(h, w)
    yeni = (int(round(w * r)), int(round(h * r)))
    rgb = cv2.resize(rgb, yeni, interpolation=cv2.INTER_LINEAR)
    ir = cv2.resize(ir, yeni, interpolation=cv2.INTER_LINEAR)
    cikti = Path(cikti)
    cikti.mkdir(parents=True, exist_ok=True)
    satirlar = []
    for s in SENARYOLAR + (list(EK_SENARYOLAR) if ek else []):
        a, b, bil = boz(rgb, ir, s, goruntu_id)
        cift = np.concatenate([a, cv2.cvtColor(b, cv2.COLOR_GRAY2BGR)], axis=1)
        cv2.putText(cift, s, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        satirlar.append(cift)
        cv2.imwrite(str(cikti / f"{s}.jpg"), cift)
    izgara = np.concatenate([cv2.resize(x, (x.shape[1] // 2, x.shape[0] // 2)) for x in satirlar], axis=0)
    cv2.imwrite(str(cikti / "izgara.jpg"), izgara)
    print(f"yazıldı: {cikti}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oztest", action="store_true")
    ap.add_argument("--ornek", nargs=2, metavar=("RGB", "IR"))
    ap.add_argument("--cikti", default="bozulma_ornek")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--goruntu-id", type=int, default=0)
    ap.add_argument("--param", action="store_true", help="parametre tablosunu JSON bas")
    ap.add_argument("--ek", action="store_true", help="--ornek ile: H11 ek senaryolarını (EK_SENARYOLAR) da çiz")
    a = ap.parse_args()
    if a.param:
        print(json.dumps({"surum": SURUM, "senaryolar": SENARYOLAR, "param": PARAM}, ensure_ascii=False, indent=1))
    elif a.ornek:
        ornek(a.ornek[0], a.ornek[1], a.cikti, a.imgsz, a.goruntu_id, a.ek)
    else:
        sys.exit(oztest())
