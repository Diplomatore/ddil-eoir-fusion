# -*- coding: utf-8 -*-
"""H15 — gerçek kodek testi: H.264 dilim kaybı + FFmpeg'in kendi hata gizlemesi (kart: hypotheses/H15.md). Yeniden eğitim YOK.

Kayıp deseni H11 ile birebir: düşen modalite ve kayıp dilim (= 16 satırlık şerit = bir MB satırı) kümesi bozulma.py'nin KENDİ RNG'si
(`_rng(0, "paket_kaybi_p{30,50}", id)`, iki bağımsız yeniden üretim: H11.kayip_seritleri + H02 kayip_seritler). Görüntü, sıfır yazılarak
değil, gerçek H.264 kodlama (libx264, tüm-intra, dilim = MB satırı, QP 23) → kayıp dilim NAL'lerinin akıştan silinmesi → FFmpeg kod
çözücüsünün kendi hata gizlemesiyle çözülerek üretilir. İçe aktarılan (DEĞİŞTİRİLMEZ): scripts/bozulma.py, scripts/rakip_degerlendir.py
(yeniden boyutlandırma = uyarlayıcının KENDİ `boyutla`'sı; değerlendirme `RD.main()`), scripts/analysis/h11_padding.py (eşleme, alt mAP,
kosum_bul, model kaydı), scripts/analysis/h13_kahin_dolgu.py (kâhin kancası), scripts/analysis/gec_fuzyon.py, hata_kirilim, tur_tahlil.

Senaryolar (H15 kodek senaryoları; bozulma.EK_SENARYOLAR'a YALNIZ BU SÜREÇTE, bellekte eklenir — bozulma.py dosyası değişmez):
  kodek_temiz            iki modalite kayıpsız kodlanıp çözülür (yalnız sıkıştırma)
  kodek_p{30,50}_U       Kol U (birincil): düşen modalitenin kayıplı akışı, her kare ayrı akış + yeni kod çözücü (uzamsal gizleme)
  kodek_p{30,50}_Z       Kol Z (ikincil): segment başına aynı kayıplı akışlar uç uca, tek kod çözücü (önceki kare kullanılabilir)
  kodek_p{30,50}_sifir   kodek-içi sıfır kontrolü (kS): kodek-temiz çözümüne kayıp şeritler 0 yazılır
  kodek_p{30,50}_Udb0    ablasyon: Kol U, `-ec guess_mvs` (deblock kapalı gizleme)
Düşmeyen modalite her senaryoda kodek-temiz çözümüdür (iki akış da sıkıştırılmış iletilir).

Alt komutlar:
  arac         FFmpeg ikilisi sha256 / sürüm / buildconf / x264 çekirdeği / HEVC ER kaynak denetimi → env/ffmpeg.json
  hazirla      --boru yolo|cft → data/kodek_onbellek/<boru>/ (akışlar, PNG'ler, kodek_kayit.jsonl, manifest.json; Kol Z karar ağacı)
  oztest       --boru yolo|cft → (b)(c)(e) denetimleri, ikinci çalıştırma bit-eşitliği, görüntü düzeyi ölçüler →
               results/analysis/h15_goruntu_<boru>.json (+ yolo'da 6 görsel pano)
  dogrula      --boru → kuyruk aşama 1 kapısı (önbellek bütünlüğü + oztest bayrakları + Kol Z seçimi beklentiyle aynı) → metrics.json
  degerlendir  --model <h11 anahtarı> --senaryolar ... --run-dir → val; test YOK
  kahin        --seed k --kol K0|Kp --run-dir → H13 kancası, kodek U/Z/kS senaryoları
  ozet         → results/analysis/h15_codec.json (C, D, Δ, R, R_iç, etiketler, yakınlık, alt notlar, tavanlar, GF, blok-bootstrap)
Kullanım: variants/h15_codec/README.md
"""
import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(WS / "variants" / "h11_padding")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

KART = "hypotheses/H15.md"
FF_DIR = WS / "env" / "araclar" / "ffmpeg" / "ffmpeg-9.1-essentials_build" / "bin"
FFMPEG = FF_DIR / "ffmpeg.exe"
FF_ZIP = WS / "env" / "araclar" / "ffmpeg" / "indirme" / "ffmpeg-9.1-essentials_build.zip"
FF_ZIP_SHA = "b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd"   # GitHub sürüm özeti ile eşleşti (aşama 0)
FFMPEG_SHA = "ed8f66cb877087a96f5bbb40a2944f0e764f2ad8870d5cb647360d912e62bc07"
ONBELLEK = WS / "data" / "kodek_onbellek"
VAL_DIR = WS / "data" / "m3fd" / "sahne" / "val"
BLOK_META = WS / "data" / "splits" / "m3fd_bolme_meta.json"
ANALIZ = WS / "results" / "analysis"

# ---- kart 'Kodlama (sabitlendi)' AYNEN
X264_PARAMS = "keyint=1:min-keyint=1:scenecut=0:bframes=0:slice-max-mbs=40:threads=1:sliced-threads=0:repeat-headers=1"
KODLAYICI = ["-c:v", "libx264", "-preset", "medium", "-profile:v", "high", "-qp", "23", "-x264-params", X264_PARAMS, "-f", "h264"]
EC_VARSAYILAN = "guess_mvs+deblock"            # FFmpeg varsayılanı, açıkça yazılır
EC_FAVOR = "guess_mvs+deblock+favor_inter"     # Kol Z-b
EC_ABL = "guess_mvs"                           # ablasyon (deblock kapalı)
MB = 16
MTU_YUK = 1400
ZAMANSAL_MAE = 2.0      # kart: kayıp MB'nin önceki çözülmüş karenin konumdaş pikselleriyle ort. mutlak farkı ≤ 2 → zamansal
Z_ESIK = 0.5            # kart Kol Z karar ağacı
DIS_PAY = 4             # (c): kayıp satırların ± 4 satır dışı bit-eşit (kart AYNEN; aşama-1 görüntü kapısı)
DEBLOK_ERIM = 16        # değerlendirme anı yapısal denetimi: H.264 döngü-içi deblok kaskadı bir MB satırını aşamaz (16 satır);
                        # aşama-1 teşhisi (h15_goruntu_*.json c_teshis): deblok kapalıyken kayıp satırlar dışı tam bit-eşit
SIZINTI_ESIK = 0.30     # (e) kart AYNEN (bilgi bayrağı; şef kararı 2026-12-09 sonrası kapı v2 ölçütüyle)
# ŞEF KARARI 2026-12-09 (İNCELE kapandı, model değerlendirmesi görülmeden; kuyruk k4-h15-v2):
#   (c) v2 = deblok KAPALI çözümde kayıp satırlar dışı bit-eşit (araç sağlaması) + deblok AÇIK ana çözümde ± DEBLOK_ERIM dışı bit-eşit
#   (e) v2 = pay_f ≤ pay_S (önceki-satır kontrolü, aynı referansa) + E_GORELI_PAY  VE  dokulu bölge payı_f ≤ E_DOKULU_ESIK  (f ∈ U, Z)
E_GORELI_PAY = 0.15
E_DOKULU_ESIK = 0.30
PSNR_MIN = 32.0         # (d)
GIZLEME_RE = re.compile(r"concealing (\d+) DC, (\d+) AC, (\d+) MV errors in ([IPB]) frame")

ANA = {"p30": "paket_kaybi_p30", "p50": "paket_kaybi_p50"}
KOLLAR_KAYIPLI = ("U", "Z", "sifir", "Udb0")
SEN = {"kodek_temiz": (None, "temiz")}
for _q, _a in ANA.items():
    for _k in KOLLAR_KAYIPLI:
        SEN[f"kodek_{_q}_{_k}"] = (_a, _k)
ZORUNLU_SEN = ("kodek_temiz", "kodek_p30_U", "kodek_p50_U", "kodek_p30_Z", "kodek_p50_Z", "kodek_p30_sifir", "kodek_p50_sifir")
ABL_SEN = ("kodek_p30_Udb0", "kodek_p50_Udb0")
KAHIN_SEN = ("kodek_p30_U", "kodek_p50_U", "kodek_p30_Z", "kodek_p50_Z", "kodek_p30_sifir", "kodek_p50_sifir")
BORU_RAKIP = {"yolo": "yolov8_dual", "cft": "cft"}


def _utf8():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass


def simdi():
    from datetime import datetime
    return datetime.now().isoformat(timespec="seconds")


def sha256_dosya(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for parca in iter(lambda: f.read(1 << 22), b""):
            h.update(parca)
    return h.hexdigest()


def dizi_sha(x):
    """Girdi dizisinin sha256'sı (şekil + dtype + bayt). Değerlendirme borusunun kendi boyutla() çıktısıyla karşılaştırılır."""
    x = np.ascontiguousarray(x)
    h = hashlib.sha256(f"{x.shape}|{x.dtype}|".encode("ascii"))
    h.update(x.tobytes())
    return h.hexdigest()


def atomik_json(yol, veri):
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, yol)


def ilerleme(run_dir, **kv):
    """Kuyruk koşumunda (kosum.py takılma kuralı) progress.json; run_dir yoksa sessiz."""
    if not run_dir:
        return
    try:
        pj = Path(run_dir) / "progress.json"
        pj.parent.mkdir(parents=True, exist_ok=True)
        eski = json.loads(pj.read_text(encoding="utf-8")) if pj.exists() else {}
        eski.update(kv)
        tmp = pj.with_suffix(".tmp")
        tmp.write_text(json.dumps(eski), encoding="utf-8")
        os.replace(tmp, pj)
    except Exception:
        pass


# ================================================================== FFmpeg çekirdeği
def ffmpeg_dogrula(zorunlu=True):
    if not FFMPEG.exists():
        raise SystemExit(f"FFmpeg yok: {FFMPEG} (aşama 0: env/ffmpeg.md)")
    s = sha256_dosya(FFMPEG)
    if zorunlu and s != FFMPEG_SHA:
        raise SystemExit(f"FFmpeg sha256 uyuşmuyor: {s} ≠ {FFMPEG_SHA} — DUR")
    return s


def _kos(cmd, girdi):
    p = subprocess.run([str(FFMPEG)] + cmd, input=girdi, capture_output=True)
    return p.returncode, p.stdout, p.stderr.decode("utf-8", errors="replace")


def bgr_i420(bgr):
    """BGR → yuv420p (I420), BT.601 sınırlı aralık (OpenCV COLOR_BGR2YUV_I420: Y 16–235, 2×2 kroma ortalaması)."""
    import cv2
    h, w = bgr.shape[:2]
    assert h % 2 == 0 and w % 2 == 0, (h, w)
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420))   # (h*3/2, w)


def i420_bgr(yuv, h, w):
    """yuv420p → BGR, aynı matris (OpenCV COLOR_YUV2BGR_I420, BT.601 sınırlı aralık, en yakın kroma)."""
    import cv2
    return np.ascontiguousarray(cv2.cvtColor(yuv.reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_I420))


def kodla(x, modalite):
    """Kart kodlayıcısı. RGB: BGR → I420 (BT.601 sınırlı) → libx264 yuv420p. IR: gray → libx264 4:0:0 (High), aralık dönüşümü yok."""
    if modalite == "rgb":
        h, w = x.shape[:2]
        ham, pf = bgr_i420(x).tobytes(), "yuv420p"
    else:
        h, w = x.shape
        ham, pf = np.ascontiguousarray(x).tobytes(), "gray"
    cmd = ["-hide_banner", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", pf, "-s", f"{w}x{h}", "-i", "-",
           "-pix_fmt", pf] + KODLAYICI + ["-"]
    rc, out, err = _kos(cmd, ham)
    if rc != 0 or not out:
        raise RuntimeError(f"kodlama başarısız ({modalite} {w}x{h}): {err[-400:]}")
    return out, cmd


def coz(bs, modalite, h, w, ec=EC_VARSAYILAN, ek_arg=()):
    """Kart kod çözücüsü: -threads 1 -enable_er 1 -ec <ec> -flags +output_corrupt. Çıktı kod çözücünün yerel biçimi
    (RGB akışı yuv420p, IR akışı 4:0:0 → gray), ölçekleyici dönüşümü yok. Dönüş: (kareler, gizleme sayıları, stderr, komut)."""
    pf = "yuv420p" if modalite == "rgb" else "gray"
    cmd = ["-hide_banner", "-nostdin", "-threads", "1", "-enable_er", "1", "-ec", ec, "-flags", "+output_corrupt"] + list(ek_arg) + [
           "-f", "h264", "-i", "-", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pf, "-"]
    rc, out, err = _kos(cmd, bs)
    if rc != 0:
        raise RuntimeError(f"kod çözme başarısız: {err[-400:]}")
    boy = w * h * 3 // 2 if modalite == "rgb" else w * h
    if len(out) % boy:
        raise RuntimeError(f"çıktı boyutu {len(out)} kare boyutunun ({boy}) katı değil")
    n = len(out) // boy
    a = np.frombuffer(out, np.uint8).reshape(n, boy)
    kareler = [a[i].reshape(h * 3 // 2, w) if modalite == "rgb" else a[i].reshape(h, w) for i in range(n)]
    gizleme = [tuple(int(v) for v in m.groups()[:3]) + (m.group(4),) for m in GIZLEME_RE.finditer(err)]
    return kareler, gizleme, err, cmd


def y_duzlem(k, modalite, h):
    return k[:h] if modalite == "rgb" else k


def goruntuye(k, modalite, h, w):
    return i420_bgr(k, h, w) if modalite == "rgb" else np.ascontiguousarray(k)


# ---------------- NAL ayrıştırma (Annex B)
def _epb_kaldir(b):
    out, sifir = bytearray(), 0
    for x in b:
        if sifir >= 2 and x == 3:
            sifir = 0
            continue
        out.append(x)
        sifir = sifir + 1 if x == 0 else 0
    return bytes(out)


class _Bit:
    def __init__(self, b):
        self.b, self.i = b, 0

    def bit(self):
        v = (self.b[self.i >> 3] >> (7 - (self.i & 7))) & 1
        self.i += 1
        return v

    def u(self, n):
        v = 0
        for _ in range(n):
            v = (v << 1) | self.bit()
        return v

    def ue(self):
        z = 0
        while self.bit() == 0:
            z += 1
        return (1 << z) - 1 + self.u(z)


def nal_ayristir(bs):
    """Annex B akışı → [{bas, son, tip, first_mb, slice_type, boy}]; bas/son başlangıç kodunu (3 ya da 4 bayt) içerir."""
    konum, i = [], 0
    while True:
        j = bs.find(b"\x00\x00\x01", i)
        if j < 0:
            break
        konum.append(j)
        i = j + 3
    nal = []
    for k, j in enumerate(konum):
        bas = j - 1 if j > 0 and bs[j - 1] == 0 else j
        if k + 1 < len(konum):
            jn = konum[k + 1]
            son = jn - 1 if bs[jn - 1] == 0 else jn
        else:
            son = len(bs)
        tip = bs[j + 3] & 0x1F
        e = {"bas": bas, "son": son, "tip": tip, "boy": son - bas}
        if tip in (1, 5):
            r = _Bit(_epb_kaldir(bs[j + 4:j + 4 + 24]))
            e["first_mb"] = r.ue()
            e["slice_type"] = r.ue()
        elif tip == 7:
            r = _Bit(_epb_kaldir(bs[j + 4:j + 4 + 24]))
            prof = r.u(8); r.u(8); r.u(8); r.ue()
            e["profile_idc"] = prof
            e["chroma_format_idc"] = r.ue() if prof in (100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135) else 1
        nal.append(e)
    return nal


def dilimler(nal):
    return [e for e in nal if e["tip"] in (1, 5)]


def dilim_dusur(bs, nal, kayip_satir, mbw):
    """Kayıp MB satırlarının dilim NAL'lerini (tip 1/5) siler; SPS/PPS/SEI asla düşmez. Dönüş (alınan akış, düşen bayt, düşen first_mb)."""
    kume = set(int(s) for s in kayip_satir)
    parca, dusen_bayt, dusen = [], 0, []
    for e in nal:
        if e["tip"] in (1, 5) and e["first_mb"] // mbw in kume:
            dusen_bayt += e["boy"]
            dusen.append(e["first_mb"])
            continue
        parca.append(bs[e["bas"]:e["son"]])
    return b"".join(parca), dusen_bayt, dusen


def alinan_harita(bs_alinan, mb_h, mbw):
    """Alıcıdaki bit akışından türetilen kayıp haritası = gelen dilimlerin first_mb_in_slice tümleyeni (MB satırı listesi)."""
    gelen = {e["first_mb"] // mbw for e in dilimler(nal_ayristir(bs_alinan))}
    return sorted(set(range(mb_h)) - gelen)


def x264_cekirdek(bs):
    m = re.search(rb"x264 - core (\d+)( r\d+ [0-9a-f]+)?", bs)
    return m.group(0).decode("ascii", "replace") if m else None


def x264_secenek(bs):
    m = re.search(rb"options: ([^\x00]+)", bs)
    return m.group(1).decode("ascii", "replace")[:2000] if m else None


def q_cozum(n_s, p):
    """ort_s[1 − (1 − q)^{n_s}] = p'yi q ∈ (0, 1)'de ikiye bölmeyle çözer (MTU eşdeğeri i.i.d. paket kayıp olasılığı)."""
    n_s = np.asarray(n_s, float)
    lo, hi = 0.0, 1.0
    for _ in range(80):
        q = (lo + hi) / 2
        if float(np.mean(1 - (1 - q) ** n_s)) < p:
            lo = q
        else:
            hi = q
    return (lo + hi) / 2


# ================================================================== veri / boru
def val_listesi(bolum=VAL_DIR):
    c = json.loads((Path(bolum) / "coco.json").read_text(encoding="utf-8"))
    return sorted(c["images"], key=lambda g: g["id"])


def segmentler(ids):
    bm = json.loads(BLOK_META.read_text(encoding="utf-8"))["sahne"]["val_bloklari_ilk_son_n"]
    seg = [[i for i in ids if int(a) <= i <= int(b)] for a, b, n in bm]
    assert all(len(s) == n for s, (_, _, n) in zip(seg, bm)), "segment sayıları manifestle uyuşmuyor"
    assert sorted(i for s in seg for i in s) == sorted(ids), "segmentler val'i kapsamıyor"
    return seg


def boyutla_fn(boru):
    """Değerlendirme borusunun KENDİ yeniden boyutlandırması (içe aktarılır, kopyalanmaz; self kullanılmaz)."""
    import rakip_degerlendir as RD
    sinif = RD.CftUyarlayici if boru == "cft" else RD.RgbtUyarlayici
    return lambda rgb, ir, imgsz=640: sinif.boyutla(None, rgb, ir, imgsz)


_BOLUM = {"dir": VAL_DIR}   # hazirla --bolum-dir (yalnız val dışı duman) bu süreçte değiştirir


def oku_boyutla(g, boru, bolum=None, imgsz=640):
    import cv2
    bolum = bolum or _BOLUM["dir"]
    rgb0 = cv2.imread(str(Path(bolum) / "images_rgb" / g["file_name"]), cv2.IMREAD_COLOR)
    ir0 = cv2.imread(str(Path(bolum) / "images_ir" / g["file_name"]), cv2.IMREAD_GRAYSCALE)
    assert rgb0 is not None and ir0 is not None, g["file_name"]
    return boyutla_fn(boru)(rgb0, ir0, imgsz)


def kayip_kaydi(h, ana, gid, bozulma_seed=0):
    """(düşen, kayıp şeritler) — iki bağımsız yeniden üretim (H11.kayip_seritleri, H02 kayip_seritler) eşit olmalı."""
    import h11_padding as H11
    from variants.h02_spatial_gate.degerlendir import kayip_seritler
    _, d1, k1 = H11.kayip_seritleri(h, ana, gid, bozulma_seed)
    d2, k2, serit = kayip_seritler(h, ana, gid, bozulma_seed)
    assert serit == MB and (d1, list(k1)) == (d2, list(k2)), (ana, gid)
    return d1, [int(s) for s in k1]


def satir_maske(h, kayip):
    m = np.zeros(h, bool)
    for s in kayip:
        m[s * MB:min(h, (s + 1) * MB)] = True
    return m


def kayip_genislet(h, kayip, pay):
    m = satir_maske(h, kayip)
    if pay <= 0:
        return m
    idx = np.where(m)[0]
    g = m.copy()
    for d in range(1, pay + 1):
        g[np.clip(idx - d, 0, h - 1)] = True
        g[np.clip(idx + d, 0, h - 1)] = True
    return g


# ================================================================== hazırla
def _onbellek(boru):
    return ONBELLEK / boru


def _png_yaz(yol, x):
    import cv2
    yol.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(yol), x, [cv2.IMWRITE_PNG_COMPRESSION, 1]), yol


def _png_oku(yol, modalite):
    import cv2
    x = cv2.imread(str(yol), cv2.IMREAD_COLOR if modalite == "rgb" else cv2.IMREAD_GRAYSCALE)
    assert x is not None, yol
    return x


def disari_esit(ham, K, m, kayip, temiz_ham, pay=DIS_PAY):
    h = K["h"]
    gen = kayip_genislet(h, kayip, pay)
    if m == "rgb":
        Y, Y0 = ham[:h], temiz_ham[:h]
        if not np.array_equal(Y[~gen], Y0[~gen]):
            return False
        # kroma (h/2 satır, iki düzlem art arda; her biri w/2 genişliğinde, satır başına iki yarım satır)
        hc, w = h // 2, K["w"]
        U, U0 = ham[h:].reshape(2 * hc, w // 2), temiz_ham[h:].reshape(2 * hc, w // 2)
        genc = gen.reshape(hc, 2).any(axis=1)
        genc2 = np.concatenate([genc, genc])
        return bool(np.array_equal(U[~genc2], U0[~genc2]))
    return bool(np.array_equal(ham[~gen], temiz_ham[~gen]))


SLF = ("-skip_loop_filter", "all")   # yalnız (c) teşhisi; önbellek görüntüleri bununla ÜRETİLMEZ


def fark_uzakligi(ham, temiz_ham, m, h, kayip):
    """Kod çözücü alanında (Y düzlemi) kodek-temizden farklı sağlam satırların en yakın kayıp satıra işaretli uzaklığı (+ aşağı)
    → {uzaklık: satır sayısı}; ve ±4 dışındaki en büyük |piksel farkı|."""
    msk = satir_maske(h, kayip)
    Y, Y0 = y_duzlem(ham, m, h).astype(np.int16), y_duzlem(temiz_ham, m, h).astype(np.int16)
    f = np.abs(Y - Y0).max(axis=1)
    idx = np.where(msk)[0]
    hist, maks = {}, 0
    for x in np.where((f > 0) & ~msk)[0]:
        dd = int(x) - idx
        u = int(dd[np.argmin(np.abs(dd))])
        hist[u] = hist.get(u, 0) + 1
        if abs(u) > DIS_PAY:
            maks = max(maks, int(f[x]))
    return {str(k): v for k, v in sorted(hist.items())}, maks


def _kare_isle_ic(g, boru, kok, rgb, ir, temiz_ham, kayit_akis):
    gid = int(g["id"])
    h, w = rgb.shape[:2]
    mbw, mbh = (w + 15) // 16, (h + 15) // 16
    K = {"id": gid, "h": h, "w": w, "mbw": mbw, "mbh": mbh, "girdi_sha": {"rgb": dizi_sha(rgb), "ir": dizi_sha(ir)},
         "akis": {}, "temiz": {}, "kayip": {}, "ihlal": [], "_temiz_ham": temiz_ham}
    giris = {"rgb": rgb, "ir": ir}
    akis = {}
    import bozulma as BZ
    for m in ("rgb", "ir"):
        bs, kcmd = kodla(giris[m], m)
        akis[m] = bs
        nal = nal_ayristir(bs)
        dl = dilimler(nal)
        fm = [e["first_mb"] for e in dl]
        sps = [e for e in nal if e["tip"] == 7]
        if len(dl) != mbh or fm != [mbw * s for s in range(mbh)]:
            K["ihlal"].append(f"b:{m}: dilim sayısı {len(dl)} ≠ {mbh} ya da first_mb ≠ {mbw}·s ({fm[:4]}…)")
        if any(e["tip"] not in (5, 6, 7, 8) for e in nal):
            K["ihlal"].append(f"b:{m}: beklenmeyen NAL tipi {sorted(set(e['tip'] for e in nal))}")
        kareler, giz, err, dcmd = coz(bs, m, h, w)
        if len(kareler) != 1:
            K["ihlal"].append(f"c:{m}: kodek-temiz çıktı kare sayısı {len(kareler)} ≠ 1")
        temiz = kareler[0]
        if not np.array_equal(temiz, temiz_ham[m]):
            K["ihlal"].append(f"c:{m}: iki ayrı kodlama+çözme bit-eşit değil")
        if giz:
            K["ihlal"].append(f"c:{m}: kayıpsız akışta gizleme satırı {giz}")
        y0 = (bgr_i420(rgb)[:h] if m == "rgb" else ir).astype(np.float64)
        mse = float(np.mean((y_duzlem(temiz, m, h).astype(np.float64) - y0) ** 2))
        K["akis"][m] = {"bayt": len(bs), "bit": 8 * len(bs), "dilim_bayt": [e["boy"] for e in dl],
                        "nal_tip": sorted(set(e["tip"] for e in nal)),
                        "chroma_format_idc": sps[0].get("chroma_format_idc") if sps else None,
                        "profile_idc": sps[0].get("profile_idc") if sps else None,
                        "psnr_y": (99.0 if mse == 0 else float(10 * np.log10(255 ** 2 / mse))),
                        "sha256": hashlib.sha256(bs).hexdigest(), "x264": x264_cekirdek(bs)}
        K["temiz"][m] = goruntuye(temiz, m, h, w)
        K.setdefault("_cmd", {"kodla": kcmd, "coz": dcmd, "x264_secenek": x264_secenek(bs)})
        if kayit_akis:
            (kok / "akis").mkdir(parents=True, exist_ok=True)
            (kok / "akis" / f"{gid:05d}_{m}.264").write_bytes(bs)
    for q, ana in ANA.items():
        d, kayip = kayip_kaydi(h, ana, gid)
        _, _, bil = BZ.boz(rgb, ir, ana, gid, 0)
        if bil.get("dusen_modalite") != d or bil.get("kayip_serit") != len(kayip):
            K["ihlal"].append(f"b:{q}: düşen modalite / şerit sayısı bozulma.boz ile uyuşmuyor ({bil} vs {d},{len(kayip)})")
        bs = akis[d]
        nal = nal_ayristir(bs)
        alinan, dusen_bayt, dusen_fm = dilim_dusur(bs, nal, kayip, mbw)
        harita = alinan_harita(alinan, mbh, mbw)
        if sorted(f // mbw for f in dusen_fm) != kayip or harita != kayip:
            K["ihlal"].append(f"b:{q}: düşürülen ({sorted(f // mbw for f in dusen_fm)}) / alınan haritası ({harita}) ≠ RNG kümesi {kayip}")
        dl = dilimler(nal)
        toplam = sum(e["boy"] for e in dl)
        ks = set(kayip)
        n_s = [math.ceil(e["boy"] / MTU_YUK) for e in dl]
        n_dusen = sum(math.ceil(e["boy"] / MTU_YUK) for e in dl if e["first_mb"] // mbw in ks)
        e_q = {"dusen": d, "kayip": kayip, "alinan_harita": harita, "dusen_bayt": dusen_bayt, "dilim_bayt_toplam": toplam,
               "bayt_kayip_orani": dusen_bayt / toplam, "mb_kayip_orani": len(kayip) / mbh, "paket_s": n_s,
               "paket_kayip_orani": n_dusen / sum(n_s), "kol": {}}
        if kayit_akis:
            (kok / "akis_kayipli").mkdir(parents=True, exist_ok=True)
            (kok / "akis_kayipli" / f"{gid:05d}_{q}_{d}.264").write_bytes(alinan)
        e_q["_alinan"] = alinan
        for kol, ec in (("U", EC_VARSAYILAN), ("Udb0", EC_ABL)):
            kareler, giz, err, dcmd = coz(alinan, d, h, w, ec)
            ek = {"ec": ec, "n_kare": len(kareler), "gizleme": giz}
            if len(kareler) != 1:
                K["ihlal"].append(f"c:{q}/{kol}: çıktı kare sayısı {len(kareler)} ≠ 1")
                e_q["kol"][kol] = ek
                continue
            if not giz:
                K["ihlal"].append(f"c:{q}/{kol}: kayıplı karede stderr gizleme satırı yok")
            ham = kareler[0]
            ek["disari_esit"] = disari_esit(ham, K, d, kayip, temiz_ham[d])
            if not ek["disari_esit"]:   # kartın (c) ±4 ölçüsü AYNEN; yapısal ihlallerden ayrı tutulur (teşhis: c_teshis)
                K.setdefault("c_dis4", []).append(f"c:{q}/{kol}: kayıp satırların ± {DIS_PAY} dışı kodek-temizle bit-eşit değil")
            ek["uzaklik"], ek["dis4_maks_fark"] = fark_uzakligi(ham, temiz_ham[d], d, h, kayip)
            ek["_ham"] = ham
            ek["_x"] = goruntuye(ham, d, h, w)
            if kol == "U":
                ek["coz_cmd"] = dcmd
            e_q["kol"][kol] = ek
        # (c) teşhisi: H.264 döngü-içi deblok kapalıyken (iki çözümde de -skip_loop_filter all) kayıp satırların DIŞI bit-eşit mi?
        t_slf = coz(akis[d], d, h, w, EC_VARSAYILAN, SLF)[0][0]
        u_slf = coz(alinan, d, h, w, EC_VARSAYILAN, SLF)[0][0]
        e_q["deblok_kapali_disari_esit"] = disari_esit(u_slf, K, d, kayip, t_slf, pay=0)
        if not e_q["deblok_kapali_disari_esit"]:
            K["ihlal"].append(f"c:{q}: deblok kapalıyken bile kayıp satırlar dışı kodek-temizle bit-eşit değil (sızıntı/hata şüphesi)")
        K["kayip"][q] = e_q
    K["_akis"] = akis
    return K


def z_coz(seg, KK, q, m, ec):
    """Kol Z: segment karelerinin (kimlik sırası) akışları uç uca; m düşmüşse kayıplı (Kol U'nun aynı bit akışı), değilse kayıpsız.
    Tek kod çözücü. Dönüş: (kareler [ham], gizleme listesi, stderr)."""
    parca = []
    for gid in seg:
        K = KK[gid]
        e = K["kayip"][q]
        parca.append(e["_alinan"] if e["dusen"] == m else K["_akis"][m])
    h, w = KK[seg[0]]["h"], KK[seg[0]]["w"]
    assert all(KK[i]["h"] == h and KK[i]["w"] == w for i in seg), "segment içinde boyut değişiyor"
    kareler, giz, err, cmd = coz(b"".join(parca), m, h, w, ec)
    return kareler, giz, err, cmd


def mb_mae(a, b, kayip, mbw, h):
    """Kayıp MB satırlarındaki her MB için ort. mutlak fark (Y düzlemi). Dönüş: liste (satır, sütun, mae)."""
    out = []
    a = a.astype(np.int16)
    b = b.astype(np.int16)
    for s in kayip:
        r0, r1 = s * MB, min(h, (s + 1) * MB)
        blok = np.abs(a[r0:r1] - b[r0:r1])
        for c in range(mbw):
            out.append((s, c, float(blok[:, c * MB:(c + 1) * MB].mean())))
    return out


def cmd_hazirla(a):
    import cv2  # noqa: F401
    t0 = time.time()
    ffsha = ffmpeg_dogrula()
    boru = a.boru
    kok = _onbellek(boru) if not a.cikti else Path(a.cikti)
    kok.mkdir(parents=True, exist_ok=True)
    if a.bolum_dir and Path(a.bolum_dir).resolve() != VAL_DIR.resolve():
        # val DIŞI duman (ör. variants/h13_oracle_mask/duman_h16): ilk n kare, ardışık 4'lü "segment"ler (yalnız kod yolu)
        _BOLUM["dir"] = Path(a.bolum_dir)
        G = [g for g in val_listesi(a.bolum_dir) if (g["width"], g["height"]) == (1024, 768)][:a.n or 12]
        ids = [int(g["id"]) for g in G]
        seg = [ids[i:i + 4] for i in range(0, len(ids), 4)]
        a.n = a.n or len(G)
    else:
        G = val_listesi()
        seg = segmentler([int(g["id"]) for g in G])
    if a.n and _BOLUM["dir"] == VAL_DIR:
        sec = set(i for s in seg for i in s[:max(2, a.n // len(seg))])   # duman: her segmentin ilk birkaç karesi (Z için ardışık)
        G = [g for g in G if int(g["id"]) in sec]
        seg = [[i for i in s if i in sec] for s in seg]
    print(f"[h15] hazırla {boru}: {len(G)} kare, {len(seg)} segment, ffmpeg sha {ffsha[:12]}…, paralel {a.paralel}", flush=True)

    def is_(g):
        rgb, ir = oku_boyutla(g, boru)
        h, w = rgb.shape[:2]
        pre = {}
        for m, x in (("rgb", rgb), ("ir", ir)):
            bs, _ = kodla(x, m)
            k, _, _, _ = coz(bs, m, h, w)
            pre[m] = k[0]
        return _kare_isle_ic(g, boru, kok, rgb, ir, pre, True)

    with ThreadPoolExecutor(max_workers=a.paralel) as ex:
        KK = {}
        for i, K in enumerate(ex.map(is_, G)):
            KK[K["id"]] = K
            if (i + 1) % 50 == 0:
                print(f"[h15]  {i + 1}/{len(G)} kare ({time.time() - t0:.0f}s)", flush=True)
                ilerleme(a.run_dir, asama="hazirla", kare=i + 1)
    print(f"[h15] U/Udb0 tamam ({time.time() - t0:.0f}s); Kol Z segment akışları…", flush=True)
    ilerleme(a.run_dir, asama="kol_z")
    # ---- Kol Z: Z-a (varsayılan) ve Z-b (favor_inter) segment başına; zamansal pay ölçümü
    zis = [(si, q, m, kol, ec) for si in range(len(seg)) for q in ANA for m in ("rgb", "ir")
           for kol, ec in (("Za", EC_VARSAYILAN), ("Zb", EC_FAVOR))]

    def z_is(t):
        si, q, m, kol, ec = t
        s = seg[si]
        kareler, giz, err, cmd = z_coz(s, KK, q, m, ec)
        return t, kareler, giz, cmd

    Z = {}
    with ThreadPoolExecutor(max_workers=a.paralel) as ex:
        for t, kareler, giz, cmd in ex.map(z_is, zis):
            Z[t] = (kareler, giz, cmd)
    zist = {"Za": {"mb": 0, "zamansal": 0, "mb_ilk_haric": 0, "zamansal_ilk_haric": 0, "kare_pay": []},
            "Zb": {"mb": 0, "zamansal": 0, "mb_ilk_haric": 0, "zamansal_ilk_haric": 0, "kare_pay": []}}
    zihlal = []
    zkayit = {}   # (gid, q, kol) → dict
    for (si, q, m, kol, ec), (kareler, giz, cmd) in Z.items():
        s = seg[si]
        if len(kareler) != len(s):
            zihlal.append(f"c:Z {kol} seg{si} {q} {m}: çıktı kare {len(kareler)} ≠ girdi {len(s)}")
            continue
        n_kayipli = sum(1 for gid in s if KK[gid]["kayip"][q]["dusen"] == m)
        if n_kayipli and len(giz) < n_kayipli:
            zihlal.append(f"c:Z {kol} seg{si} {q} {m}: gizleme satırı {len(giz)} < kayıplı kare {n_kayipli}")
        for j, gid in enumerate(s):
            K = KK[gid]
            h, w, mbw = K["h"], K["w"], K["mbw"]
            e = K["kayip"][q]
            ham = kareler[j]
            if e["dusen"] != m:
                if not np.array_equal(ham, K["_temiz_ham"][m]):
                    zihlal.append(f"c:Z {kol} {gid} {q} {m}: düşmeyen karede çıktı kodek-temizle bit-eşit değil")
                continue
            ilk = j == 0
            if ilk:
                pay, n_mb, n_z = None, len(e["kayip"]) * mbw, 0
            else:
                onceki = y_duzlem(kareler[j - 1], m, h)
                mm = mb_mae(y_duzlem(ham, m, h), onceki, e["kayip"], mbw, h)
                n_mb, n_z = len(mm), sum(1 for _, _, v in mm if v <= ZAMANSAL_MAE)
                pay = n_z / max(n_mb, 1)
            st = zist[kol]
            st["mb"] += n_mb
            st["zamansal"] += n_z
            if not ilk:
                st["mb_ilk_haric"] += n_mb
                st["zamansal_ilk_haric"] += n_z
                st["kare_pay"].append(pay)
            zkayit[(gid, q, kol)] = {"ilk_kare": ilk, "zamansal_pay": pay, "_ham": ham, "_x": goruntuye(ham, m, h, w),
                                     "disari_esit_U_ile": None}
    for kol in zist:
        st = zist[kol]
        st["pay"] = st["zamansal"] / max(st["mb"], 1)
        st["pay_ilk_haric"] = st["zamansal_ilk_haric"] / max(st["mb_ilk_haric"], 1)
        kp = np.array(st.pop("kare_pay"), float)
        st["kare_pay_dagilim"] = {"n": int(kp.size), "ort": float(kp.mean()) if kp.size else None,
                                  "q10": float(np.percentile(kp, 10)) if kp.size else None,
                                  "q50": float(np.median(kp)) if kp.size else None,
                                  "q90": float(np.percentile(kp, 90)) if kp.size else None,
                                  "tam_zamansal_kare": int((kp >= 0.999).sum()), "tam_uzamsal_kare": int((kp <= 0.001).sum())}
    # ---- karar ağacı (kart: önceden; yalnız görüntü istatistiği)
    if zist["Za"]["pay"] >= Z_ESIK:
        zsec, zgerekce = "Z-a", f"varsayılan -ec {EC_VARSAYILAN}: zamansal pay {zist['Za']['pay']:.3f} ≥ {Z_ESIK}"
    elif zist["Zb"]["pay"] >= Z_ESIK:
        zsec, zgerekce = "Z-b", (f"FFmpeg varsayılanı zamansal seçmedi (Z-a pay {zist['Za']['pay']:.3f} < {Z_ESIK}), favor_inter ile "
                                  f"zorlandı (Z-b pay {zist['Zb']['pay']:.3f} ≥ {Z_ESIK})")
    else:
        zsec, zgerekce = "DÜŞTÜ", (f"kod çözücü tüm-intra akışta önceki kareyi gizlemede kullanmadı (Z-a {zist['Za']['pay']:.3f}, "
                                   f"Z-b {zist['Zb']['pay']:.3f} < {Z_ESIK})")
    kendi_agac = zsec
    if a.z_secim:   # kart: tek karar (YOLO borusu, beklentiye yazılı); CFT borusu aynı seçimi kullanır, kendi ağacı kayda geçer
        if a.z_secim != zsec:
            zgerekce = f"beklentideki seçim ({a.z_secim}) uygulandı; bu borunun kendi ağacı: {zsec} — {zgerekce}"
        zsec = a.z_secim
    zkol = {"Z-a": "Za", "Z-b": "Zb"}.get(zsec)
    print(f"[h15] Kol Z kararı: {zsec} (kendi ağaç: {kendi_agac}) — {zgerekce}", flush=True)
    # ---- yazım
    kayit_satir = []
    for gid in sorted(KK):
        K = KK[gid]
        for m in ("rgb", "ir"):
            _png_yaz(kok / "kodek_temiz" / f"{gid:05d}_{m}.png", K["temiz"][m])
        for q, e in K["kayip"].items():
            d = e["dusen"]
            for kol in ("U", "Udb0"):
                if "_x" in e["kol"].get(kol, {}):
                    _png_yaz(kok / f"kodek_{q}_{kol}" / f"{gid:05d}_{d}.png", e["kol"][kol]["_x"])
            if zkol and (gid, q, zkol) in zkayit:
                _png_yaz(kok / f"kodek_{q}_Z" / f"{gid:05d}_{d}.png", zkayit[(gid, q, zkol)]["_x"])
        r = {"id": gid, "h": K["h"], "w": K["w"], "mbw": K["mbw"], "mbh": K["mbh"], "girdi_sha": K["girdi_sha"],
             "akis": K["akis"], "ihlal": K["ihlal"], "c_dis4": K.get("c_dis4", []),
             "kayip": {q: {k: v for k, v in e.items() if not k.startswith("_") and k != "kol"} | {
                 "kol": {kol: {k: v for k, v in ek.items() if not k.startswith("_")} for kol, ek in e["kol"].items()},
                 "Z": {kol: {k: v for k, v in zkayit[(gid, q, kol)].items() if not k.startswith("_")}
                       for kol in ("Za", "Zb") if (gid, q, kol) in zkayit}} for q, e in K["kayip"].items()}}
        kayit_satir.append(r)
    with open(kok / "kodek_kayit.jsonl", "w", encoding="utf-8") as f:
        for r in kayit_satir:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ilk = KK[min(KK)]
    ihlal = [x for K in KK.values() for x in K["ihlal"]] + zihlal
    man = {"kart": KART, "boru": boru, "zaman": simdi(), "n_kare": len(KK), "segment": [list(s) for s in seg],
           "duman_n": a.n, "ffmpeg": str(FFMPEG.relative_to(WS)).replace("\\", "/"), "ffmpeg_sha256": ffsha,
           "ffmpeg_surum": ffmpeg_surum(), "x264_cekirdek": ilk["akis"]["rgb"].get("x264"),
           "kodla_cmd_ornek": ilk["_cmd"]["kodla"], "coz_cmd_ornek": ilk["_cmd"]["coz"], "x264_secenek": ilk["_cmd"]["x264_secenek"],
           "ec": {"U": EC_VARSAYILAN, "Udb0": EC_ABL, "Za": EC_VARSAYILAN, "Zb": EC_FAVOR}, "enable_er": 1, "threads": 1,
           "renk": "RGB: OpenCV BGR→I420 (BT.601 sınırlı) → libx264 yuv420p; çözüm yuv420p → OpenCV I420→BGR (aynı matris). "
                   "IR: gray → libx264 4:0:0 (High), çözüm gray (aralık dönüşümü yok)",
           "kol_z": {"secim": zsec, "kendi_agac": kendi_agac, "zorla": a.z_secim, "gerekce": zgerekce, "istatistik": zist, "zamansal_mae_esik": ZAMANSAL_MAE, "esik": Z_ESIK},
           "girdi_sha": {str(K["id"]): K["girdi_sha"] for K in KK.values()},
           "ihlal": ihlal, "c_dis4_kare": sum(1 for K in KK.values() if K.get("c_dis4")),
           "c_dis4_toplam": sum(len(K.get("c_dis4", [])) for K in KK.values()), "kodek_kayit_sha256": sha256_dosya(kok / "kodek_kayit.jsonl"),
           "sure_sn": round(time.time() - t0, 1)}
    atomik_json(kok / "manifest.json", man)
    print(f"[h15] yazıldı {kok} · {len(KK)} kare · ihlal {len(ihlal)} · Kol Z {zsec} · {time.time() - t0:.0f}s", flush=True)
    for x in ihlal[:10]:
        print("   İHLAL", x)
    if a.run_dir:
        zb = json.loads(Path(a.beklenti).read_text(encoding="utf-8")) if a.beklenti and Path(a.beklenti).exists() else {}
        mm = {"egitim_sure_sn": 0.0, "param_sayisi": 0, "cihaz": "cpu", "alt_grup": {}, "h15_n_kare": len(KK),
              "h15_onbellek_ihlal": len(ihlal), "h15_c_dis4_kare": man["c_dis4_kare"],
              "h15_kol_z_secim": {"Z-a": 1, "Z-b": 2, "DÜŞTÜ": 0}[zsec],
              "h15_kol_z_kendi_agac_ayni": int(kendi_agac == zsec),
              "h15_kol_z_beklentiyle_ayni": int(zb.get("kol_z", {}).get("secim") == zsec),
              "h15_z_pay_Za": zist["Za"]["pay"], "h15_z_pay_Zb": zist["Zb"]["pay"]}
        mm["h15_ana"] = int(not ihlal and len(KK) == 420 and mm["h15_kol_z_beklentiyle_ayni"])
        atomik_json(Path(a.run_dir) / "metrics.json", mm)
    return 0


def ffmpeg_surum():
    rc, out, err = _kos(["-hide_banner", "-version"], b"")
    return out.decode("utf-8", "replace").splitlines()[0] if out else None


# ================================================================== önbellek okuyucu (değerlendirme)
class KodekKaynak:
    """data/kodek_onbellek/<boru>/ → senaryo görüntüleri. Girdi sha256'sı değerlendirme borusunun kendi boyutla() çıktısıyla
    karşılaştırılır (uyuşmazlık → SystemExit rc 3). Düşen modalite ve kayıp küme bozulma RNG'sinden YENİDEN üretilir ve önbellek
    kaydıyla (düşürülen liste + alınan bit akışından türetilen harita) eşleşmeli."""

    def __init__(self, boru, kok=None):
        self.boru = boru
        self.kok = Path(kok) if kok else _onbellek(boru)
        self.man = json.loads((self.kok / "manifest.json").read_text(encoding="utf-8"))
        assert self.man["boru"] == boru, (self.man["boru"], boru)
        if self.man["ihlal"]:
            raise SystemExit(f"kodek önbelleğinde {len(self.man['ihlal'])} ihlal kaydı var — DUR ({self.kok})")
        if sha256_dosya(self.kok / "kodek_kayit.jsonl") != self.man["kodek_kayit_sha256"]:
            raise SystemExit("kodek_kayit.jsonl sha256 manifestle uyuşmuyor — DUR")
        self.kayit = {}
        with open(self.kok / "kodek_kayit.jsonl", encoding="utf-8") as f:
            for s in f:
                r = json.loads(s)
                self.kayit[int(r["id"])] = r
        self.z_secim = self.man["kol_z"]["secim"]
        self.sayac = {"sha_denetlenen": 0, "esleme_ihlal": 0, "esleme_denetlenen": 0, "ornek": []}

    def senaryo_var(self, s):
        if s not in SEN:
            return False
        if SEN[s][1] == "Z":
            return self.z_secim in ("Z-a", "Z-b")
        return True

    def _ihlal(self, msg):
        self.sayac["esleme_ihlal"] += 1
        if len(self.sayac["ornek"]) < 10:
            self.sayac["ornek"].append(msg)

    def goruntu(self, rgb, ir, senaryo, gid, bozulma_seed=0):
        gid = int(gid)
        assert bozulma_seed == 0, "H15 önbelleği bozulma_seed 0 ile üretildi"
        r = self.kayit.get(gid)
        if r is None:
            raise SystemExit(f"önbellekte kare yok: {gid}")
        if dizi_sha(rgb) != r["girdi_sha"]["rgb"] or dizi_sha(ir) != r["girdi_sha"]["ir"]:
            raise SystemExit(f"GİRDİ SHA256 UYUŞMAZ (kare {gid}, boru {self.boru}): değerlendirme borusunun boyutla() çıktısı "
                             f"önbellek girdisinden farklı — DUR (tavan (c))")
        self.sayac["sha_denetlenen"] += 1
        rk = _png_oku(self.kok / "kodek_temiz" / f"{gid:05d}_rgb.png", "rgb")
        ik = _png_oku(self.kok / "kodek_temiz" / f"{gid:05d}_ir.png", "ir")
        ana, kol = SEN[senaryo]
        bilgi = {"senaryo": senaryo, "dolgu": f"kodek_{kol}", "ana_senaryo": ana, "kodek_boru": self.boru}
        if ana is None:
            return rk, ik, bilgi
        q = "p30" if ana.endswith("p30") else "p50"
        d, kayip = kayip_kaydi(rgb.shape[0], ana, gid, bozulma_seed)
        e = r["kayip"][q]
        self.sayac["esleme_denetlenen"] += 1
        if e["dusen"] != d or e["kayip"] != kayip or e["alinan_harita"] != kayip:
            self._ihlal(f"{senaryo}/{gid}: önbellek (düşen {e['dusen']}, kayıp {e['kayip']}, harita {e['alinan_harita']}) ≠ RNG ({d}, {kayip})")
        if kol == "sifir":
            x = (rk if d == "rgb" else ik).copy()
            x[satir_maske(x.shape[0], kayip)] = 0
        else:
            klasor = f"kodek_{q}_{kol}"
            if kol == "Z" and not self.senaryo_var(senaryo):
                raise SystemExit(f"Kol Z önbellekte yok (seçim: {self.z_secim})")
            x = _png_oku(self.kok / klasor / f"{gid:05d}_{d}.png", d)
        if d == "rgb":
            r2, i2 = x, ik
        else:
            r2, i2 = rk, x
        bilgi.update({"dusen_modalite": d, "kayip_serit": len(kayip)})
        return r2, i2, bilgi

    def esleme_denetle(self, rgb, ir, senaryo, gid, bozulma_seed=0):
        """bozulma.ek_esleme_denetle'nin kodek karşılığı (H11/H13 sarmalayıcıları çağırır): düşen modalite / kayıp küme / şerit dışı."""
        H = []
        ana, kol = SEN[senaryo]
        r2, i2, b = self.goruntu(rgb, ir, senaryo, gid, bozulma_seed)
        if ana is None:
            return H
        d, kayip = kayip_kaydi(rgb.shape[0], ana, gid, bozulma_seed)
        if b.get("dusen_modalite") != d or b.get("kayip_serit") != len(kayip):
            H.append(f"{senaryo}/{gid}: bilgi {b} ≠ RNG ({d}, {len(kayip)})")
        rk = _png_oku(self.kok / "kodek_temiz" / f"{int(gid):05d}_rgb.png", "rgb")
        ik = _png_oku(self.kok / "kodek_temiz" / f"{int(gid):05d}_ir.png", "ir")
        x, o = (r2, i2) if d == "rgb" else (i2, r2)
        x0, o0 = (rk, ik) if d == "rgb" else (ik, rk)
        if not np.array_equal(o, o0):
            H.append(f"{senaryo}/{gid}: düşmeyen modalite kodek-temiz değil")
        h = x.shape[0]
        if kol in ("U", "Udb0"):   # kartın (c) ±4 ölçüsü aşama-1 görüntü kapısında (oztest); burada yalnız bilgi sayacı
            gen = kayip_genislet(h, kayip, DIS_PAY)
            self.sayac["dis4_bilgi"] = self.sayac.get("dis4_bilgi", 0) + int(not np.array_equal(x[~gen], x0[~gen]))
            gen8 = kayip_genislet(h, kayip, DEBLOK_ERIM)
            if not np.array_equal(x[~gen8], x0[~gen8]):
                H.append(f"{senaryo}/{gid}: kayıp satırların ± {DEBLOK_ERIM} (deblok kaskadı erimi) dışı kodek-temizle bit-eşit değil")
        if kol == "sifir" and not np.array_equal(x[~satir_maske(h, kayip)], x0[~satir_maske(h, kayip)]):
            H.append(f"{senaryo}/{gid}: kS'de kayıp şerit dışı kodek-temiz değil")
        if kol == "sifir" and x[satir_maske(h, kayip)].any():
            H.append(f"{senaryo}/{gid}: kS'de kayıp şerit sıfır değil")
        return H


def kodek_kur(boru, kok=None):
    """Bu süreçte: kodek senaryolarını bozulma.EK_SENARYOLAR'a (bellekte) ekler, RD.boz ve BZ.ek_esleme_denetle'yi sarar.
    bozulma.py / rakip_degerlendir.py dosyaları DEĞİŞMEZ; kodek dışı senaryolar özgün fonksiyonlara gider."""
    import bozulma as BZ
    import rakip_degerlendir as RD
    KQ = KodekKaynak(boru, kok)
    for s, (ana, kol) in SEN.items():
        if KQ.senaryo_var(s):
            BZ.EK_SENARYOLAR[s] = (ana if ana else "temiz", f"kodek_{kol}")
    orij_boz, orij_den = RD.boz, BZ.ek_esleme_denetle

    def boz(rgb, ir, senaryo, goruntu_id, bozulma_seed=0):
        if senaryo in SEN:
            return KQ.goruntu(rgb, ir, senaryo, goruntu_id, bozulma_seed)
        return orij_boz(rgb, ir, senaryo, goruntu_id, bozulma_seed)

    def ek_esleme_denetle(rgb, ir, ek, goruntu_id, bozulma_seed=0):
        if ek in SEN:
            return KQ.esleme_denetle(rgb, ir, ek, goruntu_id, bozulma_seed)
        return orij_den(rgb, ir, ek, goruntu_id, bozulma_seed)

    RD.boz = boz
    BZ.ek_esleme_denetle = ek_esleme_denetle
    return KQ


# ================================================================== değerlendirme (YOLO / CFT; H11 deseni)
def cmd_degerlendir(a):
    import contextlib  # noqa: F401
    import h11_padding as H11
    from modeller import MODELLER
    t0 = time.time()
    M = MODELLER[a.model]
    boru = "cft" if M["rakip"] == "cft" else "yolo"
    run_dir = Path(a.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    agirlik, _ = H11.agirlik_bul(M["run"])
    assert agirlik.exists(), f"ağırlık yok: {agirlik}"
    sha = H11.sha256(agirlik)
    kay = json.loads(H11.AGIRLIK_KAYIT.read_text(encoding="utf-8")) if H11.AGIRLIK_KAYIT.exists() else {}
    if M["run"] in kay:
        assert kay[M["run"]]["sha256"] == sha, f"ağırlık sha256 kayıtla uyuşmuyor ({M['run']}) — DUR"
    R = json.loads((WS / "runs" / M["run"] / "metrics.json").read_text(encoding="utf-8"))
    temiz = R.get("val_map50")
    senaryolar = tuple(a.senaryolar.split(","))
    ffsha = ffmpeg_dogrula()
    import bozulma as BZ
    import rakip_degerlendir as RD
    KQ = kodek_kur(boru, a.onbellek)
    for s in senaryolar:
        assert s in ANA.values() or KQ.senaryo_var(s), f"bilinmeyen/önbellekte olmayan senaryo: {s}"
    if M["ek_modul"]:
        __import__("importlib").import_module(M["ek_modul"])
    durum = {"s": None, "h0": None, "w0": None, "h1": None, "d": None, "kayip": set()}
    dusen_kayit, alt_map, mek = {}, {}, {}
    esleme = {"denetlenen": 0, "ihlal": 0, "ornek": []}
    tutarsiz = {"tp": 0}
    orij_boz, orij_sekil, orij_fp, orij_coco = RD.boz, RD.val_sekli, RD.fp_say, RD.coco_degerlendir

    def boz(rgb, ir, senaryo, goruntu_id, bozulma_seed=0):
        r2, i2, bilgi = orij_boz(rgb, ir, senaryo, goruntu_id, bozulma_seed)
        d, kayip = None, []
        if senaryo in SEN and SEN[senaryo][0] is None:
            pass
        else:
            ana = SEN[senaryo][0] if senaryo in SEN else senaryo
            d, kayip = kayip_kaydi(rgb.shape[0], ana, goruntu_id, bozulma_seed)
            if bilgi.get("dusen_modalite") != d or bilgi.get("kayip_serit") != len(kayip):
                esleme["ihlal"] += 1
                if len(esleme["ornek"]) < 10:
                    esleme["ornek"].append(f"{senaryo}/{goruntu_id}: bilgi {bilgi} ≠ ({d}, {len(kayip)})")
        if senaryo in SEN:
            Hh = BZ.ek_esleme_denetle(rgb, ir, senaryo, goruntu_id, bozulma_seed)
            esleme["denetlenen"] += 1
            if Hh:
                esleme["ihlal"] += 1
                if len(esleme["ornek"]) < 10:
                    esleme["ornek"].append(Hh[0])
        if d is not None:
            dusen_kayit.setdefault(senaryo, {})[int(goruntu_id)] = d
        durum.update({"s": senaryo, "h1": rgb.shape[0], "d": d, "kayip": set(kayip)})
        return r2, i2, bilgi

    def val_sekli(h0, w0, *x, **k):
        durum["h0"], durum["w0"] = h0, w0
        return orij_sekil(h0, w0, *x, **k)

    def fp_say(det, gt, *x, **k):
        r = orij_fp(det, gt, *x, **k)
        gt_ok, d_sec, d_tp = H11.eslesme_bayrak(det, gt)
        if int(d_tp.sum()) != r[0]:
            tutarsiz["tp"] += 1
        if durum["d"] is None:
            return r
        olcek = durum["h1"] / durum["h0"]
        T = mek.setdefault((durum["s"], durum["d"]), {"gt_kayip": 0, "tp_kayip": 0, "gt_saglam": 0, "tp_saglam": 0,
                                                       "fp_kayip": 0, "fp_saglam": 0, "kare": 0})
        T["kare"] += 1
        for j in range(len(gt)):
            ky = "kayip" if int((gt[j, 2] + gt[j, 4]) / 2 * olcek // MB) in durum["kayip"] else "saglam"
            T[f"gt_{ky}"] += 1
            T[f"tp_{ky}"] += int(gt_ok[j])
        for i in range(len(d_sec)):
            if not d_tp[i]:
                T["fp_kayip" if int((d_sec[i, 1] + d_sec[i, 3]) / 2 * olcek // MB) in durum["kayip"] else "fp_saglam"] += 1
        return r

    def coco_degerlendir(coco_gt, sonuclar):
        r = orij_coco(coco_gt, sonuclar)
        s = durum["s"]
        D = dusen_kayit.get(s, {})
        if D:
            alt_map[s] = {f"{d}_dustu": H11.coco_alt(coco_gt, sonuclar, {i for i, v in D.items() if v == d}) for d in ("rgb", "ir")}
            alt_map[s].update({f"n_{d}_dustu": sum(1 for v in D.values() if v == d) for d in ("rgb", "ir")})
        return r

    RD.boz, RD.val_sekli, RD.fp_say, RD.coco_degerlendir = boz, val_sekli, fp_say, coco_degerlendir
    eval_dir = run_dir / "degerlendirme"
    aile = "cft" if M["rakip"] == "cft" else "yolov8"
    sys.argv = ["rakip_degerlendir.py", "--rakip", M["rakip"], "--repo", str(H11.REPO[aile]), "--agirlik", str(agirlik),
                "--bolum-dir", str(a.bolum_dir), "--imgsz", "640", "--senaryolar", ",".join(senaryolar),
                "--bozulma-seed", "0", "--cihaz", a.cihaz, "--cikti", str(eval_dir), "--ilerleme", str(run_dir / "progress.json")]
    print(f"[h15] {a.model} ({M['run']}) · boru {boru} · {','.join(senaryolar)} · ağırlık sha256 {sha[:12]}… · Kol Z {KQ.z_secim}",
          flush=True)
    RD.main()
    E = json.loads((eval_dir / "eval_ozet.json").read_text(encoding="utf-8"))
    S = E["senaryo"]
    m = metrik_topla(S, senaryolar, alt_map, mek, temiz, "h15")
    # tavan (a): sıfır p50 yeniden değerlendirmesi ↔ H11 YEREL ref koşumu (aynı cihaz)
    if a.bolum_dir == str(VAL_DIR):
        rd0 = H11.kosum_bul(WS, f"h11_{M['model']}_ref", M["seed"])
        if rd0 is not None:
            m0 = json.loads((rd0 / "metrics.json").read_text(encoding="utf-8"))
            m["h15_h11_sifir_run"] = rd0.name
            if "h11_paket_ort__sifir" in m0:
                m["h15_paket_0_yerel"] = m0["h11_paket_ort__sifir"]
            for s in ANA.values():
                if f"val_map50__{s}" in m and f"val_map50__{s}" in m0:
                    m[f"h15_a_fark__{s}"] = m[f"val_map50__{s}"] - m0[f"val_map50__{s}"]
            fa = [abs(m[f"h15_a_fark__{s}"]) for s in ANA.values() if f"h15_a_fark__{s}" in m]
            if fa:
                m["h15_a_fark_maks"] = max(fa)
            if "h15_paket__U" in m and "h15_paket_0_yerel" in m:
                m["h15_D__U"] = m["h15_paket__U"] - m["h15_paket_0_yerel"]
    m.update({"h15_esleme_ihlal": esleme["ihlal"] + KQ.sayac["esleme_ihlal"], "h15_esleme_denetlenen": esleme["denetlenen"],
              "h15_c_dis4_bilgi": KQ.sayac.get("dis4_bilgi", 0),
              "h15_girdi_sha_denetlenen": KQ.sayac["sha_denetlenen"], "h15_tp_tutarsiz": tutarsiz["tp"], "h15_seed": M["seed"],
              "h15_model": M["model"], "h15_boru": boru, "egitim_sure_sn": 0.0, "param_sayisi": E["param_sayisi"],
              "degerlendirme_sure_sn": E["degerlendirme_sure_sn"], "cihaz": E["cihaz"]})
    if temiz:
        m["h15_ref_temiz"] = temiz
    ana_s = S[senaryolar[0]]
    m["alt_grup"] = {f"ap50_{c}": v for c, v in ana_s["ap50_sinif"].items() if v is not None and math.isfinite(v)}
    m = {k: v for k, v in m.items() if not (isinstance(v, float) and not math.isfinite(v))}
    assert not any(k.startswith("test") for k in m), "test metriği metrics.json'a giremez"
    atomik_json(run_dir / "h15_ayar.json", {
        "kart": KART, "model": a.model, "ebeveyn_run": M["run"], "rakip": M["rakip"], "boru": boru,
        "agirlik": str(agirlik), "agirlik_sha256": sha, "senaryolar": list(senaryolar), "bolum_dir": str(a.bolum_dir),
        "onbellek": str(KQ.kok), "onbellek_manifest_sha256": sha256_dosya(KQ.kok / "manifest.json"),
        "kodek_kayit_sha256": KQ.man["kodek_kayit_sha256"], "ffmpeg_sha256": ffsha, "kol_z": KQ.z_secim,
        "bozulma_sha256": H11.sha256(WS / "scripts" / "bozulma.py"),
        "rakip_degerlendir_sha256": H11.sha256(WS / "scripts" / "rakip_degerlendir.py"),
        "mekanizma_ham": {f"{s}|{d}": v for (s, d), v in mek.items()}, "dusen_alt": alt_map, "esleme": esleme,
        "kodek_sayac": KQ.sayac, "zaman": simdi(), "sure_sn": round(time.time() - t0, 1)})
    atomik_json(run_dir / "metrics.json", m)
    print(f"[h15] {a.model} metrics.json · " + " ".join(f"{s}={S[s]['map50']:.2f}" for s in senaryolar)
          + f" · eşleme ihlali {m['h15_esleme_ihlal']} · tp tutarsız {tutarsiz['tp']}", flush=True)
    if m["h15_esleme_ihlal"] or tutarsiz["tp"]:
        raise SystemExit("KIRMIZI BAYRAK (H15 (b)/(c)): eşleme/denetim ihlali → DUR, İNCELE (metrics.json yazıldı)")


def metrik_topla(S, senaryolar, alt_map, mek, temiz, on):
    m = {}
    for s in senaryolar:
        e = S[s]
        m[f"val_map50__{s}"] = e["map50"]
        m[f"val_map5095__{s}"] = e["map5095"]
        m[f"val_fppi__{s}"] = e["fppi"]
        m[f"val_duyarlilik_c25__{s}"] = e["duyarlilik_c25"]
        m[f"{on}_n_tespit__{s}"] = e["n_tespit"]
        for c in ("People", "Car"):
            v = e["ap50_sinif"].get(c)
            if v is not None and math.isfinite(v):
                m[f"val_ap50_{c.lower()}__{s}"] = v
        if s in alt_map:
            for d in ("rgb", "ir"):
                m[f"val_map50__{s}__{d}_dustu"] = alt_map[s][f"{d}_dustu"]
                m[f"n__{s}__{d}_dustu"] = alt_map[s][f"n_{d}_dustu"]
        if temiz:
            m[f"val_tutma__{s}"] = e["map50"] / temiz
            m[f"{on}_temiz_fark__{s}"] = e["map50"] - temiz
        top = {"gt_kayip": 0, "tp_kayip": 0, "gt_saglam": 0, "tp_saglam": 0, "fp_kayip": 0, "fp_saglam": 0}
        for d in ("rgb", "ir"):
            T = mek.get((s, d))
            if not T:
                continue
            for kk in top:
                top[kk] += T[kk]
            if T["gt_kayip"]:
                m[f"{on}_duy_kayip__{s}__{d}_dustu"] = T["tp_kayip"] / T["gt_kayip"]
            if T["gt_saglam"]:
                m[f"{on}_duy_saglam__{s}__{d}_dustu"] = T["tp_saglam"] / T["gt_saglam"]
        if top["gt_kayip"]:
            m[f"{on}_duy_kayip__{s}"] = top["tp_kayip"] / top["gt_kayip"]
        if top["gt_saglam"]:
            m[f"{on}_duy_saglam__{s}"] = top["tp_saglam"] / top["gt_saglam"]
        if any(mek.get((s, d)) for d in ("rgb", "ir")):
            m[f"{on}_fp_kayip_serit__{s}"] = top["fp_kayip"]
            m[f"{on}_fp_saglam_serit__{s}"] = top["fp_saglam"]
    for kol in KOLLAR_KAYIPLI:
        p30, p50 = f"val_map50__kodek_p30_{kol}", f"val_map50__kodek_p50_{kol}"
        if p30 in m and p50 in m:
            m[f"{on}_paket__{kol}"] = (m[p30] + m[p50]) / 2
            m[f"{on}_p30_eksi_p50__{kol}"] = m[p30] - m[p50]
    if all(f"val_map50__{s}" in m for s in ANA.values()):
        m[f"{on}_paket__0"] = (m["val_map50__paket_kaybi_p30"] + m["val_map50__paket_kaybi_p50"]) / 2
    if "val_map50__kodek_temiz" in m:
        m[f"{on}_kodek_temiz"] = m["val_map50__kodek_temiz"]
        if temiz:
            m[f"{on}_C"] = m["val_map50__kodek_temiz"] - temiz
    # (f) tutma: kodek senaryolarında p50 / temiz(M) ve p50 − temiz(M)
    p50 = [m[f"val_map50__{s}"] for s in senaryolar if s.startswith("kodek_p50")]
    if p50 and temiz:
        m[f"{on}_f_tutma_maks"] = max(p50) / temiz
        m[f"{on}_f_temiz_fark_maks"] = max(p50) - temiz
        if "val_map50__kodek_temiz" in m:
            m[f"{on}_f_kT_fark_maks"] = max(p50) - m["val_map50__kodek_temiz"]
    # ana metrik: paket_U; yoksa kodek_temiz; yoksa sıfır p50 (tavan (a) koşumu)
    if f"{on}_paket__U" in m:
        m[f"{on}_ana"] = m[f"{on}_paket__U"]
    elif "val_map50__kodek_temiz" in m:
        m[f"{on}_ana"] = m["val_map50__kodek_temiz"]
    elif "val_map50__paket_kaybi_p50" in m:
        m[f"{on}_ana"] = m["val_map50__paket_kaybi_p50"]
    elif senaryolar:
        m[f"{on}_ana"] = m[f"val_map50__{senaryolar[0]}"]
    return m


# ================================================================== kâhin (H13 kancası; h13_kahin_dolgu.py DEĞİŞTİRİLMEZ)
def cmd_kahin(a):
    import h13_kahin_dolgu as H13
    ffsha = ffmpeg_dogrula()
    KQ = kodek_kur("yolo", a.onbellek)
    senaryolar = [s for s in (a.senaryolar.split(",") if a.senaryolar else KAHIN_SEN) if KQ.senaryo_var(s)]
    # H13 (c) maske-hash karşılaştırması ve (d) yalnız DOLGULAR üzerinden döner → bu süreçte kodek dolguları eklenir
    # (h13_kahin_dolgu.py / h11_padding.py dosyaları DEĞİŞMEZ; H13.DOLGU_SEN = H11.DOLGU_SEN aynı nesne, yalnız bellekte)
    for kol in ("U", "Z", "sifir"):
        if any(s.endswith(f"_{kol}") for s in senaryolar):
            H13.DOLGU_SEN[f"kodek_{kol}"] = {"p30": f"kodek_p30_{kol}", "p50": f"kodek_p50_{kol}"}
    H13.DOLGULAR = tuple(k for k in H13.DOLGU_SEN if k.startswith("kodek_"))
    ns = argparse.Namespace(model="h01", seed=int(a.seed), kol=a.kol, senaryolar=",".join(senaryolar), agirlik=None,
                            bolum_dir=str(a.bolum_dir), cihaz=a.cihaz, imgsz=640, run_dir=a.run_dir)
    hata = None
    try:
        H13.cmd_degerlendir(ns)
    except SystemExit as e:
        hata = e
    run_dir = Path(a.run_dir).resolve()
    mp = run_dir / "metrics.json"
    if mp.exists():
        m = json.loads(mp.read_text(encoding="utf-8"))
        for kol in ("U", "Z", "sifir"):
            p30, p50 = f"val_map50__kodek_p30_{kol}", f"val_map50__kodek_p50_{kol}"
            if p30 in m and p50 in m:
                m[f"h15_paket__{kol}"] = (m[p30] + m[p50]) / 2
        m["h15_ana"] = m.get("h15_paket__U", m.get("h13_ana", 0.0))
        m["h15_esleme_ihlal"] = int(m.get("h13_esleme_ihlal", 0)) + KQ.sayac["esleme_ihlal"]
        m["h15_girdi_sha_denetlenen"] = KQ.sayac["sha_denetlenen"]
        m["h15_kol"] = a.kol
        temiz = m.get("h13_ref_temiz")
        p50 = [m[f"val_map50__{s}"] for s in senaryolar if s.startswith("kodek_p50")]
        if p50 and temiz:
            m["h15_f_tutma_maks"] = max(p50) / temiz
            m["h15_f_temiz_fark_maks"] = max(p50) - temiz
            if a.kol == "K0" and int(a.seed) == 0:   # H13 (d) ile aynı: H01 s0
                m["h15_f_p50_maks"] = max(p50)
        atomik_json(mp, m)
        ay = run_dir / "h13_ayar.json"
        if ay.exists():
            A = json.loads(ay.read_text(encoding="utf-8"))
            A["h15"] = {"kart": KART, "onbellek": str(KQ.kok), "kodek_kayit_sha256": KQ.man["kodek_kayit_sha256"],
                        "ffmpeg_sha256": ffsha, "kol_z": KQ.z_secim, "kodek_sayac": KQ.sayac,
                        "not": "maske bozulma kaydından (H13 kare_kaydi), görüntü kodek önbelleğinden; harita ↔ RNG eşitliği kodek_sayac"}
            atomik_json(ay, A)
    if hata is not None:
        raise hata
    if KQ.sayac["esleme_ihlal"]:
        raise SystemExit("KIRMIZI BAYRAK (H15 (b)): kodek eşleme ihlali → DUR, İNCELE")


# ================================================================== öz-test (b)(c)(e) + görüntü düzeyi ölçüler
def cmd_oztest(a):
    import cv2
    import bozulma as BZ
    t0 = time.time()
    ffsha = ffmpeg_dogrula()
    boru = a.boru
    kok = Path(a.onbellek) if a.onbellek else _onbellek(boru)
    man = json.loads((kok / "manifest.json").read_text(encoding="utf-8"))
    kay = {}
    with open(kok / "kodek_kayit.jsonl", encoding="utf-8") as f:
        for s in f:
            r = json.loads(s)
            kay[int(r["id"])] = r
    G = [g for g in val_listesi() if int(g["id"]) in kay]
    seg = man["segment"]
    zsec = man["kol_z"]["secim"]
    zkol = {"Z-a": "Za", "Z-b": "Zb"}.get(zsec)
    B = {k: [] for k in ("b", "c", "c_dis4", "e", "c_dis16", "e_v2")}   # c = yapısal (kare sayısı, gizleme satırı, determinizm, deblok-kapalı); c_dis4 = kartın ±4 ölçüsü
    ct = {"uzaklik": {}, "dis4_maks_fark": 0, "deblok_kapali_ihlal": 0, "dis4_kare": 0, "kayipli_kare": 0}
    ol = {"basamak": {}, "mae": {}, "duz_blok": {}, "sizinti": {}, "psnr": {"rgb": [], "ir": []}, "bit": {"rgb": [], "ir": []}}
    oranlar = {(q, m): {"bayt": [], "mb": [], "paket": [], "n_s": [], "dusen_bayt": 0, "toplam_bayt": 0} for q in ANA for m in ("rgb", "ir")}
    gizleme = {"U": [], "Udb0": []}
    ikinci = {"kare": 0, "ihlal": 0}

    def ikinci_calisma(g):
        """Bağımsız ikinci çalıştırma: aynı kare yeniden kodlanır, kayıpla çözülür; akış ve U çıktısı önbellekle bit-eşit olmalı."""
        gid = int(g["id"])
        r = kay[gid]
        rgb, ir = oku_boyutla(g, boru)
        H = []
        if dizi_sha(rgb) != r["girdi_sha"]["rgb"] or dizi_sha(ir) != r["girdi_sha"]["ir"]:
            H.append(f"c:{gid}: girdi sha256 boru boyutla() çıktısıyla eşleşmiyor")
        x = {"rgb": rgb, "ir": ir}
        for m in ("rgb", "ir"):
            bs, _ = kodla(x[m], m)
            if bs != (kok / "akis" / f"{gid:05d}_{m}.264").read_bytes():
                H.append(f"c:{gid}/{m}: ikinci kodlama bit-eşit değil")
            k, _, _, _ = coz(bs, m, r["h"], r["w"])
            if not np.array_equal(goruntuye(k[0], m, r["h"], r["w"]), _png_oku(kok / "kodek_temiz" / f"{gid:05d}_{m}.png", m)):
                H.append(f"c:{gid}/{m}: ikinci kodek-temiz çözümü bit-eşit değil")
        for q in ANA:
            e = r["kayip"][q]
            d = e["dusen"]
            bs = (kok / "akis_kayipli" / f"{gid:05d}_{q}_{d}.264").read_bytes()
            k, _, _, _ = coz(bs, d, r["h"], r["w"], EC_VARSAYILAN)
            if not np.array_equal(goruntuye(k[0], d, r["h"], r["w"]), _png_oku(kok / f"kodek_{q}_U" / f"{gid:05d}_{d}.png", d)):
                H.append(f"c:{gid}/{q}: ikinci U çözümü bit-eşit değil")
        return H

    with ThreadPoolExecutor(max_workers=a.paralel) as ex:
        for H in ex.map(ikinci_calisma, G):
            ikinci["kare"] += 1
            if H:
                ikinci["ihlal"] += 1
                B["c"].extend(H)
    print(f"[h15] oztest {boru}: ikinci çalıştırma {ikinci} ({time.time() - t0:.0f}s)", flush=True)
    ilerleme(a.run_dir, asama="oztest_ikinci", kare=ikinci["kare"])
    # ikinci Z çalıştırması (seçilen kol; bütün segmentler) — akışlar diskten
    if zkol:
        ec = man["ec"][zkol]
        zis = [(si, q, m) for si in range(len(seg)) for q in ANA for m in ("rgb", "ir")]

        def z2(t):
            si, q, m = t
            s = seg[si]
            parca = [(kok / "akis_kayipli" / f"{gid:05d}_{q}_{m}.264").read_bytes() if kay[gid]["kayip"][q]["dusen"] == m
                     else (kok / "akis" / f"{gid:05d}_{m}.264").read_bytes() for gid in s]
            kk, _, _, _ = coz(b"".join(parca), m, kay[s[0]]["h"], kay[s[0]]["w"], ec)
            H = []
            if len(kk) != len(s):
                return [f"c:Z seg{si} {q} {m}: kare sayısı {len(kk)} ≠ {len(s)}"]
            for j, gid in enumerate(s):
                if kay[gid]["kayip"][q]["dusen"] == m:
                    if not np.array_equal(goruntuye(kk[j], m, kay[gid]["h"], kay[gid]["w"]),
                                          _png_oku(kok / f"kodek_{q}_Z" / f"{gid:05d}_{m}.png", m)):
                        H.append(f"c:Z {gid} {q}: ikinci Z çözümü bit-eşit değil")
            return H
        with ThreadPoolExecutor(max_workers=a.paralel) as ex:
            for H in ex.map(z2, zis):
                B["c"].extend(H)
    # ---- kare başına denetim + ölçüler
    for gi, g in enumerate(G):
        gid = int(g["id"])
        r = kay[gid]
        if gi % 100 == 0:
            ilerleme(a.run_dir, asama="oztest_olcum", kare=gi)
        B["b"].extend(x for x in r["ihlal"] if x.startswith("b:"))
        B["c"].extend(x for x in r["ihlal"] if x.startswith("c:"))
        B["c_dis4"].extend(f"{gid}:{x}" for x in r.get("c_dis4", []))
        for q in ANA:
            e = r["kayip"][q]
            ct["kayipli_kare"] += 1
            ct["deblok_kapali_ihlal"] += int(not e.get("deblok_kapali_disari_esit", False))
            ek = e["kol"]["U"]
            ct["dis4_kare"] += int(not ek.get("disari_esit", False))
            ct["dis4_maks_fark"] = max(ct["dis4_maks_fark"], ek.get("dis4_maks_fark", 0))
            for u, n in ek.get("uzaklik", {}).items():
                ct["uzaklik"][u] = ct["uzaklik"].get(u, 0) + n
        rgb, ir = oku_boyutla(g, boru)
        h, w = r["h"], r["w"]
        for m in ("rgb", "ir"):
            ol["psnr"][m].append(r["akis"][m]["psnr_y"])
            ol["bit"][m].append(r["akis"][m]["bit"])
            if m == "ir" and r["akis"][m]["chroma_format_idc"] != 0:
                B["b"].append(f"b:{gid}: IR akışı 4:0:0 değil (chroma_format_idc {r['akis'][m]['chroma_format_idc']})")
        tem = {m: _png_oku(kok / "kodek_temiz" / f"{gid:05d}_{m}.png", m) for m in ("rgb", "ir")}
        for q, ana in ANA.items():
            e = r["kayip"][q]
            d, kayip = kayip_kaydi(h, ana, gid)
            if (d, kayip) != (e["dusen"], e["kayip"]) or e["alinan_harita"] != kayip:
                B["b"].append(f"b:{gid}/{q}: kayıt ({e['dusen']}, {e['kayip']}, harita {e['alinan_harita']}) ≠ RNG ({d}, {kayip})")
            # H13 maske hash'i: bit akışından türetilen harita ile RNG kümesinden maske (H13 Mudahale.hucre_maske) aynı mı
            o = oranlar[(q, d)]
            o["bayt"].append(e["bayt_kayip_orani"]); o["mb"].append(e["mb_kayip_orani"]); o["paket"].append(e["paket_kayip_orani"])
            o["n_s"].extend(e["paket_s"]); o["dusen_bayt"] += e["dusen_bayt"]; o["toplam_bayt"] += e["dilim_bayt_toplam"]
            for kol in ("U", "Udb0"):
                gizleme[kol].append(e["kol"][kol]["gizleme"])
            x0 = (rgb if d == "rgb" else ir)
            xt = tem[d]
            msk = satir_maske(h, kayip)
            dol = {}
            for f, sen in (("0", ana), ("G", ana + "_gri"), ("S", ana + "_satir")):
                r2, i2, _ = BZ.boz(rgb, ir, sen, gid, 0)
                dol[f] = r2 if d == "rgb" else i2
            dol["U"] = _png_oku(kok / f"kodek_{q}_U" / f"{gid:05d}_{d}.png", d)
            dol["Udb0"] = _png_oku(kok / f"kodek_{q}_Udb0" / f"{gid:05d}_{d}.png", d)
            if zkol:
                dol["Z"] = _png_oku(kok / f"kodek_{q}_Z" / f"{gid:05d}_{d}.png", d)
            ks = xt.copy()
            ks[msk] = 0
            dol["kS"] = ks
            # (c) Kol U / Udb0 görüntü alanında: ± 4 dışı kodek-temizle bit-eşit
            gen = kayip_genislet(h, kayip, DIS_PAY)
            gen16 = kayip_genislet(h, kayip, DEBLOK_ERIM)
            for kol in ("U", "Udb0"):
                if not np.array_equal(dol[kol][~gen], xt[~gen]):
                    B["c_dis4"].append(f"c:{gid}/{q}/{kol}: görüntü alanında ± {DIS_PAY} dışı kodek-temizle bit-eşit değil")
                if not np.array_equal(dol[kol][~gen16], xt[~gen16]):   # (c) v2: deblok açık ana çözüm
                    B["c_dis16"].append(f"c16:{gid}/{q}/{kol}: görüntü alanında ± {DEBLOK_ERIM} dışı kodek-temizle bit-eşit değil")
            for f, x in dol.items():
                xi = x.astype(np.int16)
                bas = []
                for s_ in kayip:
                    r0, r1 = s_ * MB, min(h, (s_ + 1) * MB)
                    if r0 > 0 and not msk[r0 - 1]:
                        bas.append(float(np.abs(xi[r0] - xi[r0 - 1]).mean()))
                    if r1 < h and not msk[r1]:
                        bas.append(float(np.abs(xi[r1] - xi[r1 - 1]).mean()))
                ol["basamak"].setdefault(f, {}).setdefault(q, []).extend(bas)
                ol["mae"].setdefault(f, {}).setdefault(q, []).append(float(np.abs(xi[msk] - x0.astype(np.int16)[msk]).mean()))
                ol["duz_blok"].setdefault(f, {}).setdefault(q, []).append(duz_blok_payi(x, msk))
                if f in ("U", "Udb0", "Z", "S"):   # S = önceki-satır kontrolü ((e) v2 göreli eşiği; sızıntı yapamaz)
                    ref = xt   # U: kodek-temiz; Z: özgün aynı karenin kodek-temiz çözümü (kart (e))
                    pay = float((np.abs(xi[msk] - ref.astype(np.int16)[msk]) <= 1).mean())
                    ol["sizinti"].setdefault(f, {}).setdefault(q, []).append(pay)
                    pay0 = float((np.abs(xi[msk] - x0.astype(np.int16)[msk]) <= 1).mean())
                    ol["sizinti"].setdefault(f + "_ozgun", {}).setdefault(q, []).append(pay0)
                    ol["sizinti"].setdefault(f"{f}_{d}", {}).setdefault(q, []).append(pay)
                    dok = dokulu_maske(xt, msk)   # kodek-temizde 8×8 iç varyansı > 1 olan bloklar (düz bölge dışı)
                    if dok.any():
                        ol["sizinti"].setdefault(f + "_dokulu", {}).setdefault(q, []).append(
                            float((np.abs(xi[dok] - ref.astype(np.int16)[dok]) <= 1).mean()))
            ol["duz_blok"].setdefault("kT", {}).setdefault(q, []).append(duz_blok_payi(xt, msk))
            ol["mae"].setdefault("kT", {}).setdefault(q, []).append(float(np.abs(xt.astype(np.int16)[msk] - x0.astype(np.int16)[msk]).mean()))
    # ---- özet
    def ozetle(d):
        return {f: {q: float(np.mean(v)) if v else None for q, v in dq.items()} | {"ort": float(np.mean([x for v in dq.values() for x in v]))}
                for f, dq in d.items()}
    sonuc = {"kart": KART, "boru": boru, "zaman": simdi(), "n_kare": len(G), "ffmpeg_sha256": ffsha,
             "ffmpeg_surum": man.get("ffmpeg_surum"), "x264_cekirdek": man.get("x264_cekirdek"),
             "kol_z": man["kol_z"], "ikinci_calisma": ikinci}
    sonuc["psnr_y"] = {m: {"ort": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))} for m, v in ol["psnr"].items()}
    sonuc["kare_bit"] = {m: {"ort": float(np.mean(v)), "min": int(np.min(v)), "max": int(np.max(v))} for m, v in ol["bit"].items()}
    gro = {}
    for (q, m), o in oranlar.items():
        if not o["bayt"]:
            continue
        gro[f"{q}_{m}"] = {"n_kare": len(o["bayt"]), "mb_kayip_orani": float(np.mean(o["mb"])),
                           "bayt_kayip_orani_kare_ort": float(np.mean(o["bayt"])),
                           "bayt_kayip_orani_havuz": o["dusen_bayt"] / o["toplam_bayt"],
                           "paket_kayip_orani": float(np.mean(o["paket"])), "dilim_basi_paket_ort": float(np.mean(o["n_s"])),
                           "dilim_basi_paket_maks": int(np.max(o["n_s"])),
                           "q_iid_esdeger": q_cozum(o["n_s"], float(np.mean(o["mb"])))}
    for q in ANA:
        bb = [x for m in ("rgb", "ir") for x in oranlar[(q, m)]["bayt"]]
        ns = [x for m in ("rgb", "ir") for x in oranlar[(q, m)]["n_s"]]
        gro[f"{q}_havuz"] = {"bayt_kayip_orani_kare_ort": float(np.mean(bb)), "dilim_basi_paket_ort": float(np.mean(ns))}
    sonuc["gercek_oranlar"] = gro
    gz = {}
    for kol, L in gizleme.items():
        dc = [x[0][0] for x in L if x]
        gz[kol] = {"kayipli_kare": len(L), "gizleme_satirli_kare": sum(1 for x in L if x),
                   "DC_ort": float(np.mean(dc)) if dc else None, "AC_ort": float(np.mean([x[0][1] for x in L if x])) if dc else None,
                   "MV_ort": float(np.mean([x[0][2] for x in L if x])) if dc else None,
                   "kare_tipi": sorted(set(x[0][3] for x in L if x))}
    sonuc["gizleme_sayilari"] = gz
    sonuc["basamak"] = ozetle(ol["basamak"])
    sonuc["mae_ozgun"] = ozetle(ol["mae"])
    sonuc["duz_blok_payi"] = ozetle(ol["duz_blok"])
    sonuc["sizinti_payi"] = ozetle(ol["sizinti"])
    # ---- tavanlar
    sz = sonuc["sizinti_payi"]
    for f in ("U", "Z"):
        if f in sz:
            for q in ANA:
                if sz[f].get(q) is not None and sz[f][q] > SIZINTI_ESIK:
                    B["e"].append(f"e:{f}/{q}: kayıp satırlarda |fark| ≤ 1 payı {sz[f][q]:.3f} > {SIZINTI_ESIK}")
                # (e) v2 (şef kararı 2026-12-09): önceki-satır kontrolüne göreli + dokulu bölge mutlak
                v, vs = sz[f].get(q), sz.get("S", {}).get(q)
                if v is None or vs is None:
                    B["e_v2"].append(f"e2:{f}/{q}: ölçü eksik (pay {v}, S {vs})")
                elif v > vs + E_GORELI_PAY:
                    B["e_v2"].append(f"e2:{f}/{q}: pay {v:.3f} > S {vs:.3f} + {E_GORELI_PAY}")
                vd = sz.get(f + "_dokulu", {}).get(q)
                if vd is None or vd > E_DOKULU_ESIK:
                    B["e_v2"].append(f"e2:{f}/{q}: dokulu bölge payı {vd} > {E_DOKULU_ESIK}")
    psnr_bayrak = [m for m, v in sonuc["psnr_y"].items() if v["min"] < PSNR_MIN]
    nb = {k: len(v) for k, v in B.items()}
    nb["c_yapisal"] = nb.pop("c")
    nb["c"] = nb["c_yapisal"] + nb["c_dis4"]          # kartın (c)'si = yapısal + ±4
    nb["d_psnr"] = len(psnr_bayrak)
    sonuc["bayrak"] = {"b": B["b"][:50], "c_yapisal": B["c"][:50], "c_dis4": B["c_dis4"][:20], "e": B["e"], "d_psnr": psnr_bayrak,
                       "c_dis16": B["c_dis16"][:20], "e_v2": B["e_v2"], "n": nb}
    ct["uzaklik"] = {k: ct["uzaklik"][k] for k in sorted(ct["uzaklik"], key=int)}
    sonuc["c_teshis"] = ct | {"aciklama": (
        "Kartın (c) ±4 ölçüsü: Kol U kayıplı karelerin kod çözücü alanında (Y + kroma) kayıp satırların ± 4 dışı kodek-temizle "
        "bit-eşitliği. Teşhis: iki çözüm de '-skip_loop_filter all' ile (H.264 döngü-içi deblok kapalı) tekrarlanır; "
        "'deblok_kapali_ihlal' = bu durumda bile kayıp satırların DIŞINDA (pay 0) fark olan kare sayısı (0 ise farkın tek kaynağı "
        "döngü-içi deblok). 'uzaklik' = farklı sağlam satırların en yakın kayıp satıra işaretli uzaklığı (+ aşağı) → satır sayısı; "
        "'dis4_maks_fark' = ± 4 dışındaki en büyük |Y farkı|.")}
    sonuc["gecti"] = int(not any(nb[k] for k in ("b", "c", "e", "d_psnr")))
    sonuc["gecti_c_dis4_haric"] = int(not any(nb[k] for k in ("b", "c_yapisal", "e", "d_psnr")))
    # v2 (şef kararı 2026-12-09): (c) = yapısal + deblok-kapalı 0 + ± 16 dışı 0; (e) = göreli/dokulu
    sonuc["gecti_v2"] = int(not any(nb[k] for k in ("b", "c_yapisal", "c_dis16", "e_v2", "d_psnr")) and ct["deblok_kapali_ihlal"] == 0)
    sonuc["v2_olcut"] = {"karar": "şef kararı 2026-12-09 (model değerlendirmesi görülmeden; kuyruk k4-h15-v2)",
                         "c": f"deblok kapalı çözümde kayıp satırlar dışı bit-eşit + deblok açık çözümde ± {DEBLOK_ERIM} dışı bit-eşit",
                         "e": f"pay_f ≤ pay_S + {E_GORELI_PAY} VE dokulu pay_f ≤ {E_DOKULU_ESIK} (f ∈ U, Z; p30 ve p50 ayrı)"}
    sonuc["tanimlar"] = {
        "basamak": "H11 T5: kayıp bloğun üst/alt sınırında |satır farkı| ort. (yalnız komşusu sağlam sınırlar; düşen modalite dizisi, "
                   "RGB'de üç kanal ortalaması)",
        "mae_ozgun": "kayıp satırlarda doldurulmuş görüntü ile ÖZGÜN (model ölçeğinde, kodlanmamış) girdi arasındaki ort. mutlak fark",
        "duz_blok_payi": "kayıp şeritteki 8×8 blokların iç varyansı ≤ 1 olanların payı (RGB: kanal başına varyansın en büyüğü); "
                         "'kT' = aynı blokların kodek-temiz çözümdeki payı",
        "sizinti_payi": "kayıp satır piksellerinden kodek-temiz çözümüyle |fark| ≤ 1 olanların payı (tavan (e) > 0.30); "
                        "'_ozgun' ekli = özgün girdiye karşı (betimleyici); 'S' = önceki-satır dolgusu aynı ölçüde ((e) v2 kontrolü)",
        "q_iid_esdeger": f"ort_s[1 − (1 − q)^n_s] = MB kayıp oranı; n_s = ⌈dilim baytı / {MTU_YUK}⌉ (RTP FU-A varsayımı)"}
    sonuc["sure_sn"] = round(time.time() - t0, 1)
    cikti = Path(a.cikti) if a.cikti else ANALIZ / f"h15_goruntu_{boru}.json"
    atomik_json(cikti, sonuc)
    if boru == "yolo" and not a.n_gorsel == 0:
        gorsel_pano(kok, G, kay, zkol, ANALIZ / "h15_gorsel", a.n_gorsel)
    print(json.dumps({"gecti": sonuc["gecti"], "gecti_c_dis4_haric": sonuc["gecti_c_dis4_haric"], "bayrak_n": sonuc["bayrak"]["n"],
                      "c_teshis": {k: v for k, v in ct.items() if k != "aciklama"}, "psnr_y": sonuc["psnr_y"],
                      "kol_z": man["kol_z"]["secim"], "gizleme": {k: {kk: v[kk] for kk in ("kayipli_kare", "gizleme_satirli_kare", "DC_ort", "MV_ort")}
                                                              for k, v in gz.items()},
                      "basamak": {f: v["ort"] for f, v in sonuc["basamak"].items()},
                      "sizinti": {f: v["ort"] for f, v in sonuc["sizinti_payi"].items()}}, ensure_ascii=False, indent=1))
    print(f"[h15] yazıldı {cikti} ({time.time() - t0:.0f}s)")
    if a.run_dir:
        kapi_yaz(boru, a.beklenti, a.run_dir)
    return 0


def _blok_var(x, msk):
    """8×8 blok iç varyansı (RGB: kanal başına varyansın en büyüğü) — yalnız 8 satırı tamamen kayıp olan blok satırları.
    Dönüş: (blok satırı başlangıçları, varyans dizisi [n_satir, n_sutun])."""
    h, w = x.shape[:2]
    r0s = [r0 for r0 in range(0, h - 7, 8) if msk[r0:r0 + 8].all()]
    if not r0s:
        return r0s, None
    wc = (w // 8) * 8
    xs = x.astype(np.float64)
    if xs.ndim == 2:
        xs = xs[..., None]
    B = np.stack([xs[r0:r0 + 8, :wc] for r0 in r0s])                       # [n, 8, wc, ch]
    B = B.reshape(len(r0s), 8, wc // 8, 8, xs.shape[2]).transpose(0, 2, 1, 3, 4).reshape(len(r0s), wc // 8, 64, xs.shape[2])
    return r0s, B.var(axis=2).max(axis=-1)


def dokulu_maske(x, msk):
    """Kayıp satırlarda, x'in 8×8 bloğunun iç varyansı > 1 olan piksellerin maskesi."""
    h, w = x.shape[:2]
    out = np.zeros((h, w), bool)
    r0s, V = _blok_var(x, msk)
    for i, r0 in enumerate(r0s):
        out[r0:r0 + 8, :V.shape[1] * 8] = np.repeat(V[i] > 1.0, 8)[None, :]
    return out


def duz_blok_payi(x, msk):
    r0s, V = _blok_var(x, msk)
    return None if V is None else float((V <= 1.0).mean())


def gorsel_pano(kok, G, kay, zkol, cikti, n=6):
    """Aynı karede sıfır / gri / satır / U / Z (+ kodek-temiz) panosu, düşen modalite (eleştiri: kenar basamağı teşhis figürü)."""
    import cv2
    import bozulma as BZ
    cikti.mkdir(parents=True, exist_ok=True)
    rs = np.random.default_rng(0)
    sec = [G[i] for i in sorted(rs.choice(len(G), size=min(n, len(G)), replace=False))]
    for g in sec:
        gid = int(g["id"])
        rgb, ir = oku_boyutla(g, "yolo")
        e = kay[gid]["kayip"]["p50"]
        d = e["dusen"]
        pan = []
        for ad, sen in (("sifir", "paket_kaybi_p50"), ("gri", "paket_kaybi_p50_gri"), ("satir", "paket_kaybi_p50_satir")):
            r2, i2, _ = BZ.boz(rgb, ir, sen, gid, 0)
            pan.append((ad, r2 if d == "rgb" else i2))
        pan.append(("kodek U", _png_oku(kok / "kodek_p50_U" / f"{gid:05d}_{d}.png", d)))
        if zkol:
            pan.append(("kodek Z", _png_oku(kok / "kodek_p50_Z" / f"{gid:05d}_{d}.png", d)))
        pan.append(("kodek-temiz", _png_oku(kok / "kodek_temiz" / f"{gid:05d}_{d}.png", d)))
        satir = []
        for ad, x in pan:
            x3 = x if x.ndim == 3 else cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)
            x3 = x3.copy()
            cv2.putText(x3, ad, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            satir.append(x3)
        ust = np.concatenate(satir[:3], axis=1)
        alt = np.concatenate(satir[3:] + [np.zeros_like(satir[0])] * (3 - len(satir[3:])), axis=1)
        cv2.imwrite(str(cikti / f"pano_{gid:05d}_p50_{d}.png"), np.concatenate([ust, alt], axis=0))
    print(f"[h15] görsel pano: {cikti} ({len(sec)} kare)")


# ================================================================== aşama 1 kapısı
def cmd_dogrula(a):
    """Kuyruk aşama 1 kapı metrikleri (CPU, model yok) → {RUN_DIR}/metrics.json."""
    kapi_yaz(a.boru, a.beklenti, a.run_dir)


def kapi_yaz(boru, beklenti, run_dir):
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    m = kapi_metrik(boru, beklenti)
    atomik_json(run_dir / "metrics.json", m)
    print(json.dumps(m, ensure_ascii=False, indent=1))
    return m


def kapi_metrik(boru, beklenti):
    """FFmpeg sha, önbellek manifest/kayıt sha, oztest bayrakları (kartın (c)'si yapısal + ±4 ayrı), Kol Z seçimi beklentiyle aynı.
    h15_ana = 1 ⇔ v2 kapısı temiz (şef kararı 2026-12-09); kartın ±4 / 0.30 ölçüleri bilgi bayrağı (h15_bayrak_c, h15_bayrak_e)."""
    m = {"egitim_sure_sn": 0.0, "param_sayisi": 0, "cihaz": "cpu", "alt_grup": {}}
    H = []
    try:
        ffmpeg_dogrula()
        m["h15_ffmpeg_sha_ok"] = 1
    except SystemExit as e:
        m["h15_ffmpeg_sha_ok"] = 0
        H.append(str(e))
    kok = _onbellek(boru)
    man = json.loads((kok / "manifest.json").read_text(encoding="utf-8"))
    m["h15_onbellek_ihlal"] = len(man["ihlal"])
    m["h15_kayit_sha_ok"] = int(sha256_dosya(kok / "kodek_kayit.jsonl") == man["kodek_kayit_sha256"])
    m["h15_n_kare"] = man["n_kare"]
    m["h15_tam_val"] = int(man["n_kare"] == 420 and not man.get("duman_n"))
    gy = json.loads((ANALIZ / f"h15_goruntu_{boru}.json").read_text(encoding="utf-8"))
    for k, v in gy["bayrak"]["n"].items():
        m[f"h15_bayrak_{k}"] = v
    m["h15_oztest_gecti"] = gy["gecti"]
    m["h15_oztest_gecti_c_dis4_haric"] = gy["gecti_c_dis4_haric"]
    m["h15_c_deblok_kapali_ihlal"] = gy["c_teshis"]["deblok_kapali_ihlal"]
    m["h15_c_dis4_maks_fark"] = gy["c_teshis"]["dis4_maks_fark"]
    m["h15_ikinci_calisma_ihlal"] = gy["ikinci_calisma"]["ihlal"]
    m["h15_oztest_gecti_v2"] = gy.get("gecti_v2", 0)
    for f in ("S", "U_dokulu", "Z_dokulu"):
        if f in gy["sizinti_payi"]:
            m[f"h15_sizinti_{f}_maks"] = max(v for k, v in gy["sizinti_payi"][f].items() if k != "ort" and v is not None)
    for f in ("U", "Z"):
        if f in gy["sizinti_payi"]:
            m[f"h15_sizinti_{f}_maks"] = max(v for k, v in gy["sizinti_payi"][f].items() if k != "ort" and v is not None)
    m["h15_kol_z_secim"] = {"Z-a": 1, "Z-b": 2, "DÜŞTÜ": 0}[gy["kol_z"]["secim"]]
    m["h15_psnr_y_min"] = min(v["min"] for v in gy["psnr_y"].values())
    zb = json.loads(Path(beklenti).read_text(encoding="utf-8")) if beklenti and Path(beklenti).exists() else {}
    beklenen = zb.get("kol_z", {}).get("secim")
    m["h15_kol_z_beklentiyle_ayni"] = int(beklenen is not None and beklenen == man["kol_z"]["secim"])
    m["h15_kol_z_kendi_agac_ayni"] = int(man["kol_z"].get("kendi_agac", man["kol_z"]["secim"]) == man["kol_z"]["secim"])
    # h15_ana (v2, şef kararı 2026-12-09): yapısal + (c) v2 + (e) v2 + PSNR + Kol Z + tam val. Kart-AYNEN (c) ± 4 ve (e) 0.30
    # bayrakları (h15_bayrak_c, h15_bayrak_e) bilgi olarak yazılmaya devam eder.
    m["h15_ana"] = int(m["h15_ffmpeg_sha_ok"] and m["h15_kayit_sha_ok"] and not m["h15_onbellek_ihlal"]
                       and m["h15_oztest_gecti_v2"] and not m["h15_c_deblok_kapali_ihlal"]
                       and not m["h15_ikinci_calisma_ihlal"] and m["h15_kol_z_beklentiyle_ayni"] and m["h15_tam_val"])
    if H:
        m["h15_not"] = "; ".join(H)
    return m


# ================================================================== araç kaydı (aşama 0)
def cmd_arac(a):
    s = ffmpeg_dogrula(zorunlu=False)
    rc, out, err = _kos(["-hide_banner", "-version"], b"")
    ver = out.decode("utf-8", "replace")
    rc, out2, _ = _kos(["-hide_banner", "-buildconf"], b"")
    bc = out2.decode("utf-8", "replace")
    rc, out3, _ = _kos(["-hide_banner", "-h", "encoder=libx264"], b"")
    pf = [ln.strip() for ln in out3.decode("utf-8", "replace").splitlines() if "pixel formats" in ln.lower()]
    x = np.random.default_rng(0).integers(0, 256, size=(32, 32), dtype=np.uint8)
    bs, _ = kodla(x, "ir")
    kayit = {"zaman": simdi(), "ffmpeg_exe": str(FFMPEG.relative_to(WS)).replace("\\", "/"), "ffmpeg_sha256": s,
             "zip": str(FF_ZIP.relative_to(WS)).replace("\\", "/"),
             "zip_sha256": sha256_dosya(FF_ZIP) if FF_ZIP.exists() else None, "zip_sha256_beklenen": FF_ZIP_SHA,
             "surum": ver.splitlines()[0], "configuration": [ln for ln in ver.splitlines() if ln.startswith("configuration:")][0],
             "enable_gpl": "--enable-gpl" in bc, "enable_version3": "--enable-version3" in bc, "enable_libx264": "--enable-libx264" in bc,
             "libx264_pix_fmt": pf, "x264_cekirdek": x264_cekirdek(bs), "x264_secenek_ornek": x264_secenek(bs),
             "lib_surumleri": [ln for ln in ver.splitlines() if ln.startswith("lib")]}
    atomik_json(WS / "env" / "ffmpeg.json", kayit)
    print(json.dumps(kayit, ensure_ascii=False, indent=1))


# ================================================================== ozet
def _ort(x):
    x = [v for v in x if v is not None]
    return float(np.mean(x)) if x else None


def yakinlik(R, R_GS):
    if R is None or R_GS is None:
        return None
    if R >= (1 + R_GS) / 2:
        return "SIFIR-BENZERİ"
    if R >= R_GS / 2:
        return "GERÇEKÇİ-BENZERİ"
    return "GERÇEKÇİDEN-SERT"


def etiket_h11(R, dbar, seed_d, n):
    """Kart karar kuralı (1): BAĞIMSIZ / ÇEVİRİR / ÇÖKTÜ / ARA (ayrık, kapsayıcı)."""
    if dbar is None:
        return None
    if dbar <= 0 and sum(1 for v in seed_d if v <= 0) >= 2:
        return "ÇEVİRİR"
    if R is None:
        return None
    if R >= 0.6 and dbar >= 2.15 and n >= 3 and all(v > 0 for v in seed_d):
        return "BAĞIMSIZ"
    if R < 0.3:
        return "ÇÖKTÜ"
    return "ARA"


def etiket_kahin(R, dbar, seed_d, n):
    if R is None or dbar is None:
        return None
    if R >= 0.6 and dbar >= 2.15 and n >= 3 and all(v > 0 for v in seed_d):
        return "DOLGUDAN BAĞIMSIZ"
    if R < 0.3:
        return "DOLGUYA BAĞLI"
    return "ARA"


def esik_yakin(ad, deg, esikler, yakin=0.05):
    return [f"{ad} = {deg:.3f} eşiğe ({e}) < {yakin} uzak (yalnız not)" for e in esikler if deg is not None and abs(deg - e) < yakin]


ZORUNLU_MODELLER = ("dual", "h01", "rgb", "ir", "kolA", "kolB")
DOLGU_GORMEMIS = ("dual", "rgb", "ir", "kolB", "cft")


def cmd_ozet(a):
    import h11_padding as H11
    kok = Path(a.kok).resolve()
    seedler = (0, 1, 2)
    modeller = ZORUNLU_MODELLER + ("cft", "h05")
    V, eksik = {}, []
    for mo in modeller:
        for sd in seedler:
            d = H11.kosum_bul(kok, f"h15_{mo}", sd)
            if d is None:
                if mo in ZORUNLU_MODELLER:
                    eksik.append(f"h15_{mo}_s{sd}")
                continue
            r0 = H11.kosum_bul(kok, f"h11_{mo}_ref", sd)
            r1 = H11.kosum_bul(kok, f"h11_{mo}", sd)
            V[(mo, sd)] = {"m": json.loads((d / "metrics.json").read_text(encoding="utf-8")), "run": d.name,
                           "h11_0": json.loads((r0 / "metrics.json").read_text(encoding="utf-8")) if r0 else None,
                           "h11_ek": json.loads((r1 / "metrics.json").read_text(encoding="utf-8")) if r1 else None,
                           "run_h11_0": r0.name if r0 else None, "run_h11_ek": r1.name if r1 else None}
    satir = {}
    for (mo, sd), v in V.items():
        m, m0, m1 = v["m"], v["h11_0"] or {}, v["h11_ek"] or {}
        r = {"model": mo, "seed": sd, "run": v["run"], "run_h11_0": v["run_h11_0"], "run_h11_ek": v["run_h11_ek"],
             "temiz": m.get("h15_ref_temiz"), "kT": m.get("val_map50__kodek_temiz"), "C": m.get("h15_C"),
             "paket": {"0": m0.get("h11_paket_ort__sifir"), "G": m1.get("h11_paket_ort__gri"), "S": m1.get("h11_paket_ort__satir")},
             "p50": {"0": m0.get("val_map50__paket_kaybi_p50")}}
        for kol, f in (("U", "U"), ("Z", "Z"), ("sifir", "kS"), ("Udb0", "Udb0")):
            r["paket"][f] = m.get(f"h15_paket__{kol}")
            r["p50"][f] = m.get(f"val_map50__kodek_p50_{kol}")
        r["D"] = {f: (None if r["paket"][f] is None or r["paket"]["0"] is None else r["paket"][f] - r["paket"]["0"])
                  for f in ("G", "S", "U", "Z", "kS", "Udb0")}
        r["betim"] = {s: {"fppi": m.get(f"val_fppi__{s}"), "n_tespit": m.get(f"h15_n_tespit__{s}"),
                          "people": m.get(f"val_ap50_people__{s}"), "car": m.get(f"val_ap50_car__{s}"),
                          "rgb_dustu": m.get(f"val_map50__{s}__rgb_dustu"), "ir_dustu": m.get(f"val_map50__{s}__ir_dustu"),
                          "duy_kayip": m.get(f"h15_duy_kayip__{s}"), "duy_saglam": m.get(f"h15_duy_saglam__{s}"),
                          "fp_kayip_serit": m.get(f"h15_fp_kayip_serit__{s}")} for s in ZORUNLU_SEN + ABL_SEN if f"val_map50__{s}" in m}
        r["esleme_ihlal"] = m.get("h15_esleme_ihlal", 0)
        satir[f"{mo}_s{sd}"] = r
    # ---- model ortalamaları (D, C)
    mod_ort = {}
    for mo in modeller:
        rs = [satir[f"{mo}_s{sd}"] for sd in seedler if f"{mo}_s{sd}" in satir]
        if rs:
            mod_ort[mo] = {"n": len(rs), "C": _ort([x["C"] for x in rs]),
                           "D": {f: _ort([x["D"][f] for x in rs]) for f in ("G", "S", "U", "Z", "kS", "Udb0")}}

    # ---- çiftler
    def cift(A, Bm, ad):
        sds = [sd for sd in seedler if f"{A}_s{sd}" in satir and f"{Bm}_s{sd}" in satir]
        if not sds:
            return None
        ps = {}
        for sd in sds:
            ra, rb = satir[f"{A}_s{sd}"], satir[f"{Bm}_s{sd}"]
            ps[sd] = {f: (None if ra["paket"][f] is None or rb["paket"][f] is None else ra["paket"][f] - rb["paket"][f])
                      for f in ("0", "G", "S", "U", "Z", "kS", "Udb0")}
        n = len(sds)
        dbar = {f: _ort([ps[s][f] for s in sds]) if all(ps[s][f] is not None for s in sds) else None
                for f in ("0", "G", "S", "U", "Z", "kS", "Udb0")}
        d0 = dbar["0"]
        payda = d0 is not None and d0 > 1.0

        def R(f):
            return dbar[f] / d0 if payda and dbar[f] is not None else None
        Rs = {f: R(f) for f in ("G", "S", "U", "Z", "kS", "Udb0")}
        R_ic = (dbar["U"] / dbar["kS"]) if dbar["U"] is not None and dbar["kS"] not in (None, 0) else None
        R_GS = _ort([Rs["G"], Rs["S"]]) if Rs["G"] is not None and Rs["S"] is not None else None
        o = {"A": A, "B": Bm, "ad": ad, "seedler": sds, "n": n, "seed_basi": ps, "delta_ort": dbar, "R": Rs, "R_ic": R_ic,
             "R_GS": R_GS, "esikler_yakinlik": ({"SIFIR-BENZERİ_alt": (1 + R_GS) / 2, "GERÇEKÇİ-BENZERİ_alt": R_GS / 2} if R_GS else None)}
        if not payda:
            o["etiket"] = {f: f"R HESAPLANMAZ (Δ̄_0 = {d0} ≤ 1.0; betimleyici)" for f in ("U", "Z")}
            return o
        et, yk, not_ = {}, {}, []
        for f in ("U", "Z"):
            if dbar[f] is None:
                continue
            et[f] = etiket_h11(Rs[f], dbar[f], [ps[s][f] for s in sds], n)
            yk[f] = yakinlik(Rs[f], R_GS)
            not_ += esik_yakin(f"R_{f}", Rs[f], (0.6, 0.3) + ((((1 + R_GS) / 2), R_GS / 2) if R_GS else ()))
            not_ += esik_yakin(f"Δ̄_{f}", dbar[f], (2.15, 0.0))
        yk["iç"] = yakinlik(R_ic, R_GS)
        alt = []
        if dbar["kS"] is not None and (abs(dbar["kS"] - d0) > 1.0 or (yk.get("U") and yk.get("iç") and yk["U"] != yk["iç"])):
            alt.append("SIKIŞTIRMA KARIŞIKLIĞI")
        if yk.get("Z") and yk.get("U") and yk["Z"] != yk["U"]:
            alt.append("ZAMANSAL FARKLI")
        o.update({"etiket": et, "yakinlik": yk, "alt_not": alt, "esik_yakin_not": not_})
        return o

    ciftler = {}
    for A, Bm, ad in (("h01", "dual", "H01|dual (birincil)"), ("kolA", "kolB", "KolA|KolB (ikincil)"),
                      ("h05", "h01", "H05|H01 (isteğe bağlı, n=1 tanısal)")):
        c = cift(A, Bm, ad)
        if c:
            ciftler[ad] = c
    # ---- kâhin
    kahin = kahin_ozet(kok, satir, seedler)
    # ---- alt not: SIFIR EN SERT GENELLEŞTİ
    zr = [r for r in satir.values() if r["model"] in ZORUNLU_MODELLER and r["D"]["U"] is not None]
    n_poz = sum(1 for r in zr if r["D"]["U"] > 0)
    sifir_sert = {"n": len(zr), "D_U_pozitif": n_poz, "pay": n_poz / len(zr) if zr else None,
                  "alt_not": bool(zr and n_poz / len(zr) >= 0.8 and len(zr) == 18)}
    # ---- GF
    gf = gf_ozet(kok, V, satir, seedler) if not a.gf_yok else {}
    # ---- görüntü düzeyi + Spearman ρ(basamak, D(dual))
    gy = {}
    for boru in ("yolo", "cft"):
        p = ANALIZ / f"h15_goruntu_{boru}.json"
        if p.exists():
            gy[boru] = json.loads(p.read_text(encoding="utf-8"))
    rho = None
    if "yolo" in gy and "dual" in mod_ort:
        bas = gy["yolo"]["basamak"]
        fs = [f for f in ("0", "G", "S", "U", "Z") if f in bas and (f == "0" or mod_ort["dual"]["D"].get(f) is not None)]
        xs = [bas[f]["ort"] for f in fs]
        ys = [0.0 if f == "0" else mod_ort["dual"]["D"][f] for f in fs]
        if len(fs) >= 3:
            rho = {"dolgular": fs, "basamak": xs, "D_dual": ys, "spearman": spearman(xs, ys)}
    # ---- tavanlar
    bay = {}
    a_ = {}
    for mo in ("h01", "dual"):
        d = H11.kosum_bul(kok, f"h15_{mo}_sifirref", 0)
        if d is None:
            a_[f"{mo}_s0"] = "koşum yok"
            continue
        mm = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        fk = mm.get("h15_a_fark_maks")
        if fk is None or fk > 0.01:
            a_[f"{mo}_s0"] = {"fark_maks": fk, "run": d.name}
    bay["a"] = a_
    bb, bc, be = [], [], []
    for boru, g in gy.items():
        if g["bayrak"]["n"]["b"]:
            bb.append(boru)
        # (c)/(e) v2 ölçütü (şef kararı 2026-12-09, model değerlendirmesi görülmeden); kart-AYNEN ± 4 / 0.30 bilgi olarak raporlanır
        n_ = g["bayrak"]["n"]
        if (n_["c_yapisal"] or n_.get("c_dis16", 1) or g["c_teshis"]["deblok_kapali_ihlal"] or g["ikinci_calisma"]["ihlal"]):
            bc.append(boru)
        if n_.get("e_v2", 1):
            be.append({boru: g["bayrak"].get("e_v2", "v2 ölçütü yok (eski öz-test)")})
        bay.setdefault("bilgi_kart_aynen", {})[boru] = {"c_dis4": n_["c_dis4"], "e": g["bayrak"]["e"]}
    bc += [k for k, r in satir.items() if r["esleme_ihlal"]]
    bay["b"], bay["c"], bay["e"] = bb, bc, be
    bay["d"] = {mo: o["C"] for mo, o in mod_ort.items() if o["C"] is not None and (o["C"] < -3.0 or o["C"] > 1.0)}
    for boru, g in gy.items():
        if g["bayrak"]["d_psnr"]:
            bay["d"][f"psnr_{boru}"] = g["psnr_y"]
    f_ = {}
    for k, r in satir.items():
        if not r["temiz"]:
            continue
        for f in ("U", "Z", "kS", "Udb0"):
            p50 = r["p50"].get(f)
            if p50 is not None and (p50 / r["temiz"] > 0.95 or p50 > r["temiz"] - 1.0):
                f_[f"{k}/{f}"] = {"p50": p50, "temiz": r["temiz"]}
    if kahin.get("p50_maks_K0") is not None and kahin["p50_maks_K0"] > 31.0:
        f_["kahin_K0_p50"] = kahin["p50_maks_K0"]
    bay["f"] = f_
    g_ = {}
    for mo in DOLGU_GORMEMIS:
        o = mod_ort.get(mo)
        if o and o["D"]["U"] is not None and o["D"]["S"] is not None and o["D"]["U"] > o["D"]["S"] + 3.0:
            g_[f"{mo}_D_U"] = {"D_U": o["D"]["U"], "D_S": o["D"]["S"]}
    for ad, c in ciftler.items():
        RU, dU, d0 = c["R"].get("U"), c["delta_ort"].get("U"), c["delta_ort"].get("0")
        if RU is not None and RU > 1.3:
            g_[f"{ad}_R_U"] = RU
        if dU is not None and d0 is not None and dU > d0 + 2.0:
            g_[f"{ad}_delta_U"] = {"U": dU, "0": d0}
    for kol in ("K0", "Kp"):
        k = kahin.get(kol) or {}
        if k.get("delta_U") is not None and k.get("delta_0") is not None and k["delta_U"] > k["delta_0"] + 2.0:
            g_[f"kahin_{kol}"] = {"U": k["delta_U"], "0": k["delta_0"]}
    bay["g"] = g_
    kirmizi = [x for x, v in bay.items() if v and x != "bilgi_kart_aynen"]
    if kirmizi:
        for c in list(ciftler.values()) + [kahin.get("K0") or {}, kahin.get("Kp") or {}]:
            if "etiket" in c:
                c["etiket_kart"] = c["etiket"]
                c["etiket"] = "KIRMIZI BAYRAK — etiket yok, İNCELE: tavan " + ",".join(kirmizi)
    boot = {}
    cb = ciftler.get("H01|dual (birincil)")
    if a.bootstrap and cb and cb["n"] == 3:
        boot = blok_bootstrap(kok, satir, kahin, a.bootstrap, a.rng, cb)
    cikti = {"kart": KART, "zaman": simdi(), "eksik": eksik, "modeller": satir, "model_ortalama": mod_ort, "ciftler": ciftler,
             "kahin": kahin, "sifir_en_sert": sifir_sert, "gf": gf, "goruntu": {b: {k: g.get(k) for k in (
                 "psnr_y", "gercek_oranlar", "gizleme_sayilari", "basamak", "mae_ozgun", "duz_blok_payi", "sizinti_payi", "kol_z",
                 "kare_bit")} for b, g in gy.items()}, "spearman_basamak_D_dual": rho,
             "tavan_bayraklari": bay, "kirmizi_bayrak": kirmizi, "blok_bootstrap_karar_disi": boot,
             "not": "Etiketler betikle (kart 'Karar kuralı', eşikler AYNEN); yorum deney-tahlilci'nin. Kart bantları kural değildir."}
    atomik_json(Path(a.cikti), cikti)
    kisa = {ad: {"etiket": c.get("etiket"), "yakinlik": c.get("yakinlik"), "delta_ort": c["delta_ort"], "R": c["R"], "R_ic": c["R_ic"],
                 "n": c["n"], "alt_not": c.get("alt_not")} for ad, c in ciftler.items()}
    print(json.dumps({"ciftler": kisa, "kahin": {k: (v.get("etiket") if isinstance(v, dict) else v) for k, v in kahin.items()},
                      "tavan": {k: bool(v) for k, v in bay.items()}, "eksik": eksik}, ensure_ascii=False, indent=1))
    print(f"yazıldı: {a.cikti}")


def spearman(x, y):
    import numpy as np
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def kahin_ozet(kok, satir, seedler):
    """R_KM^U = Δ̄_K0(U) / Δ̄_K0(0); Δ_K0(f) = paket_f(H01 + K0) − paket_f(H01 noop). Kodek tarafında noop = kancasız H01 (H13 birim
    testinde bit-eşit); sıfır tarafı H13 yerel koşumlarından (h13_h01_{K0,noop}). Yakınlık eşikleri H13'ün R_G / R_S'sinden."""
    import h11_padding as H11
    out = {}
    h13 = {}
    for kol in ("noop", "K0", "Kp"):
        for sd in seedler:
            d = H11.kosum_bul(kok, f"h13_h01_{kol}", sd)
            if d:
                h13[(kol, sd)] = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    p50s = []
    for kol in ("K0", "Kp"):
        ps = {}
        for sd in seedler:
            d = H11.kosum_bul(kok, f"h15_kahin_{kol}", sd)
            r = satir.get(f"h01_s{sd}")
            if d is None or r is None or (kol, sd) not in h13 or ("noop", sd) not in h13:
                continue
            mk = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            e = {}
            for f, k in (("U", "U"), ("Z", "Z"), ("kS", "sifir")):
                a_ = mk.get(f"h15_paket__{k}")
                e[f] = None if a_ is None or r["paket"].get(f) is None else a_ - r["paket"][f]
            for f, k in (("0", "sifir"), ("G", "gri"), ("S", "satir")):
                a_, b_ = h13[(kol, sd)].get(f"h13_paket__{k}"), h13[("noop", sd)].get(f"h13_paket__{k}")
                e[f] = None if a_ is None or b_ is None else a_ - b_
            ps[sd] = e
            if kol == "K0" and sd == 0:
                p50s += [mk[k] for k in mk if k.startswith("val_map50__kodek_p50") and k.count("__") == 1]
        if not ps:
            continue
        sds = sorted(ps)
        n = len(sds)
        dbar = {f: _ort([ps[s][f] for s in sds]) for f in ("0", "G", "S", "U", "Z", "kS")}
        d0 = dbar["0"]
        payda = d0 is not None and d0 > 1.0
        R = {f: (dbar[f] / d0 if payda and dbar[f] is not None else None) for f in ("G", "S", "U", "Z", "kS")}
        R_GS = _ort([R["G"], R["S"]]) if R["G"] is not None and R["S"] is not None else None
        o = {"seedler": sds, "n": n, "seed_basi": ps, "delta_ort": dbar, "delta_U": dbar["U"], "delta_0": d0, "R": R, "R_GS": R_GS}
        if payda:
            o["etiket"] = {f: etiket_kahin(R[f], dbar[f], [ps[s][f] for s in sds], n) for f in ("U", "Z") if dbar[f] is not None}
            o["yakinlik"] = {f: yakinlik(R[f], R_GS) for f in ("U", "Z") if dbar[f] is not None}
        out[kol] = o
    out["p50_maks_K0"] = max(p50s) if p50s else None
    return out


GF_KOL = {"U": "U", "Z": "Z", "kS": "sifir"}


def gf_ozet(kok, V, satir, seedler):
    import gec_fuzyon as GF
    import hata_kirilim as hk
    coco_gt = hk.coco_yukle(kok / "data/m3fd/sahne/val/coco.json")
    out = {}
    for sd in seedler:
        if ("rgb", sd) not in V or ("ir", sd) not in V:
            continue
        g = {"seed": sd, "nms": {}, "wbf": {}}
        for f, src in (("0", "h11_0"), ("U", "h15"), ("Z", "h15"), ("kS", "h15"), ("T", "h15")):
            for q in ("p30", "p50"):
                if src == "h11_0":
                    s, rr, ri = ANA[q], V[("rgb", sd)]["run_h11_0"], V[("ir", sd)]["run_h11_0"]
                else:
                    if f == "T" and q == "p50":
                        continue
                    s = "kodek_temiz" if f == "T" else f"kodek_{q}_{GF_KOL[f]}"
                    rr, ri = V[("rgb", sd)]["run"], V[("ir", sd)]["run"]
                if rr is None or ri is None:
                    continue
                yr = kok / "runs" / rr / "degerlendirme" / f"preds_{s}.json.gz"
                yi = kok / "runs" / ri / "degerlendirme" / f"preds_{s}.json.gz"
                if not (yr.exists() and yi.exists()):
                    continue
                dr, di = hk.preds_oku(yr), hk.preds_oku(yi)
                g["nms"][s] = hk.Eslesme(coco_gt, GF.gf_nms(dr, di)).ap()[0]
                g["wbf"][s] = hk.Eslesme(coco_gt, GF.gf_wbf(dr, di)).ap()[0]
        for tur in ("nms", "wbf"):
            pk = {}
            for f, (s30, s50) in (("0", (ANA["p30"], ANA["p50"])), ("U", ("kodek_p30_U", "kodek_p50_U")),
                                  ("Z", ("kodek_p30_Z", "kodek_p50_Z")), ("kS", ("kodek_p30_sifir", "kodek_p50_sifir"))):
                if s30 in g[tur] and s50 in g[tur]:
                    pk[f] = (g[tur][s30] + g[tur][s50]) / 2
            g[f"{tur}_paket"] = pk
            g[f"{tur}_D"] = {f: pk[f] - pk["0"] for f in pk if f != "0" and "0" in pk}
        r = satir.get(f"h01_s{sd}")
        if r:
            g["delta_h01_eksi_gf_nms"] = {f: (r["paket"][f] - g["nms_paket"][f]) if r["paket"].get(f) is not None else None
                                          for f in g["nms_paket"]}
        out[sd] = g
    return out


def blok_bootstrap(kok, satir, kahin, n_boot, rng_seed, c):
    """Karar dışı: 10 sahne bloğu; aynı blok örneği üç seed'e uygulanır; seed-ortalama Δ'lardan R_U, R_Z, R_KM^U; sınıf olasılıkları."""
    import hata_kirilim as hk
    from tur_tahlil import BlokAP
    import h11_padding as H11
    coco_gt = hk.coco_yukle(kok / "data/m3fd/sahne/val/coco.json")
    img_ids = sorted(coco_gt.getImgIds())
    bm = json.loads(BLOK_META.read_text(encoding="utf-8"))["sahne"]["val_bloklari_ilk_son_n"]
    bloklar = [[i for i in img_ids if int(ilk) <= i <= int(son)] for (ilk, son, n) in bm]
    BA = {}
    sen = {"0": (ANA["p30"], ANA["p50"]), "U": ("kodek_p30_U", "kodek_p50_U"), "Z": ("kodek_p30_Z", "kodek_p50_Z"),
           "kS": ("kodek_p30_sifir", "kodek_p50_sifir")}
    for sd in c["seedler"]:
        for mo in (c["A"], c["B"]):
            r = satir[f"{mo}_s{sd}"]
            for f, ss in sen.items():
                run = r["run_h11_0"] if f == "0" else r["run"]
                for s in ss:
                    p = kok / "runs" / run / "degerlendirme" / f"preds_{s}.json.gz"
                    if p.exists():
                        BA[(mo, sd, s)] = BlokAP(hk.Eslesme(coco_gt, hk.preds_oku(p)), bloklar)
        for kol in ("K0",):
            d = H11.kosum_bul(kok, f"h15_kahin_{kol}", sd)
            dk = H11.kosum_bul(kok, f"h13_h01_{kol}", sd)
            dn = H11.kosum_bul(kok, "h13_h01_noop", sd)
            for run, tag, ss in ((d, "kU", sen["U"]), (dk, "k0", sen["0"]), (dn, "n0", sen["0"])):
                if run is None:
                    continue
                for s in ss:
                    p = run / "degerlendirme" / f"preds_{s}.json.gz"
                    if p.exists():
                        BA[(tag, sd, s)] = BlokAP(hk.Eslesme(coco_gt, hk.preds_oku(p)), bloklar)
    R_GS = c["R_GS"]
    R_GS_k = (kahin.get("K0") or {}).get("R_GS")

    def olc(bl):
        o = {}
        for f, (s30, s50) in sen.items():
            ds = []
            for sd in c["seedler"]:
                ka, kb = (c["A"], sd, s30), (c["B"], sd, s30)
                if all(k in BA for k in (ka, kb, (c["A"], sd, s50), (c["B"], sd, s50))):
                    pa = (BA[ka].ap(bl) + BA[(c["A"], sd, s50)].ap(bl)) / 2
                    pb = (BA[kb].ap(bl) + BA[(c["B"], sd, s50)].ap(bl)) / 2
                    ds.append(pa - pb)
            o[f"delta_{f}"] = float(np.mean(ds)) if len(ds) == len(c["seedler"]) else float("nan")
        for f in ("U", "Z", "kS"):
            o[f"R_{f}"] = o[f"delta_{f}"] / o["delta_0"] if abs(o["delta_0"]) > 1e-9 else float("nan")
        dk = []
        for sd in c["seedler"]:
            ks = [("kU", sd, sen["U"][0]), ("kU", sd, sen["U"][1]), ("h01", sd, sen["U"][0]), ("h01", sd, sen["U"][1]),
                  ("k0", sd, sen["0"][0]), ("k0", sd, sen["0"][1]), ("n0", sd, sen["0"][0]), ("n0", sd, sen["0"][1])]
            if all(k in BA for k in ks):
                ap = [BA[k].ap(bl) for k in ks]
                dk.append(((ap[0] + ap[1]) / 2 - (ap[2] + ap[3]) / 2, (ap[4] + ap[5]) / 2 - (ap[6] + ap[7]) / 2))
        if len(dk) == len(c["seedler"]):
            du, d0 = float(np.mean([x[0] for x in dk])), float(np.mean([x[1] for x in dk]))
            o["delta_K0_U"], o["delta_K0_0"] = du, d0
            o["R_KM_U"] = du / d0 if abs(d0) > 1e-9 else float("nan")
        return o
    nokta = olc(list(range(10)))
    rng = np.random.default_rng(rng_seed)
    orn = [olc(list(rng.choice(10, size=10, replace=True))) for _ in range(n_boot)]
    out = {"nokta": nokta, "bootstrap": {}}
    for mm in nokta:
        D = np.array([x.get(mm, np.nan) for x in orn], float)
        D = D[np.isfinite(D)]
        if D.size:
            out["bootstrap"][mm] = {"n": int(D.size), "GA95": [float(np.percentile(D, 2.5)), float(np.percentile(D, 97.5))]}
    for f in ("U", "Z"):
        D = np.array([x.get(f"R_{f}", np.nan) for x in orn], float)
        if np.isfinite(D).any():
            out["bootstrap"][f"P(R_{f}>=0.6)"] = float(np.nanmean(D >= 0.6))
            out["bootstrap"][f"P(R_{f}<0.3)"] = float(np.nanmean(D < 0.3))
            if R_GS:
                sinif = [yakinlik(v, R_GS) for v in D if np.isfinite(v)]
                out["bootstrap"][f"yakinlik_R_{f}"] = {k: sinif.count(k) / len(sinif) for k in
                                                       ("SIFIR-BENZERİ", "GERÇEKÇİ-BENZERİ", "GERÇEKÇİDEN-SERT")}
    D = np.array([x.get("R_KM_U", np.nan) for x in orn], float)
    if np.isfinite(D).any() and R_GS_k:
        sinif = [yakinlik(v, R_GS_k) for v in D if np.isfinite(v)]
        out["bootstrap"]["yakinlik_R_KM_U"] = {k: sinif.count(k) / len(sinif) for k in ("SIFIR-BENZERİ", "GERÇEKÇİ-BENZERİ", "GERÇEKÇİDEN-SERT")}
    out["_aciklama"] = (f"karar dışı; 10 sahne bloğu, {n_boot} yeniden örnekleme, rng {rng_seed}; aynı blok örneği üç seed'e; "
                        "preds düzeyi mAP50 (hata_kirilim.Eslesme + tur_tahlil.BlokAP); seed gürültüsünü ölçmez")
    return out


# ================================================================== main
def main():
    _utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="komut", required=True)
    sp.add_parser("arac")
    h = sp.add_parser("hazirla")
    h.add_argument("--boru", required=True, choices=("yolo", "cft"))
    h.add_argument("--paralel", type=int, default=6)
    h.add_argument("--n", type=int, default=0, help="(yalnız duman) kare sayısı hedefi (segment başına ilk kareler)")
    h.add_argument("--cikti", default=None, help="(yalnız duman) önbellek kökü; vars. data/kodek_onbellek/<boru>")
    h.add_argument("--bolum-dir", default=None, help="(yalnız val dışı duman) bölüm klasörü; vars. val")
    h.add_argument("--z-secim", default=None, choices=("Z-a", "Z-b", "DÜŞTÜ"), help="beklentideki Kol Z seçimini uygula (CFT borusu)")
    h.add_argument("--run-dir", default=None, help="kuyruk koşumu: kapı metrics.json")
    h.add_argument("--beklenti", default=str(WS / "queues" / "k4-h15.beklenti.json"))
    o = sp.add_parser("oztest")
    o.add_argument("--boru", required=True, choices=("yolo", "cft"))
    o.add_argument("--paralel", type=int, default=6)
    o.add_argument("--onbellek", default=None)
    o.add_argument("--cikti", default=None)
    o.add_argument("--n-gorsel", type=int, default=6)
    o.add_argument("--run-dir", default=None, help="kuyruk koşumu: kapı metrics.json")
    o.add_argument("--beklenti", default=str(WS / "queues" / "k4-h15.beklenti.json"))
    dg = sp.add_parser("dogrula")
    dg.add_argument("--boru", required=True, choices=("yolo", "cft"))
    dg.add_argument("--beklenti", default=str(WS / "queues" / "k4-h15.beklenti.json"))
    dg.add_argument("--run-dir", required=True)
    d = sp.add_parser("degerlendir")
    d.add_argument("--model", required=True)
    d.add_argument("--senaryolar", required=True)
    d.add_argument("--onbellek", default=None)
    d.add_argument("--bolum-dir", default=str(VAL_DIR))
    d.add_argument("--cihaz", default="cuda:0")
    d.add_argument("--run-dir", required=True)
    k = sp.add_parser("kahin")
    k.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    k.add_argument("--kol", required=True, choices=("K0", "Kp"))
    k.add_argument("--senaryolar", default=None)
    k.add_argument("--onbellek", default=None)
    k.add_argument("--bolum-dir", default=str(VAL_DIR), help="(yalnız duman) alt küme bölüm klasörü")
    k.add_argument("--cihaz", default="cuda:0")
    k.add_argument("--run-dir", required=True)
    z = sp.add_parser("ozet")
    z.add_argument("--kok", default=str(WS))
    z.add_argument("--bootstrap", type=int, default=2000)
    z.add_argument("--rng", type=int, default=0)
    z.add_argument("--gf-yok", action="store_true")
    z.add_argument("--cikti", default=str(ANALIZ / "h15_codec.json"))
    a = ap.parse_args()
    rc = {"arac": cmd_arac, "hazirla": cmd_hazirla, "oztest": cmd_oztest, "dogrula": cmd_dogrula, "degerlendir": cmd_degerlendir,
          "kahin": cmd_kahin, "ozet": cmd_ozet}[a.komut](a)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
