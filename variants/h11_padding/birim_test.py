# -*- coding: utf-8 -*-
"""H11 birim testleri (model değerlendirmesi YOK; val sonucu görülmez).

T1 bozulma.py --oztest (ana senaryoların mevcut testleri + ek senaryolar) rc 0.
T2 Eşleme denetleyicisi (tavan (c)) yanlış dolguları YAKALIYOR mu: gri 127, satır kaynağı alttan, bir şerit atlanmış,
   şerit dışı piksel değişmiş, yanlış modalite → hepsinde ihlal; doğru sürümde ihlal yok.
T3 Bayt-aynılık betiği (tavan (b)) bozuk kopyaları YAKALIYOR mu (3 val görüntüsü, YOLO ölçeği; yalnız bozulma girdileri,
   model yok): sıfır dolgu 1, SURUM değişmiş, PARAM değişmiş → rc 3; gerçek sürüm → rc 0.
T4 rakip_degerlendir.py geriye uyum: eski (yedek, eski bozulma ile) ve yeni (yeni bozulma ile) değerlendirici, AYNI sahte
   uyarlayıcıyla (CPU, girdiye bağlı deterministik tespitler), data/m3fd_duman/train'den 4 görüntü, `--senaryolar hepsi`:
   eval_ozet.json (süre alanları hariç) ve 9 preds dosyası bayt-aynı. Yeni sürümde `--ek-senaryolar hepsi` → 13 senaryo,
   `bozulma_ek_surum` var; ek ad `--senaryolar` içinde kabul; bilinmeyen ek ad reddedilir; bayraksız koşuda alan YOK.
T5 h11_padding yardımcıları: kayip_seritleri = h02 kayip_seritler (ana senaryolar, 300 id); eslesme_bayrak TP/FP sayısı =
   rakip_degerlendir.fp_say (500 rastgele durum).
T6 Model kaydı: her koşum klasörü, eval_ozet.json ve p30/p50'li metrics.json yerelde; dalga 1–2 ağırlıkları var ve sha256
   agirliklar.json ile aynı.
Kullanım: env/.venv/Scripts/python.exe variants/h11_padding/birim_test.py [--run-dir {RUN_DIR}]
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(BURADA)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
PY = sys.executable
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}
DUMAN = WS / "data" / "m3fd_duman" / "train"


def yukle(ad, yol):
    spec = importlib.util.spec_from_file_location(ad, str(yol))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def T1():
    r = subprocess.run([PY, str(WS / "scripts" / "bozulma.py"), "--oztest"], capture_output=True, text=True, encoding="utf-8", env=ENV)
    return r.returncode == 0, r.stdout.strip().splitlines()[-2:]


def T2():
    import bozulma as BZ
    rr = np.random.default_rng(9)
    rgb = rr.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    ir = rr.integers(0, 256, (480, 640), dtype=np.uint8)
    ok_dogru = all(not BZ.ek_esleme_denetle(rgb, ir, s, i) for s in BZ.EK_SENARYOLAR for i in range(30))
    orij = BZ._serit_dolgu
    sonuc = {"dogru_surumde_ihlal_yok": ok_dogru}

    def gri127(y, kayip, Y, dolgu):
        y = orij(y, kayip, Y, dolgu)
        if dolgu == "gri":
            for s in kayip:
                y[s * Y:(s + 1) * Y] = 127
        return y

    def satir_alttan(y, kayip, Y, dolgu):
        if dolgu != "satir":
            return orij(y, kayip, Y, dolgu)
        h = y.shape[0]
        ks = set(int(s) for s in kayip)
        for s in sorted(kayip, reverse=True):
            r0, r1 = s * Y, min(h, (s + 1) * Y)
            y[r0:r1] = y[r1] if r1 < h else y[r0 - 1]
        return y

    def serit_atla(y, kayip, Y, dolgu):
        return orij(y, kayip[1:], Y, dolgu)

    def disari_tasma(y, kayip, Y, dolgu):
        y = orij(y, kayip, Y, dolgu)
        ks = set(int(s) for s in kayip)
        r = next(r for r in range(y.shape[0]) if r // Y not in ks)   # ilk sağlam satır
        y[r] = y[r] ^ 1
        return y

    for ad, f in (("gri127", gri127), ("satir_alttan", satir_alttan), ("serit_atla", serit_atla), ("disari_tasma", disari_tasma)):
        BZ._serit_dolgu = f
        try:
            hedef = [s for s in BZ.EK_SENARYOLAR if (ad != "gri127" or "gri" in s) and (ad != "satir_alttan" or "satir" in s)]
            yakalanan = sum(1 for s in hedef for i in range(30) if BZ.ek_esleme_denetle(rgb, ir, s, i))
            sonuc[f"yakalandi_{ad}"] = yakalanan == len(hedef) * 30
        finally:
            BZ._serit_dolgu = orij
    # yanlış modalite: ek senaryo öbür modaliteyi bozarsa
    orij_ek = BZ._boz_ek

    def ters_modalite(rgb_, ir_, senaryo, gid, seed=0):
        r2, i2, b = orij_ek(rgb_, ir_, senaryo, gid, seed)
        b = dict(b); b["dusen_modalite"] = "ir" if b["dusen_modalite"] == "rgb" else "rgb"
        return r2, i2, b
    BZ._boz_ek = ters_modalite
    try:
        sonuc["yakalandi_ters_modalite"] = all(BZ.ek_esleme_denetle(rgb, ir, s, i) for s in BZ.EK_SENARYOLAR for i in range(10))
    finally:
        BZ._boz_ek = orij_ek
    return all(sonuc.values()), sonuc


def T3(tmp):
    kaynak = (WS / "scripts" / "bozulma.py").read_text(encoding="utf-8")
    bozuklar = {
        "sifir_dolgu_1": kaynak.replace("        y[s * yukseklik:min(h, (s + 1) * yukseklik)] = 0\n    return y, kayip",
                                        "        y[s * yukseklik:min(h, (s + 1) * yukseklik)] = 1\n    return y, kayip"),
        "surum": kaynak.replace('SURUM = "bozulma-v1 (2026-11-23)"', 'SURUM = "bozulma-v1b"'),
        "param": kaynak.replace('"gurultu": {"sigma": 0.18}', '"gurultu": {"sigma": 0.181}'),
    }
    sonuc = {}
    for ad, metin in bozuklar.items():
        assert metin != kaynak, f"bozuk kopya üretilemedi: {ad}"
        y = Path(tmp) / f"bozulma_{ad}.py"
        y.write_text(metin, encoding="utf-8")
        r = subprocess.run([PY, str(WS / "scripts" / "analysis" / "h11_bayt_ayni.py"), "--n", "3", "--olcek", "yolo", "--yeni", str(y)],
                           capture_output=True, text=True, encoding="utf-8", env=ENV)
        sonuc[f"bozuk_{ad}_rc"] = r.returncode
    r = subprocess.run([PY, str(WS / "scripts" / "analysis" / "h11_bayt_ayni.py"), "--n", "3", "--olcek", "yolo"],
                       capture_output=True, text=True, encoding="utf-8", env=ENV)
    sonuc["gercek_rc"] = r.returncode
    ok = all(v == 3 for k, v in sonuc.items() if k.startswith("bozuk")) and sonuc["gercek_rc"] == 0
    return ok, sonuc


SAHTE_KOSUCU = r'''
import importlib.util, sys, json
from pathlib import Path
rd_yol, bz_yol, *arg = sys.argv[1:]
spec = importlib.util.spec_from_file_location("bozulma", bz_yol); bz = importlib.util.module_from_spec(spec)
sys.modules["bozulma"] = bz; spec.loader.exec_module(bz)
spec = importlib.util.spec_from_file_location("rd_test", rd_yol); RD = importlib.util.module_from_spec(spec); spec.loader.exec_module(RD)
import numpy as np, torch, cv2

class Sahte:
    ad = "yolov8_dual"
    def __init__(self, *a, **k):
        self.torch = torch; self.cihaz = torch.device("cpu"); self.stride = 32; self.param = 123
    def boyutla(self, rgb, ir, imgsz):
        h0, w0 = rgb.shape[:2]; r = imgsz / max(h0, w0)
        boy = (min(int(np.ceil(w0 * r)), imgsz), min(int(np.ceil(h0 * r)), imgsz))
        return cv2.resize(rgb, boy, interpolation=cv2.INTER_LINEAR), cv2.resize(ir, boy, interpolation=cv2.INTER_LINEAR)
    def girdi(self, rgb, ir, sekil):
        x = np.concatenate([rgb.astype(np.float32), ir[..., None].astype(np.float32)], -1)
        return torch.from_numpy(x), None
    def ileri(self, x):
        m = x.mean(dim=(0, 1))                      # kanal ortalamaları → girdiye bağlı deterministik kutular
        sat = x.mean(dim=(1, 2))                    # satır ortalamaları
        y0 = float(torch.argmax(sat)) ; c = float(m[0] / 255.0)
        return torch.tensor([[50.0, max(0.0, y0 - 20), 150.0, y0 + 20, 0.3 + 0.6 * c, 0.0],
                             [200.0, 100.0, 260.0 + float(m[3]) / 4, 200.0, 0.2 + 0.7 * float(m[3] / 255.0), 1.0]])
RD.uyarlayici_kur = lambda *a, **k: Sahte()
sys.argv = ["rd"] + arg
RD.main()
'''


def T4(tmp):
    kos = Path(tmp) / "sahte_kos.py"
    kos.write_text(SAHTE_KOSUCU, encoding="utf-8")
    # 4 görüntülük bölüm (smoke/train'den; eğitim görüntüleri — val'e bakılmaz)
    bol = Path(tmp) / "bolum"
    (bol / "images_rgb").mkdir(parents=True); (bol / "images_ir").mkdir()
    c = json.loads((DUMAN / "coco.json").read_text(encoding="utf-8"))
    ims = sorted(c["images"], key=lambda g: g["id"])[:4]
    ids = {g["id"] for g in ims}
    for g in ims:
        shutil.copy2(DUMAN / "images_rgb" / g["file_name"], bol / "images_rgb" / g["file_name"])
        shutil.copy2(DUMAN / "images_ir" / g["file_name"], bol / "images_ir" / g["file_name"])
    c2 = {k: v for k, v in c.items()}
    c2["images"] = ims
    c2["annotations"] = [x for x in c["annotations"] if x["image_id"] in ids]
    (bol / "coco.json").write_text(json.dumps(c2), encoding="utf-8")
    ortak = ["--rakip", "yolov8_dual", "--repo", str(WS / "baselines" / "yolov11rgbt"), "--agirlik", "yok.pt",
             "--bolum-dir", str(bol), "--imgsz", "640", "--cihaz", "cpu"]
    eski_rd = BURADA / "backup" / "rakip_degerlendir_onceki.py"
    eski_bz = BURADA / "backup" / "bozulma_onceki.py"
    yeni_rd = WS / "scripts" / "rakip_degerlendir.py"
    yeni_bz = WS / "scripts" / "bozulma.py"

    def kos_(rd, bz, cikti, *ek):
        r = subprocess.run([PY, str(kos), str(rd), str(bz)] + ortak + ["--cikti", str(cikti)] + list(ek),
                           capture_output=True, text=True, encoding="utf-8", env=ENV, cwd=tmp)
        return r
    sonuc = {}
    a = kos_(eski_rd, eski_bz, Path(tmp) / "eski", "--senaryolar", "hepsi")
    b = kos_(yeni_rd, yeni_bz, Path(tmp) / "yeni", "--senaryolar", "hepsi")
    sonuc["rc"] = [a.returncode, b.returncode]
    if a.returncode or b.returncode:
        return False, {"rc": sonuc["rc"], "hata": (a.stderr + b.stderr)[-1500:]}

    def oz(d):
        E = json.loads((d / "eval_ozet.json").read_text(encoding="utf-8"))
        for k in ("degerlendirme_sure_sn", "gecikme_ms", "gecikme_ucuca_ms", "gecikme_n", "bolum", "agirlik"):
            E.pop(k, None)
        return E
    Ea, Eb = oz(Path(tmp) / "eski"), oz(Path(tmp) / "yeni")
    sonuc["eval_ozet_ayni"] = Ea == Eb
    sonuc["eval_ozet_anahtar_ayni"] = list(Ea) == list(Eb)
    pa = sorted(p.name for p in (Path(tmp) / "eski").glob("preds_*.json.gz"))
    pb = sorted(p.name for p in (Path(tmp) / "yeni").glob("preds_*.json.gz"))
    sonuc["preds_dosya_sayisi"] = [len(pa), len(pb)]
    import gzip
    sonuc["preds_icerik_ayni"] = pa == pb and len(pa) == 9 and all(
        gzip.open(Path(tmp) / "eski" / n).read() == gzip.open(Path(tmp) / "yeni" / n).read() for n in pa)
    sonuc["tespit_var"] = sum(len(json.loads(gzip.open(Path(tmp) / "yeni" / n).read())["tespitler"]) for n in pb) > 0
    sonuc["bayraksiz_ek_alan_yok"] = "bozulma_ek_surum" not in Eb
    c_ = kos_(yeni_rd, yeni_bz, Path(tmp) / "ek", "--senaryolar", "paket_kaybi_p30,paket_kaybi_p50", "--ek-senaryolar", "hepsi")
    if c_.returncode == 0:
        Ec = json.loads((Path(tmp) / "ek" / "eval_ozet.json").read_text(encoding="utf-8"))
        sonuc["ek_bayrak_senaryolar"] = list(Ec["senaryo"])
        sonuc["ek_bayrak_surum"] = Ec.get("bozulma_ek_surum")
        Pc = json.loads(gzip.open(Path(tmp) / "ek" / "preds_paket_kaybi_p30.json.gz").read())
        Pb = json.loads(gzip.open(Path(tmp) / "yeni" / "preds_paket_kaybi_p30.json.gz").read())
        sonuc["ek_kosuda_sifir_preds_ayni"] = Pc == Pb
        Pg = json.loads(gzip.open(Path(tmp) / "ek" / "preds_paket_kaybi_p30_gri.json.gz").read())
        sonuc["gri_preds_sifirdan_farkli"] = Pg["tespitler"] != Pb["tespitler"]
    else:
        sonuc["ek_bayrak_hata"] = c_.stderr[-800:]
    d_ = kos_(yeni_rd, yeni_bz, Path(tmp) / "ek2", "--senaryolar", "paket_kaybi_p50_satir")
    sonuc["ek_ad_senaryolar_icinde_rc"] = d_.returncode
    e_ = kos_(yeni_rd, yeni_bz, Path(tmp) / "ek3", "--senaryolar", "temiz", "--ek-senaryolar", "paket_kaybi_p40_gri")
    sonuc["bilinmeyen_ek_ad_reddedildi"] = e_.returncode != 0
    f_ = kos_(eski_rd, eski_bz, Path(tmp) / "ek4", "--senaryolar", "paket_kaybi_p30_gri")
    sonuc["eski_surum_ek_adi_reddeder"] = f_.returncode != 0
    import bozulma as BZ
    ok = (sonuc["eval_ozet_ayni"] and sonuc["eval_ozet_anahtar_ayni"] and sonuc["preds_icerik_ayni"] and sonuc["tespit_var"]
          and sonuc["bayraksiz_ek_alan_yok"] and sonuc.get("ek_bayrak_senaryolar") == ["paket_kaybi_p30", "paket_kaybi_p50"] + list(BZ.EK_SENARYOLAR)
          and sonuc.get("ek_bayrak_surum") == BZ.EK_SURUM and sonuc.get("ek_kosuda_sifir_preds_ayni") and sonuc.get("gri_preds_sifirdan_farkli")
          and sonuc["ek_ad_senaryolar_icinde_rc"] == 0 and sonuc["bilinmeyen_ek_ad_reddedildi"] and sonuc["eski_surum_ek_adi_reddeder"])
    return bool(ok), sonuc


def T5():
    import bozulma as BZ
    import rakip_degerlendir as RD
    from h11_padding import eslesme_bayrak, kayip_seritleri
    from variants.h02_spatial_gate.degerlendir import kayip_seritler
    uyum = 0
    for s in ("paket_kaybi_p30", "paket_kaybi_p50"):
        for i in range(300):
            for h in (480, 512, 470):
                a_ = kayip_seritleri(h, s, i)
                b_ = kayip_seritler(h, s, i)
                e_ = kayip_seritleri(h, s + "_gri", i)
                uyum += int(a_[1] == b_[0] and a_[2] == b_[1] and a_[0] == s and e_[1:] == a_[1:])
    rr = np.random.default_rng(4)
    esit = 0
    for _ in range(500):
        n, m = int(rr.integers(0, 15)), int(rr.integers(0, 10))
        xy = rr.uniform(0, 600, (n, 2)); wh = rr.uniform(5, 80, (n, 2))
        det = np.column_stack([xy, xy + wh, rr.uniform(0, 1, n), rr.integers(0, 3, n)]) if n else np.zeros((0, 6))
        g = rr.uniform(0, 600, (m, 2)); gw = rr.uniform(5, 80, (m, 2))
        gt = np.column_stack([rr.integers(0, 3, m), g, g + gw]) if m else np.zeros((0, 5))
        if n and m and rr.uniform() < 0.5:   # bazı tespitleri GT'ye yaklaştır
            k = min(n, m); det[:k, :4] = gt[:k, 1:] + rr.normal(0, 3, (k, 4)); det[:k, 5] = gt[:k, 0]
        tp, fp, ng = RD.fp_say(det, gt)
        ok_, d_sec, d_tp = eslesme_bayrak(det, gt)
        esit += int(tp == int(d_tp.sum()) == int(ok_.sum()) and fp == int((~d_tp).sum()) and ng == len(gt))
    return uyum == 2 * 300 * 3 and esit == 500, {"kayip_uyum": f"{uyum}/{2 * 300 * 3}", "eslesme_esit": f"{esit}/500"}


def T6():
    from modeller import MODELLER
    kayit = json.loads((BURADA / "agirliklar.json").read_text(encoding="utf-8"))
    eksik, sha_fark = [], []
    for k, M in MODELLER.items():
        d = WS / "runs" / M["run"]
        mm = d / "metrics.json"
        if not (d / "degerlendirme" / "eval_ozet.json").exists() or not mm.exists():
            eksik.append(k); continue
        m = json.loads(mm.read_text(encoding="utf-8"))
        if not all(f"val_map50__{s}" in m for s in ("paket_kaybi_p30", "paket_kaybi_p50")) or "val_map50" not in m:
            eksik.append(k + " (metrics alanı)")
        if M["dalga"] in (1, 2):
            if M["run"] not in kayit:
                eksik.append(k + " (ağırlık kaydı)"); continue
            p = WS / kayit[M["run"]]["dosya"]
            if not p.exists():
                eksik.append(k + " (ağırlık)"); continue
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            if h != kayit[M["run"]]["sha256"]:
                sha_fark.append(k)
    return not eksik and not sha_fark, {"eksik": eksik, "sha_fark": sha_fark, "model": len(MODELLER)}


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", default=None)
    a = ap.parse_args()
    t0 = time.time()
    S = {}
    with tempfile.TemporaryDirectory(prefix="h11_birim_") as tmp:
        for ad, f in (("T1_oztest", T1), ("T2_esleme_yakalar", T2), ("T3_bayt_yakalar", lambda: T3(tmp)),
                      ("T4_degerlendirici_geriye_uyum", lambda: T4(tmp)), ("T5_yardimcilar", T5), ("T6_model_kaydi", T6)):
            t = time.time()
            ok, ay = f()
            S[ad] = {"gecti": bool(ok), "ayrinti": ay, "sure_sn": round(time.time() - t, 1)}
            print(f"[h11-birim] {ad}: {'GEÇTİ' if ok else 'BAŞARISIZ'} · {json.dumps(ay, ensure_ascii=False)[:600]}", flush=True)
    gecti = all(v["gecti"] for v in S.values())
    S["gecti"] = gecti
    S["sure_sn"] = round(time.time() - t0, 1)
    S["bozulma_sha256"] = hashlib.sha256((WS / "scripts" / "bozulma.py").read_bytes()).hexdigest()
    S["rakip_degerlendir_sha256"] = hashlib.sha256((WS / "scripts" / "rakip_degerlendir.py").read_bytes()).hexdigest()
    if a.run_dir:
        rd = Path(a.run_dir)
        (rd / "birim_test.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
        m = {"h11_ana": float(sum(not v["gecti"] for k, v in S.items() if isinstance(v, dict))),
             "h11_birim_gecti": int(gecti), "egitim_sure_sn": 0.0, "param_sayisi": 0, "cihaz": "cpu", "alt_grup": {}}
        (rd / "metrics.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    print(f"[h11-birim] {'HEPSİ GEÇTİ' if gecti else 'BAŞARISIZ → DUR'} · {S['sure_sn']} s")
    return 0 if gecti else 3


if __name__ == "__main__":
    sys.exit(main())
