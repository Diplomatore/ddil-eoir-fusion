# -*- coding: utf-8 -*-
"""H11 tavan (b) + (c) — bozulma.py yamasının BAYT-AYNILIK ve EŞLEME testi + kural-tanınabilirlik sayımı (karar dışı).

(b) Yamadan önceki `bozulma.py` (variants/h11_padding/backup/bozulma_onceki.py; sha256 1ea6258a…, Colab paketlerindeki
    sürümle aynı) ile yeni `scripts/bozulma.py`: 420 val görüntüsü (sahne/val coco.json, id sıralı), MODEL GİRDİ ÖLÇEĞİNDE
    (YOLO çatalı: ceil + INTER_LINEAR; CFT: int + INTER_AREA; rakip_degerlendir.py uyarlayıcılarıyla aynı), 9 ana senaryo,
    bozulma_seed 0: her (görüntü, senaryo, ölçek) için rgb', ir' baytları ve bilgi sözlüğü karşılaştırılır; senaryo başına
    toplu sha256 (eski = yeni) yazılır. Ayrıca SENARYOLAR / BOZULMALAR / SENARYO_KODU / DDIL_ALT / FOTO_ALT / PARAM / SURUM
    eşitliği, ozet_metrikleri çıktı eşitliği ve `--oztest` (yeni sürüm) dönüş kodu.
(c) Her val görüntüsünde (iki ölçek) 4 ek senaryo için `bozulma.ek_esleme_denetle`: düşen modalite ve kayıp şerit dizisi ana
    senaryoyla ve bağımsız RNG yeniden üretimiyle aynı, şerit dışı pikseller bayt-aynı, G'de kayıp piksel = 128, S'de kayıp
    satır = kaynak satırı.
Kural-tanınabilirlik (karar dışı; kart 'Yan etkiler'): temiz val'de (YOLO model ölçeği) 16-satır ızgarasında modalite başına
    (i) tamamen sabit şerit (herhangi değer; 0 ise ayrıca), (ii) 16 satırı özdeş şerit sayısı. Karşılaştırma için ek
    senaryoların kayıp şeritlerinde aynı sayımlar.

Kullanım:  env/.venv/Scripts/python.exe scripts/analysis/h11_bayt_ayni.py [--n 420] [--olcek yolo,cft] [--run-dir {RUN_DIR}]
Çıktı: {RUN_DIR}/h11_bayt_ayni.json + metrics.json (h11_ana = toplam uyuşmazlık; 0 beklenir) · rc 0 geçti / 3 başarısız.
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import cv2

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts"))
ONCEKI = WS / "variants" / "h11_padding" / "backup" / "bozulma_onceki.py"
ONCEKI_SHA = "1ea6258a3d8e671294680e58f3b9ab608e7749ef07040ef3921b8441fefb4fee"
VAL = WS / "data" / "m3fd" / "sahne" / "val"
SABITLER = ("SENARYOLAR", "BOZULMALAR", "SENARYO_KODU", "DDIL_ALT", "FOTO_ALT", "PARAM", "SURUM")
AYNI_KALAN_FONK = ("_rng", "_gri", "_gauss_gurultu", "_gauss_bulaniklik", "_plasma_fractal", "_sis", "_kontrast",
                   "ozet_metrikleri")


def modul_yukle(ad, yol):
    spec = importlib.util.spec_from_file_location(ad, str(yol))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def boyutla(rgb, ir, imgsz, olcek):
    h0, w0 = rgb.shape[:2]
    r = imgsz / max(h0, w0)
    if r == 1:
        return rgb, ir
    if olcek == "yolo":   # RgbtUyarlayici.boyutla
        boy = (min(int(np.ceil(w0 * r)), imgsz), min(int(np.ceil(h0 * r)), imgsz))
        return cv2.resize(rgb, boy, interpolation=cv2.INTER_LINEAR), cv2.resize(ir, boy, interpolation=cv2.INTER_LINEAR)
    interp = cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR   # CftUyarlayici.boyutla
    boy = (int(w0 * r), int(h0 * r))
    return cv2.resize(rgb, boy, interpolation=interp), cv2.resize(ir, boy, interpolation=interp)


def serit_say(x, Y=16):
    """(sabit şerit, sıfır şerit, 16 satırı özdeş şerit) — yalnız tam yükseklikte şeritler için (ii)."""
    h = x.shape[0]
    n = int(np.ceil(h / Y))
    sabit = sifir = ozdes = 0
    for s in range(n):
        b = x[s * Y:min(h, (s + 1) * Y)]
        if (b == b.flat[0]).all():
            sabit += 1
            sifir += int(not b.any())
        if b.shape[0] > 1 and (b == b[0:1]).all():
            ozdes += 1
    return sabit, sifir, ozdes, n


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=0, help="0 = hepsi (420); duman için küçük sayı")
    ap.add_argument("--olcek", default="yolo,cft")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--bolum-dir", default=str(VAL))
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--yeni", default=str(WS / "scripts" / "bozulma.py"), help="sınanan sürüm (birim testi: bozuk kopya)")
    a = ap.parse_args()
    t0 = time.time()
    run_dir = Path(a.run_dir) if a.run_dir else None
    sha_onceki = hashlib.sha256(ONCEKI.read_bytes()).hexdigest()
    assert sha_onceki == ONCEKI_SHA, f"yedek bozulma_onceki.py sha256 {sha_onceki} ≠ {ONCEKI_SHA}"
    E = modul_yukle("bozulma_onceki", ONCEKI)
    Y = modul_yukle("bozulma_yeni", a.yeni)
    sonuc = {"onceki": {"dosya": str(ONCEKI.relative_to(WS)), "sha256": sha_onceki},
             "yeni": {"dosya": str(a.yeni), "sha256": hashlib.sha256(Path(a.yeni).read_bytes()).hexdigest(),
                      "ek_surum": Y.EK_SURUM}}
    # --- sabitler + fonksiyon kaynakları + ozet_metrikleri
    sabit_fark = [k for k in SABITLER if getattr(E, k) != getattr(Y, k)]
    fonk_fark = [f for f in AYNI_KALAN_FONK if inspect.getsource(getattr(E, f)) != inspect.getsource(getattr(Y, f))]
    rr = np.random.default_rng(5)
    om_fark = 0
    for _ in range(50):
        d = {s: float(rr.uniform(0, 60)) for s in E.SENARYOLAR}
        om_fark += int(E.ozet_metrikleri(d) != Y.ozet_metrikleri(d))
    ek_kesisim = sorted(set(Y.EK_SENARYOLAR) & set(Y.SENARYOLAR))
    oz = subprocess.run([sys.executable, str(a.yeni), "--oztest"], capture_output=True, text=True,
                        encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    sonuc.update({"sabit_fark": sabit_fark, "fonksiyon_kaynak_fark": fonk_fark, "ozet_metrikleri_fark": om_fark,
                  "ek_senaryolar_kesisim": ek_kesisim, "oztest_rc": oz.returncode, "oztest_cikti": oz.stdout.strip().splitlines()[-3:]})
    print(f"[h11-bayt] sabit farkı {sabit_fark} · fonksiyon farkı {fonk_fark} · ozet_metrikleri farkı {om_fark} · öz-test rc {oz.returncode}", flush=True)

    coco = json.loads((Path(a.bolum_dir) / "coco.json").read_text(encoding="utf-8"))
    ims = sorted(coco["images"], key=lambda g: g["id"])
    if a.n:
        ims = ims[:a.n]
    olcekler = a.olcek.split(",")
    hs = {(o, s): (hashlib.sha256(), hashlib.sha256()) for o in olcekler for s in E.SENARYOLAR}
    fark = {(o, s): 0 for o in olcekler for s in E.SENARYOLAR}
    fark_ornek = []
    esleme = {(o, s): 0 for o in olcekler for s in Y.EK_SENARYOLAR}
    esleme_ornek = []
    tan = {"temiz": {d: [0, 0, 0, 0] for d in ("rgb", "ir")}}
    for s in Y.EK_SENARYOLAR:
        tan[s] = {"kayip_serit": 0, "kayip_sabit": 0, "kayip_ozdes": 0}
    for k, g in enumerate(ims):
        rgb0 = cv2.imread(str(Path(a.bolum_dir) / "images_rgb" / g["file_name"]), cv2.IMREAD_COLOR)
        ir0 = cv2.imread(str(Path(a.bolum_dir) / "images_ir" / g["file_name"]), cv2.IMREAD_GRAYSCALE)
        assert rgb0 is not None and ir0 is not None, g["file_name"]
        for o in olcekler:
            rgb, ir = boyutla(rgb0, ir0, a.imgsz, o)
            for s in E.SENARYOLAR:
                re_, ie_, be = E.boz(rgb, ir, s, g["id"], 0)
                ry, iy, by = Y.boz(rgb, ir, s, g["id"], 0)
                hs[(o, s)][0].update(re_.tobytes()); hs[(o, s)][0].update(ie_.tobytes()); hs[(o, s)][0].update(json.dumps(be, sort_keys=True).encode())
                hs[(o, s)][1].update(ry.tobytes()); hs[(o, s)][1].update(iy.tobytes()); hs[(o, s)][1].update(json.dumps(by, sort_keys=True).encode())
                if not (np.array_equal(re_, ry) and np.array_equal(ie_, iy) and be == by and re_.dtype == ry.dtype):
                    fark[(o, s)] += 1
                    if len(fark_ornek) < 20:
                        fark_ornek.append([o, s, int(g["id"])])
            for s in Y.EK_SENARYOLAR:
                H = Y.ek_esleme_denetle(rgb, ir, s, g["id"], 0)
                if H:
                    esleme[(o, s)] += 1
                    if len(esleme_ornek) < 20:
                        esleme_ornek.append([o] + H[:2])
                if o == "yolo":
                    re_, ie_, b = Y.boz(rgb, ir, s, g["id"], 0)
                    x = re_ if b["dusen_modalite"] == "rgb" else ie_
                    for sr in kayip_seritleri(Y, rgb.shape[0], Y.EK_SENARYOLAR[s][0], g["id"], 0):
                        blok = x[sr * 16:min(x.shape[0], (sr + 1) * 16)]
                        tan[s]["kayip_serit"] += 1
                        tan[s]["kayip_sabit"] += int((blok == blok.flat[0]).all())
                        tan[s]["kayip_ozdes"] += int(blok.shape[0] > 1 and (blok == blok[0:1]).all())
            if o == "yolo":
                for d, x in (("rgb", rgb), ("ir", ir)):
                    sb, sf, oz_, n = serit_say(x)
                    T = tan["temiz"][d]
                    T[0] += sb; T[1] += sf; T[2] += oz_; T[3] += n
        if (k + 1) % 50 == 0 or k + 1 == len(ims):
            print(f"[h11-bayt] {k + 1}/{len(ims)} · {time.time() - t0:.0f} s · bayt farkı {sum(fark.values())} · eşleme ihlali {sum(esleme.values())}", flush=True)
            if run_dir:
                pj = run_dir / "progress.json"
                pj.write_text(json.dumps({"asama": "bayt", "adim": k + 1, "bayt_fark": sum(fark.values()),
                                          "esleme_ihlal": sum(esleme.values())}), encoding="utf-8")
    sonuc["n_goruntu"] = len(ims)
    sonuc["olcekler"] = olcekler
    sonuc["senaryo"] = {f"{o}/{s}": {"sha256_onceki": hs[(o, s)][0].hexdigest(), "sha256_yeni": hs[(o, s)][1].hexdigest(),
                                     "ayni": hs[(o, s)][0].hexdigest() == hs[(o, s)][1].hexdigest(), "fark_goruntu": fark[(o, s)]}
                        for o in olcekler for s in E.SENARYOLAR}
    sonuc["bayt_fark_ornek"] = fark_ornek
    sonuc["esleme"] = {f"{o}/{s}": esleme[(o, s)] for o in olcekler for s in Y.EK_SENARYOLAR}
    sonuc["esleme_ornek"] = esleme_ornek
    T = tan["temiz"]
    sonuc["kural_taninabilirlik"] = {
        "tanim": "YOLO model girdi ölçeği (uzun kenar 640), 16-satır ızgarası; sabit = şeridin bütün pikselleri aynı değer; "
                 "özdeş = şeridin bütün satırları birbirinin aynısı (≥2 satırlı şeritler)",
        "temiz": {d: {"serit": T[d][3], "sabit": T[d][0], "sifir": T[d][1], "ozdes_satir": T[d][2]} for d in T},
        "ek_kayip_seritler": {s: tan[s] for s in Y.EK_SENARYOLAR}}
    bayt_top = sum(fark.values())
    hash_fark = sum(1 for v in sonuc["senaryo"].values() if not v["ayni"])
    esleme_top = sum(esleme.values())
    uyusmazlik = (bayt_top + hash_fark + esleme_top + len(sabit_fark) + len(fonk_fark) + om_fark + len(ek_kesisim)
                  + int(oz.returncode != 0))
    sonuc.update({"bayt_fark_toplam": bayt_top, "hash_fark_senaryo": hash_fark, "esleme_ihlal_toplam": esleme_top,
                  "uyusmazlik_toplam": uyusmazlik, "gecti": uyusmazlik == 0, "sure_sn": round(time.time() - t0, 1)})
    print(json.dumps({k: sonuc[k] for k in ("bayt_fark_toplam", "hash_fark_senaryo", "esleme_ihlal_toplam", "sabit_fark",
                                            "fonksiyon_kaynak_fark", "oztest_rc", "uyusmazlik_toplam", "gecti", "sure_sn")},
                     ensure_ascii=False))
    print(json.dumps(sonuc["kural_taninabilirlik"], ensure_ascii=False))
    if run_dir:
        (run_dir / "h11_bayt_ayni.json").write_text(json.dumps(sonuc, ensure_ascii=False, indent=1), encoding="utf-8")
        m = {"h11_ana": float(uyusmazlik), "h11_bayt_fark_toplam": bayt_top, "h11_hash_fark_senaryo": hash_fark,
             "h11_esleme_ihlal": esleme_top, "h11_sabit_degisti": len(sabit_fark) + len(fonk_fark) + om_fark + len(ek_kesisim),
             "h11_oztest_gecti": int(oz.returncode == 0), "h11_n_goruntu": len(ims), "h11_olcek_sayisi": len(olcekler),
             "h11_temiz_sabit_serit_rgb": T["rgb"][0], "h11_temiz_sabit_serit_ir": T["ir"][0],
             "h11_temiz_sifir_serit_rgb": T["rgb"][1], "h11_temiz_sifir_serit_ir": T["ir"][1],
             "h11_temiz_ozdes_serit_rgb": T["rgb"][2], "h11_temiz_ozdes_serit_ir": T["ir"][2],
             "egitim_sure_sn": 0.0, "param_sayisi": 0, "cihaz": "cpu", "degerlendirme_sure_sn": sonuc["sure_sn"], "alt_grup": {}}
        (run_dir / "metrics.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
    if uyusmazlik:
        print("KIRMIZI BAYRAK (H11 tavan (b)/(c)): bayt-aynılık / eşleme / sabit denetimi BAŞARISIZ → DUR, İNCELE")
        return 3
    print(f"[h11-bayt] GEÇTİ · {len(ims)} görüntü × {len(olcekler)} ölçek · {time.time() - t0:.0f} s")
    return 0


def kayip_seritleri(BZ, h, ana, goruntu_id, seed):
    """Ana senaryonun RNG dizisinden kayıp şerit indeksleri (bozulma._serit_kaybi'ye girmeden, bağımsız)."""
    rng = BZ._rng(seed, ana, goruntu_id)
    rng.integers(0, 2)
    Yk = BZ.PARAM[ana]["serit_yukseklik"]
    n = int(np.ceil(h / Yk)); k = int(round(BZ.PARAM[ana]["p"] * n))
    return sorted(int(s) for s in rng.choice(n, size=k, replace=False)) if k > 0 else []


if __name__ == "__main__":
    sys.exit(main())
