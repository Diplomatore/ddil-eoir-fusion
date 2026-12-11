# -*- coding: utf-8 -*-
"""H14 AŞAMA 0 (yerel, 0 L4; kart hypotheses/H14.md 'Açılma koşulu' adım 3 + 'Bütçe' aşama 0). Eğitim YOK.

Alt komutlar:
  komsu       val komşu eşlemesi (aynı EME video segmentinde M3FD kimliği bir önceki val karesi; segmentin ilk karesinde
              bir sonraki) → data/splits/m3fd_sahne_val_komsu.json (DONDURULUR: dosya varsa ve farklıysa DURUR) +
              pHash istatistiği → results/analysis/h14_komsu_istatistik.json. Yalnız kimlik + segment numarası
              (veri_hazirla.eme_segmentleri, EME zxSplit listeleri) ve görüntü boyutu (coco.json) kullanılır; etiket, tespit
              ve test kümesi kullanılmaz.
  bayt        T senaryosu yaması + bayt-aynılık testi: 9 ana + 4 H11 ek senaryo, yamadan ÖNCEKİ bozulma.py
              (variants/h14_blind_estimator/backup/bozulma.py) ile yeni bozulma.py val'in 420 karesinde bayt-aynı mı;
              T (paket_kaybi_p{30,50}_zaman): kayıp şerit pikselleri komşunun konumdaş pikselleriyle, şerit dışı ana
              senaryoyla bayt-aynı (kart duman testi (6)); varyantın Colab dolgu modülü (dolgu.py) yerel bozulma.py ile
              bayt-aynı → {RUN_DIR}/bayt_test.json + metrics.json
  degerlendir H01 + {noop, K0} × T × seed (H13 makinesi AYNEN: scripts/analysis/h13_kahin_dolgu.py cmd_degerlendir,
              --senaryolar paket_kaybi_p30_zaman,paket_kaybi_p50_zaman) + h14_paket__zaman → {RUN_DIR}.
              `--model dual --kol noop` (k4-ek-son, 2026-12-09): taban dual × T, betimleyici, ön-kayıtsız; ozet/kapı okumaz
  ozet        Δ̄_kâhin(T) = ort_s [paket_T(H01+K0) − paket_T(H01+noop)] ve kart adım 3 kapısı (≥ 2.15) →
              results/analysis/h14_asama0.json
Kullanım: variants/h14_blind_estimator/README.md
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(WS / "variants" / "h11_padding")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

KART = "hypotheses/H14.md"
VAL_DIR = WS / "data" / "m3fd" / "sahne" / "val"
KOMSU_YOL = WS / "data" / "splits" / "m3fd_sahne_val_komsu.json"
KOMSU_IST = WS / "results" / "analysis" / "h14_komsu_istatistik.json"
T_SEN = ("paket_kaybi_p30_zaman", "paket_kaybi_p50_zaman")
MDE = 2.15                     # kart adım 3: Δ̄_kâhin(T) ≥ 2.15 (MDE_paket, H05/H13 ile aynı)
PAYDA_MIN = 1.0                # kart 'Ölçüler': Δ_kâhin(f) < 1.0 ise C hesaplanmaz


def simdi():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def atomik_json(yol, veri):
    import os
    yol = Path(yol)
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, yol)


def _utf8():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ------------------------------------------------------------------ komşu eşlemesi
def komsu_esleme_kur():
    """(eşleme sözlüğü, segment sözlüğü, denetim bilgisi). Yalnız kimlik/segment/boyut."""
    import veri_hazirla as VH
    sp = WS / "data" / "splits"
    tr = [Path(x).stem for x in VH.liste_oku(sp / "source" / "eme_zxsplit_train.txt")]
    te = [Path(x).stem for x in VH.liste_oku(sp / "source" / "eme_zxsplit_test.txt")]
    seg_no = VH.eme_segmentleri(tr, te)
    val = VH.liste_oku(sp / "m3fd_sahne_val.txt")
    coco = json.loads((VAL_DIR / "coco.json").read_text(encoding="utf-8"))
    boyut = {f"{int(g['id']):05d}": (int(g["width"]), int(g["height"])) for g in coco["images"]}
    assert sorted(boyut) == sorted(val), "coco.json kimlikleri val listesiyle aynı değil"
    gruplar = {}
    for i in sorted(val, key=int):
        gruplar.setdefault(seg_no[i], []).append(i)
    esleme, segment, yon = {}, {}, {}
    for s, ids in gruplar.items():
        assert len(ids) >= 2, f"segment {s}: tek kare (komşu yok)"
        for k, i in enumerate(ids):
            j = ids[k - 1] if k > 0 else ids[1]
            esleme[i] = j
            segment[i] = int(s)
            yon[i] = "onceki" if k > 0 else "sonraki"
    # denetimler: komşu ≠ kendisi, aynı segment, aynı özgün boyut; bloklar bölme meta'sıyla aynı
    meta = json.loads((sp / "m3fd_bolme_meta.json").read_text(encoding="utf-8"))["sahne"]["val_bloklari_ilk_son_n"]
    bloklar = sorted([ids[0], ids[-1], len(ids)] for ids in gruplar.values())
    D = {"komsu_kendisi": sum(1 for i, j in esleme.items() if i == j),
         "farkli_segment": sum(1 for i, j in esleme.items() if seg_no[i] != seg_no[j]),
         "farkli_boyut": sum(1 for i, j in esleme.items() if boyut[i] != boyut[j]),
         "val_disi_komsu": sum(1 for j in esleme.values() if j not in boyut),
         "segment_sayisi": len(gruplar), "bloklar_meta_ile_ayni": bloklar == sorted(meta),
         "ilk_kare_sonraki": sum(1 for v in yon.values() if v == "sonraki"),
         "ardisik_olmayan_onceki": sum(1 for i, j in esleme.items() if yon[i] == "onceki" and int(i) - int(j) != 1)}
    return esleme, segment, yon, boyut, D


def cmd_komsu(a):
    esleme, segment, yon, boyut, D = komsu_esleme_kur()
    hata = [k for k in ("komsu_kendisi", "farkli_segment", "farkli_boyut", "val_disi_komsu") if D[k]]
    if hata or not D["bloklar_meta_ile_ayni"]:
        raise SystemExit(f"KOMŞU EŞLEMESİ DENETİMİ BAŞARISIZ: {D}")
    veri = {"_aciklama": ("H14 zamansal-kopya (T) senaryosunun komşu eşlemesi (kart 'Yeni değerlendirme senaryosu'). Komşu = aynı EME "
                          "video segmentinde M3FD kimliği bir önceki val karesi; segmentin ilk karesinde bir sonraki. Yalnız kimlik ve "
                          "segment numarasından (EME zxSplit listeleri, veri_hazirla.eme_segmentleri) — etiket, tespit, test kümesi "
                          "kullanılmadı. İlk değerlendirmeden ÖNCE donduruldu (sha256 kuyruk beklentisinde)."),
            "kart": KART, "bolum": "m3fd/sahne/val", "kural": "onceki_kimlik_ayni_segment; ilk_karede_sonraki",
            "olusturma": simdi(), "n": len(esleme),
            "komsu": {str(int(i)): int(j) for i, j in sorted(esleme.items(), key=lambda x: int(x[0]))},
            "segment": {str(int(i)): s for i, s in sorted(segment.items(), key=lambda x: int(x[0]))},
            "denetim": D}
    icerik = json.dumps(veri, ensure_ascii=False, indent=1)
    if KOMSU_YOL.exists():
        eski = json.loads(KOMSU_YOL.read_text(encoding="utf-8"))
        if eski["komsu"] != veri["komsu"] or eski["segment"] != veri["segment"]:
            raise SystemExit(f"DUR: {KOMSU_YOL} DONDURULMUŞ ve yeni eşleme farklı (kart: ilk değerlendirmeden önce dondurulur)")
        print(f"eşleme zaten dondurulmuş ve aynı: {KOMSU_YOL} sha256 {sha256(KOMSU_YOL)}")
    else:
        KOMSU_YOL.write_text(icerik, encoding="utf-8")
        print(f"yazıldı (DONDURULDU): {KOMSU_YOL} sha256 {sha256(KOMSU_YOL)}")
    # pHash istatistiği (kart: 'Val'de komşu pHash dağılımı ve özdeş komşu payı raporlanır')
    import csv
    import random
    import numpy as np
    ph = {}
    with open(WS / "data" / "splits" / "m3fd_phash.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ph[r["id"]] = (int(r["phash_vis"], 16), int(r["phash_ir"], 16))

    def ham(x, y):
        return bin(x ^ y).count("1")
    ist = {}
    for kip, k in (("vis", 0), ("ir", 1)):
        d = np.array([ham(ph[i][k], ph[j][k]) for i, j in esleme.items()])
        ids = sorted(esleme, key=int)
        rr = random.Random(0)
        rast = np.array([ham(ph[x][k], ph[y][k]) for x, y in ((rr.choice(ids), rr.choice(ids)) for _ in range(5000)) if x != y])
        ist[kip] = {"komsu_medyan": float(np.median(d)), "komsu_q10_q90": [float(np.percentile(d, 10)), float(np.percentile(d, 90))],
                    "komsu_ort": float(d.mean()), "ozdes_pay": float((d == 0).mean()), "ozdes_n": int((d == 0).sum()),
                    "rastgele_val_cifti_medyan": float(np.median(rast)), "n": int(len(d))}
    sonuc = {"olusturma": simdi(), "kart": KART, "eşleme": str(KOMSU_YOL.relative_to(WS).as_posix()), "eşleme_sha256": sha256(KOMSU_YOL),
             "denetim": D, "phash_hamming_64": ist,
             "segment_kare": {str(s): sum(1 for v in segment.values() if v == s) for s in sorted(set(segment.values()))},
             "not": "pHash data/splits/m3fd_phash.csv (K2); rastgele çift = val içinden 5000 çift, random.Random(0)"}
    atomik_json(KOMSU_IST, sonuc)
    print(json.dumps(sonuc, ensure_ascii=False, indent=1))


# ------------------------------------------------------------------ bayt-aynılık testi
def _modul_yukle(ad, yol):
    import importlib.util
    sp = importlib.util.spec_from_file_location(ad, str(yol))
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def cmd_bayt(a):
    import cv2
    import numpy as np
    import bozulma as Y
    sys.path.insert(0, str(WS / "variants" / "h14_blind_estimator"))
    from variants.h14_blind_estimator import dolgu as DG
    t0 = time.time()
    E = _modul_yukle("bozulma_onceki", WS / "variants" / "h14_blind_estimator" / "backup" / "bozulma.py")
    sonuc = {"kart": KART, "baslangic": simdi(), "yeni_sha256": sha256(WS / "scripts" / "bozulma.py"),
             "onceki_sha256": sha256(WS / "variants" / "h14_blind_estimator" / "backup" / "bozulma.py"),
             "yeni_ek_surum": Y.EK_SURUM, "onceki_ek_surum": E.EK_SURUM, "ana_surum_ayni": Y.SURUM == E.SURUM}
    eski_ek = list(E.EK_SENARYOLAR)
    sonuc["v1_ek_korundu"] = all(Y.EK_SENARYOLAR.get(s) == E.EK_SENARYOLAR[s] for s in eski_ek)
    sonuc["h11_hepsi_ayni"] = list(Y.EK_H11) == eski_ek
    sonuc["senaryolar_ayni"] = Y.SENARYOLAR == E.SENARYOLAR and Y.PARAM == E.PARAM
    komsu = {int(k): int(v) for k, v in json.loads(KOMSU_YOL.read_text(encoding="utf-8"))["komsu"].items()}
    coco = json.loads((VAL_DIR / "coco.json").read_text(encoding="utf-8"))
    ad = {int(g["id"]): g["file_name"] for g in coco["images"]}
    import rakip_degerlendir as RD
    olcek = {}

    def oku(i):          # model ölçeği (çatal RgbtUyarlayici.boyutla ile aynı formül; sınıf kurmadan)
        if i not in olcek:
            r0 = cv2.imread(str(VAL_DIR / "images_rgb" / ad[i]), cv2.IMREAD_COLOR)
            i0 = cv2.imread(str(VAL_DIR / "images_ir" / ad[i]), cv2.IMREAD_GRAYSCALE)
            h0, w0 = r0.shape[:2]
            r = a.imgsz / max(h0, w0)
            if r != 1:
                boy = (min(int(np.ceil(w0 * r)), a.imgsz), min(int(np.ceil(h0 * r)), a.imgsz))
                r0 = cv2.resize(r0, boy, interpolation=cv2.INTER_LINEAR)
                i0 = cv2.resize(i0, boy, interpolation=cv2.INTER_LINEAR)
            olcek[i] = (r0, i0)
        return olcek[i]

    def kaynak(gid):
        j = komsu[int(gid)]
        r, i = oku(j)
        return j, r, i
    Y.zaman_kaynagi_ayarla(kaynak)
    ids = sorted(ad) if not a.n else sorted(ad)[: a.n]
    say = {"ana_ayni": 0, "ana_farkli": 0, "h11_ayni": 0, "h11_farkli": 0, "T_ihlal": 0, "T_denetlenen": 0,
           "dolgu_modulu_ayni": 0, "dolgu_modulu_farkli": 0}
    ornek = []
    T_istat = {s: {"kayip_piksel": 0, "kayip_piksel_degisen": 0} for s in T_SEN}
    for gid in ids:
        rgb, ir = oku(gid)
        for s in E.SENARYOLAR:
            x = E.boz(rgb, ir, s, gid, 0); y = Y.boz(rgb, ir, s, gid, 0)
            ok = np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and x[2] == y[2]
            say["ana_ayni" if ok else "ana_farkli"] += 1
            if not ok and len(ornek) < 10:
                ornek.append(f"ana {s}/{gid}")
        for s in eski_ek:
            x = E.boz(rgb, ir, s, gid, 0); y = Y.boz(rgb, ir, s, gid, 0)
            ok = np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and x[2] == y[2]
            say["h11_ayni" if ok else "h11_farkli"] += 1
            if not ok and len(ornek) < 10:
                ornek.append(f"h11 {s}/{gid}")
        for s in T_SEN:
            H = Y.ek_esleme_denetle(rgb, ir, s, gid, 0)          # (6): şerit içi = komşu, şerit dışı = ana, öteki modalite aynı
            say["T_denetlenen"] += 1
            if H:
                say["T_ihlal"] += 1
                if len(ornek) < 10:
                    ornek.append(H[0])
            r2, i2, b = Y.boz(rgb, ir, s, gid, 0)
            x0 = rgb if b["dusen_modalite"] == "rgb" else ir
            x2 = r2 if b["dusen_modalite"] == "rgb" else i2
            ana = Y.EK_SENARYOLAR[s][0]
            ra, ia, _ = Y.boz(rgb, ir, ana, gid, 0)
            xa = ra if b["dusen_modalite"] == "rgb" else ia
            kayip_satir = (xa.reshape(xa.shape[0], -1) == 0).all(axis=1) & ~(x0.reshape(x0.shape[0], -1) == 0).all(axis=1)
            T_istat[s]["kayip_piksel"] += int(kayip_satir.sum()) * int(np.prod(x0.shape[1:]))
            T_istat[s]["kayip_piksel_degisen"] += int((x2[kayip_satir] != x0[kayip_satir]).sum())
        # Colab dolgu modülü (variants/h14_blind_estimator/dolgu.py) ↔ yerel bozulma.py: gri, satır, zaman, sıfır
        for s in list(eski_ek) + list(T_SEN) + ["paket_kaybi_p30", "paket_kaybi_p50"]:
            ana, dg = Y.EK_SENARYOLAR.get(s, (s, "sifir"))
            y = Y.boz(rgb, ir, s, gid, 0)
            z = DG.dolgulu_boz(rgb, ir, ana, dg, gid, 0, komsu_fn=kaynak)
            ok = np.array_equal(y[0], z[0]) and np.array_equal(y[1], z[1]) and y[2]["dusen_modalite"] == z[2]["dusen_modalite"]
            say["dolgu_modulu_ayni" if ok else "dolgu_modulu_farkli"] += 1
            if not ok and len(ornek) < 10:
                ornek.append(f"dolgu.py {s}/{gid}")
    Y.zaman_kaynagi_ayarla(None)
    sonuc.update({"n_kare": len(ids), "sayim": say, "ornek_hata": ornek,
                  "T_komsu_farki": {s: {**v, "degisen_oran": v["kayip_piksel_degisen"] / max(1, v["kayip_piksel"])}
                                    for s, v in T_istat.items()},
                  "komsu_esleme_sha256": sha256(KOMSU_YOL), "sure_sn": round(time.time() - t0, 1)})
    gecti = (sonuc["v1_ek_korundu"] and sonuc["h11_hepsi_ayni"] and sonuc["senaryolar_ayni"] and sonuc["ana_surum_ayni"]
             and say["ana_farkli"] == 0 and say["h11_farkli"] == 0 and say["T_ihlal"] == 0 and say["dolgu_modulu_farkli"] == 0
             and say["ana_ayni"] == len(ids) * len(E.SENARYOLAR) and say["h11_ayni"] == len(ids) * len(eski_ek))
    sonuc["gecti"] = bool(gecti)
    print(json.dumps(sonuc, ensure_ascii=False, indent=1))
    if a.run_dir:
        rd = Path(a.run_dir)
        atomik_json(rd / "bayt_test.json", sonuc)
        atomik_json(rd / "metrics.json", {"h14_ana": int(gecti), "h14_bayt_gecti": int(gecti), "h14_bayt_n_kare": len(ids),
                                          "h14_bayt_ana_farkli": say["ana_farkli"], "h14_bayt_h11_farkli": say["h11_farkli"],
                                          "h14_T_ihlal": say["T_ihlal"], "h14_dolgu_modulu_farkli": say["dolgu_modulu_farkli"],
                                          **{f"h14_T_kayip_degisen_oran__{s}": sonuc["T_komsu_farki"][s]["degisen_oran"] for s in T_SEN},
                                          "egitim_sure_sn": 0.0, "param_sayisi": 0, "cihaz": "cpu", "alt_grup": {}})
    if not gecti:
        raise SystemExit("H14 BAYT TESTİ GEÇMEDİ → DUR")


# ------------------------------------------------------------------ değerlendirme (H13 makinesi)
def cmd_degerlendir(a):
    import h13_kahin_dolgu as H13
    assert a.kol in ("noop", "K0"), "kart adım 3: yalnız H01 + noop ve H01 + K0 (H13 seçimi K0; KR ÜSTÜN tutmadı)"
    model = getattr(a, "model", "h01")
    # k4-ek-son (2026-12-09, kullanıcı onayı; tahlil-H14-a0.md §7): taban dual × T — BETİMLEYİCİ, ÖN-KAYITSIZ, kapıya girmez.
    # Yalnız noop (kancasız; H13 birim testinde bit-eşit). H01 yolu ve çıktıları değişmedi.
    assert model == "h01" or (model == "dual" and a.kol == "noop"), "dual yalnız noop (k4-ek-son; betimleyici)"
    ns = argparse.Namespace(model=model, seed=a.seed, kol=a.kol, senaryolar=",".join(T_SEN), agirlik=None,
                            bolum_dir=str(VAL_DIR), cihaz=a.cihaz, imgsz=a.imgsz, run_dir=a.run_dir)
    H13.cmd_degerlendir(ns)
    rd = Path(a.run_dir)
    m = json.loads((rd / "metrics.json").read_text(encoding="utf-8"))
    p30, p50 = m[f"val_map50__{T_SEN[0]}"], m[f"val_map50__{T_SEN[1]}"]
    m.update({"h14_paket__zaman": (p30 + p50) / 2, "h14_p30_eksi_p50__zaman": p30 - p50, "h14_ana": (p30 + p50) / 2,
              "h14_kol": a.kol, "h14_komsu_esleme_sha256_on": sha256(KOMSU_YOL)[:12]})
    if model != "h01":
        m.update({"h14_model": model, "h14_betimleyici_onkayitsiz": 1})
    atomik_json(rd / "metrics.json", m)
    print(f"[h14-a0] {model.upper()} s{a.seed} {a.kol}: paket_T = {(p30 + p50) / 2:.2f} (p30 {p30:.2f} / p50 {p50:.2f})")


def kosum_bul(kok, varyant, seed):
    son = None
    for d in sorted((Path(kok) / "runs").glob(f"*_{varyant}_s{seed}")):
        if (d / ".done").exists() and json.loads((d / ".done").read_text(encoding="utf-8")).get("rc") == 0 \
                and (d / "metrics.json").exists():
            son = d
    return son


def cmd_ozet(a):
    import numpy as np
    kok = Path(a.kok)
    seedler = [int(s) for s in a.seedler.split(",")]
    satir, D, eksik = {}, [], []
    for s in seedler:
        r = {}
        for kol in ("noop", "K0"):
            d = kosum_bul(kok, f"h14a0_h01_{kol}", s)
            if d is None:
                eksik.append(f"{kol}_s{s}"); continue
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            r[kol] = {"run": d.name, "paket_T": m["h14_paket__zaman"], "p30": m[f"val_map50__{T_SEN[0]}"],
                      "p50": m[f"val_map50__{T_SEN[1]}"], "f_ihlal": m.get("h13_f_ihlal"), "esleme_ihlal": m.get("h13_esleme_ihlal")}
        if "noop" in r and "K0" in r:
            r["delta_kahin_T"] = r["K0"]["paket_T"] - r["noop"]["paket_T"]
            D.append(r["delta_kahin_T"])
        satir[str(s)] = r
    sonuc = {"kart": KART, "olusturma": simdi(), "seedler": seedler, "seed": satir, "eksik": eksik}
    if len(D) == len(seedler) and not eksik:
        dbar = float(np.mean(D))
        sonuc.update({"delta_kahin_T_ort": dbar, "delta_kahin_T_sd": float(np.std(D, ddof=1)) if len(D) > 1 else None,
                      "delta_kahin_T_pozitif": sum(1 for x in D if x > 0), "MDE": MDE,
                      "kapi_adim3": "AÇILIR" if dbar >= MDE else "AÇILMAZ",
                      "C_T_paydasi_olculebilir": dbar >= PAYDA_MIN,
                      "esik_yakin_not": abs(dbar - MDE) < 0.05})
        if dbar < MDE:
            sonuc["makale_cumlesi"] = ("Zamansal gizlemede kayıp konumunu bilmek kazandırmıyor: iletim yan bilgisinin değeri gizleme türüne "
                                       f"bağlı (aşama 0, n = {len(D)}; Δ̄_kâhin(T) = {dbar:+.2f} < {MDE})")
    else:
        sonuc["kapi_adim3"] = "EKSİK"
    atomik_json(Path(a.cikti), sonuc)
    print(json.dumps(sonuc, ensure_ascii=False, indent=1))


def main():
    _utf8()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="komut", required=True)
    sp.add_parser("komsu")
    b = sp.add_parser("bayt")
    b.add_argument("--n", type=int, default=0, help="(duman) ilk n kare; vars. 420'nin hepsi")
    b.add_argument("--imgsz", type=int, default=640)
    b.add_argument("--run-dir", default=None)
    d = sp.add_parser("degerlendir")
    d.add_argument("--seed", type=int, required=True, choices=(0, 1, 2))
    d.add_argument("--kol", required=True, choices=("noop", "K0"))
    d.add_argument("--model", default="h01", choices=("h01", "dual"),
                   help="vars. h01 (kart adım 3). dual yalnız noop: k4-ek-son betimleyici satırı (ön-kayıtsız, kapı dışı)")
    d.add_argument("--cihaz", default="cuda:0"); d.add_argument("--imgsz", type=int, default=640)
    d.add_argument("--run-dir", required=True)
    o = sp.add_parser("ozet")
    o.add_argument("--kok", default=str(WS)); o.add_argument("--seedler", default="0,1,2")
    o.add_argument("--cikti", default=str(WS / "results" / "analysis" / "h14_asama0.json"))
    a = ap.parse_args()
    {"komsu": cmd_komsu, "bayt": cmd_bayt, "degerlendir": cmd_degerlendir, "ozet": cmd_ozet}[a.komut](a)


if __name__ == "__main__":
    main()
