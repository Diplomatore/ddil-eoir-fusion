# -*- coding: utf-8 -*-
"""K5 DEĞERLENDİRME KÖPRÜSÜ — finalist (scripts/k5/k5_modeller.py) × bölüm × senaryo, BİR KEZ. Eğitim YOK.

Alt komutlar (hepsi kuyruk satırı; {RUN_DIR}/metrics.json standart şema):
  model        --model <anahtar> --veri m3fd_test|llvip|flir|m3fd_val [--senaryolar ana|dolgu|tam|<liste>]
               rakip_degerlendir.main() SÜREÇ İÇİ (h11/h13 deseni; dosya değişmez). Ek ölçüler (aynı tam tespit listesiyle):
               M3FD test → segment-ayrık alt kümeler (R5: train'e göre 456 = birincil; train∪val'e göre 340 = sıkı);
               OOD → coco_cikar.json (ortak olmayan GT çıkarılmış) ikinci mAP; FLIR'de Bus/Truck→Car duyarlılık satırı.
  kahin        --model h01|dual --seed s --kol noop|K0     H13 kâhin kancası (scripts/analysis/h13_kahin_dolgu.cmd_degerlendir)
  kodek-hazirla --boru yolo|cft                           H15 kodek önbelleği TEST için (h15_codec.cmd_hazirla; Kol Z = Z-a sabit)
  kodek        --model <h11 anahtarı>                      H15 kodek senaryoları (h15_codec.cmd_degerlendir)
  kodek-kahin  --seed s --kol K0                           H15 kodek × H13 kâhin (h15_codec.cmd_kahin)
  d5           --model kolA_s0_best ...                    H04 D5 ikincil satırı (best.pt) — YALNIZ VAL

TEST KİLİDİ (deney-sozlesmesi M4/D1): test/OOD bölümleri yalnız (i) DDIL_TEST_KILIDI=ACIK ortamı ve (ii) şefin yazdığı
queues/K5_TEST_KILIDI.json belirteci (finalist dosyalarının sha256'sı ŞİMDİKİ dosyalarla aynı) birlikte varsa açılır.
Bu betik kilidi AÇMAZ; ortamı şef kuyruğu başlatırken verir. Test koşumunda anahtarlar test_<metrik>, varyant '-test' son ekli.
Test metriği yanlışlıkla val anahtarıyla yazılmaz (assert). Sessiz CPU düşüşü yok (--cihaz cuda* iken CUDA yoksa rc 97).
"""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import math
import os
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(WS / "variants" / "h11_padding"), str(WS / "scripts" / "k5")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import k5_modeller as KM  # noqa: E402

VERI_KOK = Path(os.environ.get("DDIL_VERI_KOK", WS / "data")).resolve()
BOLUM = {"m3fd_test": VERI_KOK / "m3fd" / "sahne" / "test", "m3fd_val": VERI_KOK / "m3fd" / "sahne" / "val",
         "llvip": VERI_KOK / "ood" / "llvip" / "test", "flir": VERI_KOK / "ood" / "flir" / "test"}
KILITLI = {"m3fd_test", "llvip", "flir"}
SEGAYRIK = {"segayrik_train": WS / "data" / "splits" / "m3fd_sahne_test_segayrik_train.txt",
            "segayrik_trainval": WS / "data" / "splits" / "m3fd_sahne_test_segayrik_trainval.txt"}
KOMSU = {"m3fd_test": WS / "data" / "splits" / "m3fd_sahne_test_komsu.json",
         "m3fd_val": WS / "data" / "splits" / "m3fd_sahne_val_komsu.json"}
BELIRTEC = WS / "queues" / "K5_TEST_KILIDI.json"
FINALIST_DOSYALARI = [WS / "results" / "k5-finalistler.md", WS / "results" / "k5-finalistler.json", WS / "scripts" / "k5" / "k5_modeller.py"]
ONBELLEK_TEST = WS / "data" / "kodek_onbellek_test"
REPO = {"cft": WS / "baselines" / "cft", "yolov8": WS / "baselines" / "yolov11rgbt"}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def simdi():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def atomik_json(yol, veri):
    yol = Path(yol)
    tmp = yol.with_suffix(".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, yol)


def finalist_sha():
    return {p.name: sha256(p) for p in FINALIST_DOSYALARI}


def kilit_denetle(veri, run_dir=None):
    """Kilitli bölüm → ortam + belirteç (+ kuyruk koşumunda '-test' varyant). Dönüş: belirteç içeriği (kayda geçer)."""
    if veri not in KILITLI:
        return None
    if run_dir is not None:
        cfg = Path(run_dir) / "config.json"
        varyant = json.loads(cfg.read_text(encoding="utf-8")).get("varyant") if cfg.exists() else None
        if not (varyant or "").endswith("-test"):
            raise SystemExit(f"HATA: test_ anahtarları yalnız '-test' son ekli kuyruk varyantında (varyant={varyant})")
    if os.environ.get("DDIL_TEST_KILIDI") != "ACIK":
        raise SystemExit("TEST KİLİTLİ: K5 test/OOD bölümleri yalnız DDIL_TEST_KILIDI=ACIK ile (şef kuyruğu başlatırken verir)")
    if not BELIRTEC.exists():
        raise SystemExit(f"TEST KİLİTLİ: {BELIRTEC.name} yok — şef `python scripts/k5/k5_kilit.py ac` ile yazar (finalist listesi donmuş olmalı)")
    B = json.loads(BELIRTEC.read_text(encoding="utf-8"))
    simdiki = finalist_sha()
    if B.get("finalist_sha256") != simdiki:
        raise SystemExit(f"TEST KİLİTLİ: finalist dosyaları belirteçten sonra DEĞİŞMİŞ ({B.get('finalist_sha256')} ≠ {simdiki})")
    return B


def rd_yukle(rd_yol):
    """rakip_degerlendir modülü (vars. scripts/; --rd-yol yalnız duman: hazırlık sürümü) → sys.modules'a (H13/H15 de bunu kullanır)."""
    if rd_yol:
        sp = importlib.util.spec_from_file_location("rakip_degerlendir", rd_yol)
        m = importlib.util.module_from_spec(sp)
        sys.modules["rakip_degerlendir"] = m
        sp.loader.exec_module(m)
        return m
    import rakip_degerlendir as RD
    return RD


def cihaz_denetle(cihaz):
    if cihaz.startswith("cuda"):
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
            print("[k5] DUR: CUDA yok ama --cihaz cuda (sessiz CPU düşüşü yasak)", flush=True)
            sys.exit(97)


class OnYukleyici:
    """SONUÇ-NÖTR hızlandırma (2026-12-09, şef K5 süre kararı): rakip_degerlendir'in senaryo döngüsündeki cv2.imread çağrılarını
    sıradaki karelerin arka plan iş parçacığında ÖNCEDEN çözülmesiyle karşılar. Aynı dosya, aynı bayrak, aynı cv2.imread → aynı dizi
    (her çağrı yeni çözüm; paylaşılan/önbellekli dizi YOK). Sıra dışı istek (H14 komşu okuması vb.) doğrudan okunur.
    Bayt-aynılık: scripts/k5/test_onyukleme.py (eval_ozet + preds, açık/kapalı)."""

    def __init__(self, cv2_mod, bolum, goruntuler, isci=3, pencere=12):
        from concurrent.futures import ThreadPoolExecutor
        self._cv2 = cv2_mod
        self.L = []
        for g in goruntuler:
            self.L.append((str(bolum / "images_rgb" / g["file_name"]), cv2_mod.IMREAD_COLOR))
            self.L.append((str(bolum / "images_ir" / g["file_name"]), cv2_mod.IMREAD_GRAYSCALE))
        self.pos = {k: i for i, k in enumerate(self.L)}
        self.ex = ThreadPoolExecutor(max_workers=isci)
        self.pencere = pencere
        self.F = {}
        self.sayac = {"onceden": 0, "dogrudan": 0}

    def __getattr__(self, ad):
        return getattr(self._cv2, ad)

    def imread(self, yol, bayrak=None):
        anahtar = (str(yol), self._cv2.IMREAD_COLOR if bayrak is None else bayrak)
        i = self.pos.get(anahtar)
        if i is None:
            self.sayac["dogrudan"] += 1
            return self._cv2.imread(*((yol,) if bayrak is None else (yol, bayrak)))
        n = len(self.L)
        for j in range(i + 1, i + 1 + 2 * self.pencere):   # sonraki kareler (senaryo sonunda başa sarar)
            k = self.L[j % n]
            if k not in self.F and k != anahtar:
                self.F[k] = self.ex.submit(self._cv2.imread, k[0], k[1])
        f = self.F.pop(anahtar, None)
        if f is None:
            self.sayac["dogrudan"] += 1
            return self._cv2.imread(anahtar[0], anahtar[1])
        self.sayac["onceden"] += 1
        return f.result()


def coco_ek(coco_gt, sonuclar, img_ids=None):
    from pycocotools.cocoeval import COCOeval
    sec = [d for d in sonuclar if img_ids is None or d["image_id"] in img_ids]
    if not sec:
        return 0.0, 0.0
    with contextlib.redirect_stdout(io.StringIO()):
        dt = coco_gt.loadRes(sec)
        e = COCOeval(coco_gt, dt, "bbox")
        e.params.imgIds = sorted(img_ids) if img_ids is not None else sorted(coco_gt.getImgIds())
        e.evaluate(); e.accumulate(); e.summarize()
    return float(e.stats[1] * 100), float(e.stats[0] * 100)


def senaryo_listesi(arg, M=None):
    if arg in (None, "", "varsayilan"):
        return KM.senaryolar(M["senaryo_kumesi"]) if M else KM.senaryolar("ana")
    if arg in ("ana", "dolgu", "tam"):
        return KM.senaryolar(arg)
    return arg.split(",")


def onek(veri):
    return "val_" if veri == "m3fd_val" else "test_"


def sonlu(v):
    return v is not None and not (isinstance(v, float) and not math.isfinite(v))


# ------------------------------------------------------------------ model
def cmd_model(a, d5=False):
    t0 = time.time()
    tablo = KM.D5_VAL if d5 else KM.MODELLER
    if a.model not in tablo:
        raise SystemExit(f"'{a.model}' K5 finalist listesinde YOK — listede olmayan model teste giremez")
    M = tablo[a.model]
    if d5 and a.veri != "m3fd_val":
        raise SystemExit("D5 ikincil satırı YALNIZ val'de (k5-finalistler.md §D5)")
    belirtec = kilit_denetle(a.veri, a.run_dir)
    if a.veri in ("llvip", "flir") and not M["ood"]:
        raise SystemExit(f"{a.model} OOD listesinde değil")
    cihaz_denetle(a.cihaz)
    bolum = Path(a.bolum_dir).resolve() if a.bolum_dir else BOLUM[a.veri]
    if a.bolum_dir and (a.veri in KILITLI or "test" in bolum.parts):
        raise SystemExit("--bolum-dir yalnız val dumanı için (test/OOD bölümleri sabit)")
    RD = rd_yukle(a.rd_yol)
    agirlik, run = KM.agirlik_yolu(M, WS)
    assert agirlik.exists(), f"ağırlık yok: {agirlik}"
    ag_sha = sha256(agirlik)
    FJ = json.loads((WS / "results" / "k5-finalistler.json").read_text(encoding="utf-8"))
    beklenen = FJ["d5_val" if d5 else "modeller"][a.model]["agirlik_sha256"]
    if ag_sha != beklenen:
        raise SystemExit(f"DUR: {a.model} ağırlık sha256 {ag_sha[:12]} ≠ finalist kaydı {beklenen[:12]} (results/k5-finalistler.json)")
    senaryolar = senaryo_listesi(a.senaryolar, M)
    if a.veri in ("llvip", "flir"):
        senaryolar = [s for s in senaryolar if s in KM.SENARYO_KUMELERI["ana"]]   # OOD: 9 ana senaryo (kullanıcı onayı 2026-12-08)
    # rakip_degerlendir sırası: önce ana (verilen sırada), sonra ek → coco_degerlendir sayacı bu sırayı izler
    senaryolar = [s for s in senaryolar if s in KM.SENARYO_KUMELERI["ana"]] + [s for s in senaryolar if s not in KM.SENARYO_KUMELERI["ana"]]
    assert senaryolar and senaryolar[0] == "temiz", "ilk senaryo 'temiz' olmalı (tutma/temiz satırı)"
    run_dir = Path(a.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    if M["ek_modul"]:
        __import__("importlib").import_module(M["ek_modul"])
    # ---- ek COCO nesneleri (aynı tam tespit listesiyle)
    from pycocotools.coco import COCO
    ek_coco, alt_kume = {}, {}
    if (bolum / "coco_cikar.json").exists():
        with contextlib.redirect_stdout(io.StringIO()):
            ek_coco["cikar"] = COCO(str(bolum / "coco_cikar.json"))
    if a.veri == "m3fd_test" and not a.bolum_dir:
        with contextlib.redirect_stdout(io.StringIO()):
            cg = COCO(str(bolum / "coco.json"))
        ad2id = {Path(g["file_name"]).stem: g["id"] for g in cg.dataset["images"]}
        for ad, yol in SEGAYRIK.items():
            ids = {ad2id[x] for x in yol.read_text(encoding="utf-8").split()}
            alt_kume[ad] = ids
    ek_sonuc, sira = {}, {"i": 0}
    orij_coco = RD.coco_degerlendir

    def coco_degerlendir(coco_gt, sonuclar):
        r = orij_coco(coco_gt, sonuclar)
        s = senaryolar[sira["i"]]
        sira["i"] += 1
        E = ek_sonuc.setdefault(s, {})
        for ad, ids in alt_kume.items():
            E[f"map50__{ad}"], E[f"map5095__{ad}"] = coco_ek(coco_gt, sonuclar, ids)
        for ad, cc in ek_coco.items():
            E[f"map50__{ad}"], E[f"map5095__{ad}"] = coco_ek(cc, sonuclar)
        if a.veri == "flir":   # duyarlılık satırı: Bus(2)/Truck(5) tahminleri Car(1) sayılır (GT değişmez; ood_esleme.json)
            yeni = [dict(d, category_id=1) if d["category_id"] in (2, 5) else d for d in sonuclar]
            E["map50__bustruck_car"], E["map5095__bustruck_car"] = coco_ek(coco_gt, yeni)
        return r

    RD.coco_degerlendir = coco_degerlendir
    onyukle = None
    if a.onyukleme > 0:   # sonuç-nötr ön-yükleme (OnYukleyici); 0 = kapalı (bayt-aynılık testi karşılaştırması)
        with contextlib.redirect_stdout(io.StringIO()):
            _cg = COCO(str(bolum / "coco.json"))
        onyukle = OnYukleyici(RD.cv2, bolum, sorted(_cg.dataset["images"], key=lambda g: g["id"]), isci=a.onyukleme)
        RD.cv2 = onyukle
    eval_dir = run_dir / "degerlendirme"
    aile = "cft" if M["rakip"] == "cft" else "yolov8"
    argv = ["rakip_degerlendir.py", "--rakip", M["rakip"], "--repo", str(REPO[aile]), "--agirlik", str(agirlik),
            "--bolum-dir", str(bolum), "--imgsz", "640", "--senaryolar", ",".join(s for s in senaryolar if s in KM.SENARYO_KUMELERI["ana"]),
            "--bozulma-seed", "0", "--cihaz", a.cihaz, "--cikti", str(eval_dir), "--ilerleme", str(run_dir / "progress.json")]
    ek = [s for s in senaryolar if s not in KM.SENARYO_KUMELERI["ana"]]
    if ek:
        argv += ["--ek-senaryolar", ",".join(ek)]
        if any(s.endswith("_zaman") for s in ek):
            argv += ["--komsu-esleme", str(KOMSU[a.veri])]
    sys.argv = argv
    print(f"[k5] {a.model} ({run}) · {a.veri} · {len(senaryolar)} senaryo · ağırlık sha256 {ag_sha[:12]}… · kilit "
          f"{'AÇIK' if belirtec else 'yok (val)'}", flush=True)
    try:
        RD.main()
    finally:
        if onyukle is not None:
            RD.cv2 = onyukle._cv2
            onyukle.ex.shutdown(wait=False, cancel_futures=True)
    E = json.loads((eval_dir / "eval_ozet.json").read_text(encoding="utf-8"))
    S = E["senaryo"]
    p = onek(a.veri)
    if not a.bolum_dir:
        BEK_N = {"m3fd_test": 831, "m3fd_val": 420, "llvip": 3463, "flir": 1013}[a.veri]
        assert E["n_goruntu"] == BEK_N, f"görüntü sayısı {E['n_goruntu']} ≠ {BEK_N}"
    t = S["temiz"]
    m = {"k5_map50": t["map50"], f"{p}map50": t["map50"], f"{p}map5095": t["map5095"], f"{p}fppi": t["fppi"],
         f"{p}fp_sayisi": t["fp"], f"{p}duyarlilik_c25": t["duyarlilik_c25"]}
    for c, v in t["ap50_sinif"].items():
        if sonlu(v):
            m[f"{p}ap50_{c.lower()}"] = v
    for s in senaryolar:
        e = S[s]
        if s != "temiz":
            m[f"{p}map50__{s}"] = e["map50"]
            m[f"{p}map5095__{s}"] = e["map5095"]
            m[f"{p}fppi__{s}"] = e["fppi"]
            m[f"{p}duyarlilik_c25__{s}"] = e["duyarlilik_c25"]
            m[f"{p}tutma__{s}"] = e["map50"] / t["map50"] if t["map50"] > 0 else 0.0
        for k, v in ek_sonuc.get(s, {}).items():
            m[f"{p}{k}" if s == "temiz" else f"{p}{k.split('__')[0]}__{s}__{k.split('__')[1]}"] = v
    import bozulma as BZ
    oz = BZ.ozet_metrikleri({s: S[s]["map50"] for s in S if s in BZ.SENARYOLAR})
    m.update({k.replace("val_", p, 1): v for k, v in oz.items()})
    for ad, ss in (("karartma_ort", ("rgb_karartma", "ir_karartma")), ("paket_ort", ("paket_kaybi_p30", "paket_kaybi_p50")),
                   ("paket_ort__gri", ("paket_kaybi_p30_gri", "paket_kaybi_p50_gri")),
                   ("paket_ort__satir", ("paket_kaybi_p30_satir", "paket_kaybi_p50_satir")),
                   ("paket_ort__zaman", ("paket_kaybi_p30_zaman", "paket_kaybi_p50_zaman"))):
        if all(s in S for s in ss):
            m[f"{p}map50_{ad}"] = sum(S[s]["map50"] for s in ss) / len(ss)
    if all(f"{p}tutma__{s}" in m for s in ("rgb_karartma", "ir_karartma")) and M["model"] not in ("rgb", "ir", "h07tani"):
        m[f"{p}baskinlik_D"] = m[f"{p}tutma__rgb_karartma"] - m[f"{p}tutma__ir_karartma"]
    m.update({"egitim_sure_sn": 0.0, "param_sayisi": E["param_sayisi"], "degerlendirme_sure_sn": E["degerlendirme_sure_sn"],
              "cihaz": E["cihaz"], "k5_n_goruntu": E["n_goruntu"], "k5_n_senaryo": len(senaryolar)})
    if E.get("gecikme_ms") is not None:
        m["gecikme_ms"] = E["gecikme_ms"]
        m["gecikme_ucuca_ms"] = E.get("gecikme_ucuca_ms")
    m["alt_grup"] = {f"ap50_{c}": v for c, v in t["ap50_sinif"].items() if sonlu(v)}
    m = {k: v for k, v in m.items() if sonlu(v)}
    if p == "val_":
        assert not any(k.startswith("test") for k in m), "val koşumunda test anahtarı olamaz"
    else:
        assert not any(k.startswith("val_") for k in m), "test koşumunda val anahtarı olamaz"
    atomik_json(run_dir / "k5_ayar.json", {
        "model": a.model, "kayit_surum": KM.SURUM, "run": run, "rakip": M["rakip"], "grup": M["grup"], "agirlik": str(agirlik),
        "agirlik_sha256": ag_sha, "veri": a.veri, "bolum": str(bolum), "senaryolar": senaryolar, "bozulma_seed": 0,
        "fp_kurali": E.get("fp_kurali"), "kilit_belirteci": belirtec, "finalist_sha256": finalist_sha(),
        "rakip_degerlendir_sha256": sha256(Path(RD.__file__)), "bozulma_sha256": sha256(WS / "scripts" / "bozulma.py"),
        "alt_kume_n": {k: len(v) for k, v in alt_kume.items()}, "ek_coco": sorted(ek_coco), "zaman": simdi(),
        "onyukleme": {"isci": a.onyukleme, **(onyukle.sayac if onyukle else {})},
        "sure_sn": round(time.time() - t0, 1)})
    atomik_json(run_dir / "metrics.json", m)
    print(f"[k5] metrics.json · {p}map50={t['map50']:.2f} · {len(m)} anahtar · {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ sarmalayıcılar (H13 / H15) — iç koşum val_ anahtarlı yazar → test_
DUSUR = ("tutma", "temiz_fark", "ref_temiz", "h15_a_fark", "h15_paket_0_yerel", "h15_D__", "h15_h11_sifir_run")


def anahtar_cevir(m_ic, veri, ek=None):
    p = onek(veri)
    m = {}
    for k, v in m_ic.items():
        if any(x in k for x in DUSUR):     # val temizine / val referansına göreli türevler testte anlamsız → yazılmaz
            continue
        if k.startswith("val_"):
            k = p + k[4:]
        m[k] = v
    m.update(ek or {})
    if p == "test_":
        assert not any(k.startswith("val_") for k in m)
    return m


def ic_dizin(run_dir):
    d = Path(run_dir).resolve() / "ic"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_kahin(a):
    belirtec = kilit_denetle(a.veri, a.run_dir)
    cihaz_denetle(a.cihaz)
    rd_yukle(a.rd_yol)
    import h13_kahin_dolgu as H13
    bolum = Path(a.bolum_dir).resolve() if a.bolum_dir else BOLUM[a.veri]
    ic = ic_dizin(a.run_dir)
    ns = argparse.Namespace(model=a.model, seed=int(a.seed), kol=a.kol, senaryolar=a.senaryolar, agirlik=None,
                            bolum_dir=str(bolum), cihaz=a.cihaz, imgsz=640, run_dir=str(ic))
    H13.cmd_degerlendir(ns)
    m_ic = json.loads((ic / "metrics.json").read_text(encoding="utf-8"))
    ana = "paket_kaybi_p50"
    m = anahtar_cevir(m_ic, a.veri, {"k5_map50": m_ic.get(f"val_map50__{ana}")})
    atomik_json(Path(a.run_dir) / "k5_ayar.json", {"alt": "kahin", "model": a.model, "seed": a.seed, "kol": a.kol, "veri": a.veri,
                                                  "bolum": str(bolum), "kilit_belirteci": belirtec, "finalist_sha256": finalist_sha(),
                                                  "zaman": simdi()})
    atomik_json(Path(a.run_dir) / "metrics.json", m)
    print(f"[k5] kâhin {a.model}_s{a.seed} {a.kol} → {len(m)} anahtar", flush=True)


def h15_test_kur(H15, bolum, komsu_yol=None, segment_sec=None):
    """h15_codec'i TEST bölümüne yönlendirir (yalnız bu süreçte, bellekte; dosya değişmez): görüntü listesi + Kol Z segmentleri.
    Segment = komşu eşlemesindeki EME segmenti (val'de bu tanım H15'in BLOK_META segmentleriyle birebir aynı: 10/10, denetlendi).
    segment_sec (yalnız duman): bu segment numaralarının kareleri."""
    coco = json.loads((Path(bolum) / "coco.json").read_text(encoding="utf-8"))
    komsu = json.loads(Path(komsu_yol or KOMSU["m3fd_test"]).read_text(encoding="utf-8"))
    seg_no = {int(k): v for k, v in komsu["segment"].items()}
    G = sorted((g for g in coco["images"] if segment_sec is None or seg_no[int(g["id"])] in segment_sec), key=lambda g: g["id"])

    def val_listesi(bolum_=None):
        return G

    def segmentler(ids):
        g = {}
        for i in sorted(ids):
            g.setdefault(seg_no[int(i)], []).append(int(i))
        seg = [g[k] for k in sorted(g)]
        assert sorted(i for s in seg for i in s) == sorted(ids)
        return seg
    H15.val_listesi = val_listesi
    H15.segmentler = segmentler
    H15._BOLUM["dir"] = Path(bolum)


def cmd_kodek_hazirla(a):
    belirtec = kilit_denetle(a.veri, a.run_dir)
    rd_yukle(a.rd_yol)
    import h15_codec as H15
    bolum = BOLUM[a.veri]
    h15_test_kur(H15, bolum)
    kok = ONBELLEK_TEST / a.boru
    t0 = time.time()
    ns = argparse.Namespace(boru=a.boru, paralel=a.paralel, n=0, cikti=str(kok), bolum_dir=None, z_secim="Z-a", run_dir=None,
                            beklenti=None)
    H15.cmd_hazirla(ns)
    man = json.loads((kok / "manifest.json").read_text(encoding="utf-8"))
    n_bek = len(json.loads((bolum / "coco.json").read_text(encoding="utf-8"))["images"])
    if man["ihlal"] or man["n_kare"] != n_bek or man["kol_z"]["secim"] != "Z-a":
        raise SystemExit(f"DUR: kodek önbelleği kapısı: ihlal {len(man['ihlal'])}, kare {man['n_kare']}/{n_bek}, Kol Z {man['kol_z']['secim']}")
    m = {"k5_kodek_n_kare": man["n_kare"],
         "k5_kodek_ihlal": len(man["ihlal"]), "k5_kodek_segment": len(man["segment"]),
         "k5_kodek_z_secim": {"Z-a": 1, "Z-b": 2, "DÜŞTÜ": 0}[man["kol_z"]["secim"]],
         "k5_kodek_z_kendi_agac_ayni": int(man["kol_z"]["kendi_agac"] == man["kol_z"]["secim"]),
         "k5_kodek_z_pay_Za": man["kol_z"]["istatistik"]["Za"]["pay"], "egitim_sure_sn": 0.0, "param_sayisi": 0, "cihaz": "cpu",
         "alt_grup": {}, "degerlendirme_sure_sn": round(time.time() - t0, 1)}
    atomik_json(Path(a.run_dir) / "k5_ayar.json", {"alt": "kodek-hazirla", "boru": a.boru, "onbellek": str(kok),
                                                  "manifest_sha256": sha256(kok / "manifest.json"), "kilit_belirteci": belirtec,
                                                  "zaman": simdi()})
    atomik_json(Path(a.run_dir) / "metrics.json", m)


def onbellek_bekle(boru, dk=90):
    """Paralel kuyrukta kodek satırı, aynı kuyruktaki kodek-hazırla satırının manifestini bekler (yalnız sıralama; sonuç-nötr)."""
    man = ONBELLEK_TEST / boru / "manifest.json"
    t0 = time.time()
    while not man.exists():
        if time.time() - t0 > dk * 60:
            raise SystemExit(f"DUR: {man} {dk} dk içinde oluşmadı (kodek-hazırla satırı?)")
        time.sleep(30)
    time.sleep(5)   # atomik yazımdan sonra küçük pay


def cmd_kodek(a):
    belirtec = kilit_denetle(a.veri, a.run_dir)
    cihaz_denetle(a.cihaz)
    rd_yukle(a.rd_yol)
    import h15_codec as H15
    from modeller import MODELLER as H11M
    boru = "cft" if H11M[a.model]["rakip"] == "cft" else "yolo"
    if a.veri in KILITLI:
        onbellek_bekle(boru)
    ic = ic_dizin(a.run_dir)
    ns = argparse.Namespace(model=a.model, senaryolar=a.senaryolar or ",".join(KM.KODEK["senaryolar"]),
                            onbellek=str(ONBELLEK_TEST / boru), bolum_dir=str(BOLUM[a.veri]), cihaz=a.cihaz, run_dir=str(ic))
    H15.cmd_degerlendir(ns)
    m_ic = json.loads((ic / "metrics.json").read_text(encoding="utf-8"))
    m = anahtar_cevir(m_ic, a.veri, {"k5_map50": m_ic.get("val_map50__kodek_temiz")})
    atomik_json(Path(a.run_dir) / "k5_ayar.json", {"alt": "kodek", "model": a.model, "boru": boru, "veri": a.veri,
                                                  "kilit_belirteci": belirtec, "finalist_sha256": finalist_sha(), "zaman": simdi()})
    atomik_json(Path(a.run_dir) / "metrics.json", m)


def cmd_kodek_kahin(a):
    belirtec = kilit_denetle(a.veri, a.run_dir)
    cihaz_denetle(a.cihaz)
    rd_yukle(a.rd_yol)
    import h15_codec as H15
    if a.veri in KILITLI:
        onbellek_bekle("yolo")
    ic = ic_dizin(a.run_dir)
    ns = argparse.Namespace(seed=int(a.seed), kol=a.kol, senaryolar=a.senaryolar, onbellek=str(ONBELLEK_TEST / "yolo"),
                            bolum_dir=str(BOLUM[a.veri]), cihaz=a.cihaz, run_dir=str(ic))
    H15.cmd_kahin(ns)
    m_ic = json.loads((ic / "metrics.json").read_text(encoding="utf-8"))
    m = anahtar_cevir(m_ic, a.veri, {"k5_map50": m_ic.get("val_map50__kodek_p50_U")})
    atomik_json(Path(a.run_dir) / "k5_ayar.json", {"alt": "kodek-kahin", "seed": a.seed, "kol": a.kol, "veri": a.veri,
                                                  "kilit_belirteci": belirtec, "finalist_sha256": finalist_sha(), "zaman": simdi()})
    atomik_json(Path(a.run_dir) / "metrics.json", m)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="komut", required=True)

    def ortak(x, veri=True):
        if veri:
            x.add_argument("--veri", default="m3fd_test", choices=sorted(BOLUM))
        x.add_argument("--cihaz", default="cuda:0")
        x.add_argument("--run-dir", required=True)
        x.add_argument("--rd-yol", default=None, help="(yalnız duman) rakip_degerlendir hazırlık sürümü")
    mo = sp.add_parser("model"); mo.add_argument("--model", required=True); mo.add_argument("--senaryolar", default=None)
    mo.add_argument("--onyukleme", type=int, default=3, help="arka plan imread iş parçacığı (0 = kapalı; sonuç-nötr)")
    mo.add_argument("--bolum-dir", default=None, help="(yalnız val dumanı) alt küme bölümü"); ortak(mo)
    d5 = sp.add_parser("d5"); d5.add_argument("--model", required=True); d5.add_argument("--senaryolar", default="ana")
    d5.add_argument("--onyukleme", type=int, default=3)
    d5.add_argument("--bolum-dir", default=None); ortak(d5)
    ka = sp.add_parser("kahin"); ka.add_argument("--model", required=True, choices=("h01", "dual"))
    ka.add_argument("--seed", required=True, type=int); ka.add_argument("--kol", required=True, choices=("noop", "K0"))
    ka.add_argument("--senaryolar", default=None); ka.add_argument("--bolum-dir", default=None); ortak(ka)
    kh = sp.add_parser("kodek-hazirla"); kh.add_argument("--boru", required=True, choices=("yolo", "cft"))
    kh.add_argument("--paralel", type=int, default=6); ortak(kh)
    ko = sp.add_parser("kodek"); ko.add_argument("--model", required=True); ko.add_argument("--senaryolar", default=None); ortak(ko)
    kk = sp.add_parser("kodek-kahin"); kk.add_argument("--seed", required=True, type=int); kk.add_argument("--kol", default="K0")
    kk.add_argument("--senaryolar", default=None); ortak(kk)
    a = ap.parse_args()
    if a.komut == "model":
        cmd_model(a)
    elif a.komut == "d5":
        cmd_model(a, d5=True)
    else:
        {"kahin": cmd_kahin, "kodek-hazirla": cmd_kodek_hazirla, "kodek": cmd_kodek, "kodek-kahin": cmd_kodek_kahin}[a.komut](a)


if __name__ == "__main__":
    main()
