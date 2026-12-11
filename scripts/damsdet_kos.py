# -*- coding: utf-8 -*-
"""DAMSDet METRİK KÖPRÜSÜ (K5 dış rakip) — EĞİTİM YOK; yayımlı m3fd_best_model ile çıkarım, ortak sözleşmeyle çıktı.

Rakip: DAMSDet (Guo vd. 2024, ECCV) — github.com/gjj45/DAMSDet @ faeed361 (Apache-2.0), PaddlePaddle 2.5.2.
Çıkarım `scripts/damsdet_degerlendir.py` ile AYRI süreçte (Paddle ortamı) koşar; bu köprü yalnız stdlib + numpy kullanır.

Modlar:
  duman  val'den 50 eşit aralıklı kare × 9 senaryo; mAP HESAPLANMAZ (ağırlık val'i eğitimde gördü). Ayrıca resmî okuyucu
         eşdeğerlik denetimi (scripts/diagnosis/damsdet_esdegerlik.py). metrics.json: duman_* tanı alanları (metrik DEĞİL).
  test   K5, BİR KEZ: sahne/test (831) × 9 senaryo, ortak pycocotools. YALNIZ DDIL_TEST_KILIDI=ACIK ve varyant adı
         '-test' ile biterse (deney-sozlesmesi: test_<metrik> anahtarları yalnız -test varyantlarında). Önce GT denetimi:
         bizim test coco.json ↔ DAMSDet m3fd_val_new.json (kutu/sınıf birebir) — uyuşmazsa DURUR.
         metrics.json: test_map50, test_map5095, test_map50__<senaryo>, test_tutma__<senaryo>, test_map50_bozulma_ort
         (mPC), test_rpc, ...; aynı sözlük test_kilitli.json'a da yazılır.

Kullanım (kuyruk satırı; kosum.py {RUN_DIR}'i doldurur):
  env/.venv-paddle/Scripts/python.exe scripts/damsdet_kos.py --mod duman --seed 0 --run-dir {RUN_DIR}
  env/.venv-paddle/Scripts/python.exe scripts/damsdet_kos.py --mod test  --seed 0 --run-dir {RUN_DIR}
K5 EKİ (2026-12-09): --geometri resmi|ortak (vars. resmi = eski davranış), --senaryolar ana|dolgu|tam|kodek|<liste>,
--veri m3fd|llvip|flir (OOD yalnız test modunda, kilitli). Test modunda kilit = DDIL_TEST_KILIDI=ACIK + queues/K5_TEST_KILIDI.json
(finalist sha'sı; scripts/k5/k5_degerlendir.kilit_denetle) + '-test' varyant. Metrik anahtarları ek senaryolar için de
test_map50__<s> / test_map5095__<s> / test_fppi__<s> / test_tutma__<s>; nötr ana metrik k5_map50 (= temiz ya da ilk senaryo).
--seed yalnız kayıt içindir (çıkarım deterministik; bozulma_seed=0 bütün modellerle aynı).
"""
import argparse
import gzip
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parent
sys.path.insert(0, str(BURADA))
from bozulma import SENARYOLAR, EK_SENARYOLAR, ozet_metrikleri  # noqa: E402

KODEK_SEN = ["kodek_temiz", "kodek_p30_U", "kodek_p50_U", "kodek_p30_Z", "kodek_p50_Z", "kodek_p30_sifir", "kodek_p50_sifir"]
EK_H11 = ["paket_kaybi_p30_gri", "paket_kaybi_p50_gri", "paket_kaybi_p30_satir", "paket_kaybi_p50_satir"]
ZAMAN = ["paket_kaybi_p30_zaman", "paket_kaybi_p50_zaman"]
KUMELER = {"ana": list(SENARYOLAR), "dolgu": list(SENARYOLAR) + EK_H11, "tam": list(SENARYOLAR) + EK_H11 + ZAMAN,
           "kodek": KODEK_SEN}

SINIFLAR = ["People", "Car", "Bus", "Motorcycle", "Lamp", "Truck"]
VERI = Path(os.environ.get("DDIL_VERI_KOK", WS / "data")).resolve()
REPO_COMMIT = "faeed361a0ff668550339fcf48a3b4eeeb128eb8"


def simdi():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def atomik_json(yol: Path, veri):
    yol.parent.mkdir(parents=True, exist_ok=True)
    tmp = yol.with_suffix(yol.suffix + ".tmp")
    tmp.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, yol)


def akit(komut, cwd):
    print(f"[damsdet_kos] $ {' '.join(map(str, komut))}", flush=True)
    p = subprocess.Popen(list(map(str, komut)), cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"},
                         text=True, encoding="utf-8", errors="replace", bufsize=1)
    for ln in p.stdout:
        if ln.startswith(("W12", "I12")) and ("gpu_resources" in ln or "interpreter" in ln):
            continue  # Paddle glog gürültüsü
        sys.stdout.write(ln)
    return p.wait()


def gt_denetimi(test_coco: Path):
    """Bizim test GT'si ↔ DAMSDet resmî m3fd_val_new.json: dosya adı bazında (sınıf, kutu, iscrowd) birebir mi? (çıkarım YOK)"""
    from collections import defaultdict

    def oku(p):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        fn = {i["id"]: i["file_name"] for i in d["images"]}
        a = defaultdict(list)
        for x in d["annotations"]:
            a[fn[x["image_id"]]].append((int(x["category_id"]), tuple(round(float(v), 2) for v in x["bbox"]), int(x.get("iscrowd", 0))))
        return set(fn.values()), a
    f1, a1 = oku(test_coco)
    f2, a2 = oku(WS / "data" / "splits" / "source" / "damsdet_m3fd_val_new.json")
    ayni = sum(1 for f in f1 if sorted(a1[f]) == sorted(a2.get(f, [])))
    return {"bizim_kare": len(f1), "damsdet_kare": len(f2), "ayni_dosya_kumesi": f1 == f2, "gt_birebir_kare": ayni,
            "tamam": f1 == f2 and ayni == len(f1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mod", choices=["duman", "test"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-kare", type=int, default=50, help="duman: val'den eşit aralıklı kare sayısı")
    ap.add_argument("--cihaz", choices=["gpu", "cpu"], default="gpu", help="gpu yoksa DURUR (sessiz düşüş yok)")
    ap.add_argument("--bozulma-seed", type=int, default=0)
    ap.add_argument("--paddle-python", default=os.environ.get("DDIL_PADDLE_PY"),
                    help="Paddle ortamı yorumlayıcısı (vars. env/.venv-paddle; yoksa bu yorumlayıcı)")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--geometri", choices=["resmi", "ortak"], default="resmi")
    ap.add_argument("--senaryolar", default="ana", help="ana|dolgu|tam|kodek|virgüllü liste (ek senaryolar yalnız ortak geometride)")
    ap.add_argument("--veri", choices=["m3fd", "llvip", "flir"], default="m3fd")
    ap.add_argument("--kodek-onbellek", default=None, help="vars. test: data/kodek_onbellek_test/yolo · duman: data/kodek_onbellek/yolo")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    run_dir = Path(a.run_dir or os.environ.get("RUN_DIR", "")).resolve()
    if not str(run_dir) or not run_dir.exists():
        raise SystemExit("HATA: --run-dir (ya da RUN_DIR) gerekli ve var olmalı")
    varyant = None
    if (run_dir / "config.json").exists():
        varyant = json.loads((run_dir / "config.json").read_text(encoding="utf-8")).get("varyant")
    senaryolar = KUMELER[a.senaryolar] if a.senaryolar in KUMELER else a.senaryolar.split(",")
    if a.geometri == "resmi":
        assert all(s in SENARYOLAR for s in senaryolar), "ek/kodek senaryoları yalnız --geometri ortak"
    if a.veri != "m3fd":
        assert a.mod == "test" and a.geometri == "ortak", "OOD yalnız test modunda ve ortak geometride"
        assert all(s in SENARYOLAR for s in senaryolar), "OOD: 9 ana senaryo"
    if a.mod == "duman" and a.geometri == "ortak":
        assert not any(s in KODEK_SEN for s in senaryolar) or a.kodek_onbellek, "duman kodek: --kodek-onbellek (val önbelleği) gerekli"
    belirtec = None
    if a.mod == "test":
        if os.environ.get("DDIL_TEST_KILIDI") != "ACIK":
            raise SystemExit("TEST KİLİTLİ: --mod test yalnız K5'te, DDIL_TEST_KILIDI=ACIK ile (deney-sozlesmesi D1)")
        if not (varyant or "").endswith("-test"):
            raise SystemExit(f"HATA: test_ anahtarları yalnız '-test' son ekli varyantta yazılır (varyant={varyant})")
        if True:   # K5 (2026-12-09): her test koşumunda belirteç zorunlu (eski k5-damsdet kuyruğu iptal → k5-damsdet-v2)
            sys.path.insert(0, str(BURADA / "k5"))
            import k5_degerlendir as K5
            belirtec = K5.kilit_denetle("m3fd_test" if a.veri == "m3fd" else a.veri)
    py = a.paddle_python
    if not py:
        aday = WS / "env" / ".venv-paddle" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        py = str(aday) if aday.exists() else sys.executable

    bolum = (VERI / "m3fd" / "sahne" / ("test" if a.mod == "test" else "val")) if a.veri == "m3fd" else VERI / "ood" / a.veri / "test"
    ayar = {"rakip": "damsdet", "mod": a.mod, "seed": a.seed, "bozulma_seed": a.bozulma_seed, "cihaz_istek": a.cihaz,
            "bolum": str(bolum), "n_kare": a.n_kare if a.mod == "duman" else 0, "paddle_python": py,
            "repo_commit": REPO_COMMIT, "agirlik": "baselines/agirliklar/damsdet/m3fd_best_model.pdparams (yayımlı, eğitimsiz)",
            "varyant": varyant, "baslangic": simdi(), "geometri": a.geometri, "senaryolar": senaryolar, "veri": a.veri,
            "kilit_belirteci": belirtec}
    if a.mod == "test" and a.veri == "m3fd":
        ayar["gt_denetimi"] = gt_denetimi(bolum / "coco.json")
        print(f"[damsdet_kos] GT denetimi: {ayar['gt_denetimi']}", flush=True)
        if not ayar["gt_denetimi"]["tamam"]:
            atomik_json(run_dir / "kosum_ayar.json", ayar)
            raise SystemExit("DUR: test GT'si DAMSDet resmî val json'u ile birebir değil (değerlendirme koşulmadı)")
    atomik_json(run_dir / "kosum_ayar.json", ayar)
    eval_dir = run_dir / "degerlendirme"
    progress = run_dir / "progress.json"
    atomik_json(progress, {"adim": 0, "asama": "kurulum", "zaman": simdi()})

    komut = [py, BURADA / "damsdet_degerlendir.py", "--bolum-dir", bolum,
             "--senaryolar", "hepsi" if senaryolar == list(SENARYOLAR) else ",".join(senaryolar),
             "--bozulma-seed", a.bozulma_seed, "--cihaz", a.cihaz, "--cikti", eval_dir, "--ilerleme", progress]
    if a.geometri == "ortak":
        komut += ["--geometri", "ortak"]
        if any(s in ZAMAN for s in senaryolar):
            komut += ["--komsu-esleme", WS / "data" / "splits" / ("m3fd_sahne_test_komsu.json" if a.mod == "test" else "m3fd_sahne_val_komsu.json")]
        if any(s in KODEK_SEN for s in senaryolar):
            kok_k = Path(a.kodek_onbellek or (VERI / ("kodek_onbellek_test" if a.mod == "test" else "kodek_onbellek") / "yolo"))
            t_b = time.time()
            while not (kok_k / "manifest.json").exists():   # paralel kuyruk: k5-yerel'in kodek-hazırla satırını bekle (yalnız sıralama)
                if time.time() - t_b > 120 * 60:
                    raise SystemExit(f"DUR: {kok_k / 'manifest.json'} 120 dk içinde oluşmadı")
                time.sleep(30)
            komut += ["--kodek-onbellek", kok_k]
    komut += ["--metrik", "var"] if a.mod == "test" else ["--metrik", "yok", "--n-kare", a.n_kare]
    if a.mod == "duman" and a.geometri == "resmi":
        komut += ["--tani"]
    t0 = time.time()
    rc = akit(komut, cwd=WS)
    if rc != 0:
        print(f"[damsdet_kos] DEĞERLENDİRME BAŞARISIZ rc={rc}", flush=True)
        sys.exit(rc if 0 < rc < 256 else 1)
    E = json.loads((eval_dir / "eval_ozet.json").read_text(encoding="utf-8"))
    S = E["senaryo"]
    m = {"egitim_sure_sn": 0.0, "degerlendirme_sure_sn": E["degerlendirme_sure_sn"], "param_sayisi": E["param_sayisi"],
         "gecikme_ms": E.get("gecikme_ms"), "gecikme_ucuca_ms": E.get("gecikme_ucuca_ms"), "cihaz": E["cihaz"]}

    if a.mod == "duman" and a.geometri == "ortak":
        bicim_ok = 0
        for s in senaryolar:
            p = eval_dir / f"preds_{s}.json.gz"
            if p.exists():
                with gzip.open(p, "rt", encoding="utf-8") as f:
                    d = json.load(f)
                if d["senaryo"] == s and all(len(x) == 7 and 0 <= x[1] < len(SINIFLAR) for x in d["tespitler"][:1000]):
                    bicim_ok += 1
        ilk = senaryolar[0]
        m.update({"k5_map50": float(len(S)),   # nötr ana anahtar: duman'da metrik YOK → senaryo sayısı (beklenti k5-damsdet-v2)
                  "duman_senaryo_sayisi": len(S), "duman_preds_bicim_ok": bicim_ok, "duman_n_kare": E["n_goruntu"],
                  "duman_bozulma_etkili": float(sum(1 for s in senaryolar[1:] if s in S and S[s]["n_tespit_c50"] != S[ilk]["n_tespit_c50"]))})
        for s, v in S.items():
            m[f"duman_c50__{s}"] = v["n_tespit_c50"]
    elif a.mod == "duman":
        es_dir = run_dir / "esdegerlik.json"
        rc2 = akit([py, BURADA / "diagnosis" / "damsdet_esdegerlik.py", "--bolum-dir", bolum, "--n-kare", a.n_kare,
                    "--cihaz", a.cihaz, "--cikti", es_dir], cwd=WS)
        ES = json.loads(es_dir.read_text(encoding="utf-8")) if rc2 == 0 and es_dir.exists() else {}
        T = E.get("tani", {})
        ks = T.get("kanal_sirasi", {})
        # preds biçimi: ortak değerlendiricinin okuduğu dosyalar var ve ayrıştırılabilir mi
        bicim_ok = 0
        for s in SENARYOLAR:
            p = eval_dir / f"preds_{s}.json.gz"
            if p.exists():
                with gzip.open(p, "rt", encoding="utf-8") as f:
                    d = json.load(f)
                t_ = d["tespitler"]
                if d["senaryo"] == s and t_ and all(len(x) == 7 and 0 <= x[1] < len(SINIFLAR) for x in t_[:1000]):
                    bicim_ok += 1
        m.update({
            "k5_map50": float(len(S)),   # nötr ana anahtar (yukarıdaki not)
            "duman_senaryo_sayisi": len(S), "duman_preds_bicim_ok": bicim_ok, "duman_n_kare": E["n_goruntu"],
            "duman_tespit_kare_basi": T.get("kutu", {}).get("tespit_per_kare"),
            "duman_c50_kare_basi": T.get("kutu", {}).get("c50_kare_basi"),
            "duman_c50_goruntu_disi": T.get("kutu", {}).get("c50_goruntu_disi_5px"),
            "duman_sinif_eslemesi_ozdes": 1.0 if T.get("sinif_eslemesi_ozdes") else 0.0,
            "duman_kanal_eslesen_dogru": ks.get("eslesen_c50_dogru_sira"),
            "duman_kanal_eslesen_takasli": ks.get("eslesen_c50_takasli"),
            "duman_resmi_esdeger": 1.0 if ES.get("ESDEGER") else 0.0,
            "duman_resmi_maks_skor_fark": ES.get("maks_skor_fark"),
            "duman_agirlik_eslesen_anahtar_orani": E["agirlik_eslesme"]["eslesen"] / max(1, E["agirlik_eslesme"]["model_anahtar"]),
        })
        # senaryo başına ≥0.5 güvenli tespit sayısı (bozulmanın girdiye ULAŞTIĞININ kanıtı: karartmada değişmeli)
        for s, v in S.items():
            m[f"duman_c50__{s}"] = v["n_tespit_c50"]
        m["duman_bozulma_etkili"] = float(sum(1 for s in SENARYOLAR[1:] if s in S and S[s]["n_tespit_c50"] != S["temiz"]["n_tespit_c50"]))
    else:
        t = S["temiz"] if "temiz" in S else S[senaryolar[0]]   # kodek kümesi: temiz yerine kodek_temiz (tutma ona göre)
        m["k5_map50"] = t["map50"]
        m["k5_n_goruntu"] = E["n_goruntu"]
        BEK_N = {"m3fd": 831, "flir": 1013, "llvip": 3463}[a.veri]
        assert E["n_goruntu"] == BEK_N, f"görüntü sayısı {E['n_goruntu']} ≠ {BEK_N}"
        if "temiz" in S:
            m.update({"test_map50": t["map50"], "test_map5095": t["map5095"]})
        for c in SINIFLAR:
            v = t["ap50_sinif"].get(c)
            m[f"test_ap50_{c.lower()}"] = v
        m.update({"test_fp_sayisi": t["fp"], "test_fppi": t["fppi"], "test_duyarlilik_c25": t["duyarlilik_c25"]})
        for s in [x for x in senaryolar if x != "temiz"]:
            if s in S:
                m[f"test_map50__{s}"] = S[s]["map50"]
                m[f"test_map5095__{s}"] = S[s]["map5095"]
                m[f"test_fppi__{s}"] = S[s]["fppi"]
                m[f"test_duyarlilik_c25__{s}"] = S[s]["duyarlilik_c25"]
                m[f"test_tutma__{s}"] = S[s]["map50"] / t["map50"] if t["map50"] > 0 else 0.0
        if E.get("fp_kurali"):
            ayar["fp_kurali"] = E["fp_kurali"]
        if all(s in S for s in SENARYOLAR):
            om = ozet_metrikleri({s: v["map50"] for s, v in S.items() if s in SENARYOLAR})
            m.update({k.replace("val_", "test_", 1): v for k, v in om.items()})
        m["alt_grup"] = {f"ap50_{c}": t["ap50_sinif"].get(c) for c in SINIFLAR
                         if isinstance(t["ap50_sinif"].get(c), float) and math.isfinite(t["ap50_sinif"][c])}

    def sonlu(v):
        return isinstance(v, dict) or (v is not None and not isinstance(v, str) and math.isfinite(float(v)))
    m = {k: v for k, v in m.items() if k == "cihaz" or sonlu(v)}
    if a.mod == "duman":
        assert not any(k.startswith(("test", "val_map")) for k in m), "duman'da mAP/test anahtarı olamaz"
    atomik_json(run_dir / "metrics.json", m)
    if a.mod == "test":
        atomik_json(run_dir / "test_kilitli.json", {"uyari": "K5 kilitli test — DAMSDet yayımlı ağırlık, bir kez", **m})
        print(f"[damsdet_kos] TEST: mAP50={m.get('test_map50', m.get('k5_map50', float('nan'))):.2f} mAP50:95={m.get('test_map5095', float('nan')):.2f} "
              f"mPC={m.get('test_map50_bozulma_ort', float('nan')):.2f}", flush=True)
    else:
        print(f"[damsdet_kos] DUMAN tamam: {json.dumps({k: v for k, v in m.items() if k.startswith('duman_') and '__' not in k}, ensure_ascii=False)}", flush=True)
    ayar["bitis"] = simdi()
    ayar["toplam_sn"] = round(time.time() - t0, 1)
    atomik_json(run_dir / "kosum_ayar.json", ayar)
    atomik_json(progress, {"adim": len(S), "asama": "bitti", "zaman": simdi()})


if __name__ == "__main__":
    main()
