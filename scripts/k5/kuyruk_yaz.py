# -*- coding: utf-8 -*-
"""K5 kuyruklarını yazar — ÖNCE beklenti (ön-kayıt), SONRA satırlar (SK kuyruk.py ekle). Koşum BAŞLATMAZ.
  k5-m3fd-test   yerel GTX 1650: a1 val dumanı (m3fd_duman 32 kare) · a3 kilitli test (model / kâhin / kodek)
  k5-d5-val      yerel GTX 1650: H04 D5 best.pt ikincil satırı, YALNIZ val (kilit gerekmez)
  k5-damsdet-v2  yerel GTX 1650 (Paddle): a1 resmî + ortak geometri dumanı · a3 resmî/ortak/kodek test + OOD
  k5-ood         Colab L4: a1 val dumanı (pakette m3fd_duman/val) · a3 FLIR/LLVIP sıfır-atış (katman A, sonra B)
Satırlarda DDIL_TEST_KILIDI YOK: ortamı şef kuyruğu başlatırken verir; ayrıca kuyruk/K5_TEST_KILIDI.json belirteci gerekir.
Aralık türetimi (kaynak alanlarında): alt = val ort − 8 (≈ 3 × val blok-bootstrap SD 2.6, sonuclar/tahlil-*); üst = YOLO ailesi 82.5
(rastgele 8:2 sızıntılı kalibrasyon, K3) / CFT ailesi 80.2 (DAMSDet SOTA, Guo vd. 2024 T1). Val→test kayması yukarı yönlü beklenir
(CFT literatür testi 68.2 ↔ bizim val 41.7; teşhis: val segmentleri zor) → üst sınırlar geniş, ihlal = sızıntı/protokol soruşturması.
Kullanım: env/.venv/Scripts/python.exe scripts/k5/kuyruk_yaz.py [--sadece <ad>]
"""
import argparse
import json
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import k5_modeller as KM  # noqa: E402

SK = WS / "tools" / "kuyruk.py"
PY = (WS / "env" / ".venv" / "Scripts" / "python.exe").as_posix()
PP = (WS / "env" / ".venv-paddle" / "Scripts" / "python.exe").as_posix()
KOPRU = "scripts/k5/k5_degerlendir.py"
YOLO_UST, CFT_UST = 82.5, 80.2
KAY_UST = {"yolo": "üst 82.5 = YOLOv8n dual rastgele 8:2 (sızıntılı) kalibrasyon K3 — sahne testi bunu aşamaz",
           "cft": "üst 80.2 = DAMSDet M3FD mAP50 (Guo vd. 2024 T1, SOTA) — CFT ailesi bunu aşamaz"}
ANA_SURE = {"yolo": 0.071, "cft": 0.21}   # s/kare/senaryo, GTX 1650 (eval_ozet ölçümleri, H11/H15 2026-12-09)


def val_ort(run_adlari, anahtar):
    v = []
    for r in run_adlari:
        p = WS / "runs" / r / "metrics.json"
        if p.exists():
            m = json.loads(p.read_text(encoding="utf-8"))
            if anahtar in m:
                v.append(float(m[anahtar]))
    return (st.mean(v), len(v)) if v else (None, 0)


def model_val(model):
    runs = [M["run"] for M in KM.MODELLER.values() if M["model"] == model and M["run"]]
    return val_ort(runs, "val_map50"), runs


def aile(model):
    return "cft" if KM.MODELLER[f"{model}_s0"]["rakip"] == "cft" else "yolo"


def ekle(ad, varyant, seed, etiket, asama, komut, gpu=True, dk=60, kural=None, hipotez=None, ebeveyn=None):
    c = [PY, str(SK), "--kok", str(WS), "ekle", ad, "--varyant", varyant, "--seed", str(seed), "--etiket", etiket,
         "--asama", str(asama), "--zaman-siniri-dk", str(int(dk))]
    if gpu:
        c.append("--gpu-zorunlu")
    if kural:
        c += ["--kural", json.dumps(kural)]
    if hipotez:
        c += ["--hipotez", hipotez]
    if ebeveyn:
        c += ["--ebeveyn", ebeveyn]
    r = subprocess.run(c + ["--"] + komut, cwd=str(WS), capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit(f"ekle başarısız: {r.stderr[-400:]}")


def yaz_beklenti(ad, B):
    p = WS / "kuyruk" / f"{ad}.beklenti.json"
    j = WS / "kuyruk" / f"{ad}.jsonl"
    if p.exists() or j.exists():
        raise SystemExit(f"{ad}: kuyruk/beklenti zaten var — ön-kayıt üzerine yazılmaz (yeni ad: {ad}-v2)")
    B = {"_aciklama": B.pop("_aciklama"), "_yazim": time.strftime("%Y-%m-%dT%H:%M:%S") + " (deney-yürütücü; koşumdan ÖNCE, test görülmeden)",
         "metrik": "k5_map50", "yon": "max", **B}
    p.write_text(json.dumps(B, ensure_ascii=False, indent=1), encoding="utf-8")


KURAL = {"nan_kes": True, "sabit_sn": 1800}
KURAL_SARMAL = {"nan_kes": True}   # H13/H15 sarmalayıcıları progress.json'u iç dizine yazar → yalnız zaman sınırı


def dk(n_kare, n_sen, a, kat=3.0, ek=3):
    return max(15, round(n_kare * n_sen * ANA_SURE[a] / 60 * kat + ek))


# ======================================================================= k5-m3fd-test
def m3fd_test():
    ad = "k5-m3fd-test"
    R1, R3 = [], [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 60}, {"tur": "farkli_seedler_farkli"}, {"tur": "kollar_farkli"},
                  {"tur": "ikincil_aralik", "metrik": "k5_n_goruntu", "alt": 831, "ust": 831, "kaynak": "data/splits/m3fd_sahne_test.txt (831)"},
                  {"tur": "ikincil_aralik", "metrik": "test_tutma__paket_kaybi_p50", "alt": 0.0, "ust": 0.95,
                   "kaynak": "literatur-cipa §6 tavan kuralı 2 (k3/k4 kuyruklarıyla aynı)"},
                  {"tur": "ikincil_aralik", "metrik": "test_rpc", "alt": 0.0, "ust": 0.95,
                   "kaynak": "Michaelis vd. 2019: bozulmada temizin %30–60'ı; val en yüksek rpc 0.70 (H05 s0) → 0.95 üstü görülmemiş"}]
    satir = []   # (varyant, seed, etiket, asama, komut, gpu, dk, kural, hipotez, ebeveyn)
    # ---- aşama 1: val dumanı (32 kare; kilit gerekmez)
    for m, kume in (("dual_s0", "tam"), ("kolA_s0", "dolgu"), ("h02_s0", "dolgu")):
        satir.append((f"k5_duman_{m.split('_')[0]}", 0, f"K5 köprü dumanı {m} · m3fd_duman val 32 kare · {kume}", 1,
                      [PY, KOPRU, "model", "--model", m, "--veri", "m3fd_val", "--bolum-dir", "data/m3fd_duman/val", "--senaryolar",
                       kume, "--cihaz", "cuda:0", "--run-dir", "{RUN_DIR}"], True, 15, KURAL, None, None))
    satir.append(("k5_duman_kahin", 0, "K5 köprü dumanı H13 kâhin h01 s0 K0 · m3fd_duman val 32 kare", 1,
                  [PY, KOPRU, "kahin", "--model", "h01", "--seed", "0", "--kol", "K0", "--veri", "m3fd_val", "--bolum-dir",
                   "data/m3fd_duman/val", "--cihaz", "cuda:0", "--run-dir", "{RUN_DIR}"], True, 15, KURAL_SARMAL, "H13", None))
    R1 = [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 4},
          {"tur": "aralik", "alt": 5.0, "ust": 90.0, "kaynak": "CPU köprü dumanı 2026-12-09 (aynı 32 kare): h02_s0 temiz 37.50, kolA_s0 38.32, "
           "h01_s0 K0 p50 30.92; GPU↔CPU farkı ≤ 0.13 (H11 d1) → [5, 90] yalnız mekanik (çökme/0/NaN yakalayıcı)"}]
    # ---- aşama 3: test
    def model_satiri(m, s):
        M = KM.MODELLER[f"{m}_s{s}"]
        n = len(KM.senaryolar(M["senaryo_kumesi"]))
        a = aile(m)
        return (f"k5_{m}-test", s, f"K5 TEST {m} s{s} ({M['grup']}) · M3FD sahne/test 831 × {n} senaryo ({M['senaryo_kumesi']}) · "
                f"+ segment-ayrık 456/340 alt kümeleri", 3,
                [PY, KOPRU, "model", "--model", f"{m}_s{s}", "--veri", "m3fd_test", "--cihaz", "cuda:0", "--run-dir", "{RUN_DIR}"],
                True, dk(831, n, a), KURAL, M["grup"].split("_")[0] if M["grup"].startswith("H") else None, M["run"])
    sira_a = ["dual", "rgb", "ir", "h01", "kolA", "kolB", "cft"]
    sira_b = ["h07N", "h07D", "h07tani", "h02", "h05"]
    for m in sira_a:
        for s in (0, 1, 2):
            satir.append(model_satiri(m, s))
    for mo in KM.KAHIN["modeller"]:
        for kol in KM.KAHIN["kollar"]:
            for s in KM.KAHIN["seedler"]:
                satir.append((f"k5_kahin_{mo}_{kol}-test", s, f"K5 TEST H13 kâhin yan bilgi {mo} s{s} {kol} · 6 paket senaryosu", 3,
                              [PY, KOPRU, "kahin", "--model", mo, "--seed", str(s), "--kol", kol, "--veri", "m3fd_test", "--cihaz",
                               "cuda:0", "--run-dir", "{RUN_DIR}"], True, dk(831, 6, "yolo", 4), KURAL_SARMAL, "H13", None))
    for boru in ("yolo", "cft"):
        satir.append((f"k5_kodek_hazirla_{boru}-test", 0, f"K5 TEST H15 kodek önbelleği {boru} borusu (831 kare, 24 EME segmenti, Kol Z = Z-a) — "
                      "CPU/FFmpeg, model yok", 3, [PY, KOPRU, "kodek-hazirla", "--boru", boru, "--veri", "m3fd_test", "--cihaz", "cpu",
                                                  "--run-dir", "{RUN_DIR}"], False, 60, None, "H15", None))
    for mo in KM.KODEK["modeller"]:
        for s in KM.KODEK["seedler"]:
            a = aile(mo)
            satir.append((f"k5_kodek_{mo}-test", s, f"K5 TEST H15 gerçek kodek {mo} s{s} · 7 kodek senaryosu", 3,
                          [PY, KOPRU, "kodek", "--model", f"{mo}_s{s}", "--veri", "m3fd_test", "--cihaz", "cuda:0", "--run-dir",
                           "{RUN_DIR}"], True, dk(831, 7, a, 4), KURAL_SARMAL, "H15", None))
    for k in KM.KODEK["ek"]:
        satir.append((f"k5_kodek_{k.split('_')[0]}-test", int(k[-1]), f"K5 TEST H15 gerçek kodek {k} (H05 negatif, n=1)", 3,
                      [PY, KOPRU, "kodek", "--model", k, "--veri", "m3fd_test", "--cihaz", "cuda:0", "--run-dir", "{RUN_DIR}"],
                      True, dk(831, 7, "yolo", 4), KURAL_SARMAL, "H15", None))
    for s in KM.KODEK["kahin"]["seedler"]:
        satir.append(("k5_kodek_kahin_K0-test", s, f"K5 TEST H15 kodek × H13 kâhin K0 h01 s{s}", 3,
                      [PY, KOPRU, "kodek-kahin", "--seed", str(s), "--kol", "K0", "--veri", "m3fd_test", "--cihaz", "cuda:0",
                       "--run-dir", "{RUN_DIR}"], True, dk(831, 6, "yolo", 4), KURAL_SARMAL, "H15", None))
    for m in sira_b:
        for s in (0, 1, 2):
            satir.append(model_satiri(m, s))
    # ---- aralıklar (varyant başına; val kaynaklı)
    for m in sira_a + sira_b:
        (o, n), runs = model_val(m)
        a = aile(m)
        R3.append({"tur": "aralik", "varyant": f"k5_{m}-test", "alt": round(o - 8, 2), "ust": YOLO_UST if a == "yolo" else CFT_UST,
                   "kaynak": f"alt = val temiz ort {o:.2f} (n={n}; runs {', '.join(r[:15] for r in runs)}) − 8 (3 × blok-bootstrap SD 2.6); "
                             + KAY_UST[a]})
    R3.append({"tur": "aralik", "varyant": "k5_cft-test", "alt": 66.2, "ust": 70.2,
               "kaynak": "CFT replikasyon çıpası: Qingyun vd. CFT M3FD sahne testi mAP50 68.2 (DAMSDet T1 aktarımı) ± 2.0 (literatur-cipa §3)"})
    for mo in KM.KAHIN["modeller"]:
        for kol in KM.KAHIN["kollar"]:
            runs = [r.name for r in (WS / "runs").glob(f"*_h13_{mo}_{kol}_s*")]
            o, n = val_ort(runs, "val_map50__paket_kaybi_p50")
            R3.append({"tur": "aralik", "varyant": f"k5_kahin_{mo}_{kol}-test", "alt": round(o - 8, 2), "ust": YOLO_UST,
                       "kaynak": f"k5_map50 = p50 mAP50; val ort {o:.2f} (n={n}, runs *_h13_{mo}_{kol}_s*) − 8; {KAY_UST['yolo']}"})
    for mo in KM.KODEK["modeller"] + ["h05"]:
        runs = [r.name for r in (WS / "runs").glob(f"*_h15_{mo}_s*") if r.name.rsplit("_", 1)[1] in ("s0", "s1", "s2")
                and r.name.endswith(tuple(f"_h15_{mo}_s{i}" for i in range(3)))]
        o, n = val_ort(runs, "val_map50__kodek_temiz")
        a = aile(mo)
        R3.append({"tur": "aralik", "varyant": f"k5_kodek_{mo}-test", "alt": round(o - 8, 2), "ust": YOLO_UST if a == "yolo" else CFT_UST,
                   "kaynak": f"k5_map50 = kodek_temiz mAP50; val ort {o:.2f} (n={n}, runs *_h15_{mo}_s*) − 8; {KAY_UST[a]}"})
    runs = [r.name for r in (WS / "runs").glob("*_h15_kahin_K0_s*")]
    o, n = val_ort(runs, "val_map50__kodek_p50_U")
    R3.append({"tur": "aralik", "varyant": "k5_kodek_kahin_K0-test", "alt": round(o - 8, 2), "ust": YOLO_UST,
               "kaynak": f"k5_map50 = kodek_p50_U mAP50; val ort {o:.2f} (n={n}, runs *_h15_kahin_K0_s*) − 8; {KAY_UST['yolo']}"})
    yaz_beklenti(ad, {"_aciklama": "K5 M3FD kilitli test — finalist listesi sonuclar/k5-finalistler.md (k5-finalist-v1). a1 = val dumanı "
                      "(m3fd_duman/val 32 kare; kilit gerekmez). a3 = sahne/test 831 BİR KEZ (DDIL_TEST_KILIDI=ACIK + kuyruk/K5_TEST_KILIDI.json, "
                      "'-test' varyant). Kodek hazırlık satırları k5_map50 yazmaz (metrik değil; kapı: ihlal 0, 831 kare, Kol Z = Z-a, aksi rc≠0). "
                      "H05 s1/s2 satırları k4-h05b koşumları yerele işlenmeden 'bul' ile DURUR (rc≠0; diğer satırları etkilemez).",
                      "asama": {"1": {"aciklama": "köprü dumanı (val 32 kare)", "kurallar": R1},
                                "3": {"aciklama": "kilitli test", "kurallar": R3}}})
    for x in satir:
        ekle(ad, *x)
    return ad, satir


# ======================================================================= k5-d5-val
def d5_val():
    ad = "k5-d5-val"
    satir, R = [], [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 6}, {"tur": "farkli_seedler_farkli"}, {"tur": "kollar_farkli"}]
    for m in ("kolA", "kolB"):
        for s in (0, 1, 2):
            satir.append((f"k5_d5_{m}_best", s, f"H04 D5 ikincil satır (best.pt, seçim kuralı duyarlılığı; karar VERMEZ) {m} s{s} · val 420 × 9", 3,
                          [PY, KOPRU, "d5", "--model", f"{m}_s{s}_best", "--veri", "m3fd_val", "--cihaz", "cuda:0", "--run-dir", "{RUN_DIR}"],
                          True, dk(420, 9, "cft"), KURAL, "H04", KM.MODELLER[f"{m}_s{s}"]["run"]))
        (o, n), runs = model_val(m)
        R.append({"tur": "aralik", "varyant": f"k5_d5_{m}_best", "alt": round(o - 5, 2), "ust": round(o + 5, 2),
                  "kaynak": f"aynı koşumun last.pt val ort {o:.2f} (n={n}); best.pt repo-fitness ile temiz val'de seçildi → ≥ last beklenir, "
                            "±5 = ft20 (20 ep) eğrisinde val mAP50 salınımı (tahlil-H04 §3.4)"})
    yaz_beklenti(ad, {"_aciklama": "H04 D5 (k5-finalistler.md §7): best.pt ikincil satırı YALNIZ VAL; teste girmez. Kilit gerekmez.",
                      "asama": {"3": {"aciklama": "val duyarlılık", "kurallar": R}}})
    for x in satir:
        ekle(ad, *x)
    return ad, satir


# ======================================================================= k5-damsdet-v2
def damsdet_v2():
    ad = "k5-damsdet-v2"
    dkos = "scripts/damsdet_kos.py"
    kodek = ",".join(KM.KODEK["senaryolar"])
    S = []
    S.append(("damsdet_duman_resmi", 0, "DAMSDet resmî geometri dumanı (val 50 kare; mAP YOK; resmî okuyucu eşdeğerliği)", 1,
              [PP, dkos, "--mod", "duman", "--geometri", "resmi", "--seed", "0", "--run-dir", "{RUN_DIR}"], True, 20, KURAL, None, None))
    S.append(("damsdet_duman_ortak", 0, "DAMSDet ortak geometri dumanı (val 20 kare × tam 15 + kodek 7; mAP YOK)", 1,
              [PP, dkos, "--mod", "duman", "--geometri", "ortak", "--n-kare", "20", "--senaryolar",
               ",".join(KM.senaryolar("tam")) + "," + kodek, "--kodek-onbellek", "data/kodek_onbellek/yolo", "--seed", "0",
               "--run-dir", "{RUN_DIR}"], True, 25, KURAL, None, None))
    S.append(("damsdet_resmi-test", 0, "DAMSDet resmî geometri (replikasyon) · test 831 × 9", 3,
              [PP, dkos, "--mod", "test", "--geometri", "resmi", "--senaryolar", "ana", "--seed", "0", "--run-dir", "{RUN_DIR}"], True, 150, KURAL, None, None))
    S.append(("damsdet_ortak-test", 0, "DAMSDet ortak geometri (YOLO/CFT ile aynı bozulma noktası) · test 831 × 15 (tam)", 3,
              [PP, dkos, "--mod", "test", "--geometri", "ortak", "--senaryolar", "tam", "--seed", "0", "--run-dir", "{RUN_DIR}"], True, 240, KURAL, None, None))
    S.append(("damsdet_kodek-test", 0, "DAMSDet ortak geometri × H15 kodek (test YOLO önbelleği; k5-m3fd-test SONRASI) · 831 × 7", 3,
              [PP, dkos, "--mod", "test", "--geometri", "ortak", "--senaryolar", "kodek", "--seed", "0", "--run-dir", "{RUN_DIR}"], True, 120, KURAL, "H15", None))
    S.append(("k5_ood_ac_llvip", 0, "LLVIP test paketini sha256 doğrulayıp data/ood altına aç (CPU; görüntüye bakılmaz)", 3,
              [PY, "scripts/k5/ood_ac.py", "--veri", "llvip", "--run-dir", "{RUN_DIR}"], False, 20, None, None, None))
    for v, n in (("flir", 1013), ("llvip", 3463)):
        S.append((f"damsdet_{v}-test", 0, f"DAMSDet sıfır-atış OOD {v} test {n} × 9 (ortak geometri)", 3,
                  [PP, dkos, "--mod", "test", "--veri", v, "--geometri", "ortak", "--senaryolar", "ana", "--seed", "0", "--run-dir", "{RUN_DIR}"],
                  True, max(60, round(n * 9 * 0.35 / 60 * 2.5)), KURAL, None, None))
    R1 = [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 2},
          {"tur": "ikincil_aralik", "metrik": "duman_preds_bicim_ok", "alt": 9, "ust": 22, "kaynak": "her senaryo preds_<s>.json.gz ortak biçimde (resmî 9, ortak 22)"},
          {"tur": "ikincil_aralik", "metrik": "duman_resmi_esdeger", "alt": 1, "ust": 1, "kaynak": "damsdet_esdegerlik.py (yalnız resmî duman yazar)"},
          {"tur": "ikincil_aralik", "metrik": "duman_agirlik_eslesen_anahtar_orani", "alt": 1.0, "ust": 1.0, "kaynak": "yayımlı pdparams tam eşleşme"},
          {"tur": "ikincil_aralik", "metrik": "duman_c50_goruntu_disi", "alt": 0, "ust": 0, "kaynak": "kutular özgün piksel sınırında"},
          {"tur": "ikincil_aralik", "metrik": "duman_bozulma_etkili", "alt": 4, "ust": 21,
           "kaynak": "CPU dumanı 2026-12-09 (5 kare): 7 bozulmanın 5'i c50 sayısını değiştirdi; 20 karede en az 4 beklenir"}]
    R3 = [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 5}, {"tur": "kollar_farkli"},
          {"tur": "aralik", "varyant": "damsdet_resmi-test", "alt": 78.2, "ust": 82.2,
           "kaynak": "Guo vd. 2024 DAMSDet T1: M3FD mAP50 80.2 ± 2.0 (k5-damsdet ön-kaydıyla aynı; rakip-kurucu 2026-12-08)"},
          {"tur": "aralik", "varyant": "damsdet_ortak-test", "alt": 72.2, "ust": 82.2,
           "kaynak": "resmî aralık + alt pay −6: çift yeniden örnekleme (640×480 doğrusal → 640×640 kübik); 5-kare CPU dumanında resmî↔ortak "
                     "c50 kutu IoU ort 0.934 → küçük düşüş beklenir; resmîyi aşması beklenmez"},
          {"tur": "aralik", "varyant": "damsdet_kodek-test", "alt": 68.2, "ust": 82.2,
           "kaynak": "k5_map50 = kodek_temiz; ortak aralık − 4 (H.264 QP23 tüm-intra artefaktı; val'de YOLO kodek_temiz − temiz ≈ −1…−3, H15)"},
          {"tur": "aralik", "varyant": "damsdet_flir-test", "alt": 0.5, "ust": 80.0,
           "kaynak": "sıfır-atış OOD; FLIR alan içi CFT mAP50 78.7 (Qingyun vd. 2021) → M3FD ağırlığı bunu aşamaz; alt yalnız mekanik"},
          {"tur": "aralik", "varyant": "damsdet_llvip-test", "alt": 0.5, "ust": 97.6,
           "kaynak": "sıfır-atış OOD; LLVIP alan içi YOLOv5 IR mAP50 ≈ 94.6–97.6 (Jia vd. 2021) → aşılamaz; alt yalnız mekanik"},
          {"tur": "ikincil_aralik", "metrik": "test_map50__rgb_karartma", "alt": 30.0, "ust": 82.2,
           "kaynak": "Yang vd. 2025 Scarf-DETR T1: DAMSDet IR-only 44.4 (M3FD); OOD satırları da bu anahtarı yazar → geniş"},
          {"tur": "ikincil_aralik", "metrik": "test_tutma__paket_kaybi_p50", "alt": 0.0, "ust": 0.95, "kaynak": "literatur-cipa §6 tavan kuralı 2"}]
    yaz_beklenti(ad, {"_aciklama": "K5 DAMSDet v2 — eski k5-damsdet (rakip-kurucu, 2026-12-08) İPTAL: a1 duman satırı test_map50 yazmadığı için "
                      "aşama kapısı 'başarılı koşum yok' ile düşecekti ve şef 2026-12-09 'özgün ölçekte, YOLO/CFT ile aynı nokta' istedi. "
                      "Ana karşılaştırma = ortak geometri; resmî = replikasyon. Kodek satırı k5-m3fd-test'in test kodek önbelleğinden SONRA. "
                      "Test satırları DDIL_TEST_KILIDI=ACIK + K5_TEST_KILIDI.json ister. Ana anahtar k5_map50 (duman: senaryo sayısı).",
                      "asama": {"1": {"aciklama": "duman", "kurallar": R1}, "3": {"aciklama": "kilitli test + OOD", "kurallar": R3}}})
    for x in S:
        ekle(ad, *x)
    return ad, S


# ======================================================================= k5-ood (Colab)
def ood():
    ad = "k5-ood"
    S = []
    for m in ("dual_s0", "kolA_s0", "h02_s0"):
        S.append((f"k5_ood_duman_{m.split('_')[0]}", 0, f"K5 OOD köprü dumanı (L4) {m} · m3fd_duman val 32 kare × 9", 1,
                  ["python", KOPRU, "model", "--model", m, "--veri", "m3fd_val", "--bolum-dir", "data/m3fd_duman/val", "--senaryolar",
                   "ana", "--cihaz", "cuda:0", "--run-dir", "{RUN_DIR}"], True, 15, KURAL, None, None))
    katman_a = ["dual", "rgb", "ir", "h01", "cft", "kolA", "kolB"]
    katman_b = ["h02", "h05", "h07N", "h07D", "h07tani"]
    hiz = {("yolo", "flir"): 0.07, ("yolo", "llvip"): 0.09, ("cft", "flir"): 0.10, ("cft", "llvip"): 0.12}   # L4 s/kare/senaryo (K3/K4 eval_ozet)
    N = {"flir": 1013, "llvip": 3463}
    for katman in (katman_a, katman_b):
        for v in ("flir", "llvip"):
            for m in katman:
                a = aile(m)
                for s in (0, 1, 2):
                    S.append((f"k5_ood_{v}_{m}-test", s, f"K5 OOD sıfır-atış {v} {m} s{s} · {N[v]} × 9 ana senaryo "
                              f"({'katman A' if katman is katman_a else 'katman B'})", 3,
                              ["python", KOPRU, "model", "--model", f"{m}_s{s}", "--veri", v, "--cihaz", "cuda:0", "--run-dir", "{RUN_DIR}"],
                              True, max(20, round(N[v] * 9 * hiz[(a, v)] / 60 * 2.5 + 5)), KURAL, None, KM.MODELLER[f"{m}_s{s}"]["run"]))
    R1 = [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 3},
          {"tur": "aralik", "alt": 5.0, "ust": 90.0, "kaynak": "CPU köprü dumanı 2026-12-09 (aynı 32 kare): h02_s0 37.50, kolA_s0 38.32; yalnız mekanik"}]
    R3 = [{"tur": "sonlu"}, {"tur": "min_kosum", "n": 60}, {"tur": "farkli_seedler_farkli"}, {"tur": "kollar_farkli"},
          {"tur": "ikincil_aralik", "metrik": "test_tutma__paket_kaybi_p50", "alt": 0.0, "ust": 1.0,
           "kaynak": "OOD'de temiz değer küçük olabilir → yalnız ≤ 1 (bozulma temizden iyi olamaz; ±örnekleme gürültüsü küçük)"}]
    for v, ust, kay in (("flir", 80.0, "FLIR alan içi CFT mAP50 78.7 (Qingyun vd. 2021) → sıfır-atış aşamaz"),
                        ("llvip", 97.6, "LLVIP alan içi YOLOv5 IR mAP50 ≈ 94.6–97.6 (Jia vd. 2021) → sıfır-atış aşamaz")):
        for m in katman_a + katman_b:
            R3.append({"tur": "aralik", "varyant": f"k5_ood_{v}_{m}-test", "alt": 0.5, "ust": ust,
                       "kaynak": f"sıfır-atış; M3FD→{v} aktarım değeri literatürde yok → alt yalnız mekanik (0 = sınıf eşlemesi hatası); üst: {kay}"})
    yaz_beklenti(ad, {"_aciklama": "K5 OOD sıfır-atış (LLVIP test 3463, FLIR align_validation 1013) — Colab L4, k5-paket.zip. a1 = val dumanı "
                      "(pakette data/m3fd_duman/val). a3 = kilitli (DDIL_TEST_KILIDI=ACIK; defter yalnız Drive'da kuyruk/K5_TEST_KILIDI.json "
                      "varsa ortamı verir). Sıra: katman A (dual, rgb, ir, H01, CFT, Kol A, Kol B) FLIR→LLVIP, sonra katman B (H02, H05, H07). "
                      "FPPI K5 OOD kuralı (ortak sınıflar + iscrowd yok-sayma); ikinci mAP coco_cikar.json.",
                      "asama": {"1": {"aciklama": "köprü dumanı (L4)", "kurallar": R1}, "3": {"aciklama": "OOD kilitli", "kurallar": R3}}})
    for x in S:
        ekle(ad, *x)
    return ad, S


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sadece", default=None)
    a = ap.parse_args()
    for f in (m3fd_test, d5_val, damsdet_v2, ood):
        if a.sadece and f.__name__ != a.sadece:
            continue
        ad, S = f()
        top = sum(x[6] for x in S)
        print(f"{ad}: {len(S)} satır (a1 {sum(1 for x in S if x[3] == 1)}, a3 {sum(1 for x in S if x[3] == 3)}) · zaman sınırları toplamı {top} dk")


if __name__ == "__main__":
    main()
