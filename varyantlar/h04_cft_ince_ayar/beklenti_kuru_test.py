# -*- coding: utf-8 -*-
"""H04 beklenti KURU doğrulaması (yalnız stdlib; gerçek betikler, sahte koşumlar, geçici kök — WS/runs'a dokunmaz).

1. Üretici (kuyruk/uret_k4_h04_beklenti.py): sahte CFT taban (k3-cft-v2 s0/s1/s2) → beklenti; değerler formülle mi
   (MDE = max(1.3, 3.04·σ), geçerlilik = temiz_s0 − 3.0); DUR durumları: 2 seed rc=0, k4-h04 koşumu zaten var, dosya zaten var.
2. Senaryolar (her biri ayrı geçici kökte): yerleşik aşama kapısı (SK beklenti_kontrol.py, kuyruk.py'nin çağırdığı) +
   ön-kapı (on_kapi.kontrol → beklenti_ozel.py --asama 2, aşama-3 satırlarının yaptığı) → "s1/s2 eğitilir mi?";
   aşama 3 özel kapı (tavan İHLAL / öldürme göstergesi UYARI).
3. beklenti_ozel.py geriye uyumu: ESKİ sürüm (--eski) ile YENİ sürüm mevcut beklenti dosyalarında (k4-h02, k4-h01, k3-cft-v2)
   sahte koşumlarla AYNI rapor ve çıkış kodu (zaman damgası satırı hariç).
Çıktı: duman/beklenti_kuru_test_sonuc.json. Çıkış 0 = hepsi beklendiği gibi.
Kullanım: <python> varyantlar/h04_cft_ince_ayar/beklenti_kuru_test.py [--eski <eski beklenti_ozel.py>] [--sk <SK scripts>]
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
SK_VARS = WS / "tools"
sys.path.insert(0, str(BURADA))
import on_kapi  # noqa: E402

PY = sys.executable
URET = WS / "kuyruk" / "uret_k4_h04_beklenti.py"
SAYAC = [0]
SENARYO8 = ["temiz", "rgb_karartma", "ir_karartma", "paket_kaybi_p30", "paket_kaybi_p50", "gurultu", "bulaniklik", "sis",
            "ir_kontrast_kaybi"]
PARAM = 206225635


def metrik(temiz, rgb, ir, p30=None, p50=None, epoch=150.0, p_d=0.0, md=(0.0, 0.0), son_epoch=20, gec=39.0, foto=None,
           tutma_rgb=None):
    p30 = temiz * 0.7 if p30 is None else p30
    p50 = temiz * 0.6 if p50 is None else p50
    foto = foto if foto is not None else [temiz * 0.3, temiz * 0.4, temiz * 0.9, temiz * 0.85]
    S = dict(zip(SENARYO8, [temiz, rgb, ir, p30, p50] + foto))
    m = {"val_map50": temiz, "val_map5095": temiz / 2, "param_sayisi": PARAM, "epoch_sure_sn": epoch, "son_epoch": son_epoch,
         "gecikme_ms": gec, "p_d": p_d, "md_oran_rgb": md[0], "md_oran_ir": md[1], "md_oran_ikisi": 0.0,
         "md_oran_toplam": md[0] + md[1], "cihaz": "SAHTE L4"}
    for s in SENARYO8[1:]:
        m[f"val_map50__{s}"] = S[s]
        m[f"val_tutma__{s}"] = S[s] / temiz
    if tutma_rgb is not None:
        m["val_tutma__rgb_karartma"] = tutma_rgb
    m["val_map50_ddil_ort"] = (rgb + ir + p30 + p50) / 4
    m["val_map50_bozulma_ort"] = sum(S[s] for s in SENARYO8[1:]) / 8
    m["val_map50_karartma_ort"] = (rgb + ir) / 2
    m["val_map50_paket_ort"] = (p30 + p50) / 2
    m["val_tutma_karartma_ort"] = m["val_map50_karartma_ort"] / temiz
    return m


def kosum(kok, kuyruk, varyant, seed, asama, m, rc=0):
    SAYAC[0] += 1
    d = kok / "runs" / f"20261208-{SAYAC[0]:06d}_{varyant}_s{seed}"
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"run_id": d.name, "varyant": varyant, "seed": str(seed), "kuyruk": kuyruk,
                                               "asama": asama}), encoding="utf-8")
    (d / ".done").write_text(json.dumps({"rc": rc, "sure_sn": 3600.0, "metrics_var": rc == 0 and m is not None,
                                         "metrics": m if rc == 0 else None}), encoding="utf-8")


TABAN = {0: (40.0, 8.0, 30.0, 20.0), 1: (41.0, 8.5, 30.5, 20.6), 2: (39.5, 7.8, 29.6, 19.4)}   # temiz, rgb, ir, ddil hedefi


def taban_yaz(kok, seedler=(0, 1, 2), rc1=0):
    for s in seedler:
        t, r, i, d = TABAN[s]
        p = 4 * d - r - i   # p30 + p50 → DDIL = d
        kosum(kok, "k3-cft-v2", "cft", s, 3, metrik(t, r, i, p30=p * 0.55, p50=p * 0.45, epoch=157.0),
              rc=(rc1 if s == 1 else 0))


def kok_hazirla(t):
    kok = Path(t)
    for d in ("runs", "kuyruk", "sonuclar"):
        (kok / d).mkdir(parents=True, exist_ok=True)
    return kok


def uret(kok, *ek):
    r = subprocess.run([PY, str(URET), "--kok", str(kok), *ek], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout + r.stderr


def kontrol(kok, sk, asama):
    r = subprocess.run([PY, str(sk / "beklenti_kontrol.py"), "--kok", str(kok), "--kuyruk", "k4-h04", "--asama", str(asama)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout


def ozel(kok, asama, betik=WS / "scripts" / "beklenti_ozel.py", beklenti="kuyruk/k4-h04.beklenti.json",
         kuyruklar="k4-h04,k3-cft-v2"):
    r = subprocess.run([PY, str(betik), "--kok", str(kok), "--beklenti", beklenti, "--kuyruklar", kuyruklar, "--asama", str(asama)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, r.stdout


def ihlal_satirlari(cikti):
    return [ln for ln in cikti.splitlines() if ("İHLAL" in ln and ln.startswith("|") and "kural" not in ln.split("|")[1])
            or ("UYARI" in ln and ln.startswith("|") and "veri" not in ln)][:12]


def kol(temiz, kar_rgb, kar_ir, a=True, **k):
    return metrik(temiz, kar_rgb, kar_ir, p_d=0.30 if a else 0.0, md=(0.15, 0.15) if a else (0.0, 0.0), **k)


def senaryo_kos(sk, ad, s0, tam=None, b_rc=0):
    """s0 = (A_s0 metrik, B_s0 metrik); tam = {seed: (A, B)} aşama 3 (verilirse aşama 3 kapıları da koşar)."""
    with tempfile.TemporaryDirectory() as t:
        kok = kok_hazirla(t)
        taban_yaz(kok)
        rc_u, out_u = uret(kok)
        assert rc_u == 0, out_u
        kosum(kok, "k4-h04", "cft_ft20_md_duman", 0, 1, kol(30.0, 10.0, 25.0, son_epoch=2))
        kosum(kok, "k4-h04", "cft_ft20_duman", 0, 1, kol(30.5, 9.0, 24.0, a=False, son_epoch=2))
        k1, _ = kontrol(kok, sk, 1)
        kosum(kok, "k4-h04", "cft_ft20_md", 0, 2, s0[0])
        kosum(kok, "k4-h04", "cft_ft20", 0, 2, s0[1], rc=b_rc)
        k2, o2 = kontrol(kok, sk, 2)
        g, rc_o, oo = on_kapi.kontrol(kok, python=PY)
        sonuc = {"a1_kontrol_rc": k1, "a2_kontrol_rc": k2, "a2_onkapi_rc": rc_o,
                 "s1_s2_egitilir": k2 not in (2, 3) and g,
                 "a2_bulgular": ihlal_satirlari(o2) + ihlal_satirlari(oo)}
        if tam and sonuc["s1_s2_egitilir"]:
            for s, (ma, mb) in tam.items():
                kosum(kok, "k4-h04", "cft_ft20_md", s, 3, ma)
                kosum(kok, "k4-h04", "cft_ft20", s, 3, mb)
            k3, o3 = kontrol(kok, sk, 3)
            r3, oo3 = ozel(kok, 3)
            sonuc.update({"a3_kontrol_rc": k3, "a3_ozel_rc": r3, "a3_bulgular": ihlal_satirlari(o3) + ihlal_satirlari(oo3)})
        return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eski", default=None, help="eski beklenti_ozel.py (geriye uyum testi)")
    ap.add_argument("--sk", default=str(SK_VARS))
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sk = Path(a.sk)
    R, tum_ok = {}, True

    def kayit(ad, ok, d):
        nonlocal tum_ok
        tum_ok &= bool(ok)
        R[ad] = {"beklendigi_gibi": bool(ok), **d}
        print(f"{ad:<34} {'OK ' if ok else 'HATA'} {json.dumps(d, ensure_ascii=False)[:600]}", flush=True)

    # ---------------- 1. üretici
    with tempfile.TemporaryDirectory() as t:
        kok = kok_hazirla(t)
        taban_yaz(kok)
        rc, out = uret(kok)
        B = json.loads((kok / "kuyruk" / "k4-h04.beklenti.json").read_text(encoding="utf-8")) if rc == 0 else {}
        import statistics
        sig = statistics.stdev([20.0, 20.6, 19.4])
        mde_bek = max(1.3, 3.04 * sig)
        tb = B.get("taban", {})
        gec = [r for r in B.get("ozel_kurallar", []) if r.get("varyant") == "cft_ft20" and r.get("metrik") == "val_map50"
               and 2 in r.get("asamalar", [])]
        mde_kural = [r for r in B.get("ozel_kurallar", []) if r.get("metrik") == "val_map50_ddil_ort" and r.get("seviye") == "UYARI"
                     and r.get("referans") == "cft_ft20"]
        ok = (rc == 0 and abs(tb["MDE_DDIL"]["deger"] - mde_bek) < 1e-4 and abs(tb["gecerlilik_alt_sinir"]["deger"] - 37.0) < 1e-6
              and gec and abs(gec[0]["alt"] - 37.0) < 1e-6 and mde_kural and abs(mde_kural[0]["alt"] - mde_bek) < 1e-4
              and tb["param_sayisi"] == PARAM and all(r.get("kaynak") for r in B["ozel_kurallar"]))
        kayit("uretici_degerler", ok, {"rc": rc, "sigma": tb.get("sigma_DDIL"), "MDE": tb.get("MDE_DDIL", {}).get("deger"),
                                       "MDE_beklenen": round(mde_bek, 6), "gecerlilik_alt": tb.get("gecerlilik_alt_sinir"),
                                       "ozel_kural_sayisi": len(B.get("ozel_kurallar", []))})
        rc2, out2 = uret(kok)
        kayit("uretici_var_olan_dosya_DUR", rc2 == 2 and "zaten var" in out2, {"rc": rc2})
    with tempfile.TemporaryDirectory() as t:
        kok = kok_hazirla(t)
        taban_yaz(kok, rc1=1)
        rc, out = uret(kok)
        kayit("uretici_2_seed_rc0_DUR", rc == 2 and not (kok / "kuyruk" / "k4-h04.beklenti.json").exists() and "3 seed" in out,
              {"rc": rc, "mesaj": out.strip().splitlines()[0][:160]})
    with tempfile.TemporaryDirectory() as t:
        kok = kok_hazirla(t)
        taban_yaz(kok, seedler=(0, 1))
        rc, out = uret(kok)
        kayit("uretici_eksik_seed_DUR", rc == 2, {"rc": rc})
    with tempfile.TemporaryDirectory() as t:
        kok = kok_hazirla(t)
        taban_yaz(kok)
        kosum(kok, "k4-h04", "cft_ft20_md_duman", 0, 1, kol(30.0, 10.0, 25.0, son_epoch=2))
        rc, out = uret(kok)
        kayit("uretici_h04_kosumu_var_DUR", rc == 2 and "M1" in out, {"rc": rc})

    # ---------------- 2. senaryolar (taban s0: temiz 40.0 → geçerlilik alt 37.0; MDE ≈ 1.824)
    B0 = kol(39.6, 8.2, 29.8, a=False)                     # Kol B s0 ≈ taban
    tam_iyi = {1: (kol(40.0, 15.0, 33.0, p30=29.0, p50=25.0), kol(40.5, 8.6, 30.2, a=False)),
               2: (kol(39.0, 14.5, 32.0, p30=28.5, p50=24.5), kol(39.4, 7.9, 29.4, a=False))}
    S = {
        "NOMINAL_etki_var": (dict(s0=(kol(39.2, 15.5, 33.0, p30=28.6, p50=24.8), B0), tam=tam_iyi),
                             lambda r: r["s1_s2_egitilir"] and r["a3_kontrol_rc"] in (0, 1) and r["a3_ozel_rc"] == 0),
        "ETKISIZ": (dict(s0=(kol(39.5, 8.4, 30.0), B0)), lambda r: not r["s1_s2_egitilir"] and r["a2_onkapi_rc"] == 2),
        "ESIK_ALTI_s0_karartma_+1.8": (dict(s0=(kol(39.5, 10.0, 31.6), B0)),
                                       lambda r: not r["s1_s2_egitilir"] and r["a2_onkapi_rc"] == 2),
        "ESIK_ALTI_Dbar_karartma_<3_UYARI": (dict(s0=(kol(39.5, 11.0, 31.8), B0),   # s0 Δkar +2.4 geçer
                                                  tam={1: (kol(40.3, 11.0, 32.6), kol(40.5, 8.6, 30.2, a=False)),
                                                       2: (kol(39.2, 10.4, 31.7), kol(39.4, 7.9, 29.4, a=False))}),
                                             lambda r: r["s1_s2_egitilir"] and r["a3_ozel_rc"] == 1
                                             and any("ÖLDÜR (i)" in x for x in r["a3_bulgular"])),
        "TEMIZ_KORUMA_s0_-2.6": (dict(s0=(kol(37.0, 15.0, 33.0), B0)), lambda r: not r["s1_s2_egitilir"]),
        "TEMIZ_KORUMA_Dbar_-1.4_UYARI": (dict(s0=(kol(38.1, 15.0, 33.0), B0),
                                              tam={1: (kol(39.1, 15.2, 33.0), kol(40.5, 8.6, 30.2, a=False)),
                                                   2: (kol(38.1, 14.6, 32.0), kol(39.4, 7.9, 29.4, a=False))}),
                                         lambda r: r["s1_s2_egitilir"] and r["a3_ozel_rc"] == 1
                                         and any("ÖLDÜR (iii)" in x for x in r["a3_bulgular"])),
        "TAVAN_a_tutma_0.95": (dict(s0=(kol(39.0, 36.0, 38.1), B0)), lambda r: not r["s1_s2_egitilir"]),
        "TAVAN_b_rgb_karartma_tutma>1": (dict(s0=(kol(39.2, 15.5, 33.0, tutma_rgb=1.02), B0)),
                                         lambda r: not r["s1_s2_egitilir"] and r["a2_kontrol_rc"] == 2),
        "TAVAN_d_DDIL_+20": (dict(s0=(kol(39.4, 26.0, 37.0, p30=37.0, p50=36.0), kol(39.6, 8.2, 29.8, p30=10.0, p50=8.0, a=False))),
                             lambda r: not r["s1_s2_egitilir"] and r["a2_kontrol_rc"] in (0, 1) and r["a2_onkapi_rc"] == 2),
        "GECERLILIK_B_temiz<taban-3": (dict(s0=(kol(35.8, 12.0, 30.0), kol(36.5, 7.0, 27.0, a=False))),
                                       lambda r: not r["s1_s2_egitilir"] and r["a2_onkapi_rc"] == 2),
        "GECERLILIK_epoch_orani_1.6": (dict(s0=(kol(39.2, 15.5, 33.0, epoch=232.0), kol(39.6, 8.2, 29.8, a=False, epoch=145.0))),
                                       lambda r: not r["s1_s2_egitilir"] and r["a2_kontrol_rc"] in (0, 1)),
        "TEK_SEED_YUKSEK_Dbar_OK": (dict(s0=(kol(39.6, 15.5, 33.0), B0),
                                         tam={1: (kol(44.1, 16.0, 34.0), kol(40.5, 8.6, 30.2, a=False)),
                                              2: (kol(39.4, 14.5, 32.0), kol(39.4, 7.9, 29.4, a=False))}),
                                    lambda r: r["s1_s2_egitilir"] and r["a3_kontrol_rc"] in (0, 1) and r["a3_ozel_rc"] in (0, 1)
                                    and not any("İHLAL" in x for x in r["a3_bulgular"])),
        "EKSIK_VERI_B_s0_coktu": (dict(s0=(kol(39.2, 15.5, 33.0), B0), b_rc=1),
                                  lambda r: not r["s1_s2_egitilir"] and r["a2_kontrol_rc"] == 2 and r["a2_onkapi_rc"] == 2),
        "PLASEBO_dropout_devrede_degil": (dict(s0=(dict(B0, p_d=0.30), B0)),
                                          lambda r: not r["s1_s2_egitilir"] and r["a2_kontrol_rc"] == 2),
    }
    for ad, (girdi, beklenen) in S.items():
        r = senaryo_kos(sk, ad, **girdi)
        kayit(ad, beklenen(r), r)

    # ---------------- 3. beklenti_ozel geriye uyum (eski ↔ yeni, mevcut beklenti dosyaları)
    if a.eski:
        with tempfile.TemporaryDirectory() as t:
            kok = kok_hazirla(t)
            for ad in ("k4-h02", "k4-h01", "k3-cft-v2"):
                shutil.copy2(WS / "kuyruk" / f"{ad}.beklenti.json", kok / "kuyruk" / f"{ad}.beklenti.json")
            for s in (0, 1, 2):
                kosum(kok, "k4-h01", "yolov8_dual_md", s, 2 if s == 0 else 3, metrik(35.0 + s, 30.0, 22.0, epoch=30.9, gec=11.5))
                kosum(kok, "k4-h02", "yolov8_dual_kapi", s, 2 if s == 0 else 3, metrik(35.5 + s, 31.0, 23.5, epoch=33.0, gec=12.0))
                kosum(kok, "k3-yolo-v3", "yolov8_rgb", s, 2, metrik(25.9, 0.5, 0.2))
                kosum(kok, "k3-yolo-v3", "yolov8_ir", s, 2, metrik(31.8, 0.3, 0.4))
                kosum(kok, "k3-cft-v2", "cft", s, 3, metrik(40.0 + s, 8.0, 30.0))
            esit = {}
            for ad, kq in (("k4-h02", "k4-h02,k4-h01,k3-yolo-v3"), ("k4-h01", "k4-h01,k3-yolo-v3"), ("k3-cft-v2", "k3-cft-v2,k3-yolo-v3")):
                for asama in (1, 2, 3):
                    cikti = {}
                    for surum, betik in (("eski", Path(a.eski)), ("yeni", WS / "scripts" / "beklenti_ozel.py")):
                        rc, out = ozel(kok, asama, betik, f"kuyruk/{ad}.beklenti.json", kq)
                        cikti[surum] = (rc, [ln for ln in out.splitlines() if not ln.startswith("*")])
                    esit[f"{ad}/a{asama}"] = cikti["eski"] == cikti["yeni"]
        kayit("beklenti_ozel_geriye_uyum", all(esit.values()), esit)

    (BURADA / "duman").mkdir(exist_ok=True)
    R["hepsi_beklendigi_gibi"] = tum_ok
    (BURADA / "duman" / "beklenti_kuru_test_sonuc.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SONUÇ:", "HEPSİ BEKLENDİĞİ GİBİ" if tum_ok else "BEKLENMEYEN VAR", "→", BURADA / "duman" / "beklenti_kuru_test_sonuc.json")
    return 0 if tum_ok else 1


if __name__ == "__main__":
    sys.exit(main())
