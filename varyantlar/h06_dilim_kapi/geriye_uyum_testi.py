# -*- coding: utf-8 -*-
"""H06 + H07 geriye uyum testi — `scripts/rakip_kos.py` ESKİ (H06/H07 öncesi, duman/yedek/rakip_kos.py) ve YENİ sürümü
mevcut kollarda (cft, yolov8_dual/rgb/ir, yolov8_dual_md, yolov8_dual_kapi, yolov8_dual_md_dilim) bayt düzeyinde aynı mı?
H05'in testindeki sahte ortam (`varyantlar/h05_dilim_dropout/geriye_uyum_testi.py`: yukle, kos) İÇE AKTARILIR; yalnız
sahte alt süreç, yeni kolların yazdığı dosyaları da (md_sayim, kapi_ozdeslik, h07_yukleme) üretecek biçimde genişletilir.
Yeni kollar: yolov8_dual_md_dilim_kapi (H06), yolov8_dual_rgbcoco / _md, yolov8_rgb_coco (H07) — komutlar ve alanlar denetlenir.
Kullanım: env/.venv/Scripts/python.exe varyantlar/h06_dilim_kapi/geriye_uyum_testi.py [--eski ...]   Çıkış 0 = geçti.
"""
import argparse
import importlib
import json
import sys
import tempfile
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
sys.path.insert(0, str(WS))
T5 = importlib.import_module("varyantlar.h05_dilim_dropout.geriye_uyum_testi")


def kos(mod, argv, tmp):
    """T5.kos + yeni kolların eğitim dosyaları (sahte). Mevcut kollar için T5.kos ile aynı davranış."""
    orij = T5.kos

    def sar(m, a, t):
        eski_akit_kur = None
        return orij(m, a, t)
    # T5.kos içindeki akit'i kuran kodu değiştirmeden genişletmek için modül özniteliği akit'i sonradan sarıyoruz
    gercek_main = mod.main

    def main():
        akit = mod.akit

        def akit2(komut, cwd, log_on_ek, env=None):
            rc = akit(komut, cwd, log_on_ek, env)
            k = [str(x) for x in komut]
            if "--project" in k:
                e = Path(k[k.index("--project") + 1]) / k[k.index("--name") + 1]
                j = " ".join(k)
                if "h06_dilim_kapi" in j:
                    (e / "md_sayim.json").write_text(json.dumps({"p_d": 0.3, "epochlar": {str(i): {
                        "goruntu": 100, "rgb_tam": 7, "rgb_blok": 8, "ir_tam": 7, "ir_blok": 8, "ikisi": 0, "rgb_sifir": 15,
                        "ir_sifir": 15, "blok_piksel_toplam": 6.4, "bant": 0, "batch": 7} for i in range(3)}}), encoding="utf-8")
                    (e / "kapi_ozdeslik.json").write_text(json.dumps({"ozdeslik": {"eval": {"maks_mutlak_fark": 0.0},
                                                                                   "train": {"maks_mutlak_fark": 0.0}}}), encoding="utf-8")
                if "h07_baskinlik_rgbcoco" in j:
                    (e / "h07_yukleme.json").write_text(json.dumps({"yuklenen_tensor": 125, "agirlik_sha256": "x", "pin": "x"}),
                                                        encoding="utf-8")
            return rc
        mod.akit = akit2
        return gercek_main()
    mod.main = main
    return sar(mod, argv, tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eski", default=str(BURADA / "duman" / "yedek" / "rakip_kos.py"))
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    yeni = WS / "scripts" / "rakip_kos.py"
    kollar = {
        "cft": ["--rakip", "cft", "--bolme", "sahne", "--seed", "1", "--epochs", "3"],
        "yolov8_dual": ["--rakip", "yolov8_dual", "--bolme", "sahne", "--seed", "0", "--epochs", "3", "--cache", "False", "--close-mosaic", "0"],
        "yolov8_rgb": ["--rakip", "yolov8_rgb", "--bolme", "duman", "--seed", "2", "--epochs", "2", "--imgsz", "320"],
        "yolov8_ir": ["--rakip", "yolov8_ir", "--bolme", "lit8020", "--seed", "0", "--epochs", "3"],
        "yolov8_dual_md": ["--rakip", "yolov8_dual_md", "--bolme", "sahne", "--seed", "0", "--epochs", "3", "--cache", "False",
                           "--close-mosaic", "0", "--modalite-dropout", "0.30"],
        "yolov8_dual_md_vars": ["--rakip", "yolov8_dual_md", "--bolme", "duman", "--seed", "1", "--epochs", "2", "--bozulma", "yok"],
        "yolov8_dual_sadece_deg": ["--rakip", "yolov8_dual", "--bolme", "sahne", "--seed", "0", "--sadece-degerlendir", "X/best.pt"],
        "yolov8_dual_kapi": ["--rakip", "yolov8_dual_kapi", "--bolme", "sahne", "--seed", "0", "--epochs", "3", "--cache", "False",
                             "--close-mosaic", "0", "--modalite-dropout", "0.30"],
        "yolov8_dual_md_dilim": ["--rakip", "yolov8_dual_md_dilim", "--bolme", "sahne", "--seed", "1", "--epochs", "3", "--cache", "False",
                                 "--close-mosaic", "0", "--modalite-dropout", "0.30", "--dilim-pay", "0.5"],
    }
    tum_ok = True
    for ad, argv in kollar.items():
        sonuc = {}
        for surum, yol in (("eski", a.eski), ("yeni", yeni)):
            with tempfile.TemporaryDirectory() as t:
                sonuc[surum] = kos(T5.yukle(yol, f"rk_{surum}_{ad}"), argv, Path(t))
        esit = {k: sonuc["eski"][k] == sonuc["yeni"][k] for k in ("komut", "kosum_ayar", "metrics")}
        ok = all(esit.values()) and sonuc["eski"]["metrics"] is not None
        tum_ok &= ok
        print(f"{ad:<24} {'AYNI' if ok else 'FARKLI'}  {esit}")

    def yeni_kol(argv):
        with tempfile.TemporaryDirectory() as t:
            y = kos(T5.yukle(yeni, "rk_" + argv[1]), argv, Path(t))
        return y["komut"], json.loads(y["metrics"]), json.loads(y["kosum_ayar"])

    ortak = ["--bolme", "sahne", "--seed", "0", "--epochs", "3", "--cache", "False", "--close-mosaic", "0"]
    # H06
    (eg, dg), m, ay = yeni_kol(["--rakip", "yolov8_dual_md_dilim_kapi"] + ortak)
    k6 = {"egit_h06": eg[1].replace("\\", "/").endswith("varyantlar/h06_dilim_kapi/egit.py"),
          "bayraklar_h05_ile_ayni": eg[eg.index("--modalite-dropout") + 1] == "0.3" and eg[eg.index("--dilim-modu") + 1] == "blok"
          and eg[eg.index("--dilim-pay") + 1] == "0.5" and eg[eg.index("--kol") + 1] == "dual",
          "degerlendirici_h02": dg[1].replace("\\", "/").endswith("varyantlar/h02_uzamsal_kapi/degerlendir.py")
          and "--ek-modul" in dg and dg[dg.index("--rakip") + 1] == "yolov8_dual",
          "alanlar": all(x in m for x in ("val_map50_paket_ort", "val_map50_paket_p30_eksi_p50", "md_oran_rgb_blok",
                                          "kapi_ozdeslik_maks_fark", "val_kapi_orani_p3__paket_kaybi_p50")),
          "ayar": ay.get("egit_betigi") == "varyantlar/h06_dilim_kapi/egit.py" and "uzamsal_kapi" in ay and "dilim" in ay,
          "test_yok": not any(x.startswith("test") for x in m)}
    print("H06 yolov8_dual_md_dilim_kapi", "GEÇTİ" if all(k6.values()) else "KALDI", k6)
    # H05 ile H06 eğitim komutu: yalnız betik farklı olmalı
    with tempfile.TemporaryDirectory() as t:
        e5 = kos(T5.yukle(yeni, "rk_h05k"), ["--rakip", "yolov8_dual_md_dilim"] + ortak, Path(t))["komut"][0]
    k6b = e5[2:] == eg[2:]
    print("H06 eğitim argümanları = H05 eğitim argümanları (betik hariç):", "GEÇTİ" if k6b else "KALDI")
    tum_ok &= all(k6.values()) and k6b
    # H07
    for rk, kol, mod, rd, dropout in (("yolov8_dual_rgbcoco", "dual", "rgbdal", "yolov8_dual", False),
                                      ("yolov8_dual_rgbcoco_md", "dual", "rgbdal", "yolov8_dual", True),
                                      ("yolov8_rgb_coco", "rgb", "tum", "yolov8_rgb", False)):
        (eg, dg), m, ay = yeni_kol(["--rakip", rk] + ortak)
        k7 = {"egit_h07": eg[1].replace("\\", "/").endswith("varyantlar/h07_baskinlik_rgbcoco/egit.py"),
              "kol_mod": eg[eg.index("--kol") + 1] == kol and eg[eg.index("--h07-mod") + 1] == mod,
              "dropout": ("--modalite-dropout" in eg) == dropout and (not dropout or eg[eg.index("--modalite-dropout") + 1] == "0.3"),
              "degerlendirici_ortak": dg[1].replace("\\", "/").endswith("scripts/rakip_degerlendir.py") and dg[dg.index("--rakip") + 1] == rd,
              "alanlar": m.get("h07_yuklenen_tensor") == 125 and m.get("h07_agirlik_pin_ok") == 1
              and (("val_baskinlik_D" in m) == (kol == "dual")) and (("val_map50_karartma_ort" in m) == dropout),
              "ayar": ay.get("h07", {}).get("mod") == mod and len(ay["h07"].get("sha256", "")) == 64,
              "test_yok": not any(x.startswith("test") for x in m)}
        if kol == "dual":
            k7["D_tanim"] = abs(m["val_baskinlik_D"] - (m["val_tutma__rgb_karartma"] - m["val_tutma__ir_karartma"])) < 1e-12
        print(f"H07 {rk}", "GEÇTİ" if all(k7.values()) else "KALDI", k7)
        tum_ok &= all(k7.values())
    # karşılaştırma: Kol N eğitim argümanları = taban (_egit_rgbt) argümanları + --h07-mod; Kol D = H01 + --h07-mod
    with tempfile.TemporaryDirectory() as t:
        et = kos(T5.yukle(yeni, "rk_t"), ["--rakip", "yolov8_dual"] + ortak, Path(t))["komut"][0]
    with tempfile.TemporaryDirectory() as t:
        eh = kos(T5.yukle(yeni, "rk_h1"), ["--rakip", "yolov8_dual_md"] + ortak, Path(t))["komut"][0]
    with tempfile.TemporaryDirectory() as t:
        en = kos(T5.yukle(yeni, "rk_n"), ["--rakip", "yolov8_dual_rgbcoco"] + ortak, Path(t))["komut"][0]
    with tempfile.TemporaryDirectory() as t:
        ed = kos(T5.yukle(yeni, "rk_d"), ["--rakip", "yolov8_dual_rgbcoco_md"] + ortak, Path(t))["komut"][0]
    esn = en[2:] == et[2:] + ["--h07-mod", "rgbdal"]
    esd = ed[2:] == eh[2:] + ["--h07-mod", "rgbdal"]
    print("Kol N argümanları = taban + --h07-mod:", "GEÇTİ" if esn else f"KALDI {en[2:]} vs {et[2:]}")
    print("Kol D argümanları = H01 + --h07-mod:", "GEÇTİ" if esd else f"KALDI {ed[2:]} vs {eh[2:]}")
    tum_ok &= esn and esd
    with tempfile.TemporaryDirectory() as t:
        try:
            kos(T5.yukle(yeni, "rk_ret"), ["--rakip", "yolov8_dual_rgbcoco", "--modalite-dropout", "0.3"] + ortak, Path(t))
            ret = False
        except SystemExit:
            ret = True
    print("Kol N'de --modalite-dropout reddi:", "GEÇTİ" if ret else "KALDI")
    tum_ok &= ret
    print("SONUÇ:", "HEPSİ AYNI / GEÇTİ" if tum_ok else "FARK VAR")
    return 0 if tum_ok else 1


if __name__ == "__main__":
    sys.exit(main())
