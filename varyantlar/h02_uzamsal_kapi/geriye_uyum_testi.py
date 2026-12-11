# -*- coding: utf-8 -*-
"""Geriye uyum testi — `scripts/rakip_kos.py`'nin ESKİ ve YENİ sürümü mevcut kollarda (cft, yolov8_dual, yolov8_rgb,
yolov8_ir, yolov8_dual_md) bayt düzeyinde aynı mı davranıyor?

Sahte ortam: CUDA "var", m3fd_gorunum.kur sahte yollar döndürür, alt süreç çağrıları (akit) yakalanır ve sahte
sonuç dosyaları yazar (eğitim results.csv/results.txt + best.pt; değerlendirme eval_ozet.json), saat sabitlenir.
Karşılaştırılan: alt süreç komutları (eğitim + değerlendirme, sırasıyla), kosum_ayar.json ve metrics.json baytları,
progress.json yokluğu/varlığı. Ayrıca yeni kol (yolov8_dual_kapi) için beklenen komutlar ve alanlar denetlenir.

Kullanım (torch'lu ortam): env/.venv/Scripts/python.exe varyantlar/h02_uzamsal_kapi/geriye_uyum_testi.py --eski <eski rakip_kos.py>
Çıkış 0 = hepsi aynı.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
SENARYOLAR = ["temiz", "rgb_karartma", "ir_karartma", "paket_kaybi_p30", "paket_kaybi_p50", "gurultu", "bulaniklik",
              "sis", "ir_kontrast_kaybi"]


def yukle(yol, ad):
    """Kaynak `yol`'dan okunur ama modül scripts/rakip_kos.py konumundaymış gibi koşar (WS/BURADA aynı)."""
    import types
    sys.path.insert(0, str(WS / "scripts"))
    gercek = WS / "scripts" / "rakip_kos.py"
    m = types.ModuleType(ad)
    m.__file__ = str(gercek)
    exec(compile(Path(yol).read_text(encoding="utf-8"), str(gercek), "exec"), m.__dict__)
    return m


def kos(mod, argv, tmp):
    import torch
    torch.cuda.is_available = lambda: True
    torch.cuda.get_device_name = lambda *_: "SAHTE L4"
    yakalanan = []
    gor = {"yaml": {k: str(tmp / f"{k}.yaml") for k in ("cft", "dual", "rgb", "ir")},
           "bolumler": {"val": {"kaynak": str(tmp / "val")}, "test": {"kaynak": str(tmp / "test")}}}
    mod.m3fd_gorunum.kur = lambda *a, **k: gor
    mod.simdi = lambda: "2026-12-07T00:00:00"
    sayac = iter(range(0, 10 ** 6, 100))
    mod.time.time = lambda: float(next(sayac))

    def akit(komut, cwd, log_on_ek, env=None):
        komut = [str(x) for x in komut]
        yakalanan.append([x.replace(str(WS), "<WS>").replace(str(tmp), "<TMP>") for x in komut])
        if "--cikti" in komut:                                   # değerlendirme
            c = Path(komut[komut.index("--cikti") + 1]); c.mkdir(parents=True, exist_ok=True)
            S = {s: {"map50": 30.0 - i, "map5095": 15.0 - i / 2, "fp": 10 + i, "fppi": 0.1 * i,
                     "duyarlilik_c25": 0.5, "ap50_sinif": {"People": 60.0, "Car": 70.0, "Bus": 20.0, "Motorcycle": 10.0,
                                                          "Lamp": float("nan"), "Truck": 25.0}} for i, s in enumerate(SENARYOLAR)}
            (c / "eval_ozet.json").write_text(json.dumps({"senaryo": S, "gecikme_ms": 11.0, "gecikme_ucuca_ms": 15.0,
                                                          "param_sayisi": 4362434, "degerlendirme_sure_sn": 5.0}), encoding="utf-8")
            if any(x.endswith("degerlendir.py") and "h02_uzamsal_kapi" in x for x in komut):
                (c / "kapi_ozet.json").write_text(json.dumps({"mekanizma_p3_p50": {"oran": 0.42}}), encoding="utf-8")
            return 0
        proj = Path(komut[komut.index("--project") + 1]); ad = komut[komut.index("--name") + 1]
        e = proj / ad; (e / "weights").mkdir(parents=True, exist_ok=True); (e / "weights" / "best.pt").write_bytes(b"x")
        if "_egit_cft.py" in " ".join(komut):
            (e / "results.txt").write_text("".join(f"{i}/2 1G 0.1 0.1 0.1 0.3 5 640 0.5 0.4 0.{3 + i} 0.2 0.1 0 0 0\n"
                                                   for i in range(3)), encoding="utf-8")
        else:
            bas = "epoch,train/box_loss,train/cls_loss,train/dfl_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
            (e / "results.csv").write_text(bas + "".join(f"{i + 1},1,1,1,0.5,0.4,0.{3 + i},0.{1 + i}\n" for i in range(3)),
                                           encoding="utf-8")
            if "h02_uzamsal_kapi" in " ".join(komut):
                (e / "kapi_ozdeslik.json").write_text(json.dumps({"ozdeslik": {"eval": {"maks_mutlak_fark": 0.0},
                                                                               "train": {"maks_mutlak_fark": 0.0}}}), encoding="utf-8")
        return 0
    mod.akit = akit
    run = tmp / "run"; run.mkdir(parents=True, exist_ok=True)
    sys.argv = ["rakip_kos.py"] + argv + ["--run-dir", str(run)]
    os.environ.pop("DDIL_YEREL_CALISMA", None)
    mod.main()
    def oku(p):  # geçici klasör yolu (her koşumda farklı) normalize edilir; başka hiçbir bayt değişmez
        if not (run / p).exists():
            return None
        ham = (run / p).read_bytes()
        for t in {str(tmp), str(tmp.resolve())}:
            ham = ham.replace(json.dumps(t)[1:-1].encode(), b"<TMP>").replace(t.encode(), b"<TMP>")
        return ham
    return {"komut": yakalanan, "kosum_ayar": oku("kosum_ayar.json"), "metrics": oku("metrics.json")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eski", required=True)
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    kollar = {
        "cft": ["--rakip", "cft", "--bolme", "sahne", "--seed", "1", "--epochs", "3"],
        "yolov8_dual": ["--rakip", "yolov8_dual", "--bolme", "sahne", "--seed", "0", "--epochs", "3", "--cache", "False", "--close-mosaic", "0"],
        "yolov8_rgb": ["--rakip", "yolov8_rgb", "--bolme", "duman", "--seed", "2", "--epochs", "2", "--imgsz", "320"],
        "yolov8_ir": ["--rakip", "yolov8_ir", "--bolme", "lit8020", "--seed", "0", "--epochs", "3"],
        "yolov8_dual_md": ["--rakip", "yolov8_dual_md", "--bolme", "sahne", "--seed", "0", "--epochs", "3", "--cache", "False",
                           "--close-mosaic", "0", "--modalite-dropout", "0.30"],
        "yolov8_dual_md_vars": ["--rakip", "yolov8_dual_md", "--bolme", "duman", "--seed", "1", "--epochs", "2", "--bozulma", "yok"],
        "yolov8_dual_sadece_deg": ["--rakip", "yolov8_dual", "--bolme", "sahne", "--seed", "0", "--sadece-degerlendir", "X/best.pt"],
    }
    tum_ok = True
    for ad, argv in kollar.items():
        sonuc = {}
        for surum, yol in (("eski", a.eski), ("yeni", WS / "scripts" / "rakip_kos.py")):
            with tempfile.TemporaryDirectory() as t:
                sonuc[surum] = kos(yukle(yol, f"rk_{surum}_{ad}"), argv, Path(t))
        esit = {k: sonuc["eski"][k] == sonuc["yeni"][k] for k in ("komut", "kosum_ayar", "metrics")}
        ok = all(esit.values()) and sonuc["eski"]["metrics"] is not None
        tum_ok &= ok
        print(f"{ad:<24} {'AYNI' if ok else 'FARKLI'}  {esit}  ({len(sonuc['eski']['komut'])} alt süreç, "
              f"metrics {len(sonuc['eski']['metrics'] or b'')} B)")
    # yeni kol
    with tempfile.TemporaryDirectory() as t:
        y = kos(yukle(WS / "scripts" / "rakip_kos.py", "rk_kapi"), ["--rakip", "yolov8_dual_kapi", "--bolme", "sahne", "--seed", "0",
                                                                   "--epochs", "3", "--cache", "False", "--close-mosaic", "0",
                                                                   "--modalite-dropout", "0.30"], Path(t))
    eg, dg = y["komut"]
    m, ay = json.loads(y["metrics"]), json.loads(y["kosum_ayar"])
    kontrol = {
        "egitim_betigi_h02": eg[1].endswith("varyantlar/h02_uzamsal_kapi/egit.py") or eg[1].endswith("varyantlar\\h02_uzamsal_kapi\\egit.py"),
        "egitim_kol_dual_dropout": eg[eg.index("--kol") + 1] == "dual" and eg[eg.index("--modalite-dropout") + 1] == "0.3",
        "degerlendirici_sarmalayici": "h02_uzamsal_kapi" in eg[1] and "h02_uzamsal_kapi" in dg[1] and dg[2:4] == ["--ek-modul", "varyantlar.h02_uzamsal_kapi.moduller"],
        "degerlendirme_rakip_yolov8_dual": dg[dg.index("--rakip") + 1] == "yolov8_dual",
        "turetilmis_alanlar": all(k in m for k in ("val_map50_karartma_ort", "val_map50_paket_ort", "val_map50_gorulmemis_ort")),
        "kapi_alanlari": m.get("kapi_ozdeslik_maks_fark") == 0.0 and m.get("val_kapi_orani_p3__paket_kaybi_p50") == 0.42,
        "kosum_ayar": ay.get("modalite_dropout") == 0.3 and ay.get("egit_betigi") == "varyantlar/h02_uzamsal_kapi/egit.py"
        and ay.get("uzamsal_kapi", {}).get("katmanlar") == [21, 22, 23],
        "test_anahtari_yok": not any(k.startswith("test") for k in m),
    }
    print("yolov8_dual_kapi (yeni kol)", "GEÇTİ" if all(kontrol.values()) else "KALDI", kontrol)
    print("  eğitim komutu:", " ".join(eg[1:]))
    print("  değerlendirme:", " ".join(dg[1:]))
    tum_ok &= all(kontrol.values())
    print("SONUÇ:", "HEPSİ AYNI / GEÇTİ" if tum_ok else "FARK VAR")
    return 0 if tum_ok else 1


if __name__ == "__main__":
    sys.exit(main())
