# -*- coding: utf-8 -*-
"""k4-h02 beklenti dosyasının KURU doğrulaması — sahte koşumlarla, kuyruk dışı geçici bir kökte (gerçek runs/ ve
sonuclar/ hiç yazılmaz). Gerçek kapı betikleri koşar: SK/beklenti_kontrol.py (aşama kapısı) ve scripts/beklenti_ozel.py
(Δ̄ / ortalama kuralları; --kuyruklar k4-h02,k4-h01,k3-yolo-v3 — defter hücre 6 ile aynı).

Geçici kökte: H01 (kuyruk k4-h01, yolov8_dual_md s0–s2) ve tek-modalite tabanları (k3-yolo-v3, yolov8_rgb/ir s0–s2)
GERÇEK .done metrics değerleriyle kopyalanır; H02 koşumları H01'in eşli seed değerlerine senaryo farkları eklenerek üretilir.
Her senaryo için beklenen çıkış kodları önceden yazılıdır (0 GEÇTİ · 1 UYARI · 2 İHLAL).

Kullanım: <python> varyantlar/h02_uzamsal_kapi/beklenti_kuru_test.py   (çıkış 0 = bütün senaryolar beklendiği gibi)
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BURADA = Path(__file__).resolve().parent
WS = BURADA.parents[1]
SK = WS / "tools"
BEKLENTI = WS / "kuyruk" / "k4-h02.beklenti.json"
H02_PARAM = 4491608
H02_DUMAN = "20261207-111226_yolov8_dual_kapi_duman_yerel_s0"


def gercek(kuyruk, varyant):
    out = {}
    for c in (WS / "runs").glob("*/config.json"):
        cj = json.loads(c.read_text(encoding="utf-8"))
        dn = c.parent / ".done"
        if cj.get("kuyruk") == kuyruk and cj.get("varyant") == varyant and dn.exists():
            dj = json.loads(dn.read_text(encoding="utf-8"))
            if dj.get("rc") == 0:
                out[str(cj["seed"])] = dj["metrics"]
    assert sorted(out) == ["0", "1", "2"], (kuyruk, varyant, sorted(out))
    return out


def yaz(kok, run_id, varyant, seed, kuyruk, asama, metrics, rc=0):
    d = kok / "runs" / run_id
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"run_id": run_id, "varyant": varyant, "seed": str(seed), "kuyruk": kuyruk,
                                               "asama": asama}), encoding="utf-8")
    (d / ".done").write_text(json.dumps({"rc": rc, "sure_sn": 3400.0, "metrics": metrics}), encoding="utf-8")


def h02_metrics(h01_s, fark):
    """H01 seed metriklerinden H02 sahte metrikleri: fark = {anahtar: +Δ} (DDIL/paket tutarlılığı elle verilir)."""
    m = dict(h01_s)
    for k, v in fark.items():
        if k.startswith("="):
            m[k[1:]] = v
        else:
            m[k] = m[k] + v
    m.setdefault("param_sayisi", H02_PARAM)
    m["param_sayisi"] = fark.get("=param_sayisi", H02_PARAM)
    m["kapi_ozdeslik_maks_fark"] = fark.get("=kapi_ozdeslik_maks_fark", 0.0)
    return m


def kos_kapi(kok, asama):
    r1 = subprocess.run([sys.executable, str(SK / "beklenti_kontrol.py"), "--kok", str(kok), "--kuyruk", "k4-h02",
                         "--asama", str(asama)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    r2 = subprocess.run([sys.executable, str(WS / "scripts" / "beklenti_ozel.py"), "--kok", str(kok), "--beklenti",
                         "kuyruk/k4-h02.beklenti.json", "--kuyruklar", "k4-h02,k4-h01,k3-yolo-v3", "--asama", str(asama)],
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    ihlal = [ln for ln in (r1.stdout + r2.stdout).splitlines() if "İHLAL |" in ln or "İHLAL" in ln.split("|")[1:2]]
    return r1.returncode, r2.returncode, ihlal


# senaryo: (ad, aşama, {seed: fark}, beklenen (kontrol_rc, ozel_rc), açıklama). ozel_rc None = bakılmaz
D_IYI = {"val_map50_ddil_ort": 1.5, "val_map50_paket_ort": 2.0, "val_map50": -0.3}
SENARYOLAR = [
    ("a1_duman_gecer", 1, None, (0, None), "Colab dumanı yerel duman metrikleriyle"),
    ("a2_gecer", 2, {0: D_IYI}, (0, None), "s0: DDIL +1.5, paket +2.0, temiz −0.3 → kapı GEÇMELİ"),
    ("a2_etkisiz_kol", 2, {0: {}}, (2, None), "plasebo: H02 s0 = H01 s0 (kapı devreye girmemiş) → İHLAL"),
    ("a2_ddil_esik_alti", 2, {0: {"val_map50_ddil_ort": 0.3, "val_map50_paket_ort": 1.0}}, (2, None),
     "eşik altı: Δ_s0(DDIL) +0.3 < +0.5 → İHLAL"),
    ("a2_paket_sifir", 2, {0: {"val_map50_ddil_ort": 1.0, "val_map50_paket_ort": 0.0}}, (2, None),
     "Δ_s0(paket) = 0 (> 0 değil) → İHLAL"),
    ("a2_temiz_koruma", 2, {0: dict(D_IYI, val_map50=-2.5)}, (2, None), "temiz koruma: Δ_s0(temiz) −2.5 < −2.0 → İHLAL"),
    ("a2_tavan_ddil", 2, {0: {"val_map50_ddil_ort": 8.5, "val_map50_paket_ort": 9.0}}, (2, None),
     "tavan (c) s0-eşli: Δ_s0(DDIL) +8.5 > +8 → İHLAL"),
    ("a2_tavan_temiz", 2, {0: dict(D_IYI, val_map50=3.2)}, (2, None), "tavan (d) s0-eşli: Δ_s0(temiz) +3.2 > +3 → İHLAL"),
    ("a2_tavan_tutma", 2, {0: dict(D_IYI, **{"=val_tutma__paket_kaybi_p50": 0.96})}, (2, None), "tavan (a): p50 tutma 0.96 → İHLAL"),
    ("a2_sure", 2, {0: dict(D_IYI, **{"=epoch_sure_sn": 47.0})}, (2, None), "epoch_sure_sn 47 > 1.5 × 30.74 → İHLAL"),
    ("a2_param_yanlis", 2, {0: dict(D_IYI, **{"=param_sayisi": 4362434})}, (2, None), "param = H01 (kapı takılmamış) → İHLAL"),
    ("a3_gecer", 3, {0: D_IYI, 1: D_IYI, 2: D_IYI}, (0, 0), "3 seed DDIL +1.5 → aşama 3 ve özel kapı GEÇMELİ"),
    ("a3_s1_tipi_tek_seed_yuksek", 3,
     {0: dict(D_IYI, val_map50=2.0), 1: dict(D_IYI, val_map50=3.85), 2: dict(D_IYI, val_map50=1.3)}, (0, 0),
     "s1 temiz Δ +3.85 (tek seed > 3) ama Δ̄ = +2.38 ≤ 3 → GEÇMELİ (tur-1 sahte İHLAL'i tekrarlanmamalı)"),
    ("a3_s1_tipi_ddil", 3,
     {0: {"val_map50_ddil_ort": 7.0}, 1: {"val_map50_ddil_ort": 8.6}, 2: {"val_map50_ddil_ort": 7.5}}, (0, 0),
     "s1 DDIL Δ +8.6 (tek seed > 8) ama Δ̄ = +7.7 ≤ 8 → GEÇMELİ"),
    ("a3_tavan_ddil_ort", 3, {s: {"val_map50_ddil_ort": 8.4} for s in (0, 1, 2)}, (0, 2), "Δ̄(DDIL) +8.4 > 8 → özel kapı İHLAL"),
    ("a3_tavan_temiz_ort", 3, {s: dict(D_IYI, val_map50=3.3) for s in (0, 1, 2)}, (0, 2), "Δ̄(temiz) +3.3 > 3 → özel kapı İHLAL"),
    ("a3_tavan_karartma_ort", 3, {s: dict(D_IYI, **{"=val_map50__rgb_karartma": 34.2}) for s in (0, 1, 2)}, (0, 2),
     "RGB karartma ort. 34.2 > IR-only 31.83 + 2 → özel kapı İHLAL"),
    ("a3_sure_uyari", 3, {s: dict(D_IYI, **{"=gecikme_ms": 13.6}) for s in (0, 1, 2)}, (0, 1),
     "gecikme 13.6 > hedef 13.1 (≤ 1.5× H01) → yalnız UYARI"),
]


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    H01 = gercek("k4-h01", "yolov8_dual_md")
    RGB, IR = gercek("k3-yolo-v3", "yolov8_rgb"), gercek("k3-yolo-v3", "yolov8_ir")
    duman = json.loads((WS / "runs" / H02_DUMAN / ".done").read_text(encoding="utf-8"))["metrics"]
    sonuc, tum_ok = [], True
    for ad, asama, farklar, beklenen, aciklama in SENARYOLAR:
        with tempfile.TemporaryDirectory() as t:
            kok = Path(t)
            (kok / "kuyruk").mkdir()
            shutil.copy2(BEKLENTI, kok / "kuyruk" / "k4-h02.beklenti.json")
            for s in ("0", "1", "2"):
                yaz(kok, f"h01_s{s}", "yolov8_dual_md", s, "k4-h01", 2 if s == "0" else 3, H01[s])
                yaz(kok, f"rgb_s{s}", "yolov8_rgb", s, "k3-yolo-v3", 2, RGB[s])
                yaz(kok, f"ir_s{s}", "yolov8_ir", s, "k3-yolo-v3", 2, IR[s])
            if asama == 1:
                yaz(kok, "h02_duman", "yolov8_dual_kapi_duman", 0, "k4-h02", 1, duman)
            else:
                for s, f in farklar.items():
                    yaz(kok, f"h02_s{s}", "yolov8_dual_kapi", s, "k4-h02", 2 if s == 0 else 3, h02_metrics(H01[str(s)], f))
            rk, ro, ihlal = kos_kapi(kok, asama)
        ok = rk == beklenen[0] and (beklenen[1] is None or ro == beklenen[1])
        tum_ok &= ok
        sonuc.append({"senaryo": ad, "asama": asama, "kontrol_rc": rk, "ozel_rc": ro, "beklenen": list(beklenen),
                      "dogru": ok, "aciklama": aciklama, "ihlal_satirlari": [x[:220] for x in ihlal][:4]})
        print(f"{'OK  ' if ok else 'YANLIŞ'} {ad:<28} a{asama} kontrol rc={rk} özel rc={ro} (beklenen {beklenen})  {aciklama}")
        for x in ihlal[:3]:
            print("        ↳", x[:200])
    out = BURADA / "duman" / "beklenti_kuru_test_sonuc.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"beklenti": str(BEKLENTI.relative_to(WS).as_posix()), "hepsi_dogru": tum_ok, "senaryolar": sonuc},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print("SONUÇ:", "BÜTÜN SENARYOLAR BEKLENDİĞİ GİBİ" if tum_ok else "BEKLENMEYEN SONUÇ VAR", "→", out)
    return 0 if tum_ok else 1


if __name__ == "__main__":
    sys.exit(main())
