# -*- coding: utf-8 -*-
"""k4-h05 beklenti dosyasının KURU doğrulaması (H02 testinden uyarlandı) — sahte koşumlarla, kuyruk dışı geçici bir kökte
(gerçek runs/ ve sonuclar/ hiç yazılmaz). Gerçek kapı betikleri koşar: SK/beklenti_kontrol.py (aşama kapısı) ve
scripts/beklenti_ozel.py (seed-eşli Δ̄ / ortalama kuralları; --kuyruklar k4-h05,k4-h01,k3-yolo-v3 — defter hücre 6 ile aynı).

Geçici kökte: H01 (kuyruk k4-h01, yolov8_dual_md s0–s2) ve tek-modalite tabanları (k3-yolo-v3) GERÇEK .done metrics
değerleriyle kopyalanır; H05 koşumları H01'in eşli seed değerlerine senaryo farkları eklenerek üretilir (p30 − p50 türetilmiş
alanı ve md_* sayaçları tutarlı biçimde). Her senaryo için beklenen çıkış kodları önceden yazılıdır (0 GEÇTİ · 1 UYARI · 2 İHLAL).

Kullanım: <python> varyantlar/h05_dilim_dropout/beklenti_kuru_test.py   (çıkış 0 = bütün senaryolar beklendiği gibi)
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
BEKLENTI = WS / "kuyruk" / "k4-h05.beklenti.json"
PARAM = 4362434
H05_DUMAN = "20261208-110921_yolov8_dual_md_dilim_duman_yerel_s0"
V = "yolov8_dual_md_dilim"
SAYAC = {"md_goruntu_toplam": 294800, "md_oran_rgb_tam": 0.0749, "md_oran_rgb_blok": 0.0751, "md_oran_ir_tam": 0.0752,
         "md_oran_ir_blok": 0.0748, "md_oran_temiz": 0.70, "md_ikisi_birden": 0, "md_blok_piksel_orani_ort": 0.4004,
         "md_tam_genislik_bant_orani": 0.0021}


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


def h05_metrics(h01_s, fark):
    """H01 seed metriklerinden H05 sahte metrikleri: fark = {anahtar: +Δ}; '=anahtar' mutlak değer. Paket ort. = ort(p30, p50)
    ve p30 − p50 türetilmiş alanı farklardan sonra yeniden hesaplanır (verilmediyse)."""
    m = dict(h01_s)
    for k, v in fark.items():
        if not k.startswith("="):
            m[k] = m[k] + v
    if "val_map50__paket_kaybi_p30" in fark or "val_map50__paket_kaybi_p50" in fark:
        m["val_map50_paket_ort"] = (m["val_map50__paket_kaybi_p30"] + m["val_map50__paket_kaybi_p50"]) / 2
    m["val_map50_paket_p30_eksi_p50"] = m["val_map50__paket_kaybi_p30"] - m["val_map50__paket_kaybi_p50"]
    m["param_sayisi"] = PARAM
    m.update(SAYAC)
    for k, v in fark.items():
        if k.startswith("="):
            m[k[1:]] = v
    return m


def kos_kapi(kok, asama):
    r1 = subprocess.run([sys.executable, str(SK / "beklenti_kontrol.py"), "--kok", str(kok), "--kuyruk", "k4-h05",
                         "--asama", str(asama)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    r2 = subprocess.run([sys.executable, str(WS / "scripts" / "beklenti_ozel.py"), "--kok", str(kok), "--beklenti",
                         "kuyruk/k4-h05.beklenti.json", "--kuyruklar", "k4-h05,k4-h01,k3-yolo-v3", "--asama", str(asama)],
                        capture_output=True, text=True, encoding="utf-8", errors="replace")
    ihlal = [ln for ln in (r1.stdout + r2.stdout).splitlines() if "İHLAL |" in ln or "UYARI |" in ln]
    return r1.returncode, r2.returncode, ihlal


P = lambda p30, p50, **k: {"val_map50__paket_kaybi_p30": p30, "val_map50__paket_kaybi_p50": p50, **k}  # noqa: E731
D_IYI = P(1.5, 3.5, val_map50_karartma_ort=-1.0, val_map50_ddil_ort=0.75, val_map50=-0.3, val_map50_bozulma_ort=0.4)   # paket +2.5
SENARYOLAR = [
    ("a1_duman_gecer", 1, None, (0, None), "Colab dumanı yerel duman metrikleriyle (maskeler deterministik → aynı sayımlar)"),
    ("a2_gecer", 2, {0: D_IYI}, (0, 0), "s0: paket +2.5, karartma −1, temiz −0.3 → kapı GEÇMELİ"),
    ("a2_etkisiz_kol", 2, {0: {}}, (2, 2), "plasebo: H05 s0 = H01 s0 → Δ paket 0 < +0.8 → İHLAL"),
    ("a2_paket_esik_alti", 2, {0: P(0.7, 0.7)}, (2, 2), "Δ_s0(paket) +0.7 < +0.8 → İHLAL"),
    ("a2_paket_esikte", 2, {0: P(0.85, 0.85)}, (0, 0), "Δ_s0(paket) +0.85 ≥ +0.8 → GEÇMELİ"),
    ("a2_karartma_bedeli", 2, {0: dict(D_IYI, val_map50_karartma_ort=-3.2)}, (2, 2), "Δ_s0(karartma) −3.2 < −3.0 → İHLAL"),
    ("a2_karartma_sinirda", 2, {0: dict(D_IYI, val_map50_karartma_ort=-2.9)}, (0, 0), "Δ_s0(karartma) −2.9 ≥ −3.0 → GEÇMELİ"),
    ("a2_temiz_koruma", 2, {0: dict(D_IYI, val_map50=-2.1)}, (2, 2), "Δ_s0(temiz) −2.1 < −2.0 → İHLAL"),
    ("a2_tavan_paket", 2, {0: P(8.2, 8.2)}, (2, 2), "tavan (b) s0-eşli: Δ paket +8.2 > +8 → İHLAL"),
    ("a2_tavan_temiz", 2, {0: dict(D_IYI, val_map50=3.2)}, (2, 2), "tavan (d) s0-eşli: Δ temiz +3.2 > +3 → İHLAL"),
    ("a2_tavan_ddil", 2, {0: dict(D_IYI, val_map50_ddil_ort=5.2)}, (2, 2), "tavan (e) s0-eşli: Δ DDIL +5.2 > +5 → İHLAL"),
    ("a2_tavan_f", 2, {0: P(4.0, 0.5)}, (2, 2), "tavan (f) s0-eşli: Δp30 − Δp50 = +3.5 > +3 → İHLAL"),
    ("a2_f_sinirda", 2, {0: P(3.0, 0.2)}, (0, 0), "tavan (f): Δp30 − Δp50 = +2.8 ≤ +3 → GEÇMELİ"),
    ("a2_tavan_tutma", 2, {0: dict(D_IYI, **{"=val_tutma__paket_kaybi_p50": 0.96})}, (2, 0), "tavan (a): p50 tutma 0.96 → yerleşik İHLAL"),
    ("a2_tavan_ir_karartma", 2, {0: dict(D_IYI, **{"=val_map50__ir_karartma": 28.0})}, (2, 0), "tavan (c): IR karartma 28.0 > 27.88 → İHLAL"),
    ("a2_sure", 2, {0: dict(D_IYI, **{"=epoch_sure_sn": 38.5})}, (2, 2), "epoch_sure_sn 38.5 > 1.25 × 30.74 = 38.425 → İHLAL"),
    ("a2_sure_sinirda", 2, {0: dict(D_IYI, **{"=epoch_sure_sn": 38.4})}, (0, 0), "epoch_sure_sn 38.4 ≤ 38.425 → GEÇMELİ"),
    ("a2_blok_devrede_degil", 2, {0: dict(D_IYI, **{"=md_oran_rgb_blok": 0.0, "=md_oran_rgb_tam": 0.15, "=md_oran_ir_blok": 0.0,
                                                     "=md_oran_ir_tam": 0.15})}, (2, 0),
     "plasebo: blok modu devrede değil (H01 davranışı) → yerleşik İHLAL"),
    ("a2_bant", 2, {0: dict(D_IYI, **{"=md_tam_genislik_bant_orani": 0.02})}, (2, 0), "tam genişlik bant %2 > %1 → İHLAL"),
    ("a2_param", 2, {0: dict(D_IYI, **{"=param_sayisi": 4491608})}, (2, 2), "param değişmiş (mimari değişmemeli) → İHLAL"),
    ("a3_gecer", 3, {0: D_IYI, 1: D_IYI, 2: D_IYI}, (0, 0), "3 seed paket +2.5, DDIL +0.75 → aşama 3 ve özel kapı GEÇMELİ"),
    ("a3_tek_seed_temiz_yuksek", 3, {0: dict(D_IYI, val_map50=2.0), 1: dict(D_IYI, val_map50=3.85), 2: dict(D_IYI, val_map50=1.3)},
     (0, 0), "s1 temiz Δ +3.85 (tek seed > 3) ama Δ̄ = +2.38 ≤ 3 → GEÇMELİ (tur-1 sahte İHLAL'i tekrarlanmamalı)"),
    ("a3_tavan_paket_ort", 3, {s: P(8.4, 8.4) for s in (0, 1, 2)}, (0, 2), "Δ̄(paket) +8.4 > 8 → özel kapı İHLAL"),
    ("a3_tavan_f_ort", 3, {s: P(5.0, 1.0) for s in (0, 1, 2)}, (0, 2), "Δ̄p30 − Δ̄p50 = +4 > 3 → özel kapı İHLAL"),
    ("a3_tavan_tutma_s1", 3, {0: D_IYI, 1: dict(D_IYI, **{"=val_tutma__paket_kaybi_p30": 0.96}), 2: D_IYI}, (2, 2),
     "tavan (a) herhangi bir seed'de: s1 p30 tutma 0.96 → yerleşik ve özel İHLAL"),
    ("a3_tavan_rgb_karartma_ort", 3, {s: dict(D_IYI, **{"=val_map50__rgb_karartma": 34.2}) for s in (0, 1, 2)}, (0, 2),
     "RGB karartma ort. 34.2 > IR-only 31.83 + 2 → özel kapı İHLAL"),
    ("a3_oldur_i_mde_alti", 3, {s: P(1.0, 2.0) for s in (0, 1, 2)}, (0, 1), "Δ̄(paket) +1.5 < MDE 2.15 → yalnız UYARI (karar tahlilcide)"),
    ("a3_oldur_iii_karartma", 3, {s: dict(D_IYI, val_map50_karartma_ort=-2.5) for s in (0, 1, 2)}, (0, 1),
     "Δ̄(karartma) −2.5 < −2.0 → UYARI (ÖLDÜR (iii) adayı; karar tahlilcide)"),
]


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    H01 = gercek("k4-h01", "yolov8_dual_md")
    RGB, IR = gercek("k3-yolo-v3", "yolov8_rgb"), gercek("k3-yolo-v3", "yolov8_ir")
    duman = json.loads((WS / "runs" / H05_DUMAN / ".done").read_text(encoding="utf-8"))["metrics"]
    sonuc, tum_ok = [], True
    for ad, asama, farklar, beklenen, aciklama in SENARYOLAR:
        with tempfile.TemporaryDirectory() as t:
            kok = Path(t)
            (kok / "kuyruk").mkdir()
            shutil.copy2(BEKLENTI, kok / "kuyruk" / "k4-h05.beklenti.json")
            for s in ("0", "1", "2"):
                yaz(kok, f"h01_s{s}", "yolov8_dual_md", s, "k4-h01", 2 if s == "0" else 3, H01[s])
                yaz(kok, f"rgb_s{s}", "yolov8_rgb", s, "k3-yolo-v3", 2, RGB[s])
                yaz(kok, f"ir_s{s}", "yolov8_ir", s, "k3-yolo-v3", 2, IR[s])
            if asama == 1:
                yaz(kok, "h05_duman", V + "_duman", 0, "k4-h05", 1, duman)
            else:
                for s, f in farklar.items():
                    yaz(kok, f"h05_s{s}", V, s, "k4-h05", 2 if s == 0 else 3, h05_metrics(H01[str(s)], f))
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
