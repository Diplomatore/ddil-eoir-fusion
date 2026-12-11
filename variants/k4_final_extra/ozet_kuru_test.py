# -*- coding: utf-8 -*-
"""k4-ek-son kuru testi: özet betikleri bu kuyruğun satırlarını (varyant adlarıyla) alıyor mu? Gerçek runs/ ve results/'a YAZMAZ.
(A) h15_codec.py ozet: geçici kökte sahte koşumlar (H15 ozet_kuru_test.senaryo + h15_h05 / h11_h05_ref / h11_h05 s0–s2)
    → 'H05|H01' çifti n = 3, seedler [0,1,2]; yalnız s0 varken n = 1 (kontrol); h15_h05 koşum adı = kuyruk varyantı.
(B) h14_gf_T.py: geçici kökte sahte `*_h14a0_dual_noop_s{0,1,2}` (metrics: h14_paket__zaman) → dual_T_satiri dual hücresini doldurur,
    R_T = Δ̄_T / Δ̄_0 elle hesapla eşit (Δ̄_0 GERÇEK h11_padding.json yerel GTX değerlerinden); koşum yokken None.
    --tam: h14_gf_T.main() gerçek girdilerle, çıktı geçici dosyaya (sahte dual koşumlarıyla) → tablo 'zaman' satırında dual dolu.
Kullanım: env/.venv/Scripts/python.exe variants/k4_final_extra/ozet_kuru_test.py [--tam]"""
import argparse
import json
import shutil
import statistics as st
import sys
import tempfile
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(WS / "variants" / "h11_padding"), str(WS / "variants" / "h15_codec")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
SONUC = []


def kontrol(ad, ok, ayr=""):
    SONUC.append(bool(ok))
    print(f"  [{'OK ' if ok else 'HATA'}] {ad}" + (f" — {ayr}" if ayr else ""), flush=True)


def kos(kok, ad, sd, m, zaman="20261209-230000"):
    d = kok / "runs" / f"{zaman}_{ad}_s{sd}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    (d / ".done").write_text(json.dumps({"rc": 0}), encoding="utf-8")
    return d.name


def test_h15():
    import h15_codec as K
    import ozet_kuru_test as T15          # variants/h15_codec/ozet_kuru_test.py (senaryo üreticisi; değiştirilmedi)
    print("(A) h15_codec.py ozet — H05|H01 çifti")
    for seedler, beklenen in (((0, 1, 2), 3), ((0,), 1)):
        kok = Path(tempfile.mkdtemp(prefix="ek_son_h15_"))
        try:
            T15.senaryo(kok, dU=3.1)
            adlar = {}
            for sd in seedler:
                P0 = 30.0 + 0.2 * sd
                kos(kok, "h11_h05_ref", sd, {"h11_paket_ort__sifir": P0, "val_map50__paket_kaybi_p50": P0 - 2})
                kos(kok, "h11_h05", sd, {"h11_paket_ort__gri": P0 - 4.0, "h11_paket_ort__satir": P0 - 2.0})
                m = {"h15_ref_temiz": 35.0, "val_map50__kodek_temiz": 35.1, "h15_C": 0.1, "h15_esleme_ihlal": 0}
                for kol, v in (("U", P0 - 2.4), ("Z", P0 - 0.7), ("sifir", P0 - 0.3)):
                    m[f"h15_paket__{kol}"] = v
                    m[f"val_map50__kodek_p30_{kol}"] = v + 1
                    m[f"val_map50__kodek_p50_{kol}"] = v - 1
                adlar[sd] = kos(kok, "h15_h05", sd, m)
            K.ANALIZ = kok / "analysis"
            cikti = kok / "o.json"
            K.cmd_ozet(argparse.Namespace(kok=str(kok), bootstrap=0, rng=0, gf_yok=True, cikti=str(cikti)))
            o = json.loads(cikti.read_text(encoding="utf-8"))
            c = [v for k, v in o["ciftler"].items() if k.startswith("H05|H01")]
            kontrol(f"A{beklenen} H05|H01 çifti n = {beklenen}", c and c[0]["n"] == beklenen and c[0]["seedler"] == list(seedler),
                    f"n={c[0]['n'] if c else None} seedler={c[0]['seedler'] if c else None}")
            sat = o.get("modeller") or {}
            runs = [sat[f"h05_s{sd}"]["run"] for sd in seedler if f"h05_s{sd}" in sat] if isinstance(sat, dict) else []
            if runs:
                kontrol(f"A{beklenen}b h05 satırları kuyruk varyantı adıyla okundu (h15_h05)", runs == [adlar[sd] for sd in seedler], str(runs))
            if beklenen == 3:
                d = c[0]["delta_ort"]
                kontrol("A3c Δ̄_U(H05|H01) seed-eşli ortalama hesaplandı (sonlu)", d.get("U") is not None, f"Δ̄_U = {d.get('U')}")
        finally:
            shutil.rmtree(kok, ignore_errors=True)


def test_h14(tam):
    import h14_gf_T as G
    print("(B) h14_gf_T.py — dual × T hücresi")
    h11 = json.loads((WS / "results/analysis/h11_padding.json").read_text(encoding="utf-8"))
    a0 = json.loads((WS / "results/analysis/h14_asama0.json").read_text(encoding="utf-8"))
    kok = Path(tempfile.mkdtemp(prefix="ek_son_h14_"))
    try:
        dual, blok = G.dual_T_satiri(kok, h11, a0)
        kontrol("B0 koşum yokken dual = None, eksik s0–s2", dual is None and blok["eksik"] == ["s0", "s1", "s2"], str(blok["eksik"]))
        sahte = {0: 20.0, 1: 21.0, 2: 19.5}
        kos(kok, "h14a0_dual_noop", 0, {"h14_paket__zaman": 99.0}, zaman="20261209-220000")   # eski koşum: EN SONU seçilmeli
        adlar = {sd: kos(kok, "h14a0_dual_noop", sd, {"h14_paket__zaman": v}) for sd, v in sahte.items()}
        dual, blok = G.dual_T_satiri(kok, h11, a0)
        kontrol("B1 dual hücresi sahte koşumlardan (en son koşum seçildi)", dual == [sahte[s] for s in (0, 1, 2)]
                and blok["kosumlar"] == adlar, str(dual))
        h01T = [a0["seed"][str(s)]["noop"]["paket_T"] for s in (0, 1, 2)]
        d0 = st.mean(h11["modeller"][f"h01_s{s}"]["paket_sifir"] - h11["modeller"][f"dual_s{s}"]["paket_sifir"] for s in (0, 1, 2))
        RT = st.mean(a - b for a, b in zip(h01T, dual)) / d0
        kontrol("B2 R_T = Δ̄_T / Δ̄_0 (yerel GTX h11_padding.json payda) elle hesapla eşit", abs(blok["R"]["zaman"] - RT) < 1e-12,
                f"R_T {blok['R']['zaman']:.4f}; Δ̄_0 {d0:.3f}")
        kontrol("B3 ref kaynağı yerel GTX beyanı", "GTX" in blok["ref_kaynak"])
        if tam:
            cikti = kok / "h14_gf_T.kuru.json"
            G.main(cikti=str(cikti), kok_dual=kok)
            o = json.loads(cikti.read_text(encoding="utf-8"))
            kontrol("B4 tam: tablo 'zaman' satırında dual dolu + ort/sd", o["tablo_seed"]["zaman"]["dual"] == dual
                    and o["tablo_ort_sd"]["zaman"]["dual"] is not None, str(o["tablo_ort_sd"]["zaman"]["dual"]))
            gercek = json.loads((WS / "results/analysis/h14_gf_T.json").read_text(encoding="utf-8"))
            ayni = all(o["tablo_seed"][f] == gercek["tablo_seed"][f] for f in ("sifir", "gri", "satir")) and \
                all(o["tablo_seed"]["zaman"][k] == gercek["tablo_seed"]["zaman"][k] for k in gercek["tablo_seed"]["zaman"] if k != "dual")
            kontrol("B5 tam: dual dışı bütün hücreler mevcut h14_gf_T.json ile aynı (regresyon yok)", ayni)
    finally:
        shutil.rmtree(kok, ignore_errors=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tam", action="store_true")
    a = ap.parse_args()
    test_h15()
    test_h14(a.tam)
    print(f"SONUÇ: {sum(SONUC)}/{len(SONUC)}")
    return 0 if all(SONUC) else 1


if __name__ == "__main__":
    sys.exit(main())
