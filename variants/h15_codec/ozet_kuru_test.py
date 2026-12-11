# -*- coding: utf-8 -*-
"""H15 `ozet` kuru testi: geçici kökte sahte koşumlarla (h15_*, h11_*_ref / h11_*, h13_h01_{noop,K0,Kp}, h15_kahin_*, sifirref)
etiket (kart kural (1)), yakınlık sınıfı (2), kâhin (3), alt notlar ve tavan (a)(d)(f)(g) mantığı. Gerçek koşum/val'e dokunmaz.
Kullanım: env/.venv/Scripts/python.exe variants/h15_codec/ozet_kuru_test.py"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
for _p in (str(WS), str(WS / "scripts"), str(WS / "scripts" / "analysis"), str(WS / "variants" / "h11_padding")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import h15_codec as K  # noqa: E402

SONUC = []


def kos(kok, ad, sd, m):
    d = kok / "runs" / f"20261209-120000_{ad}_s{sd}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    (d / ".done").write_text(json.dumps({"rc": 0}), encoding="utf-8")


def senaryo(kok, dU, dZ=None, dkS=None, C=-0.5, a_fark=0.0, kahinU=3.0, p50_kodek=20.0, dS_dual=8.46, temiz=35.0):
    """Model başına paket değerleri: paket_0 (H11 yerel ref), G, S (H11), U/Z/kS (H15). Çift Δ'ları seed'den bağımsız sabit."""
    dZ = dU if dZ is None else dZ
    dkS = 5.65 if dkS is None else dkS
    taban = {"dual": 20.0, "rgb": 18.0, "ir": 17.0, "kolB": 22.0, "h01": 25.65, "kolA": 26.73}
    for mo, p0 in taban.items():
        for sd in (0, 1, 2):
            jit = 0.1 * sd
            P0 = p0 + jit
            # dual → H01 farkı: Δ0 5.65, ΔG 3.43, ΔS 2.94; KolA−KolB: 4.73 / 2.49 / 2.26
            G = P0 + (4.36 if mo in ("dual", "rgb", "ir", "kolB") else (4.36 - 5.65 + 3.43 if mo == "h01" else 4.0 - 4.73 + 2.49))
            S = P0 + (dS_dual if mo in ("dual", "rgb", "ir", "kolB") else (dS_dual - 5.65 + 2.94 if mo == "h01" else 7.0 - 4.73 + 2.26))
            if mo in ("h01",):
                U = 20.0 + 5.5 + jit + dU
                Z = 20.0 + 7.0 + jit + dZ
                kS = 20.0 - 0.3 + jit + dkS
            elif mo == "kolA":
                U = 22.0 + 4.5 + jit + dU * 4.73 / 5.65
                Z, kS = U, 22.0 + jit + 4.73
            elif mo == "kolB":
                U, Z, kS = 22.0 + 4.5 + jit, 22.0 + 6 + jit, 22.0 + jit
            else:
                U, Z, kS = P0 + 5.5, P0 + 7.0, P0 - 0.3
            kos(kok, f"h11_{mo}_ref", sd, {"h11_paket_ort__sifir": P0, "val_map50__paket_kaybi_p50": P0 - 2})
            kos(kok, f"h11_{mo}", sd, {"h11_paket_ort__gri": G, "h11_paket_ort__satir": S})
            m = {"h15_ref_temiz": temiz, "val_map50__kodek_temiz": temiz + C, "h15_C": C, "h15_esleme_ihlal": 0}
            for kol, v in (("U", U), ("Z", Z), ("sifir", kS), ("Udb0", U - 0.5)):
                m[f"h15_paket__{kol}"] = v
                m[f"val_map50__kodek_p30_{kol}"] = v + 2
                m[f"val_map50__kodek_p50_{kol}"] = p50_kodek if (mo == "dual" and kol == "U") else min(v - 2, 25.0)
            kos(kok, f"h15_{mo}", sd, m)
        if mo in ("h01", "dual"):
            kos(kok, f"h15_{mo}_sifirref", 0, {"h15_a_fark_maks": a_fark})
    for sd in (0, 1, 2):
        kos(kok, "h13_h01_noop", sd, {"h13_paket__sifir": 25.0, "h13_paket__gri": 27.0, "h13_paket__satir": 29.0})
        kos(kok, "h13_h01_K0", sd, {"h13_paket__sifir": 30.61, "h13_paket__gri": 30.82, "h13_paket__satir": 31.19})
        kos(kok, "h13_h01_Kp", sd, {"h13_paket__sifir": 29.0, "h13_paket__gri": 30.0, "h13_paket__satir": 30.5})
        U_h01 = 20.0 + 5.5 + 0.1 * sd + dU
        kos(kok, "h15_kahin_K0", sd, {"h15_paket__U": U_h01 + kahinU, "h15_paket__Z": U_h01 + 1, "h15_paket__sifir": U_h01,
                                      "val_map50__kodek_p50_U": 25.0})
        kos(kok, "h15_kahin_Kp", sd, {"h15_paket__U": U_h01 + 1, "h15_paket__Z": U_h01, "h15_paket__sifir": U_h01})


def calistir(adi, **kw):
    kok = Path(tempfile.mkdtemp(prefix="h15_ozet_"))
    try:
        senaryo(kok, **kw)
        # gerçek results/analysis/h15_goruntu_*.json okunmasın (görüntü tavanları (b)(c)(e) burada sınanmaz)
        K.ANALIZ = kok / "analysis"
        cikti = kok / "o.json"
        K.cmd_ozet(argparse.Namespace(kok=str(kok), bootstrap=0, rng=0, gf_yok=True, cikti=str(cikti)))
        return json.loads(cikti.read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(kok, ignore_errors=True)


def kontrol(ad, ok, ayr=""):
    SONUC.append(ok)
    print(f"  [{'OK ' if ok else 'HATA'}] {ad}" + (f" — {ayr}" if ayr else ""), flush=True)


def main():
    K._utf8()
    print("H15 ozet kuru testi")
    # 1) Δ̄_U = 3.1 → R_U ≈ 0.549: ARA + GERÇEKÇİ-BENZERİ; kâhin Δ_K0(U) 3.0 / Δ_K0(0) 5.61 → R 0.535 ARA
    o = calistir("ara", dU=3.1 - 5.65 + 5.65 - 5.5 + 5.5 - 0.0)   # h01 U − dual U = (25.5 + dU) − (20 + 5.5) = dU
    c = o["ciftler"]["H01|dual (birincil)"]
    kontrol("1 R_U ≈ 0.549 → ARA", c["etiket"].get("U") == "ARA" and abs(c["R"]["U"] - 3.1 / 5.65) < 1e-6, f"{c['R']['U']:.3f} {c['etiket']}")
    kontrol("1b R_GS = ort(0.607, 0.520) → GERÇEKÇİ-BENZERİ", c["yakinlik"].get("U") == "GERÇEKÇİ-BENZERİ" and abs(c["R_GS"] - (3.43 / 5.65 + 2.94 / 5.65) / 2) < 1e-6,
            f"R_GS {c['R_GS']:.3f}")
    k = o["kahin"]["K0"]
    kontrol("1c kâhin Δ_K0(0) = 5.61, R_KM^U = 3/5.61 → ARA", abs(k["delta_0"] - 5.61) < 1e-6 and k["etiket"]["U"] == "ARA", f"{k['R']['U']:.3f}")
    kontrol("1d kırmızı bayrak yok", not o["kirmizi_bayrak"], str(o["kirmizi_bayrak"]))
    kontrol("1e SIFIR EN SERT: 18 model-seed, D_U > 0 sayımı", o["sifir_en_sert"]["n"] == 18, str(o["sifir_en_sert"]))
    # 2) Δ̄_U = 5.0 → R 0.885 → BAĞIMSIZ + SIFIR-BENZERİ
    o = calistir("bag", dU=5.0)
    c = o["ciftler"]["H01|dual (birincil)"]
    kontrol("2 R_U 0.885 → BAĞIMSIZ, SIFIR-BENZERİ", c["etiket"].get("U") == "BAĞIMSIZ" and c["yakinlik"]["U"] == "SIFIR-BENZERİ")
    # 3) Δ̄_U = −0.5 → ÇEVİRİR; Δ̄_U = 1.0 → R 0.177 → ÇÖKTÜ + GERÇEKÇİDEN-SERT
    o = calistir("cev", dU=-0.5)
    kontrol("3 Δ̄_U −0.5 (3/3 ≤ 0) → ÇEVİRİR", o["ciftler"]["H01|dual (birincil)"]["etiket"].get("U") == "ÇEVİRİR")
    o = calistir("cok", dU=1.0)
    c = o["ciftler"]["H01|dual (birincil)"]
    kontrol("3b R_U 0.177 → ÇÖKTÜ, GERÇEKÇİDEN-SERT", c["etiket"].get("U") == "ÇÖKTÜ" and c["yakinlik"]["U"] == "GERÇEKÇİDEN-SERT")
    # 4) SIKIŞTIRMA KARIŞIKLIĞI: Δ̄_kS − Δ̄_0 > 1 ; ZAMANSAL FARKLI: Z sınıfı U'dan farklı
    o = calistir("alt", dU=3.1, dZ=5.0, dkS=7.2)
    c = o["ciftler"]["H01|dual (birincil)"]
    kontrol("4 alt notlar SIKIŞTIRMA KARIŞIKLIĞI + ZAMANSAL FARKLI", "SIKIŞTIRMA KARIŞIKLIĞI" in c["alt_not"] and "ZAMANSAL FARKLI" in c["alt_not"],
            str(c["alt_not"]))
    # 5) tavanlar
    o = calistir("g", dU=8.0)
    kontrol("5 (g) Δ̄_U > Δ̄_0 + 2 → KIRMIZI BAYRAK, etiket yok", "g" in o["kirmizi_bayrak"] and
            str(o["ciftler"]["H01|dual (birincil)"]["etiket"]).startswith("KIRMIZI"), str(o["kirmizi_bayrak"]))
    o = calistir("d", dU=3.1, C=-3.5)
    kontrol("5b (d) C < −3 → bayrak", "d" in o["kirmizi_bayrak"])
    o = calistir("a", dU=3.1, a_fark=0.02)
    kontrol("5c (a) sıfır p50 yeniden değerlendirme farkı > 0.01 → bayrak", "a" in o["kirmizi_bayrak"])
    o = calistir("f", dU=3.1, p50_kodek=34.5)
    kontrol("5d (f) p50 > temiz − 1.0 → bayrak", "f" in o["kirmizi_bayrak"], str(list(o["tavan_bayraklari"]["f"])[:2]))
    o = calistir("gs", dU=3.1, dS_dual=1.0)
    kontrol("5e (g) dolgu görmemiş D̄_U > D̄_S + 3 → bayrak", "g" in o["kirmizi_bayrak"], str(list(o["tavan_bayraklari"]["g"])[:3]))
    print(f"SONUÇ: {sum(SONUC)}/{len(SONUC)}")
    return 0 if all(SONUC) else 1


if __name__ == "__main__":
    sys.exit(main())
