# -*- coding: utf-8 -*-
"""H13b `ozet` kuru testi: sahte koşumlar GEÇİCİ kökte (gerçek runs/ ve sonuclar/'a yazmaz) → etiket / alt not / tavan
(a)–(e) mantığı kart 'Karar kuralı' ile beklendiği gibi mi. Kp ve K0 seed Δ'ları kartın bildiği H13 değerleri. Bootstrap kapalı.
Kullanım: env/.venv/Scripts/python.exe varyantlar/h13b_kp_kontrol/ozet_kuru_test.py
"""
import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts" / "analiz"))
import h13b_kp_kontrol as HB  # noqa: E402

SEN = HB.DOLGU_SEN
NOOP = {"sifir": 22.0, "gri": 24.5, "satir": 27.3}
KP = {"sifir": [3.88, 4.75, 3.39], "gri": [2.73, 3.57, 2.80], "satir": [1.94, 1.50, 1.09]}   # kart körlük beyanı
K0 = {"sifir": 5.61, "gri": 3.82, "satir": 2.19}


def yaz(d, m):
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    (d / ".done").write_text(json.dumps({"rc": 0}), encoding="utf-8")


def metrik(paket, ek=None, tespit=1000.0, p50_ek=0.0):
    m = {"h13_ref_temiz": 50.0, "h13_esleme_ihlal": 0, "h13b_f_ihlal": 0, "h13b_olcek_sapma_maks": 1e-8, "h13b_phat_fark_maks": 0.0}
    for f, v in paket.items():
        m[f"h13_paket__{f}"] = v
        for q, dv in (("p30", 1.0), ("p50", -1.0 + p50_ek)):
            sc = SEN[f][q]
            m[f"val_map50__{sc}"] = v + dv
            m.update({f"h13_n_tespit__{sc}": tespit, f"val_fppi__{sc}": tespit / 600, f"h13_duy_saglam__{sc}": 0.43,
                      f"h13_duy_kayip__{sc}": 0.30, f"h13_fp_saglam_serit__{sc}": tespit / 2, f"h13_fp_kayip_serit__{sc}": tespit / 5})
    m.update(ek or {})
    return m


def g(v, s):
    return v[s] if isinstance(v, (list, tuple)) else v


def senaryo(t, seedler=(0, 1, 2), birim=True):
    kok = Path(tempfile.mkdtemp(prefix="h13b_kuru_"))
    for s in seedler:
        yaz(kok / "runs" / HB.REF["noop"][s], metrik(NOOP))
        yaz(kok / "runs" / HB.REF["Kp"][s], metrik({f: NOOP[f] + KP[f][s] for f in SEN}, tespit=830.0))
        yaz(kok / "runs" / HB.REF["K0"][s], metrik({f: NOOP[f] + K0[f] for f in SEN}))
        for kol in HB.YENI:
            D = t[kol]
            yaz(kok / "runs" / f"20990101-00000{s}_h13b_h01_{kol}_s{s}",
                metrik({f: NOOP[f] + g(D[f], s) for f in SEN}, t.get(f"ek_{kol}"), tespit=g(t.get(f"tespit_{kol}", 800.0), s),
                       p50_ek=t.get(f"p50_ek_{kol}", 0.0)))
    if birim:
        yaz(kok / "runs" / "20990101-000000_h13b_birim_s0", {"birim_gecti": 1, "h13b_ana": 1})
    c = kok / "ozet.json"
    HB.cmd_ozet(types.SimpleNamespace(kok=str(kok), ref_kok=str(kok), seedler=",".join(map(str, seedler)),
                                      bootstrap=0, rng=0, cikti=str(c)))
    out = json.loads(c.read_text(encoding="utf-8"))
    shutil.rmtree(kok, ignore_errors=True)
    return out


def T(ters_g, ikisi_g, ters_0=-0.5, ters_s=-0.5, ikisi_0=1.0, ikisi_s=0.5, **kw):
    return dict({"Kpters": {"sifir": ters_0, "gri": ters_g, "satir": ters_s},
                 "Kpikisi": {"sifir": ikisi_0, "gri": ikisi_g, "satir": ikisi_s}}, **kw)


DURUMLAR = [
    # ad, tanım, birincil başı, ikincil başı, alt notlar (tam küme), kırmızı (tam küme), seedler, birim
    ("BİLGİ + GÖRELİ AĞIRLIK", T(-0.5, 1.0), "BİLGİ", "BİLGİ", ["GÖRELİ AĞIRLIK"], [], (0, 1, 2), True),
    ("BİLGİ + KISMA YETER (J 0.53)", T(-0.5, 2.5), "BİLGİ", "BİLGİ", ["KISMA YETER"], [], (0, 1, 2), True),
    ("GENEL + KÜRESEL", T(2.6, 2.5, ters_0=3.5), "GENEL KÜÇÜLTME", "GENEL KÜÇÜLTME", ["KÜRESEL"], [], (0, 1, 2), True),
    ("GENEL, KÜRESEL değil (ikisi 1.0)", T(2.6, 1.0, ters_0=2.0), "GENEL KÜÇÜLTME", "KARIŞIK", [], [], (0, 1, 2), True),
    ("KARIŞIK (ters 1.5)", T(1.5, 2.0), "KARIŞIK", "BİLGİ", [], [], (0, 1, 2), True),
    ("sınır: ters 0.88 → I 2.153 ≥ 2.15 → BİLGİ", T(0.88, 1.0), "BİLGİ", "BİLGİ", ["GÖRELİ AĞIRLIK"], [], (0, 1, 2), True),
    ("sınır: ters 0.90 → I 2.133 → KARIŞIK", T(0.90, 1.0), "KARIŞIK", "BİLGİ", [], [], (0, 1, 2), True),
    ("sınır: ters 2.151 → GENEL (2.15 tam değeri sahte veride kayan nokta 2.1499…)", T(2.151, 1.0), "GENEL KÜÇÜLTME", "BİLGİ", [], [], (0, 1, 2), True),
    ("sınır: ters 2.14 → KARIŞIK", T(2.14, 1.0), "KARIŞIK", "BİLGİ", [], [], (0, 1, 2), True),
    ("BİLGİ eşikleri ama 1 seed I ≤ 0 → KARIŞIK", T([-0.5, -0.5, 3.0], 1.0), "KARIŞIK", "BİLGİ", [], [], (0, 1, 2), True),
    ("GENEL eşikleri ama 1 seed ters ≤ 0 → KARIŞIK", T([3.5, 3.6, -0.1], 1.0), "KARIŞIK", "BİLGİ", [], [], (0, 1, 2), True),
    ("ikincil sıfır GENEL (ters_0 3.01)", T(-0.5, 1.0, ters_0=3.02), "BİLGİ", "GENEL KÜÇÜLTME", ["GÖRELİ AĞIRLIK"], [], (0, 1, 2), True),
    ("ikincil sıfır 3.00 → KARIŞIK", T(-0.5, 1.0, ters_0=3.0), "BİLGİ", "KARIŞIK", ["GÖRELİ AĞIRLIK"], [], (0, 1, 2), True),
    ("tavan (b): ters G 4.9 > K0 3.82 + 1", T(4.9, 1.0), "KIRMIZI", "KIRMIZI", [], ["b"], (0, 1, 2), True),
    ("tavan (c): p50 > 31 (Kpikisi)", T(-0.5, 1.0, p50_ek_Kpikisi=6.0), "KIRMIZI", "KIRMIZI", [], ["c"], (0, 1, 2), True),
    ("tavan (d): s0 Δ_ters(G) 6.5", T([6.5, 0.0, 0.0], 1.0), "KIRMIZI", "KIRMIZI", [], ["d"], (0, 1, 2), True),
    ("tavan (e): Kpters tespit %25 noop", T(-0.5, 1.0, tespit_Kpters=250.0), "KIRMIZI", "KIRMIZI", [], ["e"], (0, 1, 2), True),
    ("tavan (a): birim yok", T(-0.5, 1.0), "KIRMIZI", "KIRMIZI", [], ["a"], (0, 1, 2), False),
    ("tavan (a): p̂ farkı 1e-9", T(-0.5, 1.0, ek_Kpters={"h13b_phat_fark_maks": 1e-9}), "KIRMIZI", "KIRMIZI", [], ["a"], (0, 1, 2), True),
    ("n = 2 tanısal", T(-0.5, 1.0), "BİLGİ", "BİLGİ", ["GÖRELİ AĞIRLIK"], [], (0, 1), True),
]


def main():
    HB.H11._utf8()
    gecen = 0
    for ad, t, e1, e2, alt, kir, seedler, birim in DURUMLAR:
        o = senaryo(t, seedler, birim)
        z = o["ozet"]
        ok = (z["etiket_birincil_gri"].startswith(e1) and z["etiket_ikincil_sifir"].startswith(e2)
              and z["alt_notlar"] == alt and sorted(o["kirmizi_bayrak"]) == sorted(kir)
              and z["satir_betimleyici"].startswith("ETİKET YOK")
              and (len(seedler) == 3 or "tanısal" in z["etiket_birincil_gri"]))
        gecen += ok
        print(f"{'OK ' if ok else 'HATA'} {ad}: {z['etiket_birincil_gri']} | {z['etiket_ikincil_sifir']} | alt {z['alt_notlar']} "
              f"| kırmızı {o['kirmizi_bayrak']} | I_G {z['paket']['I']['gri']:.3f} J_G {z['paket']['J']['gri']:.3f}")
    # Q ve mekanizma tanımı denetimi (ilk durum)
    o = senaryo(DURUMLAR[0][1])
    P = o["ozet"]["paket"]
    q_ok = abs(P["Q_ters"]["gri"] - (-0.5 / P["delta_Kp"]["gri"])) < 1e-9 and abs(P["delta_Kp"]["gri"] - 3.0333333) < 1e-6
    mk = o["mekanizma"]["Kpters"]["noop_a_gore"]
    mek_ok = abs(mk["tespit_deg"] - (-0.2)) < 1e-9 and abs(mk["duy_saglam_fark"]) < 1e-12
    print(f"{'OK ' if q_ok else 'HATA'} Q_ters(G) ve Δ̄_Kp(G) = 3.033 · {'OK ' if mek_ok else 'HATA'} mekanizma (tespit −%20)")
    toplam = len(DURUMLAR) + 2
    gecen += q_ok + mek_ok
    print(f"{gecen}/{toplam}")
    sys.exit(0 if gecen == toplam else 1)


if __name__ == "__main__":
    main()
