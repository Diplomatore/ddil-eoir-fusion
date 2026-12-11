# -*- coding: utf-8 -*-
"""H13 `ozet` kuru testi: sahte koşumlar GEÇİCİ kökte (gerçek runs/ ve sonuclar/'a yazmaz) → etiket / alt not / H14 / tavan
mantığı kart 'Karar kuralı' ile beklendiği gibi mi. Bootstrap kapalı (preds yok).
Kullanım: env/.venv/Scripts/python.exe varyantlar/h13_kahin_maske/ozet_kuru_test.py
"""
import json
import sys
import tempfile
import types
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "scripts" / "analiz"))
import h13_kahin_dolgu as H13  # noqa: E402

SEN = H13.DOLGU_SEN


def kosum(kok, model, kol, s, paket, ek=None):
    d = kok / "runs" / f"20990101-00000{s}_h13_{model}_{kol}_s{s}"
    d.mkdir(parents=True)
    m = {"h13_ref_temiz": 50.0, "h13_maske_hash_esit": 1, "h13_c_oran_fark_maks": 0.0, "h13_f_ihlal": 0, "h13_esleme_ihlal": 0}
    for f, v in paket.items():
        m[f"val_map50__{SEN[f]['p30']}"] = v + 1.0
        m[f"val_map50__{SEN[f]['p50']}"] = v - 1.0
        m[f"h13_paket__{f}"] = v
    if kol == "noop":
        m.update({"h13_a_fark_maks": 0.0, "h13_a_ref_eksik": 0})
    if kol == "K0" and model == "h01":
        m.update({"h13_b_fark_maks": 0.0, "h13_b_ref_eksik": 0})
    if kol == "Kp":
        m["h13_kp_olcek_sapma_maks"] = 1e-8
    if kol == "K0kay":
        m["h13_kay_f_ihlal"] = 0
    m.update(ek or {})
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    (d / ".done").write_text(json.dumps({"rc": 0}), encoding="utf-8")
    (d / "h13_ayar.json").write_text("{}", encoding="utf-8")


def senaryo(tanim, seedler=(0, 1, 2)):
    """tanim: noop (s,f→v), K0 Δ(f), KR Δ, Kp Δ, K0kay Δ, dual noop, dual K0 Δ (seed başına liste ya da sabit)."""
    kok = Path(tempfile.mkdtemp(prefix="h13_kuru_"))
    for s in seedler:
        g = lambda k, f: (tanim[k][f][s] if isinstance(tanim[k][f], (list, tuple)) else tanim[k][f])   # noqa: E731
        noop = {f: g("noop", f) for f in SEN}
        kosum(kok, "h01", "noop", s, noop, tanim.get("ek_noop"))
        for kol in ("K0", "KR", "Kp", "K0kay"):
            kosum(kok, "h01", kol, s, {f: noop[f] + g(kol, f) for f in SEN}, tanim.get(f"ek_{kol}"))
        kosum(kok, "dual", "noop", s, {f: 15.0 for f in SEN})
        kosum(kok, "dual", "K0", s, {f: 15.0 + 5.0 for f in SEN})
    cikti = kok / "ozet.json"
    H13.cmd_ozet(types.SimpleNamespace(kok=str(kok), seedler=",".join(map(str, seedler)), bootstrap=0, rng=0, cikti=str(cikti)))
    return json.loads(cikti.read_text(encoding="utf-8"))


NOOP = {"sifir": 22.0, "gri": 24.5, "satir": 27.3}        # D_G +2.5, D_S +5.3 (taban kayması deseni)
TEMEL = {"noop": NOOP, "K0": {"sifir": 6.0, "gri": 4.0, "satir": 1.0}, "KR": {"sifir": 5.5, "gri": 3.5, "satir": 0.5},
         "Kp": {"sifir": -0.5, "gri": -0.5, "satir": -0.5}, "K0kay": {"sifir": 0.5, "gri": 0.5, "satir": 0.5}}


def tur(ad, deg, **kw):
    t = json.loads(json.dumps(TEMEL))
    for k, v in deg.items():
        t[k] = v
    t.update(kw)
    return ad, t


DURUMLAR = [
    # (ad, tanım, beklenen birincil başlangıcı, beklenen H14 başlangıcı, beklenen alt notlar (alt küme), seedler)
    (*tur("BAĞIMSIZ (R_G 0.667, Δ_G 4.0, 3/3 +)", {}), "DOLGUDAN BAĞIMSIZ", "AÇILIR", {"Kp ≈ 0"}, (0, 1, 2)),
    (*tur("BAĞIMSIZ eşiği tuttu ama 1 seed Δ_G ≤ 0 → ARA", {"K0": {"sifir": 6.0, "gri": [6.0, 6.0, -0.5], "satir": 1.0}}),
     "ARA", "AÇILIR", set(), (0, 1, 2)),
    (*tur("ARA (R_G 0.5)", {"K0": {"sifir": 6.0, "gri": 3.0, "satir": 1.0}}), "ARA", "AÇILIR", set(), (0, 1, 2)),
    (*tur("ARA ama max Δ < MDE → H14 açılmaz", {"K0": {"sifir": 3.0, "gri": 1.5, "satir": 1.0}, "K0kay": {"sifir": -1.0, "gri": 0, "satir": 0}}),
     "ARA", "AÇILMAZ", set(), (0, 1, 2)),
    (*tur("BAĞLI (R_G 0.2)", {"K0": {"sifir": 6.0, "gri": 1.2, "satir": 0.3}}), "DOLGUYA BAĞLI", "AÇILMAZ (DOLGUYA", set(), (0, 1, 2)),
    (*tur("payda koruması Δ̄_K0(0) = 0.8", {"K0": {"sifir": 0.8, "gri": 0.5, "satir": 0.2}, "K0kay": {"sifir": -2.0, "gri": 0, "satir": 0}}),
     "İNCELE", "BEKLER (İNCELE)", set(), (0, 1, 2)),
    (*tur("(g) L̄_0 < 2.15 → KIRMIZI", {"K0kay": {"sifir": 4.5, "gri": 0.5, "satir": 0.5}}), "KIRMIZI BAYRAK", "BEKLER", set(), (0, 1, 2)),
    (*tur("(a) noop ↔ H11 0.02 → KIRMIZI", {}, ek_noop={"h13_a_fark_maks": 0.02}), "KIRMIZI BAYRAK", "BEKLER", set(), (0, 1, 2)),
    (*tur("(c) maske hash eşit değil → KIRMIZI", {}, ek_K0={"h13_maske_hash_esit": 0, "h13_b_fark_maks": 0.0, "h13_b_ref_eksik": 0}),
     "KIRMIZI BAYRAK", "BEKLER", set(), (0, 1, 2)),
    (*tur("(f) K0-kay şerit/hücre ihlali → KIRMIZI", {}, ek_K0kay={"h13_kay_f_ihlal": 3}), "KIRMIZI BAYRAK", "BEKLER", set(), (0, 1, 2)),
    (*tur("KR ÜSTÜN + UÇ NOKTA DEĞİŞMEZ", {"K0": {"sifir": 6.0, "gri": 4.0, "satir": 1.0}, "KR": {"sifir": 7.5, "gri": 5.5, "satir": 2.5},
                                             "noop": {"sifir": 22.0, "gri": 23.5, "satir": 26.0}}),
     "DOLGUDAN BAĞIMSIZ", "AÇILIR", {"KR ÜSTÜN"}, (0, 1, 2)),
    (*tur("n = 1 tanısal", {}), "DOLGUDAN BAĞIMSIZ", "AÇILIR", set(), (0,)),
]


def main():
    H13.H11._utf8()
    sonuc = []
    for ad, t, bek1, bek_h14, bek_alt, seedler in DURUMLAR:
        o = senaryo(t, seedler)
        e1 = o["ozet"].get("etiket_birincil_gri", "")
        h14 = o.get("H14") or ""
        alt = set(o["ozet"].get("alt_notlar", []))
        ok = e1.startswith(bek1) and h14.startswith(bek_h14) and bek_alt <= alt
        if ad.startswith("n = 1"):
            ok = ok and "tanısal" in e1
        if "KR ÜSTÜN" in ad:
            ok = ok and o["ozet"]["kanca_secimi_H14"] == "KR" and "UÇ NOKTA DEĞİŞMEZ" in alt
        sonuc.append(ok)
        print(f"{'GEÇTİ' if ok else 'KALDI'} · {ad} → birincil «{e1}» · ikincil «{o['ozet'].get('etiket_ikincil_satir')}» · "
              f"alt {sorted(alt)} · H14 «{h14}» · kırmızı {o['kirmizi_bayrak']}")
    print(f"{sum(sonuc)}/{len(sonuc)} beklendiği gibi")
    if not all(sonuc):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
