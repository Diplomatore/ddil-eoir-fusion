# -*- coding: utf-8 -*-
"""Çapraz-koşum / çapraz-metrik TAVAN kuralları (literatur-cipa.md §6) — SK/beklenti_kontrol.py'nin TAMAMLAYICISI.

Yerleşik kapı (beklenti_kontrol.py) tek bir ana metrik üzerinde çalışır; §6 kural 1 ise farklı koşumların farklı
metriklerini karşılaştırır (ör. füzyonun IR-kararması mAP50'si ≤ RGB-only'nin temiz mAP50'si + 2). Bu kurallar
beklenti dosyasının `ozel_kurallar` alanında ÖN-KAYITLIDIR (koşumdan önce yazıldı); bu betik onları uygular.
Kuyruklar arası referans (k3-cft'deki CFT ↔ k3-yolo'daki RGB-only) için `--kuyruklar` birden fazla ad alır.

Kural biçimi:
 {"tur": "capraz_tavan", "varyant": "yolov8_dual", "metrik": "val_map50__ir_karartma",
  "referans": "yolov8_rgb", "referans_metrik": "val_map50", "en_cok": 2.0, "seviye": "İHLAL"|"UYARI", "kaynak": "..."}
   → ort(varyant.metrik) − ort(referans.referans_metrik) ≤ en_cok
 {"tur": "metrik_aralik", "varyant": "...", "metrik": "...", "alt": x, "ust": y, "seviye": ..., "kaynak": "..."}

SEED-EŞLİ kural türleri (2026-12-07, K4 H04: Kol A − Kol B aynı seed'lerle; mevcut türlerin davranışı DEĞİŞMEDİ):
 {"tur": "esli_fark", "varyant": A, "referans": B, "metrik": m, ["referans_metrik": m2], ["seedler": ["0"]],
  ["alt": x], ["ust": y], ["min_n": k], ["eksik_seviye": "İHLAL"|"UYARI" (vars. UYARI)], "seviye": ..., "kaynak": ...}
   → Δ̄ = ort_s [A_s.m − B_s.m2] (ortak seed'ler; `seedler` verilirse yalnız onlar ve HEPSİ bulunmalı); alt ≤ Δ̄ ≤ ust
 {"tur": "esli_oran", ... aynı alanlar} → ort_s(A_s.m) / ort_s(B_s.m2) (ortak seed'ler); alt ≤ oran ≤ ust
 {"tur": "seed_aralik", "varyant": V, "metrik": m, ["seedler"], ["alt"], ["ust"], ["min_n"], ["eksik_seviye"], ...}
   → HER seed'in değeri [alt, ust] içinde (biri dışarıdaysa `seviye`)
 {"tur": "esli_fark_fark", "varyant": A, "referans": B, "metrik": m1, "metrik2": m2, ["seedler"], ["alt"], ["ust"],
  ["min_n"], ["eksik_seviye"], ...}   (2026-12-08, K4 H05 tavan (f); mevcut türler DEĞİŞMEDİ)
   → Δ̄(m1) − Δ̄(m2) = ort_s [(A_s.m1 − B_s.m1) − (A_s.m2 − B_s.m2)]; alt ≤ değer ≤ ust
 Seed eşleme config.json 'seed' alanından; aynı (varyant, seed) birden fazlaysa en yeni koşum klasörü (ad sırası) alınır.
 Eksik veri (seed/metrik yok ya da n < min_n) → `eksik_seviye` (s0 kapısı gibi DURDURAN kurallarda İHLAL verilir).

Kullanım:
  python beklenti_ozel.py --kok WS --beklenti kuyruk/k3-yolo.beklenti.json --kuyruklar k3-yolo[,k3-cft] --asama 4
Çıkış: 0 GEÇTİ · 1 UYARI · 2 İHLAL · 3 veri yok. Rapor: sonuclar/beklenti-ozel-<ilk kuyruk>-asama<k>.md
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean


def kosumlar(kok, kuyruklar, asama):
    out = defaultdict(list)
    for d in (kok / "runs").glob("*/"):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cj = json.loads(c.read_text(encoding="utf-8")); dj = json.loads(dn.read_text(encoding="utf-8"))
        kq = str(cj.get("kuyruk") or "")
        if not any(kq == k or kq.startswith(k + "-devam") for k in kuyruklar):
            continue
        if asama is not None and int(cj.get("asama", 3)) != asama:
            continue
        if dj.get("rc") == 0 and dj.get("metrics"):
            out[cj["varyant"]].append(dj["metrics"])
    return out


def ort(K, v, m):
    xs = [float(x[m]) for x in K.get(v, []) if isinstance(x.get(m), (int, float)) and math.isfinite(float(x[m]))]
    return (mean(xs), len(xs)) if xs else (None, 0)


def kosumlar_seedli(kok, kuyruklar):
    """varyant → seed (str) → metrics (rc 0). Aynı (varyant, seed) birden fazlaysa en yeni klasör (ad sırası) kazanır."""
    out = defaultdict(dict)
    for d in sorted((kok / "runs").glob("*/")):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cj = json.loads(c.read_text(encoding="utf-8")); dj = json.loads(dn.read_text(encoding="utf-8"))
        kq = str(cj.get("kuyruk") or "")
        if not any(kq == k or kq.startswith(k + "-devam") for k in kuyruklar):
            continue
        if dj.get("rc") == 0 and dj.get("metrics"):
            out[cj["varyant"]][str(cj.get("seed"))] = dj["metrics"]
    return out


def _deger(x, m):
    v = x.get(m)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) else None


def esli_kural(KS, r):
    """esli_fark / esli_oran / seed_aralik / esli_fark_fark → (seviye, mesaj)."""
    sev, eksik = r.get("seviye", "İHLAL"), r.get("eksik_seviye", "UYARI")
    istenen = [str(s) for s in r["seedler"]] if r.get("seedler") is not None else None
    alt, ust = r.get("alt"), r.get("ust")

    def aralikta(x):
        return (alt is None or x >= alt) and (ust is None or x <= ust)
    sinir = f"[{'-∞' if alt is None else alt}, {'+∞' if ust is None else ust}]"
    if r["tur"] == "seed_aralik":
        A = KS.get(r["varyant"], {})
        seedler = istenen if istenen is not None else sorted(A)
        degerler = {s: _deger(A[s], r["metrik"]) if s in A else None for s in seedler}
        yok = [s for s, x in degerler.items() if x is None]
        var = {s: x for s, x in degerler.items() if x is not None}
        if yok or len(var) < r.get("min_n", 1):
            return eksik, f"veri eksik: {r['varyant']}.{r['metrik']} seed {yok or '-'} (n={len(var)}, en az {r.get('min_n', 1)})"
        kotu = {s: x for s, x in var.items() if not aralikta(x)}
        return ("OK" if not kotu else sev), (f"{r['varyant']}.{r['metrik']} her seed {sinir}: "
                                             + ", ".join(f"s{s}={x:.4g}{'' if s not in kotu else ' ✖'}" for s, x in var.items()))
    A, B = KS.get(r["varyant"], {}), KS.get(r["referans"], {})
    if r["tur"] == "esli_fark_fark":
        m1, m2_ = r["metrik"], r["metrik2"]
        ortak = sorted(set(A) & set(B)) if istenen is None else istenen

        def ff(s):
            if s not in A or s not in B:
                return None
            d = [_deger(A[s], m1), _deger(B[s], m1), _deger(A[s], m2_), _deger(B[s], m2_)]
            return None if any(x is None for x in d) else (d[0] - d[1]) - (d[2] - d[3])
        degerler = {s: ff(s) for s in ortak}
        yok = [s for s, x in degerler.items() if x is None]
        tam = {s: x for s, x in degerler.items() if x is not None}
        if yok or len(tam) < r.get("min_n", 1):
            return eksik, (f"veri eksik: {r['varyant']} / {r['referans']} {m1}, {m2_} seed {yok or '-'} "
                           f"(eşli n={len(tam)}, en az {r.get('min_n', 1)})")
        d = mean(tam.values())
        ok = aralikta(d)
        return ("OK" if ok else sev), (f"Δ̄({m1}) − Δ̄({m2_}) [{r['varyant']} − {r['referans']}] = {d:+.3f} (n={len(tam)}; "
                                       + ", ".join(f"s{s} {v:+.2f}" for s, v in tam.items())
                                       + f") {'∈' if ok else '∉'} {sinir}")
    m2 = r.get("referans_metrik", r["metrik"])
    ortak = sorted(set(A) & set(B)) if istenen is None else istenen
    ciftler = {s: (_deger(A[s], r["metrik"]) if s in A else None, _deger(B[s], m2) if s in B else None) for s in ortak}
    yok = [s for s, (x, y) in ciftler.items() if x is None or y is None]
    tam = {s: xy for s, xy in ciftler.items() if xy[0] is not None and xy[1] is not None}
    if yok or len(tam) < r.get("min_n", 1):
        return eksik, (f"veri eksik: {r['varyant']}.{r['metrik']} / {r['referans']}.{m2} seed {yok or '-'} "
                       f"(eşli n={len(tam)}, en az {r.get('min_n', 1)})")
    if r["tur"] == "esli_fark":
        farklar = {s: x - y for s, (x, y) in tam.items()}
        d = mean(farklar.values())
        ok = aralikta(d)
        return ("OK" if ok else sev), (f"Δ̄({r['varyant']}.{r['metrik']} − {r['referans']}.{m2}) = {d:+.3f} (n={len(tam)}; "
                                       + ", ".join(f"s{s} {v:+.2f}" for s, v in farklar.items())
                                       + f") {'∈' if ok else '∉'} {sinir}")
    pay, payda = mean(x for x, _ in tam.values()), mean(y for _, y in tam.values())
    oran = pay / payda if payda else float("inf")
    ok = aralikta(oran)
    return ("OK" if ok else sev), (f"{r['varyant']}.{r['metrik']} / {r['referans']}.{m2} = {pay:.4g}/{payda:.4g} = {oran:.3f} "
                                   f"(n={len(tam)}) {'∈' if ok else '∉'} {sinir}")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kok", required=True)
    ap.add_argument("--beklenti", required=True)
    ap.add_argument("--kuyruklar", required=True)
    ap.add_argument("--asama", type=int, default=None, help="yalnız bu aşamanın koşumları (vars. hepsi)")
    a = ap.parse_args()
    kok = Path(a.kok).resolve()
    bp = Path(a.beklenti)
    bp = bp if bp.is_absolute() else kok / bp
    B = json.loads(bp.read_text(encoding="utf-8"))
    kurallar = [r for r in B.get("ozel_kurallar", []) if a.asama is None or a.asama in r.get("asamalar", [a.asama])]
    kuyruklar = a.kuyruklar.split(",")
    K = kosumlar(kok, kuyruklar, None)  # referanslar başka aşamada/kuyrukta olabilir → hepsi; varyant adı ayırt eder
    KS = None  # seed-eşli kurallar için (yalnız gerekirse kurulur)
    bulgular = []
    for r in kurallar:
        sev = r.get("seviye", "İHLAL")
        if r["tur"] == "capraz_tavan":
            x, nx = ort(K, r["varyant"], r["metrik"])
            y, ny = ort(K, r["referans"], r["referans_metrik"])
            if x is None or y is None:
                bulgular.append(("UYARI", r, f"veri yok: {r['varyant']}.{r['metrik']} (n={nx}) / {r['referans']}.{r['referans_metrik']} (n={ny})"))
                continue
            fark = x - y
            ok = fark <= r["en_cok"]
            bulgular.append(("OK" if ok else sev, r, f"{r['varyant']}.{r['metrik']}={x:.2f} (n={nx}) − {r['referans']}.{r['referans_metrik']}={y:.2f} "
                             f"(n={ny}) = {fark:+.2f} {'≤' if ok else '>'} {r['en_cok']}"
                             + ("" if ok else " → GÖRÜLMEMİŞ KADAR İYİ: bozulma uygulanmıyor/sızıntı/kol karışması soruşturması")))
        elif r["tur"] == "metrik_aralik":
            x, nx = ort(K, r["varyant"], r["metrik"])
            if x is None:
                bulgular.append(("UYARI", r, f"veri yok: {r['varyant']}.{r['metrik']}")); continue
            ok = r["alt"] <= x <= r["ust"]
            bulgular.append(("OK" if ok else sev, r, f"{r['varyant']}.{r['metrik']}={x:.4g} (n={nx}) {'∈' if ok else '∉'} [{r['alt']}, {r['ust']}]"))
        elif r["tur"] in ("esli_fark", "esli_oran", "seed_aralik", "esli_fark_fark"):
            if KS is None:
                KS = kosumlar_seedli(kok, kuyruklar)
            s_, m_ = esli_kural(KS, r)
            bulgular.append((s_, r, m_))
        else:
            bulgular.append(("UYARI", r, "bilinmeyen kural"))
    if not kurallar:
        print("VERİ YOK: bu aşama için özel kural yok"); return 3
    ihlal = [b for b in bulgular if b[0] == "İHLAL"]; uyari = [b for b in bulgular if b[0] == "UYARI"]
    karar = "İHLAL" if ihlal else ("GEÇTİ (uyarılı)" if uyari else "GEÇTİ")
    L = [f"# Özel Beklenti Kapısı (§6 tavan) — {','.join(kuyruklar)} aşama {a.asama} → **{karar}**",
         f"*{datetime.now():%Y-%m-%d %H:%M}* · beklenti `{bp.name}` · varyantlar: "
         + ", ".join(f"{v}(n={len(x)})" for v, x in sorted(K.items())), "",
         "| seviye | kural | bulgu | kaynak |", "|---|---|---|---|"]
    for s, r, m in bulgular:
        L.append(f"| {s} | {r['tur']} | {m} | {r.get('kaynak', '?')} |")
    out = kok / "sonuclar" / f"beklenti-ozel-{kuyruklar[0]}-asama{a.asama}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L)); print(f"yazıldı: {out}")
    return 2 if ihlal else (1 if uyari else 0)


if __name__ == "__main__":
    sys.exit(main())
