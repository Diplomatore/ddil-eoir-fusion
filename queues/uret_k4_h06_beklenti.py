#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""uret_k4_h06_beklenti.py — queues/k4-h06.beklenti.json ÜRETİCİSİ (yalnız stdlib; H04 üreticisinin deseni).

Kart hypotheses/H06.md'nin s0 kapısı, tavanları (a)–(f) ve öldürme göstergeleri H05'in (ebeveyn, `yolov8_dual_md_dilim`)
sonuçlarına bağlı. H06 kartı yazılırken H05'in hiçbir sonucu görülmemişti (körlük beyanı); sayılar kartta FORMÜLLE sabitlendi:
  s0 kapısı (H05 s0'a göre): Δ_s0(temiz) ≥ −3.0 · epoch_sure_sn ≤ 1.5 × H05 s0 · gecikme_ms ≤ 1.5 × H05 s0 · tavan (a)–(f) yok ·
             md_sayim dört mod oranı H05 s0 ile AYNI sayılar (tek-değişken plasebo) · başlangıç özdeşliği (maks fark 0)
  MDE_paket(H05) = max(1.3, 3.04 · σ_paket(H05, n = 3))   (σ: örneklem std, n−1; H05 kartındaki formülün aynısı)
Bu betik H05 bitince, k4-h06'nın HİÇBİR koşumu yokken bir kez koşulur (şef yerelde ya da k4_h06 defteri hücre 1'de).

Ön koşullar (ONCELIK 'TUR 3+' K.5 dalları; biri tutmazsa DUR, rc 2, dosya yazılmaz):
  - k4-h05 ailesinde (k4-h05, k4-h05-devamN, k4-h05-tamam…) varyant yolov8_dual_md_dilim seed 0/1/2 HER BİRİ rc=0 metrics'li.
    Eksikse: H05 s0 kapısında durduysa → önce H05-tamamlama (s1, s2; H05 kararı değişmez), sonra bu betik.
  - H05 aşama-3 özel kapısında (scripts/beklenti_ozel.py; tavan kuralları İHLAL düzeyinde) İHLAL yok → yoksa "H05 tavan
    bayrağı → H06 BEKLER" (K.5). Öldürme kuralları (UYARI) H06'yı durdurmaz (kart: H05 ÖLDÜR dallarında H06 yine koşar).
  - H05 plasebo denetimi: her seed'de md_oran_{rgb,ir}_{tam,blok} ∈ [0.065, 0.085], md_ikisi_birden = 0.
  - Bu dosya ve k4-h06 koşumu yok (ön-kayıt; --zorla ile geçilir).
  - H05 İNCELE kararı (deney-tahlilci) betikle görülemez: şef H05 tahlilini görmeden k4-h06'yı başlatmaz (defter başlığında da yazılı).
Kullanım: PYTHONIOENCODING=utf-8 <python> queues/uret_k4_h06_beklenti.py [--kok WS] [--cikti queues/k4-h06.beklenti.json] [--zorla]
"""
import argparse
import json
import math
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
V, VD = "yolov8_dual_md_dilim_kapi", "yolov8_dual_md_dilim_kapi_duman"
E, ED = "yolov8_dual_md_dilim", "yolov8_dual_md_dilim_duman"
SEEDLER = ["0", "1", "2"]
PARAM = 4491608
MD = ("md_oran_rgb_tam", "md_oran_rgb_blok", "md_oran_ir_tam", "md_oran_ir_blok")
GEREKLI = ("val_map50", "val_map50_paket_ort", "val_map50_ddil_ort", "epoch_sure_sn", "gecikme_ms") + MD
H01 = {"0": "20261207-044840_yolov8_dual_md_s0", "1": "20261207-054530_yolov8_dual_md_s1", "2": "20261207-064208_yolov8_dual_md_s2"}
H02_S0 = "20261208-051836_yolov8_dual_kapi_s0"


def aile_kosumlari(kok, onek, varyant):
    out = {}
    for d in sorted((kok / "runs").glob("*/")):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cj = json.loads(c.read_text(encoding="utf-8")); dj = json.loads(dn.read_text(encoding="utf-8"))
        if str(cj.get("kuyruk") or "").startswith(onek) and cj.get("varyant") == varyant and dj.get("rc") == 0 and dj.get("metrics"):
            out[str(cj.get("seed"))] = {"run": d.name, "kuyruk": cj["kuyruk"], "m": dj["metrics"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kok", default=str(WS))
    ap.add_argument("--cikti", default="queues/k4-h06.beklenti.json")
    ap.add_argument("--zorla", action="store_true")
    a = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    kok = Path(a.kok).resolve()
    cikti = Path(a.cikti); cikti = cikti if cikti.is_absolute() else kok / cikti
    if cikti.exists() and not a.zorla:
        print(f"DUR: {cikti} zaten var (ön-kayıt bir kez yazılır; --zorla)"); return 2
    h6 = [d.name for d in (kok / "runs").glob("*/") if (d / "config.json").exists()
          and str(json.loads((d / "config.json").read_text(encoding="utf-8")).get("kuyruk") or "").startswith("k4-h06")]
    if h6 and not a.zorla:
        print(f"DUR: k4-h06 koşumu zaten var ({h6[:3]}) → beklenti koşumdan SONRA yazılamaz (M1)"); return 2
    K = aile_kosumlari(kok, "k4-h05", E)
    eksik = [s for s in SEEDLER if s not in K]
    if eksik:
        print(f"DUR: H05 seed(ler) {eksik} rc=0 değil/yok (bulunan: {sorted(K)}). H05 s0 kapısında durduysa ONCELIK K.5: önce "
              "H05-tamamlama (s1, s2; H05 kararı değişmez), sonra bu betik. Kuyruk BAŞLATILMAZ."); return 2
    for s in SEEDLER:
        yok = [g for g in GEREKLI if not isinstance(K[s]["m"].get(g), (int, float)) or not math.isfinite(float(K[s]["m"][g]))]
        if yok:
            print(f"DUR: H05 s{s} ({K[s]['run']}) alan(lar) yok/sonlu değil: {yok}"); return 2
        kotu = [g for g in MD if not 0.065 <= K[s]["m"][g] <= 0.085] + (["md_ikisi_birden"] if K[s]["m"].get("md_ikisi_birden") != 0 else [])
        if kotu:
            print(f"DUR: H05 plasebo denetimi s{s}: {kotu} → K.5 'plasebo başarısız → H06 koşmaz'"); return 2
    kuyruklar = sorted({K[s]["kuyruk"] for s in SEEDLER})
    r = subprocess.run([sys.executable, str(kok / "scripts" / "beklenti_ozel.py"), "--kok", str(kok), "--beklenti",
                        "queues/k4-h05.beklenti.json", "--kuyruklar", ",".join(kuyruklar + ["k4-h01", "k3-yolo-v3"]), "--asama", "3"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(kok))
    if r.returncode == 2:
        print(r.stdout[-3000:])
        print("DUR: H05 aşama-3 özel kapısında İHLAL (tavan bayrağı) → K.5: H06 BEKLER (H05 teşhisi bitene kadar). --zorla yalnız şef kararıyla.")
        if not a.zorla:
            return 2
    h05_ozel_rc = r.returncode
    e0 = K["0"]["m"]
    paket = [float(K[s]["m"]["val_map50_paket_ort"]) for s in SEEDLER]
    sigma = statistics.stdev(paket)
    mde = max(1.3, 3.04 * sigma)
    t0, ep0, gm0, pk0 = float(e0["val_map50"]), float(e0["epoch_sure_sn"]), float(e0["gecikme_ms"]), float(e0["val_map50_paket_ort"])
    D = aile_kosumlari(kok, "k4-h05", ED).get("0")
    k = lambda x, n=6: round(float(x), n)   # noqa: E731
    kay = lambda s: f"H05 s0 {K['0']['run']}: {s}"   # noqa: E731
    a1 = [{"tur": "sonlu"},
          {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "metrik tanımı (yüzde); 2 epoch'ta ~0 (k4-h05 dumanı)"},
          {"tur": "ikincil_aralik", "metrik": "param_sayisi", "alt": PARAM, "ust": PARAM, "kaynak": "H06.md 'Yan etkiler' ≈ 4.49 M (H02 ile aynı); yerel duman 4.491.608"},
          {"tur": "ikincil_aralik", "metrik": "kapi_ozdeslik_maks_fark", "alt": 0.0, "ust": 0.0, "kaynak": "H06.md s0 kapısı: başlangıç özdeşliği (w ≡ 1, H05 mimarisiyle maks fark 0.0)"},
          {"tur": "ikincil_aralik", "metrik": "md_ikisi_birden", "alt": 0, "ust": 0, "kaynak": "H05 preprocess_batch: iki modalite asla birlikte"}]
    if D:
        for g in MD:
            if g in D["m"]:
                a1.append({"tur": "ikincil_aralik", "metrik": g, "alt": D["m"][g], "ust": D["m"][g],
                           "kaynak": f"tek-değişken plasebo: H06 dumanı aynı seed/argümanlarla H05 Colab dumanının ({D['run']}) md sayılarını BİREBİR vermeli (yerel duman: md_sayim.json bayt-aynı)"})
    a1.append({"tur": "min_kosum", "n": 1})
    a2 = [{"tur": "sonlu"},
          {"tur": "aralik", "varyant": V, "alt": 0.0, "ust": k(pk0 + 8.0),
           "kaynak": kay(f"tavan (c) Δ̄(paket) > +8.0 — n=1'de s0-eşli: H05 s0 paket {pk0:.4f} + 8. Paket yönü kapıyı DURDURMAZ (kart; alt sınır yok)")},
          {"tur": "ikincil_aralik", "metrik": "val_map50", "alt": k(t0 - 3.0), "ust": k(t0 + 3.0),
           "kaynak": kay(f"s0 kapısı Δ_s0(temiz) ≥ −3.0 ve tavan (e) Δ(temiz) > +3 (s0-eşli); H05 s0 temiz {t0:.4f}")},
          {"tur": "ikincil_aralik", "metrik": "epoch_sure_sn", "alt": 1, "ust": k(1.5 * ep0, 3), "kaynak": kay(f"s0 kapısı epoch_sure_sn ≤ 1.5 × {ep0}")},
          {"tur": "ikincil_aralik", "metrik": "gecikme_ms", "alt": 0, "ust": k(1.5 * gm0, 4), "kaynak": kay(f"s0 kapısı gecikme_ms ≤ 1.5 × {gm0:.4f}")},
          {"tur": "ikincil_aralik", "metrik": "val_tutma__paket_kaybi_p30", "alt": 0.0, "ust": 0.95, "kaynak": "H06.md tavan (a) (cipa §6 kural 2)"},
          {"tur": "ikincil_aralik", "metrik": "val_tutma__paket_kaybi_p50", "alt": 0.0, "ust": 0.95, "kaynak": "H06.md tavan (a)"},
          {"tur": "ikincil_aralik", "metrik": "val_map50__paket_kaybi_p50", "alt": 0.0, "ust": 31.0, "kaynak": "H06.md tavan (b): seed başına p50 > 31.0"},
          {"tur": "ikincil_aralik", "metrik": "val_map50__ir_karartma", "alt": 0.0, "ust": 27.88, "kaynak": "H06.md tavan (d) IR karartma > 27.88 (cipa §6 kural 1)"},
          {"tur": "ikincil_aralik", "metrik": "val_map50__rgb_karartma", "alt": 0.0, "ust": 33.83, "kaynak": "H06.md tavan (d) RGB karartma > 33.83"},
          {"tur": "ikincil_aralik", "metrik": "param_sayisi", "alt": PARAM, "ust": PARAM, "kaynak": "H06.md 'Yan etkiler'"},
          {"tur": "ikincil_aralik", "metrik": "kapi_ozdeslik_maks_fark", "alt": 0.0, "ust": 0.0, "kaynak": "H06.md s0 kapısı başlangıç özdeşliği"},
          {"tur": "ikincil_aralik", "metrik": "md_ikisi_birden", "alt": 0, "ust": 0, "kaynak": "H05 preprocess_batch"}]
    for g in MD:
        a2.append({"tur": "ikincil_aralik", "metrik": g, "alt": e0[g], "ust": e0[g],
                   "kaynak": kay(f"s0 kapısı 'md_sayim.json'da dört mod oranı ≈ 0.075 (H05 ile AYNI sayılar, tek-değişken plasebo)': H05 s0 {g} = {e0[g]}")})
    a2.append({"tur": "min_kosum", "n": 1})
    a3 = [{"tur": "sonlu"}, {"tur": "farkli_seedler_farkli"}, {"tur": "min_kosum", "n": 2},
          {"tur": "aralik", "varyant": V, "alt": 0.0, "ust": 100.0, "kaynak": "mekanik; Δ̄ tavanları ozel_kurallar'da (3 seed, ebeveyn k4-h05)"},
          {"tur": "ikincil_aralik", "metrik": "param_sayisi", "alt": PARAM, "ust": PARAM, "kaynak": "deterministik"},
          {"tur": "ikincil_aralik", "metrik": "kapi_ozdeslik_maks_fark", "alt": 0.0, "ust": 0.0, "kaynak": "her seed özdeşlik"},
          {"tur": "ikincil_aralik", "metrik": "md_ikisi_birden", "alt": 0, "ust": 0, "kaynak": "H05 preprocess_batch"},
          {"tur": "ikincil_aralik", "metrik": "val_tutma__paket_kaybi_p30", "alt": 0.0, "ust": 0.95, "kaynak": "tavan (a), seed başına"},
          {"tur": "ikincil_aralik", "metrik": "val_tutma__paket_kaybi_p50", "alt": 0.0, "ust": 0.95, "kaynak": "tavan (a), seed başına"},
          {"tur": "ikincil_aralik", "metrik": "val_map50__paket_kaybi_p50", "alt": 0.0, "ust": 31.0, "kaynak": "tavan (b), seed başına"},
          {"tur": "ikincil_aralik", "metrik": "epoch_sure_sn", "alt": 1, "ust": 75, "kaynak": "patoloji tavanı (k4-h02/h05 ile aynı)"}]
    oz = []

    def ozel(tur, sev, kaynak, **kw):
        r_ = {"tur": tur, "asamalar": [3], "varyant": V, "seviye": sev, "kaynak": kaynak}
        if tur != "capraz_tavan":
            r_.update({"referans": E, "seedler": SEEDLER, "min_n": 3, "eksik_seviye": "UYARI"})
        r_.update(kw); oz.append(r_)
    for g in MD:
        ozel("esli_fark", "İHLAL", f"tek-değişken plasebo: md sayıları H05 ile her seed'de aynı (Δ = 0) — {g}", metrik=g, alt=0.0, ust=0.0)
    ozel("esli_fark", "İHLAL", "H06.md tavan (c): Δ̄(paket ort.) > +8.0", metrik="val_map50_paket_ort", ust=8.0)
    ozel("esli_fark", "İHLAL", "H06.md tavan (e): Δ̄(temiz) > +3 (kural 4)", metrik="val_map50", ust=3.0)
    ozel("capraz_tavan", "İHLAL", "H06.md tavan (d) IR karartma > RGB-only + 2 = 27.88 (ortalamalar; referans k3-yolo-v3)",
         metrik="val_map50__ir_karartma", referans="yolov8_rgb", referans_metrik="val_map50", en_cok=2.0)
    ozel("capraz_tavan", "İHLAL", "H06.md tavan (d) RGB karartma > IR-only + 2 = 33.83 (ortalamalar; referans k3-yolo-v3)",
         metrik="val_map50__rgb_karartma", referans="yolov8_ir", referans_metrik="val_map50", en_cok=2.0)
    ozel("esli_fark", "UYARI", f"H06.md ÖLDÜR (i): Δ̄(paket ort.) < MDE_paket(H05) = {mde:.4f} (formül max(1.3, 3.04·σ), σ = {sigma:.4f}, n = 3)",
         metrik="val_map50_paket_ort", alt=round(mde, 4))
    ozel("esli_fark", "UYARI", "H06.md ÖLDÜR (ii): Δ̄(DDIL) < 0", metrik="val_map50_ddil_ort", alt=0.0)
    ozel("esli_fark", "UYARI", "H06.md ÖLDÜR (iii): Δ̄(temiz) < −1.0", metrik="val_map50", alt=-1.0)
    ozel("esli_oran", "UYARI", "H06.md ÖLDÜR (iv): gecikme_ms > 1.5 × H05", metrik="gecikme_ms", ust=1.5)
    ozel("esli_oran", "UYARI", "H06.md ÖLDÜR (iv): epoch_sure_sn > 1.5 × H05", metrik="epoch_sure_sn", ust=1.5)
    ozel("esli_fark", "UYARI", "H06.md TUT koşulu Δ̄(mPC) ≥ 0 (bilgi)", metrik="val_map50_bozulma_ort", alt=0.0)
    oz.append({"tur": "metrik_aralik", "asamalar": [2, 3], "varyant": V, "metrik": "param_sayisi", "alt": PARAM, "ust": PARAM,
               "seviye": "İHLAL", "kaynak": "H06.md 'Yan etkiler'"})
    B = {"_aciklama": (
        "ÖN-KAYIT — queues/uret_k4_h06_beklenti.py ile FORMÜLLE üretildi (H06.md s0 kapısı, tavanlar (a)–(f), ÖLDÜR (i)–(iv); "
        "sayılar H05 sonuçlarından, kartta önceden sabitlenmiş formüllerle), k4-h06'nın hiçbir koşumu yokken. Aşama 1 = Colab duman "
        "(mekanik + H05 dumanıyla md sayıları aynı); aşama 2 = s0 TAM = kartın s0 PATOLOJİ kapısı (İHLAL → s1/s2 başlamaz, kart: DUR, "
        "İNCELE — ÖLDÜR değil; paket/DDIL yönü kapıyı DURDURMAZ); aşama 3 = s1, s2 (son aşama; özel kurallar hücre 6'da, ebeveyn "
        "k4-h05 ailesi, taban k3-yolo-v3). Tavan (f) (mekanizma oranı < 0.05 VE Δ_s(paket) ≤ 0, P3/P4) iki koşullu ve P4 oranı "
        "metrics.json'da değil (kapi_ozet.json) → deney-tahlilci uygular. Keşif etiketleri (ÖĞRENİLDİ, I_kapı, SİNYAL-BAĞIMLI) "
        "deney-tahlilci'de (H01/H02 hücreleri; kart: scripts/analysis/h06_etkilesim.py). H05 İNCELE kararı betikle görülemez: şef denetler."),
        "metrik": "val_map50_paket_ort", "yon": "max",
        "ebeveyn_degerleri": {
            "uretici": "queues/uret_k4_h06_beklenti.py", "uretim_zamani": datetime.now().isoformat(timespec="seconds"),
            "H05_run_id": {s: K[s]["run"] for s in SEEDLER}, "H05_kuyruk": kuyruklar, "H05_ozel_kapi_rc_asama3": h05_ozel_rc,
            "H05_duman_run_id": D["run"] if D else None,
            "H05_s0": {g: e0[g] for g in GEREKLI + ("val_map50__paket_kaybi_p50",) if g in e0},
            "H05_paket_seed": dict(zip(SEEDLER, paket)), "sigma_paket_H05": sigma,
            "MDE_paket_H05": {"deger": mde, "formul": f"max(1.3, 3.04 · {sigma:.6f}) = {mde:.6f}"},
            "faktoriyel_hucreler": {"H01": H01, "H02": {"0": H02_S0, "1": "k4-h02b", "2": "k4-h02b"}}},
        "asama": {"1": {"aciklama": "DUMAN (Colab L4)", "kurallar": a1},
                  "2": {"aciklama": "s0 TAM = H06.md s0 patoloji kapısı (H05 s0'a göre, formülle)", "kurallar": a2},
                  "3": {"aciklama": "TAM s1, s2 (mekanik + seed başı tavanlar); Δ̄ kuralları ozel_kurallar'da", "kurallar": a3}},
        "ozel_kurallar": oz,
        "_degisiklik_gunlugu": [f"{datetime.now():%Y-%m-%d %H:%M} uret_k4_h06_beklenti.py: ilk üretim (H05 {', '.join(K[s]['run'] for s in SEEDLER)})"]}
    cikti.parent.mkdir(parents=True, exist_ok=True)
    cikti.write_text(json.dumps(B, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"yazıldı: {cikti}\n  H05 s0 temiz {t0:.3f} paket {pk0:.3f} epoch {ep0} gecikme {gm0:.3f} · σ_paket {sigma:.4f} → MDE {mde:.4f}"
          f"\n  aşama 2 temiz ∈ [{t0 - 3:.3f}, {t0 + 3:.3f}], epoch ≤ {1.5 * ep0:.2f}, gecikme ≤ {1.5 * gm0:.3f}, md = H05 s0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
