#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""uret_k4_h04_beklenti.py — queues/k4-h04.beklenti.json ÜRETİCİSİ (yalnız stdlib).

Kart hypotheses/H04.md'nin s0 kapısı, geçerlilik koşulu, tavanları (a)–(f) ve öldürme göstergeleri CFT TABAN (k3-cft-v2)
sonuçlarına bağlı: temiz(CFT taban s0) ve MDE_DDIL^CFT = max(1.3, 3.04 · σ_DDIL(CFT taban, n=3)). Bu değerler H04 kartı
yazılırken BİLİNMİYORDU (körlük beyanı); formül kartta sabitlendi. Bu betik k3-cft-v2 bitince, H04'ün HİÇBİR koşumu yokken
ŞEF tarafından bir kez koşulur ve beklenti dosyasını formülle yazar (H02'deki desen; her eşiğin 'kaynak' alanında türetim).

Ön koşullar (biri tutmazsa DUR, rc 2, dosya yazılmaz):
  - k3-cft-v2 (ya da -devamN) altında varyant 'cft', seed 0/1/2'nin HER BİRİ için tam olarak bir rc=0 koşum, metrics'li
    (ONCELIK §a: biri geçersizse H04 eldeki seed'lerle 'YETERSİZ SEED' koşabilir — o karar şef/kullanıcıda, bu betik DURUR)
  - üç koşumun param_sayisi aynı; gerekli metrik alanları var
  - queues/k4-h04.beklenti.json henüz yok ve runs/ altında k4-h04* kuyruğuna ait koşum yok (ön-kayıt; --zorla ile geçilir)
σ: örneklem standart sapması (n−1; statistics.stdev), H02/tahlil-tur1 MDE hesabıyla aynı tanım.

Kullanım (şef, yerel; k3-cft-v2 sonuç zip'i WS'ye açıldıktan sonra):
  PYTHONIOENCODING=utf-8 <python> queues/uret_k4_h04_beklenti.py [--kok WS] [--cikti queues/k4-h04.beklenti.json] [--zorla]
Çıktı: queues/k4-h04.beklenti.json (+ ekrana özet). Sonra: colab/paket_hazirla.py (yeni sürüm) ya da dosyayı Drive'da
queues/ altına kopyala; defter k4_h04.ipynb dosya yoksa DURUR.
"""
import argparse
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
A, B = "cft_ft20_md", "cft_ft20"          # kart: Kol A (dropout), Kol B (kontrol = karar ebeveyni)
AD, BD = "cft_ft20_md_duman", "cft_ft20_duman"
TABAN = "cft"
SEEDLER = ["0", "1", "2"]
EPOCH_TAM, EPOCH_DUMAN = 20, 2
ONUCUS_EPOCH_SN = 157.11   # k3-cft ön-uçuş (runs/20261206-213815_cft_onucus_s0, L4) — kartın bütçe satırı (157 s)
GEREKLI = ("val_map50", "val_map50_ddil_ort", "val_map50__rgb_karartma", "val_map50__ir_karartma", "param_sayisi")


def taban_kosumlari(kok, kuyruk):
    bul = {}
    for d in sorted((kok / "runs").glob("*/")):
        c, dn = d / "config.json", d / ".done"
        if not (c.exists() and dn.exists()):
            continue
        cj = json.loads(c.read_text(encoding="utf-8"))
        kq = str(cj.get("kuyruk") or "")
        if not (kq == kuyruk or kq.startswith(kuyruk + "-devam")) or cj.get("varyant") != TABAN:
            continue
        dj = json.loads(dn.read_text(encoding="utf-8"))
        m = dj.get("metrics")
        if m is None and (d / "metrics.json").exists():
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        bul.setdefault(str(cj.get("seed")), []).append({"run_id": d.name, "rc": dj.get("rc"), "m": m or {}})
    return bul


def h04_kosumu_var(kok):
    for d in (kok / "runs").glob("*/"):
        c = d / "config.json"
        if c.exists() and str(json.loads(c.read_text(encoding="utf-8")).get("kuyruk") or "").startswith("k4-h04"):
            return d.name
    return None


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kok", default=str(WS))
    ap.add_argument("--cikti", default="queues/k4-h04.beklenti.json")
    ap.add_argument("--taban-kuyruk", default="k3-cft-v2")
    ap.add_argument("--zorla", action="store_true", help="var olan dosyanın / var olan k4-h04 koşumunun üzerine (ön-kayıt ihlali riski)")
    a = ap.parse_args()
    kok = Path(a.kok).resolve()
    cikti = Path(a.cikti)
    cikti = cikti if cikti.is_absolute() else kok / cikti
    if cikti.exists() and not a.zorla:
        print(f"DUR: {cikti} zaten var (ön-kayıt bir kez yazılır; bilerek yeniden üretmek için --zorla)"); return 2
    vh = h04_kosumu_var(kok)
    if vh and not a.zorla:
        print(f"DUR: k4-h04 kuyruğuna ait koşum zaten var ({vh}) → beklenti koşumdan SONRA yazılamaz (M1)"); return 2

    T = taban_kosumlari(kok, a.taban_kuyruk)
    sorun = []
    sec = {}
    for s in SEEDLER:
        gecerli = [k for k in T.get(s, []) if k["rc"] == 0 and k["m"]]
        if len(gecerli) != 1:
            sorun.append(f"seed {s}: {len(gecerli)} geçerli koşum (rc=0, metrics) — bulunan: "
                         f"{[(k['run_id'], k['rc']) for k in T.get(s, [])] or 'yok'}")
            continue
        eksik = [g for g in GEREKLI if not isinstance(gecerli[0]["m"].get(g), (int, float))]
        if eksik:
            sorun.append(f"seed {s} ({gecerli[0]['run_id']}): metrik eksik {eksik}")
            continue
        sec[s] = gecerli[0]
    if sorun:
        print(f"DUR: CFT taban ({a.taban_kuyruk}) 3 seed rc=0 değil → beklenti YAZILMADI.\n  " + "\n  ".join(sorun)
              + "\n  (ONCELIK §a: eksik seed'le 'YETERSİZ SEED' koşumu şef/kullanıcı kararıdır.)")
        return 2
    params = {sec[s]["m"]["param_sayisi"] for s in SEEDLER}
    if len(params) != 1:
        print(f"DUR: taban param_sayisi seed'ler arasında farklı: {params}"); return 2
    param = int(params.pop())
    ddil = {s: float(sec[s]["m"]["val_map50_ddil_ort"]) for s in SEEDLER}
    temiz = {s: float(sec[s]["m"]["val_map50"]) for s in SEEDLER}
    sigma = statistics.stdev(ddil.values())
    mde = max(1.3, 3.04 * sigma)
    temiz_s0 = temiz["0"]
    gecer_alt = round(temiz_s0 - 3.0, 6)
    run_id = {s: sec[s]["run_id"] for s in SEEDLER}
    epoch_pat = round(1.5 * ONUCUS_EPOCH_SN, 2)
    if not all(math.isfinite(x) for x in list(ddil.values()) + list(temiz.values())):
        print("DUR: taban değerleri sonlu değil"); return 2

    kay_kart = "hypotheses/H04.md"
    s0 = ["0"]
    tum = SEEDLER

    def ozel(tur, asama, **k):
        r = {"tur": tur, "asamalar": [asama]}
        r.update(k)
        return r
    kontrol_ortak = [
        {"tur": "ikincil_aralik", "metrik": "param_sayisi", "alt": param, "ust": param,
         "kaynak": f"{kay_kart} 'Yan etkiler' (param değişmemeli, ≈206.2 M); kesin değer CFT taban metrics.json (3 seed aynı: {param})"},
        {"tur": "ikincil_aralik", "metrik": "md_oran_ikisi", "alt": 0.0, "ust": 0.0,
         "kaynak": f"{kay_kart} 'Değişen tek şey': iki modalite aynı görüntüde asla birlikte sıfırlanmaz (md_sayim.json)"},
    ]
    tutma = [
        {"tur": "ikincil_aralik", "metrik": "val_tutma__rgb_karartma", "alt": 0.0, "ust": 1.0,
         "kaynak": f"{kay_kart} tavan (b): herhangi bir seed'de tek karartma senaryosunun tutma oranı > 1.00 (iki kol)"},
        {"tur": "ikincil_aralik", "metrik": "val_tutma__ir_karartma", "alt": 0.0, "ust": 1.0,
         "kaynak": f"{kay_kart} tavan (b) (iki kol)"},
        {"tur": "ikincil_aralik", "metrik": "val_tutma__paket_kaybi_p30", "alt": 0.0, "ust": 0.95,
         "kaynak": f"{kay_kart} tavan (c): val_tutma__paket_kaybi_p30 > 0.95 (cipa §6 kural 2, mimariden bağımsız)"},
        {"tur": "ikincil_aralik", "metrik": "val_tutma__paket_kaybi_p50", "alt": 0.0, "ust": 0.95,
         "kaynak": f"{kay_kart} tavan (c): val_tutma__paket_kaybi_p50 > 0.95"},
        {"tur": "ikincil_aralik", "metrik": "epoch_sure_sn", "alt": 1, "ust": epoch_pat,
         "kaynak": f"patoloji tavanı = 1.5 × CFT ön-uçuş epoch süresi {ONUCUS_EPOCH_SN} s (L4; kart bütçe satırı 157 s). "
                   "Kartın eşli 1.5× kuralı ozel_kurallar'da (esli_oran)"},
    ]
    mekanik = {"tur": "aralik", "alt": 0.0, "ust": 100.0, "kaynak": "metrik tanımı gereği mAP50 ∈ [0,100] (yüzde)"}
    B_ = {
        "_aciklama": (
            "ÖN-KAYIT (uret_k4_h04_beklenti.py ile ÜRETİLDİ; hypotheses/H04.md mtime'ından SONRA, k3-cft-v2 bittikten sonra, "
            "kuyruk k4-h04 hiç başlatılmadan ÖNCE). Taban-bağımlı eşikler formülle: temiz(CFT taban s0) ve MDE_DDIL^CFT = "
            "max(1.3, 3.04·σ_DDIL(CFT taban, n=3)) (kart 'Öldürme kuralı'). Aşamalar: 1 = Colab duman (cft_ft20_md_duman, "
            "cft_ft20_duman; m3fd_duman 2 ep 320, taban s0 best.pt); 2 = ön-uçuş = s0 Kol A + Kol B (20 ep) = KARTIN s0 KAPISI; "
            "3 = s1, s2 iki kol. KURAL AYRIMI: (1) yerleşik beklenti_kontrol (kuyruk.py aşama kapısı) yalnız SEED-BAŞI kurallar: "
            "mekanik, param, md_oran_ikisi, tutma tavanları (b)/(c) (iki kol, kart 'herhangi bir seed'), epoch patoloji tavanı, "
            "plasebo (kollar_farkli: A ve B aynı seed'de bit-bit aynıysa dropout devreye girmemiş). (2) A−B EŞLİ farklar ve "
            "kola özgü kurallar ozel_kurallar'da (scripts/beklenti_ozel.py; esli_fark/esli_oran/seed_aralik). Aşama 2 özel "
            "kuralları = s0 kapısının eşli kısmı: kuyruk.py aşamalar arasında beklenti_ozel'i çağırmadığı için her aşama-3 "
            "satırı eğitimden önce bunu koşar (varyant_kos.py --on-kapi → on_kapi.py); İHLAL ya da eksik veri → koşum "
            "BAŞLAMAZ (rc 3, 0 L4). Aşama 3 özel kuralları: tavanlar (Δ̄, 3 seed) İHLAL = kırmızı bayrak (kart: İNCELE); "
            "öldürme/TUT göstergeleri UYARI (bilgi) — TUT/ÖLDÜR/İNCELE kararı, t-testi, blok tutarlılığı deney-tahlilci'de. "
            "Kol B − CFT taban farkları tanı (referans k3-cft-v2). Defter hücre 6: --kuyruklar k4-h04,k3-cft-v2."),
        "metrik": "val_map50_ddil_ort",
        "yon": "max",
        "taban": {
            "kuyruk": a.taban_kuyruk, "varyant": TABAN, "run_id": run_id,
            "val_map50": {s: round(temiz[s], 6) for s in SEEDLER},
            "val_map50_ddil_ort": {s: round(ddil[s], 6) for s in SEEDLER},
            "sigma_DDIL": round(sigma, 6),
            "MDE_DDIL": {"deger": round(mde, 6),
                         "formul": f"max(1.3, 3.04 · σ_DDIL) = max(1.3, 3.04 · {sigma:.4f} = {3.04 * sigma:.4f}) = {mde:.4f}",
                         "kaynak": f"{kay_kart} 'Öldürme kuralı' (formül önceden sabit); σ = statistics.stdev (n−1), n=3"},
            "temiz_s0": round(temiz_s0, 6),
            "gecerlilik_alt_sinir": {"deger": gecer_alt, "formul": f"temiz(CFT taban s0) − 3.0 = {temiz_s0:.4f} − 3.0"},
            "param_sayisi": param,
            "kaynak": f"runs/{{{','.join(run_id.values())}}}/.done metrics (rc 0); üretim {datetime.now().isoformat(timespec='seconds')}",
        },
        "asama": {
            "1": {"aciklama": "DUMAN (Colab L4): yeni köprü (varyant_kos.py → egit.py → rakip_kos.py --sadece-degerlendir) iki kolda "
                              "çalışıyor; taban s0 best.pt bulundu, soyulmuş, anchor korundu (egit.py E2/E3 tutmazsa eğitim başlamaz); "
                              "metrics.json standart şemada + H04 alanları, test_ yok; iki kol farklı (dropout devrede).",
                  "kurallar": [{"tur": "sonlu"}, mekanik, *kontrol_ortak,
                               {"tur": "ikincil_aralik", "metrik": "son_epoch", "alt": EPOCH_DUMAN, "ust": EPOCH_DUMAN,
                                "kaynak": "kuyruk satırı --epochs 2 (birincil ağırlık = son epoch)"},
                               {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 2}]},
            "2": {"aciklama": f"ÖN-UÇUŞ = s0 Kol A + Kol B (sahne, 20 ep) = {kay_kart} 's0 kapısı'. Burada seed-başı kısım "
                              "(mekanik, plasebo, tutma tavanları (b)/(c), param, patoloji). Eşli kısım (Δ_s0 karartma ≥ +2.0, "
                              "Δ_s0 temiz ≥ −2.0, tavanlar (a)/(d)/(e)/(f), geçerlilik temiz(B_s0) ≥ taban s0 − 3.0 ve epoch oranı "
                              "≤ 1.5, dropout oranları) ozel_kurallar asamalar [2]'de; aşama-3 satırları --on-kapi ile sınar. "
                              "İHLAL → s1/s2 eğitilmez; etki koşulu → ÖLDÜR (n=1), geçerlilik → İNCELE (kart).",
                  "kurallar": [{"tur": "sonlu"}, mekanik, *kontrol_ortak,
                               {"tur": "ikincil_aralik", "metrik": "son_epoch", "alt": EPOCH_TAM, "ust": EPOCH_TAM,
                                "kaynak": f"{kay_kart}: 20 ep ince ayar, birincil = son epoch"},
                               *tutma, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 2}]},
            "3": {"aciklama": "TAM — s1, s2 iki kol. Son aşama (kuyruk.py bundan sonra kapı koşmaz; hücre 6 bilgi amaçlı). Burada "
                              "yalnız seed-başı kurallar; Δ̄ tavanları ve öldürme göstergeleri ozel_kurallar asamalar [3] (s0+s1+s2). "
                              "beklenti_kontrol yalnız bu aşamanın koşumlarını sayar → min_kosum 4 (+ aşama 2'deki s0 = 6).",
                  "kurallar": [{"tur": "sonlu"}, mekanik, *kontrol_ortak,
                               {"tur": "ikincil_aralik", "metrik": "son_epoch", "alt": EPOCH_TAM, "ust": EPOCH_TAM,
                                "kaynak": f"{kay_kart}: 20 ep"},
                               *tutma, {"tur": "farkli_seedler_farkli"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": 4}]},
        },
        "ozel_kurallar": [
            # ---- aşama 1 (duman, bilgi): dropout devrede mi
            ozel("seed_aralik", 1, varyant=AD, metrik="md_oran_toplam", alt=0.05, ust=0.6, seviye="UYARI", eksik_seviye="UYARI",
                 kaynak="duman: Kol A'da sıfırlama gerçekleşti (64 görüntü × 2 ep; beklenen ≈0.30, küçük örneklem)"),
            ozel("seed_aralik", 1, varyant=BD, metrik="md_oran_toplam", alt=0.0, ust=0.0, seviye="İHLAL", eksik_seviye="UYARI",
                 kaynak=f"{kay_kart}: Kol B p_d = 0"),
            # ---- aşama 2 = s0 KAPISI (eşli kısım; aşama-3 satırları --on-kapi ile UYGULAR; eksik veri → İHLAL)
            ozel("esli_fark", 2, varyant=A, referans=B, metrik="val_map50_karartma_ort", seedler=s0, alt=2.0, seviye="İHLAL",
                 eksik_seviye="İHLAL", kaynak=f"{kay_kart} s0 kapısı ETKİ: Δ_s0(karartma ort.) ≥ +2.0 → tutmazsa DUR, ÖLDÜR (n=1)"),
            ozel("esli_fark", 2, varyant=A, referans=B, metrik="val_map50", seedler=s0, alt=-2.0, seviye="İHLAL",
                 eksik_seviye="İHLAL", kaynak=f"{kay_kart} s0 kapısı ETKİ: Δ_s0(temiz) ≥ −2.0"),
            ozel("esli_fark", 2, varyant=A, referans=B, metrik="val_map50_ddil_ort", seedler=s0, ust=15.0, seviye="İHLAL",
                 eksik_seviye="İHLAL", kaynak=f"{kay_kart} tavan (d): Δ(DDIL) > +15 (n=1'de s0-eşli; kart 's0 kapısı: tavan bayrağı yok')"),
            ozel("esli_fark", 2, varyant=A, referans=B, metrik="val_map50", seedler=s0, ust=3.0, seviye="İHLAL",
                 eksik_seviye="İHLAL", kaynak=f"{kay_kart} tavan (e): Δ(temiz) > +3 (s0-eşli)"),
            ozel("esli_fark", 2, varyant=A, referans=B, metrik="val_map50_karartma_ort", seedler=s0, ust=20.0, seviye="İHLAL",
                 eksik_seviye="İHLAL", kaynak=f"{kay_kart} tavan (f): Δ(karartma ort.) > +20 (s0-eşli)"),
            ozel("seed_aralik", 2, varyant=A, metrik="val_tutma_karartma_ort", seedler=s0, alt=0.0, ust=0.92, seviye="İHLAL",
                 eksik_seviye="İHLAL", kaynak=f"{kay_kart} tavan (a): Kol A karartma ort./temiz > 0.92 (FlexibleFusion 0.87; GF 0.88)"),
            ozel("seed_aralik", 2, varyant=B, metrik="val_map50", seedler=s0, alt=gecer_alt, seviye="İHLAL", eksik_seviye="İHLAL",
                 kaynak=f"{kay_kart} s0 GEÇERLİLİK: temiz(B_s0) ≥ temiz(CFT taban s0) − 3.0 = {temiz_s0:.4f} − 3.0 "
                        f"(taban {run_id['0']}) → tutmazsa DUR, İNCELE (H04b otomatik açılmaz)"),
            ozel("esli_oran", 2, varyant=A, referans=B, metrik="epoch_sure_sn", seedler=s0, ust=1.5, seviye="İHLAL",
                 eksik_seviye="İHLAL", kaynak=f"{kay_kart} s0 GEÇERLİLİK: epoch_sure_sn(A_s0) ≤ 1.5 × B_s0"),
            ozel("seed_aralik", 2, varyant=A, metrik="md_oran_rgb", seedler=s0, alt=0.14, ust=0.16, seviye="İHLAL",
                 eksik_seviye="İHLAL", kaynak=f"{kay_kart} 'Değişen tek şey': RGB %15 (2948 × 20 = 58.960 örnek, binom σ ≈ 0.0015 → ±0.01 ≈ 6.8σ)"),
            ozel("seed_aralik", 2, varyant=A, metrik="md_oran_ir", seedler=s0, alt=0.14, ust=0.16, seviye="İHLAL",
                 eksik_seviye="İHLAL", kaynak=f"{kay_kart} 'Değişen tek şey': IR %15"),
            ozel("seed_aralik", 2, varyant=B, metrik="md_oran_toplam", seedler=s0, alt=0.0, ust=0.0, seviye="İHLAL",
                 eksik_seviye="İHLAL", kaynak=f"{kay_kart}: Kol B p_d = 0 (aynı betik)"),
            # ---- aşama 3: Δ̄ tavanları (kırmızı bayrak, kart: İNCELE) — 3 seed, seed-eşli
            ozel("esli_fark", 3, varyant=A, referans=B, metrik="val_map50_ddil_ort", seedler=tum, ust=15.0, seviye="İHLAL",
                 kaynak=f"{kay_kart} tavan (d): Δ̄(A−B, DDIL) > +15"),
            ozel("esli_fark", 3, varyant=A, referans=B, metrik="val_map50", seedler=tum, ust=3.0, seviye="İHLAL",
                 kaynak=f"{kay_kart} tavan (e): Δ̄(A−B, temiz) > +3 — tek seed farkı tetiklemez (tur-1 dersi)"),
            ozel("esli_fark", 3, varyant=A, referans=B, metrik="val_map50_karartma_ort", seedler=tum, ust=20.0, seviye="İHLAL",
                 kaynak=f"{kay_kart} tavan (f): Δ̄(A−B, karartma ort.) > +20"),
            ozel("seed_aralik", 3, varyant=A, metrik="val_tutma_karartma_ort", seedler=tum, alt=0.0, ust=0.92, seviye="İHLAL",
                 kaynak=f"{kay_kart} tavan (a): HERHANGİ bir seed'de Kol A karartma ort./temiz > 0.92"),
            ozel("seed_aralik", 3, varyant=A, metrik="md_oran_rgb", seedler=tum, alt=0.14, ust=0.16, seviye="İHLAL",
                 kaynak=f"{kay_kart} 'Değişen tek şey' (her seed)"),
            ozel("seed_aralik", 3, varyant=A, metrik="md_oran_ir", seedler=tum, alt=0.14, ust=0.16, seviye="İHLAL",
                 kaynak=f"{kay_kart} 'Değişen tek şey' (her seed)"),
            ozel("seed_aralik", 3, varyant=B, metrik="md_oran_toplam", seedler=tum, alt=0.0, ust=0.0, seviye="İHLAL",
                 kaynak=f"{kay_kart}: Kol B p_d = 0 (her seed)"),
            # ---- aşama 3: öldürme / TUT göstergeleri (UYARI = bilgi; karar deney-tahlilci'de)
            ozel("esli_fark", 3, varyant=A, referans=B, metrik="val_map50_karartma_ort", seedler=tum, alt=3.0, seviye="UYARI",
                 kaynak=f"{kay_kart} ÖLDÜR (i): Δ̄(karartma ort.) < +3.0"),
            ozel("esli_fark", 3, varyant=A, referans=B, metrik="val_map50_ddil_ort", seedler=tum, alt=round(mde, 6), seviye="UYARI",
                 kaynak=f"{kay_kart} ÖLDÜR (ii) / TUT: Δ̄(DDIL) < MDE_DDIL^CFT = {mde:.4f} (formül taban.MDE_DDIL)"),
            ozel("esli_fark", 3, varyant=A, referans=B, metrik="val_map50", seedler=tum, alt=-1.0, seviye="UYARI",
                 kaynak=f"{kay_kart} ÖLDÜR (iii): Δ̄(temiz) < −1.0 (temiz koruma)"),
            ozel("esli_fark", 3, varyant=A, referans=B, metrik="val_map50_bozulma_ort", seedler=tum, alt=0.0, seviye="UYARI",
                 kaynak=f"{kay_kart} TUT koşulu: Δ̄(mPC) ≥ 0"),
            ozel("esli_fark", 3, varyant=B, referans=TABAN, metrik="val_map50", seedler=tum, alt=-3.0, seviye="UYARI",
                 kaynak=f"{kay_kart} TUT koşulu 'Kol B geçerli': Δ̄(temiz, B − CFT taban) ≥ −3.0 (değilse İNCELE dalı); referans k3-cft-v2"),
            ozel("esli_fark", 3, varyant=B, referans=TABAN, metrik="val_map50_ddil_ort", seedler=tum, alt=-3.0, ust=3.0,
                 seviye="UYARI", kaynak=f"{kay_kart} ince ayar tanısı: |Δ̄(DDIL, B − taban)| > 3 → 'ince ayar kendi başına dayanıklılığı değiştiriyor' notu (karar vermez)"),
            ozel("esli_oran", 3, varyant=A, referans=B, metrik="epoch_sure_sn", seedler=tum, ust=1.25, seviye="UYARI",
                 kaynak=f"{kay_kart} 'Yan etkiler': epoch_sure_sn > 1.25 × B ise uyarı"),
            ozel("esli_oran", 3, varyant=A, referans=B, metrik="gecikme_ms", seedler=tum, alt=0.8, ust=1.25, seviye="UYARI",
                 kaynak=f"{kay_kart} 'Yan etkiler': gecikme_ms değişmemeli (aynı mimari; ölçüm gürültüsü payı ±%25)"),
        ],
        "_degisiklik_gunlugu": [
            f"{datetime.now():%Y-%m-%d %H:%M} uret_k4_h04_beklenti.py: ilk üretim (taban {a.taban_kuyruk}: "
            + ", ".join(f"s{s}={run_id[s]}" for s in SEEDLER) + f"; σ_DDIL={sigma:.4f}, MDE={mde:.4f}, temiz_s0={temiz_s0:.4f})."],
    }
    cikti.parent.mkdir(parents=True, exist_ok=True)
    cikti.write_text(json.dumps(B_, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"yazıldı: {cikti}")
    print(f"  taban run'lar: {run_id}")
    print(f"  temiz(taban s0) = {temiz_s0:.4f} → geçerlilik alt sınırı temiz(B_s0) ≥ {gecer_alt:.4f}")
    print(f"  σ_DDIL(taban, n=3) = {sigma:.4f} → MDE_DDIL^CFT = {mde:.4f}")
    print(f"  param_sayisi = {param} · epoch patoloji tavanı {epoch_pat} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
