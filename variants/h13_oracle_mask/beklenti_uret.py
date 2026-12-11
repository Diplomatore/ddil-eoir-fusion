# -*- coding: utf-8 -*-
"""H13 kuyruk beklenti dosyası (ön-kayıt) üreticisi → queues/k4-h13.beklenti.json. Kart eşikleri AYNEN (hypotheses/H13.md
'Literatürde görülmemiş kadar iyi eşiği' (a)–(g), 'Geçerlilik kapısı', 'Beklenen etki'). Dosya zaten varsa ya da herhangi bir
`h13_*` koşumu varsa DURUR (ön-kayıt sonradan yazılmaz / ezilmez).

Tavan (a) referansı YEREL: H11'in aynı model / dolgu / GTX 1650 koşumları (d1/d2 emsali; Colab metrics.json'ı değil). Değerler
koşum anında `h13_kahin_dolgu.py degerlendir` içinde fark metriği olarak yazılır (h13_a_fark_maks) → s1/s2 ve dual H11 değerleri bu
dosyaya kopyalanmaz (kart: "değerleri görülmeden kontrol eşiği olarak"). Tek sayısal çıpa: H01 s0 gri paket (tahlil-H11-d1'de
GÖRÜLDÜ, kart körlük beyanı (2)).

Kullanım: env/.venv/Scripts/python.exe variants/h13_oracle_mask/beklenti_uret.py [--kok WS]
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
KAYNAK = "hypotheses/H13.md"
A = f"{KAYNAK} tavan (a): noop(f), H11'in aynı model/dolgu/YEREL cihaz koşumundan p30 ya da p50'de > 0.01 farklı → KIRMIZI BAYRAK, DUR (geçerlilik kapısı 2)"
B = f"{KAYNAK} tavan (b): H01 K0 sıfır, H09b 20261208-140003_h09b_h01_K0_s0'dan > 0.01 farklı (p30, p50) → DUR"
C = f"{KAYNAK} tavan (c): M_m üç dolguda bayt-aynı (hash) VE değişen hücre oranı H09b'den ± 0.001 → değilse DUR"
D = f"{KAYNAK} tavan (d): kâhin kolunda p50_f > temiz − 1.0 ya da tutma > 0.95 ya da H01 s0 p50_f > 31.0 → KIRMIZI BAYRAK, İNCELE"
E = f"{KAYNAK} tavan (e): E_f > +6.0 → KIRMIZI BAYRAK, İNCELE (kanca dolguya göre farklı takılıyor olabilir)"
F = f"{KAYNAK} tavan (f): uygulama denetimi (h13_ayar.json) — K0/KR/K0-kay dilim × hücre, KR ölçek 2, Kp ölçek 1 − p̂ ± 1e-6, K0-kay şerit sayısı/oran"
G = f"{KAYNAK} tavan (g): L̄_0 = Δ̄_K0(0) − Δ̄_K0-kay(0) < 2.15 (MDE_paket) → kâhin yorumu kurulamaz (yalnız sıfır; n = 3)"
KART_BANTLARI = {
    "_not": "Kartın 'Beklenen etki' bantları (n = 3 seed ortalaması, H01) — KURAL DEĞİL (kart: sonucun yönü durdurmaz); tahlilci için ön-kayıt kopyası.",
    "Delta_K0_0": [4.5, 7.5], "Delta_K0_0_merkez": 6.0,
    "E_G": [-3, 3], "E_G_merkez": 0.5, "E_S": [-3, 4], "E_S_merkez": 1.0,
    "Delta_K0_G": [1.0, 6.5], "Delta_K0_G_merkez": 4.0, "R_KM_G": [0.15, 1.1], "R_KM_G_merkez": 0.65,
    "Delta_K0_S": [-1.5, 4.5], "Delta_K0_S_merkez": 1.5, "R_KM_S": [-0.25, 0.75], "R_KM_S_merkez": 0.25,
    "KR_eksi_K0_her_dolgu": [-3, 2], "KR_eksi_K0_merkez": -0.3,
    "Delta_Kp_f": [-3, 1], "Delta_Kp_merkez": -0.5,
    "Delta_K0kay_0": [-2, 3], "Delta_K0kay_0_merkez": 0.5, "L_0": [3, 8],
    "dual_Delta_K0_0": [2, 9], "dual_Delta_K0_0_merkez": 5, "I_do_0": [-3, 4],
    "onsel_birincil_gri": {"DOLGUDAN BAĞIMSIZ": 0.50, "ARA": 0.35, "DOLGUYA BAĞLI": 0.15},
    "onsel_ikincil_satir": {"BAĞIMSIZ": 0.20, "ARA": 0.35, "BAĞLI": 0.45},
    "P(Kp ≈ 0 ya da negatif)": 0.80,
    "etiket_kurali": "Δ̄_K0(0) ≤ 1.0 → İNCELE (R yok). DOLGUDAN BAĞIMSIZ := R^G ≥ 0.6 VE Δ̄_K0(G) ≥ 2.15 VE 3/3 seed Δ_K0(G) > 0; "
                     "DOLGUYA BAĞLI := R^G < 0.3; ARA: geri kalan. İkincil aynı kural S ile. H14 açılır ⇔ birincil ∈ {BAĞIMSIZ, ARA} VE "
                     "max(Δ̄_K0(G), Δ̄_K0(S)) ≥ 2.15 VE tavan bayrağı yok. Hesap: scripts/analysis/h13_kahin_dolgu.py ozet"}


def ia(metrik, alt, ust, kaynak):
    return {"tur": "ikincil_aralik", "metrik": metrik, "alt": alt, "ust": ust, "kaynak": kaynak}


def denetim(asama3=False):
    K = [ia("h13_a_fark_maks", 0.0, 0.01, A),
         ia("h13_b_fark_maks", 0.0, 0.01, B),
         ia("h13_maske_hash_esit", 1, 1, C),
         ia("h13_c_oran_fark_maks", 0.0, 0.001, C),
         ia("h13_c_karsilastirilan", 18, 18, C + " — plasebo yakalayıcı: 6 senaryo × 3 katman karşılaştırıldı"),
         ia("h13_f_ihlal", 0, 0, F),
         ia("h13_kp_olcek_sapma_maks", 0.0, 1e-6, F),
         ia("h13_kay_f_ihlal", 0, 0, F + " (şerit sayısı, piksel sayısı, k21/k22 hücre sayısı kare başına eşit; k23 betimleyici)"),
         ia("h13_esleme_ihlal", 0, 0, "bozulma kaydı ↔ boz() bilgisi + bozulma.ek_esleme_denetle (H11 tavan (c) denetimi)"),
         ia("h13_esleme_denetlenen", 1680, 1680, "4 ek senaryo × 420 val karesi denetlendi (plasebo yakalayıcı: dolgu senaryoları gerçekten koştu)"),
         ia("h13_tp_tutarsiz", 0, 0, "mekanizma sayacı eşlemesi = rakip_degerlendir.fp_say (gözlem kancası denetimi)"),
         ia("h13_d_temiz_fark_maks", -100.0, -1.0, D),
         ia("h13_d_tutma_maks", 0.0, 0.95, D),
         ia("h13_d_p50_maks", 0.0, 31.0, D),
         ia("h13_E_maks", -100.0, 6.0, E)]
    if not asama3:   # s0'da referans ZORUNLU; s1/s2'de (b) yalnız 'varsa' (kart)
        K += [ia("h13_a_ref_eksik", 0, 0, A + " — H11 yerel referans koşumu bulunmalı"),
              ia("h13_b_ref_eksik", 0, 0, B + " — s0 referansı bulunmalı")]
    else:
        K += [ia("h13_a_ref_eksik", 0, 0, A + " — H11 yerel referans koşumu bulunmalı")]
    return K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kok", default=str(WS))
    a = ap.parse_args()
    kok = Path(a.kok).resolve()
    hedef = kok / "queues" / "k4-h13.beklenti.json"
    if hedef.exists():
        raise SystemExit(f"DUR: {hedef} zaten var (ön-kayıt ezilmez)")
    var = sorted(p.name for p in (kok / "runs").glob("*_h13_*"))
    if var:
        raise SystemExit(f"DUR: h13 koşumu var ({var[:3]}…) — ön-kayıt koşumdan önce yazılır")
    kart = kok / "hypotheses" / "H13.md"
    assert kart.exists()
    r = json.loads((kok / "runs" / "20261208-145928_h11_h01_s0" / "metrics.json").read_text(encoding="utf-8"))
    gri = r["h11_paket_ort__gri"]
    B_ = {
        "_aciklama": ("ÖN-KAYIT (deney-yürütücü, " + datetime.now().strftime("%Y-%m-%d %H:%M") + "; H13.md mtime'ından SONRA, hiçbir h13 "
                      "koşumu yokken). YEREL kuyruk (GTX 1650, 0 L4), kademeli: aşama 1 = birim testi (GPU + CPU) + duman (m3fd_duman/train, "
                      "K0-kay); aşama 2 = H01 s0 beş kol (noop, K0, KR, Kp, K0-kay) × 6 senaryo — tavan (a) [YEREL H11 refine], (b), (c), (d), "
                      "(e), (f) DURDURUR; aşama 3 = H01 s1/s2 beş kol + dual (dropout'suz taban) s0–s2 noop/K0 (son aşama; kurallar bilgi amaçlı, "
                      "şef elle koşar). Sonucun yönü durdurmaz (kart): yon_vs kuralı YOK, bantlar yalnız ön-kayıt kopyası. Etiketler "
                      "`scripts/analysis/h13_kahin_dolgu.py ozet --seedler 0,1,2` ile. (d)/(e) kartta 'KIRMIZI BAYRAK, İNCELE' → aşama 2'de "
                      "kapıya kondu (İNCELE = kuyruk durur, şef inceler)."),
        "kart": KAYNAK, "kart_mtime": datetime.fromtimestamp(kart.stat().st_mtime).isoformat(timespec="seconds"),
        "metrik": "h13_ana", "metrik_tanim": "paket_gri = ort(p30_gri, p50_gri) mAP50 (birim koşumunda 1 = geçti)", "yon": "max",
        "kart_beklenti_bantlari": KART_BANTLARI,
        "asama": {
            "1": {"aciklama": "birim testi (kart geçerlilik kapısı 1; GPU + CPU) + duman (kod yolu; val'e bakılmaz)",
                  "kurallar": [{"tur": "sonlu"},
                               {"tur": "aralik", "varyant": "h13_birim", "alt": 1, "ust": 1, "kaynak": f"{KAYNAK} geçerlilik kapısı (1): birim testi geçti = 1"},
                               {"tur": "aralik", "varyant": "h13_duman_K0kay", "alt": 0.0, "ust": 100.0, "kaynak": "mAP50 tanımı (duman: yalnız kod yolu)"},
                               ia("h13_f_ihlal", 0, 0, F), ia("h13_kay_f_ihlal", 0, 0, F), ia("h13_maske_hash_esit", 1, 1, C),
                               ia("h13_esleme_ihlal", 0, 0, "bozulma kaydı eşlemesi"), ia("h13_tp_tutarsiz", 0, 0, "gözlem kancası denetimi"),
                               {"tur": "min_kosum", "n": 2}]},
            "2": {"aciklama": "H01 s0 × 5 kol — kontroller (a), (b), (c) + uygulama (f) + tavan (d), (e); DURDURUR",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "kollar_farkli"},
                               {"tur": "aralik", "varyant": "h13_h01_noop", "alt": gri - 0.01, "ust": gri + 0.01,
                                "kaynak": f"{A}; çıpa: H11 d1 YEREL 20261208-145928_h11_h01_s0 h11_paket_ort__gri = {gri:.6f} (tahlil-H11-d1 24.53, kart körlük beyanı (2))"},
                               {"tur": "sure_orani", "referans": "h13_h01_noop", "en_cok": 3.0}]
                              + denetim() + [{"tur": "min_kosum", "n": 5}]},
            "3": {"aciklama": "H01 s1/s2 × 5 kol + dual s0–s2 × (noop, K0) — son aşama, kurallar bilgi amaçlı",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "farkli_seedler_farkli"}, {"tur": "kollar_farkli"}]
                              + denetim(asama3=True) + [{"tur": "min_kosum", "n": 16}]}},
        "ozel_kurallar": [
            {"tur": "esli_fark", "varyant": "h13_h01_K0", "referans": "h13_h01_K0kay", "metrik": "h13_paket__sifir",
             "seedler": ["0", "1", "2"], "alt": 2.15, "eksik_seviye": "UYARI", "seviye": "İHLAL", "asamalar": [3], "kaynak": G}],
        "_degisiklik_gunlugu": [f"{datetime.now():%Y-%m-%d %H:%M} (deney-yürütücü): ilk ön-kayıt; hiçbir h13 koşumu yok (yalnız kuyruk dışı "
                                "CPU birim testi ve 6 görüntülük CPU dumanı scratchpad'de, runs/'a yazılmadı)."]}
    hedef.write_text(json.dumps(B_, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"yazıldı: {hedef} (çıpa gri paket {gri:.6f})")


if __name__ == "__main__":
    main()
