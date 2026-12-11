# -*- coding: utf-8 -*-
"""H13b kuyruk beklenti dosyası (ön-kayıt) üreticisi → queues/k4-h13b.beklenti.json. Kart eşikleri AYNEN
(hypotheses/H13b.md 'Karar kuralı', 'Literatürde görülmemiş kadar iyi eşiği / kırmızı bayraklar' (a)–(e), 'Geçerlilik kapısı',
'Beklenen etki'). Dosya zaten varsa ya da herhangi bir `h13b_*` koşumu varsa DURUR (ön-kayıt sonradan yazılmaz / ezilmez).

Kapı (kart 'Geçerlilik kapısı (yalnız patoloji)'): aşama 1–2'de YALNIZ (a) uygulama/birim ve (e) çöküş DURDURUR. (b)(c)(d) kırmızı
bayrakları etiketi düşürür (İNCELE) ama kart "Kp-ters s0'ın yönü ne olursa olsun s1/s2 koşar" dediği için aşama 2'de durdurmaz:
`ozel_kurallar` (UYARI, aşama 2) ve aşama 3 bilgi kuralları. Sonucun yönü durdurmaz → yon_vs / tavan kuralı YOK.

Kullanım: env/.venv/Scripts/python.exe variants/h13b_kp_control/beklenti_uret.py [--kok WS]
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
KAYNAK = "hypotheses/H13b.md"
A = f"{KAYNAK} kırmızı bayrak (a): Kp ↔ H13 Kp bit-eşit, noop ↔ kancasız bit-eşit, Kp-ters düşen dilim bit-eşit + kalan × (1 − p̂) ± 1e-6, Kp-ikisi iki dilim × (1 − p̂) ± 1e-6, p̂ özeti H13 h13_ayar.json phat_ozet ile ± 1e-12 → DUR (geçerlilik kapısı)"
B = f"{KAYNAK} kırmızı bayrak (b): Δ̄_X(f) > Δ̄_K0(f) + 1.0 (gri > 4.82, sıfır > 6.61, satır > 3.19) → etiket yok, İNCELE"
C = f"{KAYNAK} kırmızı bayrak (c): herhangi bir kolda p50_f > 31.0 ya da p50 tutma > 0.95 → etiket yok, İNCELE"
D = f"{KAYNAK} kırmızı bayrak (d): Δ_X(f) > +6.0 herhangi bir seed/dolguda → etiket yok, İNCELE"
E = f"{KAYNAK} kırmızı bayrak (e): herhangi bir kolda tespit sayısı noop'un %30'unun altında (çöküş) → DUR (geçerlilik kapısı)"
KR = '{"nan_kes":true,"sabit_sn":600,"ilerleme_zorunlu_sn":600}'
KART_BANTLARI = {
    "_not": "Kartın 'Beklenen etki' bantları (n = 3 seed ortalaması, H01, noop'a göre) — KURAL DEĞİL (kart: sonucun yönü durdurmaz); tahlilci için ön-kayıt kopyası.",
    "Delta_ters_G": [-4.0, 3.0], "Delta_ters_G_merkez": -0.5, "Delta_ters_0": [-5.0, 4.0], "Delta_ters_0_merkez": -0.5,
    "Delta_ikisi_G": [-3.0, 4.0], "Delta_ikisi_G_merkez": 1.0, "Delta_ikisi_0": [-3.0, 5.0], "Delta_ikisi_0_merkez": 1.5,
    "Delta_ters_S_betimleyici": [-4.0, 2.5], "Delta_ikisi_S_betimleyici": [-3.0, 3.0],
    "mekanizma_sifir_gri_p30_p50": {"Kpters": {"tespit_degisim": [-0.40, -0.05], "saglam_serit_duy_fark": [-0.12, 0.01], "fppi_degisim": [-0.40, 0.05]},
                                    "Kpikisi": {"tespit_degisim": [-0.50, -0.10], "fppi_degisim": [-0.50, -0.05]}},
    "okuma_bagi": {"B": "Kp-ters sağlam-şerit duyarlılığı noop'un ≥ 0.03 altında", "G": "Kp-ters FPPI düşüşü ≥ %12 (Kp: −%22)",
                   "_not": "etiket değil; tahlilde tutarlılık kontrolü"},
    "onsel_birincil_gri": {"BİLGİ": 0.45, "KARIŞIK": 0.35, "GENEL KÜÇÜLTME": 0.20},
    "bilinen_sabit_referans": {"Delta_Kp_G": 3.03, "Delta_Kp_0": 4.01, "Delta_Kp_S": 1.51, "Delta_Kp_G_seed": [2.73, 3.57, 2.80],
                               "Delta_Kp_0_seed": [3.88, 4.75, 3.39], "Delta_Kp_S_seed": [1.94, 1.50, 1.09],
                               "_not": "H13'ten GÖRÜLDÜ (kart körlük beyanı); karar ölçüsü değil, sabit referans"},
    "etiket_kurali": "Birincil gri, n = 3. Payda koruması: Δ̄_Kp(f) < 2.15 → etiket yok (satır yalnız betimleyici). "
                     "BİLGİ := I_G ≥ 2.15 VE Δ̄_ters(G) ≤ +1.0 VE 3/3 seed I_G > 0 (eşdeğeri Δ̄_ters(G) ≤ 0.88). "
                     "GENEL KÜÇÜLTME := Δ̄_ters(G) ≥ Δ̄_Kp(G) − 1.0 VE Δ̄_ters(G) ≥ 2.15 VE 3/3 seed Δ_ters(G) > 0 (eşdeğeri ≥ 2.15). "
                     "KARIŞIK := geri kalan. İkincil sıfır aynı kural (BİLGİ ⇔ Δ̄_ters(0) ≤ 1.0 + 3/3 I_0 > 0; GENEL ⇔ Δ̄_ters(0) ≥ 3.01 + 3/3 > 0). "
                     "Alt notlar: GÖRELİ AĞIRLIK := BİLGİ VE J_G ≥ 1.0; KISMA YETER := BİLGİ VE J_G < 1.0; KÜRESEL := GENEL VE Δ̄_ikisi(G) ≥ 2.03. "
                     "Eşiğe < 0.05 uzak değerler yalnız not; eşikler gevşetilmez. Hesap: scripts/analysis/h13b_kp_control.py ozet --seedler 0,1,2",
}


def ia(metrik, alt, ust, kaynak):
    return {"tur": "ikincil_aralik", "metrik": metrik, "alt": alt, "ust": ust, "kaynak": kaynak}


def uygulama_kurallari(val=True):
    k = [ia("h13b_f_ihlal", 0, 0, A + " — kol denetimi (düşen/kalan dilim kimliği, ölçek)"),
         ia("h13b_olcek_sapma_maks", 0.0, 1e-6, A),
         ia("h13_esleme_ihlal", 0, 0, "bozulma kaydı ↔ boz() bilgisi + bozulma.ek_esleme_denetle (H13 yolu)"),
         ia("h13_maske_hash_esit", 1, 1, "H13 yolu: kayıp maskesi üç dolguda bayt-aynı (Kp ailesi maskeyi uygulamaz; kare kaydı denetimi)")]
    if val:
        k += [ia("h13b_phat_fark_maks", 0.0, 1e-12, A + " — p̂ özeti (ort/min/max, 6 senaryo) ↔ aynı seed'in H13 Kp koşumu h13_ayar.json"),
              ia("h13b_phat_ref_eksik", 0, 0, A + " — H13 Kp referans h13_ayar.json bulunmalı"),
              ia("h13b_ref_eksik", 0, 0, f"{KAYNAK} üst tablo: noop/Kp/K0 sabit referans koşumları bulunmalı"),
              ia("h13_esleme_denetlenen", 1680, 1680, "4 ek senaryo × 420 val karesi denetlendi (plasebo yakalayıcı: dolgu senaryoları gerçekten koştu)"),
              ia("h13_tp_tutarsiz", 0, 0, "mekanizma sayacı eşlemesi = rakip_degerlendir.fp_say (gözlem kancası denetimi)"),
              ia("h13b_noop_esit_senaryo", 0, 0, "plasebo yakalayıcı: hiçbir senaryoda mAP50 H13 noop ile bit-aynı olmamalı (ölçek devreye girmiş)"),
              ia("h13b_Kp_esit_senaryo", 0, 0, "plasebo yakalayıcı: hiçbir senaryoda mAP50 H13 Kp ile bit-aynı olmamalı (kol Kp yoluna düşmemiş)"),
              ia("h13b_tespit_orani_min", 0.30, 1e9, E)]
    return k


def bayrak_kurallari():
    return [ia("h13b_c_p50_maks", 0.0, 31.0, C), ia("h13b_c_tutma_maks", 0.0, 0.95, C), ia("h13b_delta_maks", -100.0, 6.0, D)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kok", default=str(WS))
    a = ap.parse_args()
    kok = Path(a.kok).resolve()
    hedef = kok / "queues" / "k4-h13b.beklenti.json"
    if hedef.exists():
        raise SystemExit(f"DUR: {hedef} zaten var (ön-kayıt ezilmez)")
    var = sorted(p.name for p in (kok / "runs").glob("*_h13b_*"))
    if var:
        raise SystemExit(f"DUR: h13b koşumu var ({var[:3]}…) — beklenti koşumdan ÖNCE yazılır")
    kart = kok / KAYNAK
    kmt = datetime.fromtimestamp(kart.stat().st_mtime)
    assert datetime.now() > kmt
    BK = {
        "_aciklama": f"ÖN-KAYIT (deney-yürütücü, {datetime.now():%Y-%m-%d %H:%M}; H13b.md mtime'ından SONRA, hiçbir h13b koşumu yokken). "
                     "YEREL kuyruk (GTX 1650, 0 L4), kademeli: aşama 1 = birim testi (kart (a); val'den 20 görüntü × p30/p50, GPU + CPU) + duman "
                     "(m3fd_duman/train tam-şeritli 62 kare, Kpters/Kpikisi × 6 senaryo; val'e bakılmaz); aşama 2 = H01 s0 Kpters + Kpikisi × 6 senaryo "
                     "— (a) uygulama + (e) çöküş DURDURUR (kart geçerlilik kapısı); (b)(c)(d) ozel_kurallar UYARI (kart: yön durdurmaz, s1/s2 her durumda "
                     "koşar); aşama 3 = H01 s1/s2 (son aşama; kurallar bilgi amaçlı, şef elle koşar). noop/Kp/K0 YENİDEN KOŞULMAZ (H13 koşumları sabit "
                     "referans). Etiketler `scripts/analysis/h13b_kp_control.py ozet --seedler 0,1,2`.",
        "kart": KAYNAK, "kart_mtime": kmt.isoformat(timespec="seconds"),
        "metrik": "h13b_ana", "metrik_tanim": "paket_gri = ort(p30_gri, p50_gri) mAP50 (birim koşumunda 1 = geçti)", "yon": "max",
        "referans_kosumlar": {"noop": ["20261209-004950_h13_h01_noop_s0", "20261209-012315_h13_h01_noop_s1", "20261209-012731_h13_h01_noop_s2"],
                              "Kp": ["20261209-010425_h13_h01_Kp_s0", "20261209-014228_h13_h01_Kp_s1", "20261209-014639_h13_h01_Kp_s2"],
                              "K0": ["20261209-005427_h13_h01_K0_s0", "20261209-011336_h13_h01_K0_s1", "20261209-011822_h13_h01_K0_s2"],
                              "_kaynak": "hypotheses/H13b.md üst tablo = results/analysis/h13_kahin_dolgu.json kosumlar (betik assert eder)"},
        "esikler_kart": {"MDE": 2.15, "e": 1.0, "BILGI_ters_G_ust": 0.88, "GENEL_ters_G_alt": 2.15, "BILGI_ters_0_ust": 1.0,
                         "GENEL_ters_0_alt": 3.01, "KURESEL_ikisi_G_alt": 2.03, "J_G_alt": 1.0,
                         "tavan_b": {"gri": 4.82, "sifir": 6.61, "satir": 3.19}, "tavan_c": {"p50": 31.0, "tutma": 0.95},
                         "tavan_d": 6.0, "tavan_e": 0.30, "a_olcek": 1e-6, "a_phat": 1e-12},
        "kart_beklenti_bantlari": KART_BANTLARI,
        "asama": {
            "1": {"aciklama": "birim testi (kart (a); GPU + CPU) + duman (kod yolu; val'e bakılmaz)",
                  "kurallar": [{"tur": "sonlu"},
                               {"tur": "aralik", "varyant": "h13b_birim", "alt": 1, "ust": 1, "kaynak": A + " — birim testi geçti = 1"},
                               {"tur": "aralik", "varyant": "h13b_duman_Kpters", "alt": 0.0, "ust": 100.0, "kaynak": "mAP50 tanımı (duman: yalnız kod yolu)"},
                               {"tur": "aralik", "varyant": "h13b_duman_Kpikisi", "alt": 0.0, "ust": 100.0, "kaynak": "mAP50 tanımı (duman: yalnız kod yolu)"},
                               {"tur": "kollar_farkli"},
                               ia("h13b_phat_fark_maks", 0.0, 1e-12, A + " (birim: 420 val karesi modelsiz p̂ ↔ H13 Kp s0/s1/s2)"),
                               ia("h13b_olcek_goreli_sapma_maks", 0.0, 1e-6, A)]
                  + uygulama_kurallari(val=False) + [{"tur": "min_kosum", "n": 3}]},
            "2": {"aciklama": "H01 s0 × {Kpters, Kpikisi} × 6 senaryo — (a) + (e) DURDURUR (kart geçerlilik kapısı); yön durdurmaz",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "kollar_farkli"}] + uygulama_kurallari(True)
                  + [{"tur": "sure_orani", "referans": "h13b_h01_Kpters", "en_cok": 3.0}, {"tur": "min_kosum", "n": 2}]},
            "3": {"aciklama": "H01 s1/s2 × {Kpters, Kpikisi} — son aşama, kurallar bilgi amaçlı (şef elle); (c)(d) burada İHLAL = İNCELE",
                  "kurallar": [{"tur": "sonlu"}, {"tur": "farkli_seedler_farkli"}, {"tur": "kollar_farkli"}] + uygulama_kurallari(True)
                  + bayrak_kurallari() + [{"tur": "min_kosum", "n": 4}]},
        },
        "ozel_kurallar": (
            [{"tur": "seed_aralik", "varyant": v, "metrik": m_, "alt": lo, "ust": hi, "seviye": "UYARI", "eksik_seviye": "UYARI",
              "asamalar": [2], "kaynak": k_ + " (aşama 2: kart yön/bayrakla durdurmaz → UYARI; özet etiketi düşürür)"}
             for v in ("h13b_h01_Kpters", "h13b_h01_Kpikisi")
             for m_, lo, hi, k_ in (("h13b_c_p50_maks", 0.0, 31.0, C), ("h13b_c_tutma_maks", 0.0, 0.95, C), ("h13b_delta_maks", -100.0, 6.0, D))]
            + [{"tur": "metrik_aralik", "varyant": v, "metrik": f"h13b_eksi_K0__{f}", "alt": -100.0, "ust": 1.0,
                "seviye": "UYARI" if asm == 2 else "İHLAL", "asamalar": [asm],
                "kaynak": B + f" — ort_s(paket_X − paket_K0) = Δ̄_X({f}) − Δ̄_K0({f}) (noop sadeleşir)"}
               for asm in (2, 3) for v in ("h13b_h01_Kpters", "h13b_h01_Kpikisi") for f in ("sifir", "gri", "satir")]
            + [{"tur": "seed_aralik", "varyant": v, "metrik": "h13b_delta_maks", "alt": -100.0, "ust": 6.0, "seedler": ["0", "1", "2"],
                "seviye": "İHLAL", "eksik_seviye": "UYARI", "asamalar": [3], "kaynak": D} for v in ("h13b_h01_Kpters", "h13b_h01_Kpikisi")]
        ),
        "_degisiklik_gunlugu": [f"{datetime.now():%Y-%m-%d %H:%M} (deney-yürütücü): ilk ön-kayıt; hiçbir h13b koşumu yok "
                                "(yalnız ozet kuru testi, sahte koşumlar geçici kökte)."],
    }
    hedef.write_text(json.dumps(BK, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"yazıldı: {hedef}")


if __name__ == "__main__":
    main()
