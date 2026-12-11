# -*- coding: utf-8 -*-
"""H11 kuyruk beklenti dosyaları (ön-kayıt) üreticisi — kart eşikleri AYNEN (hypotheses/H11.md 'Literatürde görülmemiş kadar iyi
eşiği' (a)–(f), 'Geçerlilik kapısı', 'Beklenen sonuç'); sayısal sınırlar modellerin KENDİ metrics.json'larından formülle.
Dosya zaten varsa ya da o kuyruğun herhangi bir koşumu varsa DURUR (ön-kayıt sonradan yazılmaz / ezilmez).

Kullanım: env/.venv/Scripts/python.exe variants/h11_padding/beklenti_uret.py --kuyruk k4-h11-d1|k4-h11-d2|k4-h11-d4 [--kok WS]
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

BURADA = Path(__file__).resolve().parent
sys.path.insert(0, str(BURADA))
from modeller import DALGALAR, MODELLER  # noqa: E402

TAVAN_A = 0.01
KAYNAK_A = "H11.md tavan (a): sıfır-dolgu yeniden değerlendirmesi modelin kendi metrics.json'ındaki p30/p50'den > 0.01 farklı → DUR, İNCELE (Colab↔yerel H09'da ≤ 0.0062)"
KURAL_GPU = "{\"nan_kes\":true,\"sabit_sn\":600,\"ilerleme_zorunlu_sn\":600}"
KURAL_CFT = "{\"nan_kes\":true,\"sabit_sn\":1200,\"ilerleme_zorunlu_sn\":1500}"
KART_BANTLARI = {
    "_not": "Kartın 'Beklenen sonuç' bantları — KURAL DEĞİL (sonucun yönü durdurmaz, kart 'Geçerlilik kapısı'); tahlilci için ön-kayıt kopyası.",
    "H05_s0": {"paket_0": 30.45, "D_G": [-8, -1], "D_G_merkez": -4, "D_S": [-9, -2], "D_S_merkez": -5},
    "H01_s0": {"paket_0": 22.30, "D_G": [-3, 2], "D_G_merkez": -0.5, "D_S": [-4, 2], "D_S_merkez": -1},
    "R_G(H05|H01)": [0.0, 0.9], "R_G_merkez": 0.45, "R_S(H05|H01)": [-0.1, 0.8], "R_S_merkez": 0.35,
    "onsel_H05": {"ÇÖKTÜ": 0.35, "ARA": 0.45, "ARA_icinde_DUZLUK": 0.20, "KORUNDU": 0.20},
    "H01|dual": {"Delta_0": 5.6, "R_f": [0.3, 1.1], "R_merkez": 0.7, "P_KORUNDU": 0.50},
    "dual_rgb_ir": {"D_G": [-3, 3], "D_S": [-4, 3], "merkez": 0, "not": "önceki-satırda FPPI artışı beklenir"},
    "GF_nms": {"D_f": [-5, 1], "merkez": -1.5, "p50_eksi_p30_sifir": 1.5, "G_ve_S_de_kuculur_P": 0.6},
    "H02_s0": {"D_f": [-3, 2]}, "KolA|KolB": {"R_f": [0.3, 1.1]}, "H06|H05": "bant yok, betimleyici",
    "etiket_kurali": "KORUNDU: her iki dolguda R_f ≥ 0.6 VE Δ_f ≥ 2.15 [n=3: 3/3 seed Δ_f > 0]; ÇÖKTÜ: her iki dolguda R_f < 0.3; ARA: geri kalanı; Δ_0 ≤ 1.0 → R yok"}


def ref(model_key):
    WS = BURADA.parents[1]
    m = json.loads((WS / "runs" / MODELLER[model_key]["run"] / "metrics.json").read_text(encoding="utf-8"))
    return m


def asama_sifir(anahtarlar):
    K = [{"tur": "sonlu"}]
    gruplar = {}
    for k in anahtarlar:
        gruplar.setdefault(MODELLER[k]["model"], []).append(k)
    for model, ks in gruplar.items():   # 'aralik' varyant içi seed ORTALAMASINA uygulanır → referans da aynı seed'lerin ortalaması
        ps, ac = [], []
        for k in ks:
            m = ref(k)
            ps.append((m["val_map50__paket_kaybi_p30"] + m["val_map50__paket_kaybi_p50"]) / 2)
            ac.append(f"{MODELLER[k]['run']} p30 {m['val_map50__paket_kaybi_p30']:.6f} p50 {m['val_map50__paket_kaybi_p50']:.6f}")
        p = sum(ps) / len(ps)
        K.append({"tur": "aralik", "varyant": f"h11_{model}_ref", "alt": p - TAVAN_A, "ust": p + TAVAN_A,
                  "kaynak": f"{KAYNAK_A}; ref paket ort (seed ort., n={len(ks)}) {p:.6f}: " + "; ".join(ac)})
    for s in ("paket_kaybi_p30", "paket_kaybi_p50"):
        K.append({"tur": "ikincil_aralik", "metrik": f"h11_ref_fark__val_map50__{s}", "alt": -TAVAN_A, "ust": TAVAN_A, "kaynak": KAYNAK_A})
    K += [{"tur": "ikincil_aralik", "metrik": "h11_esleme_ihlal", "alt": 0, "ust": 0, "kaynak": "H11.md tavan (c): düşen modalite / kayıp şerit sayısı bozulma.py bilgisi = bağımsız RNG yeniden üretimi"},
          {"tur": "ikincil_aralik", "metrik": "h11_tp_tutarsiz", "alt": 0, "ust": 0, "kaynak": "mekanizma sayacı eşlemesi = rakip_degerlendir.fp_say (gözlem kancası denetimi)"},
          {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": len(anahtarlar)}]
    return K


def asama_ek(anahtarlar, cift=None, n420=420):
    K = [{"tur": "sonlu"}, {"tur": "kollar_farkli"}, {"tur": "min_kosum", "n": len(anahtarlar)},
         {"tur": "ikincil_aralik", "metrik": "h11_esleme_ihlal", "alt": 0, "ust": 0, "kaynak": "H11.md tavan (c): ek senaryo ↔ ana senaryo eşlemesi (modalite, şerit dizisi, şerit dışı bayt-aynı, G = 128, S = kaynak satırı)"},
         {"tur": "ikincil_aralik", "metrik": "h11_esleme_denetlenen", "alt": 4 * n420, "ust": 4 * n420, "kaynak": "tavan (c) denetimi her val karesinde × 4 ek senaryo koştu (plasebo yakalayıcı: ek senaryo gerçekten uygulandı)"},
         {"tur": "ikincil_aralik", "metrik": "h11_tp_tutarsiz", "alt": 0, "ust": 0, "kaynak": "gözlem kancası denetimi"}]
    for f in ("gri", "satir"):
        K.append({"tur": "ikincil_aralik", "metrik": f"val_tutma__paket_kaybi_p50_{f}", "alt": 0.0, "ust": 0.95, "kaynak": "H11.md tavan (d): p50_f / temiz > 0.95 → KIRMIZI BAYRAK"})
        K.append({"tur": "ikincil_aralik", "metrik": f"h11_temiz_fark__paket_kaybi_p50_{f}", "alt": -100.0, "ust": 1.0, "kaynak": "H11.md tavan (d): p50_f > modelin temizi + 1.0 → KIRMIZI BAYRAK"})
    if cift:
        A, B = cift
        K.append({"tur": "yon_vs", "varyant": A, "referans": B, "beklenen": "+", "en_az": 0.0,
                  "kaynak": "H11.md 'Beklenen sonuç': R_G 0.0–0.9, R_S −0.1–0.8 → Δ_f ≳ 0 (BİLGİ AMAÇLI; son aşama, yön durdurmaz)"})
    return K


def ozel_kurallar(dalga):
    R = []
    if dalga == 1:
        for f in ("gri", "satir"):
            R.append({"tur": "esli_fark", "varyant": "h11_h05", "referans": "h11_h01", "metrik": f"h11_D__{f}", "seedler": ["0"],
                      "ust": 2.0, "eksik_seviye": "UYARI", "seviye": "İHLAL", "asamalar": [3],
                      "kaynak": f"H11.md tavan (e): D_{f}(H05) − D_{f}(H01) > +2.0 → imza dışı hata (ör. dolgu yanlış modalitede)"})
    if dalga == 2:
        for f in ("gri", "satir"):
            R.append({"tur": "seed_aralik", "varyant": "h11_dual", "metrik": f"h11_D__{f}", "seedler": ["0", "1", "2"], "alt": -100.0, "ust": 5.0,
                      "eksik_seviye": "UYARI", "seviye": "İHLAL", "asamalar": [3],
                      "kaynak": f"H11.md tavan (f): D_{f}(dual) > +5 → uygulama hatası"})
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kuyruk", required=True, choices=("k4-h11-d1", "k4-h11-d2", "k4-h11-d4"))
    ap.add_argument("--kok", default=str(BURADA.parents[1]))
    a = ap.parse_args()
    kok = Path(a.kok)
    hedef = kok / "queues" / f"{a.kuyruk}.beklenti.json"
    if hedef.exists():
        raise SystemExit(f"DUR: {hedef} zaten var (ön-kayıt ezilmez)")
    for c in (kok / "runs").glob("*/config.json"):
        if json.loads(c.read_text(encoding="utf-8")).get("kuyruk") == a.kuyruk:
            raise SystemExit(f"DUR: {a.kuyruk} kuyruğunun koşumu var ({c.parent.name}); beklenti sonradan yazılmaz")
    dalga = int(a.kuyruk[-1])
    anahtar = DALGALAR[dalga]
    ana = {"_aciklama": "", "metrik": "h11_ana", "yon": "max", "kart_beklenti_bantlari": KART_BANTLARI, "asama": {},
           "ozel_kurallar": ozel_kurallar(dalga),
           "_degisiklik_gunlugu": [f"{datetime.now():%Y-%m-%d %H:%M} (deney-yürütücü): ilk ön-kayıt, {a.kuyruk} kuyruğunun hiçbir koşumu yokken "
                                   f"(yalnız kuyruk dışı birim testi runs/*_h11_birim_s0; model değerlendirmesi yok)."]}
    if dalga == 1:
        ana["_aciklama"] = (
            "ÖN-KAYIT (deney-yürütücü, 2026-12-08; hypotheses/H11.md mtime'ından (14:21:15) SONRA, hiçbir H11 model değerlendirmesi yokken). "
            "YEREL kuyruk (GTX 1650, 0 L4), kademeli. Kart 'Geçerlilik kapısı' sırası: (1) bayt-aynılık + eşleme testi (tavan (b), (c)) → "
            "(2) dalga 1 sıfır referansları (tavan (a)) → (3) ek senaryolar. Tavan tutmazsa DUR, İNCELE; SONUCUN YÖNÜ DURDURMAZ. "
            "Ana metrik `h11_ana`: aşama 1 = bayt/eşleme/sabit uyuşmazlık toplamı (0 beklenir); aşama 2 = sıfır-dolgu paket ort. (yerel yeniden "
            "değerlendirme; modelin kendi metrics.json'ı ± 0.01); aşama 3 = ort(paket_G, paket_S). Aşama 3 son aşama → kuyruk kapısı koşmaz; kurallar "
            "bilgi amaçlı (`beklenti_kontrol.py --asama 3` + `scripts/beklenti_ozel.py --asama 3` elle). Etiketler (KORUNDU/ÇÖKTÜ/ARA), R_f ve tavan (a)–(f) "
            "`scripts/analysis/h11_padding.py ozet --dalga 1` ile. farkli_seedler_farkli uygulanmaz (n = 1 seed); sure_orani uygulanmaz (eğitim yok). "
            "Plasebo yakalayıcı: aşama 3 kollar_farkli + h11_esleme_denetlenen = 1680 (ek senaryolar gerçekten uygulandı); birim testi T4 (gri preds ≠ sıfır preds).")
        ana["asama"]["1"] = {"aciklama": "h11_bayt: 420 val × 2 ölçek (YOLO/CFT) × 9 ana senaryo eski/yeni bozulma.py bayt-aynı; 4 ek senaryo eşleme; sabitler; öz-test. CPU.",
                             "kurallar": [{"tur": "sonlu"},
                                          {"tur": "aralik", "varyant": "h11_bayt", "alt": 0, "ust": 0, "kaynak": "H11.md tavan (b) + (c): herhangi bir uyuşmazlık → DUR, İNCELE"},
                                          {"tur": "ikincil_aralik", "metrik": "h11_bayt_fark_toplam", "alt": 0, "ust": 0, "kaynak": "tavan (b): 9 ana senaryo, 420 val, eski = yeni"},
                                          {"tur": "ikincil_aralik", "metrik": "h11_hash_fark_senaryo", "alt": 0, "ust": 0, "kaynak": "tavan (b): senaryo başına toplu sha256 eşit"},
                                          {"tur": "ikincil_aralik", "metrik": "h11_esleme_ihlal", "alt": 0, "ust": 0, "kaynak": "tavan (c)"},
                                          {"tur": "ikincil_aralik", "metrik": "h11_sabit_degisti", "alt": 0, "ust": 0, "kaynak": "tavan (b): SENARYOLAR/BOZULMALAR/SENARYO_KODU/DDIL_ALT/FOTO_ALT/PARAM/SURUM, ozet_metrikleri değişmedi"},
                                          {"tur": "ikincil_aralik", "metrik": "h11_oztest_gecti", "alt": 1, "ust": 1, "kaynak": "tavan (b): --oztest"},
                                          {"tur": "ikincil_aralik", "metrik": "h11_n_goruntu", "alt": 420, "ust": 420, "kaynak": "kart: 420 val görüntüsü"},
                                          {"tur": "min_kosum", "n": 1}]}
        ana["asama"]["2"] = {"aciklama": "Sıfır-dolgu yerel yeniden değerlendirme (p30, p50): H05 s0, H01 s0 — tavan (a)", "kurallar": asama_sifir(anahtar)}
        ana["asama"]["3"] = {"aciklama": "Ek senaryolar (p30/p50 × gri/satır): H05 s0, H01 s0 — son aşama, kurallar bilgi amaçlı", "kurallar": asama_ek(anahtar, ("h11_h05", "h11_h01"))}
    else:
        ad = "dalga 2 (H01 s1/s2, taban dual s0–s2, RGB-only s0–s2, IR-only s0–s2, H02 s0; GF özet aşamasında preds'ten)" if dalga == 2 else \
             "dalga 4 (CFT taban s0–s2, H04 Kol A (ft20_md) s0–s2, Kol B (ft20) s0–s2; ağırlık = koşumun eval_ozet 'agirlik' dosyası: taban best.pt, kollar last.pt)"
        on = "aşama 1 = ağırlık kopyası (Drive → runs/<id>/egitim/weights/, sha256 → variants/h11_padding/agirliklar.json); " if dalga == 4 else ""
        ana["_aciklama"] = (
            f"ÖN-KAYIT (deney-yürütücü, 2026-12-08; H11.md mtime'ından SONRA, bu kuyruğun hiçbir koşumu yokken). YEREL kuyruk, kademeli: {ad}. "
            f"ÖNKOŞUL: k4-h11-d1 aşama 1 (bayt-aynılık, tavan (b)/(c)) GEÇMİŞ olmalı — şef bu kuyruğu ondan sonra başlatır. {on}"
            "aşama 2 = sıfır-dolgu yeniden değerlendirme (tavan (a), DURDURUR); aşama 3 = 4 ek senaryo (son aşama, kurallar bilgi amaçlı). "
            "Sonucun yönü durdurmaz. Etiketler `scripts/analysis/h11_padding.py ozet --dalga " + str(dalga) + "` ile.")
        n = 1
        if dalga == 4:
            ana["asama"]["1"] = {"aciklama": "ağırlık kopyası + sha256", "kurallar": [
                {"tur": "sonlu"}, {"tur": "aralik", "varyant": "h11_agirlik_d4", "alt": 9, "ust": 9, "kaynak": "kart 'Ebeveyn': dalga 4 = 9 CFT ağırlığı"}, {"tur": "min_kosum", "n": 1}]}
        ana["asama"]["2"] = {"aciklama": "sıfır-dolgu yeniden değerlendirme — tavan (a)", "kurallar": asama_sifir(anahtar)}
        cift = None if dalga == 2 else ("h11_kolA", "h11_kolB")   # d2'de H01 yalnız s1/s2 (s0 d1'de) → yön çifti özet betiğinde seed-eşli
        K = asama_ek(anahtar, cift)
        # tavan (f) yalnız taban dual'a (kart): ozel_kurallar seed_aralik h11_dual.h11_D__{gri,satir} ≤ +5 (beklenti_ozel.py --asama 3)
        ana["asama"]["3"] = {"aciklama": "4 ek senaryo — son aşama, kurallar bilgi amaçlı", "kurallar": K}
    hedef.write_text(json.dumps(ana, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"yazıldı: {hedef}")


if __name__ == "__main__":
    main()
