# -*- coding: utf-8 -*-
"""H15 v2 ön-kaydı (şef kararı 2026-12-09: (c)/(e) İNCELE kapandı, model değerlendirmesi görülmeden).
kuyruk/k4-h15-v2.jsonl = k4-h15.jsonl ile satır-aynı (bayt kopyası); kuyruk/k4-h15-v2.beklenti.json = v1 + aşama-1 (c)/(e) v2 ölçütü
+ _degisiklik_gunlugu. Koşum BAŞLATMAZ; dosyalar varsa üzerine yazmaz.
Kullanım: PYTHONUTF8=1 env/.venv/Scripts/python.exe varyantlar/h15_kodek/kuyruk_uret_v2.py"""
import copy
import json
from datetime import datetime
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
Q = WS / "kuyruk"
V1, V2 = "k4-h15", "k4-h15-v2"
GORELI, DOKULU, ERIM = 0.15, 0.30, 16   # scripts/analiz/h15_kodek.py E_GORELI_PAY, E_DOKULU_ESIK, DEBLOK_ERIM ile aynı
KAYNAK = "ŞEF KARARI 2026-12-09 (İNCELE kapandı; model değerlendirmesi görülmeden, araç sağlaması ölçümleriyle)"


def main():
    bp, kp = Q / f"{V2}.beklenti.json", Q / f"{V2}.jsonl"
    if bp.exists() or kp.exists():
        raise SystemExit(f"VAR: {bp.name} / {kp.name} — üzerine yazılmaz")
    if list((WS / "runs").glob("*_h15_*")):
        raise SystemExit("h15 koşumu zaten var — beklenti koşumdan ÖNCE yazılmalı")
    B1 = json.loads((Q / f"{V1}.beklenti.json").read_text(encoding="utf-8"))
    B = copy.deepcopy(B1)
    i = B["_aciklama"].index("BİLİNEN AÇIK İNCELE")
    B["_aciklama"] = (B["_aciklama"][:i].replace("ÖN-KAYIT (deney-yürütücü,", f"ÖN-KAYIT v2 (deney-yürütücü, {datetime.now():%Y-%m-%d %H:%M};", 1)
                      + "Aşama 1 (c)/(e) kuralları v2 ölçütüyle (şef kararı, _degisiklik_gunlugu); kart-AYNEN ± 4 / 0.30 bayrakları "
                        "(h15_bayrak_c, h15_bayrak_e) bilgi olarak metrics.json'da kalır, kapı kuralı değil. v1 (k4-h15) koşulmaz.")
    a1 = [
        {"tur": "sonlu"},
        {"tur": "aralik", "alt": 1, "ust": 1, "kaynak": f"hipotezler/H15.md geçerlilik kapısı aşama 1; h15_ana = v2 yapısal kapı ({KAYNAK})"},
        {"tur": "ikincil_aralik", "metrik": "h15_bayrak_b", "alt": 0, "ust": 0, "kaynak": "tavan (b) bit akışı (kart AYNEN)"},
        {"tur": "ikincil_aralik", "metrik": "h15_bayrak_c_yapisal", "alt": 0, "ust": 0,
         "kaynak": "tavan (c) kart AYNEN kısmı: kare sayısı, gizleme satırı, düşmeyen modalite, iki çalıştırma, girdi sha"},
        {"tur": "ikincil_aralik", "metrik": "h15_c_deblok_kapali_ihlal", "alt": 0, "ust": 0,
         "kaynak": f"tavan (c) v2-1 ({KAYNAK}): deblok KAPALI (-skip_loop_filter all) çözümde kayıp satırlar dışı kodek-temizle bit-eşit (araç sağlaması)"},
        {"tur": "ikincil_aralik", "metrik": "h15_bayrak_c_dis16", "alt": 0, "ust": 0,
         "kaynak": f"tavan (c) v2-2 ({KAYNAK}): deblok AÇIK ana çözümde (FFmpeg varsayılanı) kayıp satırların ± {ERIM} dışı kodek-temizle bit-eşit"},
        {"tur": "ikincil_aralik", "metrik": "h15_ikinci_calisma_ihlal", "alt": 0, "ust": 0, "kaynak": "tavan (c): iki çalıştırma bit-eşit"},
        {"tur": "ikincil_aralik", "metrik": "h15_onbellek_ihlal", "alt": 0, "ust": 0, "kaynak": "tavan (b)/(c) önbellek üretimi"},
        {"tur": "ikincil_aralik", "metrik": "h15_bayrak_e_v2", "alt": 0, "ust": 0,
         "kaynak": f"tavan (e) v2 ({KAYNAK}): f ∈ U, Z ve p30/p50 ayrı: pay_f ≤ pay_önceki-satır (S, aynı referansa) + {GORELI} VE dokulu bölge payı_f ≤ {DOKULU}"},
        {"tur": "ikincil_aralik", "metrik": "h15_sizinti_U_dokulu_maks", "alt": 0.0, "ust": DOKULU, "kaynak": f"tavan (e) v2 dokulu bölge ({KAYNAK})"},
        {"tur": "ikincil_aralik", "metrik": "h15_sizinti_Z_dokulu_maks", "alt": 0.0, "ust": DOKULU, "kaynak": f"tavan (e) v2 dokulu bölge ({KAYNAK})"},
        {"tur": "ikincil_aralik", "metrik": "h15_bayrak_d_psnr", "alt": 0, "ust": 0, "kaynak": "tavan (d): PSNR_Y < 32 dB (kart AYNEN)"},
        {"tur": "ikincil_aralik", "metrik": "h15_psnr_y_min", "alt": 32.0, "ust": 99.0, "kaynak": "tavan (d): PSNR_Y < 32 dB (kart AYNEN)"},
        {"tur": "ikincil_aralik", "metrik": "h15_kol_z_beklentiyle_ayni", "alt": 1, "ust": 1,
         "kaynak": "kart Kol Z karar ağacı: seçim model değerlendirmesinden önce beklentiye yazıldı"},
        {"tur": "min_kosum", "n": 3}]
    B["asama"]["1"] = {"aciklama": "aşama 1 (CPU, model yok): kart geçerlilik kapısı (b), (c) v2, (d)-PSNR, (e) v2, Kol Z — DURDURUR", "kurallar": a1}
    B["degisiklik_v1_v2"] = {"kaldirilan_kurallar": ["h15_bayrak_c (kart-AYNEN ± 4) [0,0]", "h15_bayrak_e (kart-AYNEN 0.30) [0,0]"],
                             "eklenen_kurallar": ["h15_bayrak_c_dis16", "h15_bayrak_e_v2", "h15_sizinti_U_dokulu_maks", "h15_sizinti_Z_dokulu_maks"],
                             "degismeyen": "aşama 2 ve 3 kuralları, kol_z, bantlar, tavan (a) teşhis prosedürü, kuyruk satırları (bayt-aynı)"}
    B["_degisiklik_gunlugu"] = [{
        "zaman": datetime.now().isoformat(timespec="seconds"),
        "kim": "deney-yürütücü (şef kararıyla)",
        "neden": (
            "Model değerlendirmesi görülmeden (runs/ altında hiçbir h15 koşumu yokken), yalnız aşama-1 araç sağlaması ölçümleriyle: "
            "(c) kart-AYNEN ± 4: 840 kayıplı karenin 684'ünde ihlal, fark ≤ 3 gri düzey, kayıp satırdan −3/+7 satır; aynı akışlar "
            "-skip_loop_filter all ile çözülünce kayıp satırlar dışında 0 ihlal → tek kaynak H.264 döngü-içi deblok kaskadı (kayıp MB'nin "
            "komşusundaki sağlam MB'nin kenar filtresi değişir), sızıntı ya da eşleme hatası değil. (e) kart-AYNEN 0.30: U p30 0.312, "
            "Z p30/p50 0.389/0.363; sızıntı yapamayan önceki-satır dolgusu aynı ölçüde 0.281/0.241, gri 0.016; dokulu bölgede U 0.186 / "
            "Z 0.266 → ölçü düz bölgelerde gizlemenin doğal başarısını sayıyor; bit akışında kayıp dilimler yok (alınan haritadan "
            "türetilir, gizleme sayısı = kayıp MB). Şef kararı: İNCELE kapandı, hata değil."),
        "degisiklik": (
            f"(c) → deblok kapalı çözümde kayıp satırlar dışı bit-eşit + deblok açık ana çözümde ± {ERIM} dışı bit-eşit; "
            f"(e) → pay_f ≤ pay_önceki-satır + {GORELI} VE dokulu pay ≤ {DOKULU}. Ana koşullar FFmpeg varsayılanı (deblok açık). "
            "Kenar basamağı, PSNR, QP ≈ 20: betimleyici not, kural değil. Kartın üst kısmı değişmedi (kart Sonuç/sapma notu)."),
        "kaynak": "sonuclar/analiz/h15_goruntu_yolo.json (c_teshis, sizinti_payi, v2_olcut); varyantlar/h15_kodek/README.md"}]
    bp.write_text(json.dumps(B, ensure_ascii=False, indent=1), encoding="utf-8")
    kp.write_bytes((Q / f"{V1}.jsonl").read_bytes())
    n = sum(1 for _ in kp.open(encoding="utf-8"))
    print(f"yazıldı {bp}\nyazıldı {kp} · {n} satır (k4-h15 ile bayt-aynı)")


if __name__ == "__main__":
    main()
